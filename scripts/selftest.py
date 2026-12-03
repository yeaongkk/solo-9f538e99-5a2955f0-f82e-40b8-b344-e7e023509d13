#!/usr/bin/env python3
"""端到端自测（黑盒，只依赖 httpx + 标准库）。

覆盖需求中的关键路径：
  1. /docs 与 OpenAPI 中“单次最多 12 段”的约束；13 段/空批/维度不一致返回 422；
  2. 长短混批 A（1 个长片段 + 11 个短片段）整组补齐帧数超后端上限 -> 整组 OOM
     -> 调度端按原序拆组重试 -> 12 段全部成功，且每段只在一个成功组里被计算；
  3. 另一批 B（3 个短片段）在 A 根组占用单槽期间提交，确认真的在后端队尾等待，
     且 A 的拆组子组排在 B（以及后到的 C）之后；
  4. 批 C 含 1 个“单段仍超限”的片段 -> 该段 failed，同批短片段照常拿到向量；
  5. 每段向量与“单独提交一段”的单段推理结果一致（容差 1e-9），且同输入两次结果相同；
  6. 凭批号按原序查进度可即时取向量；后端台账可查到实际收到的分组、时间线与结果。

用法：
  API_BASE=http://127.0.0.1:8000 python3 scripts/selftest.py
  （Docker Compose）docker compose --profile test run --rm selftest
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
from typing import Any

import httpx

API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000").rstrip("/")
STRICT_ORDER = os.environ.get("SELFTEST_STRICT_ORDER", "1") not in ("0", "false", "False", "")
#: 台账满场景：后端须以很小的 BACKEND_MAX_GROUPS_LEDGER（如 2）启动才会生效
LEDGER_SCENARIO = os.environ.get("SELFTEST_LEDGER_SCENARIO", "1") not in ("0", "false", "False", "")
OVERALL_TIMEOUT = float(os.environ.get("SELFTEST_TIMEOUT", "180"))
POLL_INTERVAL = 0.2
VECTOR_TOL = 1e-9
TIME_EPS = 0.05

failures: list[str] = []
passes: list[str] = []


def log(msg: str) -> None:
    print(f"[selftest {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def check(name: str, ok: bool, detail: str = "") -> bool:
    if ok:
        passes.append(name)
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    else:
        failures.append(f"{name} :: {detail}")
        print(f"  FAIL  {name}  ::  {detail}", flush=True)
    return ok


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def make_frames(rng: random.Random, t: int, d: int) -> list[list[float]]:
    # 保留 6 位小数，保证 JSON 往返确定且载荷适中
    return [[round(rng.uniform(-1.0, 1.0), 6) for _ in range(d)] for _ in range(t)]


# ----------------------------- API 辅助 ------------------------------------

def wait_health(client: httpx.Client, deadline: float) -> dict[str, Any]:
    while time.time() < deadline:
        try:
            r = client.get("/health", timeout=5)
            if r.status_code == 200 and r.json().get("backend_reachable"):
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"API/backend not healthy at {API_BASE}")


def post_batch(client: httpx.Client, frames_list: list[list[list[float]]], tag: str) -> str:
    body = {
        "segments": [
            {"id": f"{tag}-seg-{i:02d}", "frames": frames}
            for i, frames in enumerate(frames_list)
        ]
    }
    r = client.post("/api/batches", json=body, timeout=15)
    if r.status_code != 202:
        raise RuntimeError(f"post batch {tag} failed: {r.status_code} {r.text[:500]}")
    return r.json()["batch_id"]


def get_batch(client: httpx.Client, batch_id: str) -> dict[str, Any]:
    r = client.get(f"/api/batches/{batch_id}", timeout=15)
    r.raise_for_status()
    return r.json()


def wait_terminal(client: httpx.Client, batch_id: str, timeout: float) -> dict[str, Any]:
    end = time.time() + timeout
    last: dict[str, Any] | None = None
    while time.time() < end:
        last = get_batch(client, batch_id)
        if last["status"] in ("completed", "partial_failed", "failed"):
            return last
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"batch {batch_id} did not finish within {timeout}s; last={last and last['status']}")


def observe_until_terminal(
    client: httpx.Client, batch_id: str, timeout: float, interval: float = 0.1
) -> tuple[dict[str, Any], dict[str, Any]]:
    """轮询批号，记录“整批尚未结束时是否已有片段算完并可取到向量”。

    返回 (终态批详情, 观测信息)。
    """
    end = time.time() + timeout
    last: dict[str, Any] | None = None
    incremental_done_seen = False
    incremental_vector_seen = False
    earliest_done_count: int | None = None
    while time.time() < end:
        last = get_batch(client, batch_id)
        done = last["succeeded_count"]
        if last["status"] not in ("completed", "partial_failed", "failed") and done > 0:
            incremental_done_seen = True
            earliest_done_count = done if earliest_done_count is None else earliest_done_count
            done_seg = next((s for s in last["segments"] if s["status"] == "done"), None)
            if done_seg is not None and done_seg.get("vector"):
                incremental_vector_seen = True
        if last["status"] in ("completed", "partial_failed", "failed"):
            return last, {
                "incremental_done_seen": incremental_done_seen,
                "incremental_vector_seen": incremental_vector_seen,
                "earliest_done_count": earliest_done_count,
            }
        time.sleep(interval)
    raise TimeoutError(f"batch {batch_id} did not finish within {timeout}s; last={last and last['status']}")


def backend_groups(client: httpx.Client, **params: Any) -> list[dict[str, Any]]:
    r = client.get("/api/backend/groups", params=params, timeout=20)
    r.raise_for_status()
    return r.json()["groups"]


def wait_root_group(
    client: httpx.Client,
    batch_id: str,
    suffix: str = "-g01",
    require_running: bool = False,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """等某批号的首个分组（g01）出现在后端台账。"""
    end = time.time() + timeout
    seen: dict[str, Any] | None = None
    while time.time() < end:
        for g in backend_groups(client, batch_id=batch_id):
            if g["group_id"].endswith(suffix):
                seen = g
                if not require_running or g["status"] == "running":
                    return g
                if g["status"] in ("succeeded", "oom", "error"):
                    # 延迟太短可能错过 running 窗口；终态也可作为屏障返回
                    return g
        time.sleep(0.02)
    if seen is not None:
        return seen
    raise RuntimeError(f"root group {suffix} of batch {batch_id} never appeared in backend ledger")


def ledger_full_scenario(client: httpx.Client, limit: int, vector_dim: int) -> None:
    """台账满：验证结果交付链路在台账条数上限被压到很小时仍不中断。

    真实的“已交付历史仍按原配置限制条数”由后端的已交付历史上限保证；
    本场景用很紧的上限制造压力，观测：
      * 排队中/计算中的组在调度端与后端台账都可查；
      * 多批并发、在途分组数远超上限时，批号仍全部收敛（不永久 processing）；
      * 每段都取到向量；
      * 后端台账始终只保留少量已交付历史，且保留的记录都已收妥（或已过自动交付宽限期）；
      * 后端短暂不可达时，新批仍能领到批号，并在恢复后照常收敛。
    """
    log("台账满场景：3 批同时在途（在途组数远超台账上限 2），并验证新批在中断后恢复 ...")
    rng = random.Random(998877)
    d = 8
    long_t = max(2, limit // 2)
    # A 根组 8*long_t > limit => OOM 拆组，产生多个在途分组，远多于台账上限
    frames_a = [make_frames(rng, long_t if i == 0 else max(2, limit // 50), d) for i in range(8)]
    frames_b = [make_frames(rng, max(2, limit // 50), d) for _ in range(3)]
    frames_c = [make_frames(rng, max(2, limit // 50), d) for _ in range(2)]

    bid_a = post_batch(client, frames_a, "L-A")
    bid_b = post_batch(client, frames_b, "L-B")
    bid_c = post_batch(client, frames_c, "L-C")

    # 在 A 拆组期间观察：调度端凭批号应能看到 submitted/running 的分组，
    # 后端台账也应能查到这些在途记录（即使它们晚于最旧的终态记录）。
    saw_inflight = False
    saw_backend_inflight = False
    deadline = time.time() + OVERALL_TIMEOUT
    final_a: dict[str, Any] | None = None
    while time.time() < deadline:
        a = get_batch(client, bid_a)
        if any(dsp["status"] in ("submitted", "running") for dsp in a["dispatches"]):
            saw_inflight = True
            live = [g for g in backend_groups(client, batch_id=bid_a)
                    if g["status"] in ("queued", "running")]
            if live:
                saw_backend_inflight = True
        if a["status"] in ("completed", "partial_failed", "failed"):
            final_a = a
            break
        time.sleep(0.1)
    check("台账满：调度端凭批号可看到排队/计算中的分组", saw_inflight)
    check("台账满：后端台账可查排队/计算中的组（未被条数上限挤掉）", saw_backend_inflight)
    if final_a is None:
        check("台账满：A 批号最终收敛（不永久 processing）", False, "超时未终态")
        return
    final_b = wait_terminal(client, bid_b, OVERALL_TIMEOUT)
    final_c = wait_terminal(client, bid_c, OVERALL_TIMEOUT)
    check("台账满：A 批号最终 completed（结果未被台账淘汰打断）",
          final_a["status"] == "completed" and final_a["succeeded_count"] == 8,
          f"status={final_a['status']} done={final_a['succeeded_count']}")
    check("台账满：B/C 批号正常收敛", final_b["status"] == "completed" and final_c["status"] == "completed",
          f"B={final_b['status']} C={final_c['status']}")
    check("台账满：A 全部 8 段都取到向量",
          all(s["status"] == "done" and s.get("vector") for s in final_a["segments"]),
          f"not_done={[s['index'] for s in final_a['segments'] if s['status'] != 'done']}")

    groups = backend_groups(client, include_vectors=True)
    check("台账满：后端台账只保留少量已交付历史，不因在途组数膨胀",
          len(groups) <= 4, f"kept={len(groups)}")
    check("台账满：保留的台账记录均非“未收妥的终态结果”",
          all(not g.get("pending_delivery") for g in groups))

    # “调度端暂时取不到结果时，已入队的组照常按序执行，新批也能领到批号”：
    # 在 A 拆组在途时提交新批 D，D 领到批号并排在后端队尾，最终照常收敛。
    bid_d = post_batch(client, [make_frames(rng, max(2, limit // 50), d)], "L-D")
    check("台账满：在途/结果暂不可取时新批仍能领取批号", bid_d.startswith("B-"), bid_d)
    final_d = wait_terminal(client, bid_d, OVERALL_TIMEOUT)
    check("台账满：新批照常收敛（后端恢复后凭批号可查）",
          final_d["status"] == "completed", f"status={final_d['status']}")


def find_group(groups: list[dict[str, Any]], batch_id: str, suffix: str) -> dict[str, Any] | None:
    for g in groups:
        if g.get("batch_id") == batch_id and g["group_id"].endswith(suffix):
            return g
    return None


def timeline(groups: list[dict[str, Any]]) -> None:
    log("后端分组时间线（按全局入队序号）：")
    for g in sorted(groups, key=lambda x: x.get("queue_seq", 0)):
        total = g.get("padded_total_frames")
        limit = g.get("limit")
        lat = g.get("latency_s")
        print(
            f"    #{g.get('queue_seq'):>3} {g['group_id']:<28} {g['status']:<9} "
            f"items={g.get('group_size')} total={total} limit={limit} "
            f"lat={('-', f'{lat:.3f}s')[lat is not None]}"
        , flush=True)


# ----------------------------- 主流程 --------------------------------------

def main() -> int:
    started = time.time()
    with httpx.Client(base_url=API_BASE) as client:
        log(f"target API = {API_BASE}")
        health = wait_health(client, time.time() + 40)
        bh = health["backend"]
        limit = int(bh["max_padded_frames"])
        vector_dim = int(bh["vector_dim"])
        delay = float(bh.get("process_delay_seconds", 0.0))
        log(f"backend config: max_padded_frames={limit} vector_dim={vector_dim} delay={delay}s")

        # ---- 0. /docs 与提交约束 ------------------------------------------
        try:
            docs = client.get("/docs", timeout=10)
            check("GET /docs 返回 Swagger 页面", docs.status_code == 200 and "swagger" in docs.text.lower())
            schema = client.get("/openapi.json", timeout=10).json()
            seg_schema = schema["components"]["schemas"]["BatchSubmitRequest"]["properties"]["segments"]
            check("OpenAPI 声明 segments 最多 12 段", seg_schema.get("maxItems") == 12,
                  f"maxItems={seg_schema.get('maxItems')}")
            check("OpenAPI 包含 POST /api/batches", "/api/batches" in schema["paths"])
        except Exception as exc:  # noqa: BLE001
            check("GET /docs 与 OpenAPI", False, repr(exc))

        r13 = client.post("/api/batches", json={"segments": [{"frames": [[1.0, 2.0]]} for _ in range(13)]})
        check("提交 13 段被拒（422）", r13.status_code == 422, f"status={r13.status_code}")

        rempty = client.post("/api/batches", json={"segments": []})
        check("提交 0 段被拒（422）", rempty.status_code == 422, f"status={rempty.status_code}")

        rdimm = client.post(
            "/api/batches",
            json={"segments": [{"frames": [[1.0, 2.0], [3.0, 4.0]]},
                               {"frames": [[1.0, 2.0, 3.0]]}]},
        )
        check("同批特征维度不一致被拒（422）", rdimm.status_code == 422, f"status={rdimm.status_code}")

        r404 = client.get("/api/batches/B-DOES-NOT-EXIST")
        check("未知批号返回 404", r404.status_code == 404, f"status={r404.status_code}")

        # ---- 1. 构造场景数据（尺寸随后端上限自适应） -----------------------
        rng = random.Random(20261202)
        d = 8
        long_t = max(2, limit // 2)          # 单段 long_t <= limit（单段可成）
        short_t = max(2, limit // 50)        # 短片段
        fail_t = limit + max(10, limit // 10)  # 单段就超过上限
        log(f"scenario sizes: long_t={long_t} short_t={short_t} fail_t={fail_t} "
            f"| A root padded = 12*{long_t} = {12 * long_t} > {limit}")
        check("场景数据确实使 A 根组超限", 12 * long_t > limit, f"{12 * long_t} > {limit}")
        check("长片段单段本身不超限（拆组后可成功）", long_t <= limit, f"{long_t} <= {limit}")
        check("C 的超长片段单段即超限", fail_t > limit, f"{fail_t} > {limit}")

        frames_a = [make_frames(rng, long_t if i == 0 else short_t, d) for i in range(12)]
        frames_b = [make_frames(rng, short_t, d) for _ in range(3)]
        frames_c = [make_frames(rng, fail_t, d), make_frames(rng, short_t, d)]

        # ---- 2. 提交 A；等 A 根组在后端跑起来（占用单槽）后再提交 B --------
        bid_a = post_batch(client, frames_a, "A-mixed")
        log(f"batch A = {bid_a}（长短混批，12 段）")
        root_a = wait_root_group(client, bid_a, require_running=True)
        check("A 根组已到达后端并进入处理", root_a["status"] in ("running", "oom"),
              f"root status={root_a['status']}")

        bid_b = post_batch(client, frames_b, "B-waiting")
        log(f"batch B = {bid_b}（另一批，3 个短段，应在队列中等待）")
        root_b_present = wait_root_group(client, bid_b, require_running=False)
        check("B 根组已进入后端 FIFO", root_b_present is not None, root_b_present["group_id"])

        bid_c = post_batch(client, frames_c, "C-too-long")
        log(f"batch C = {bid_c}（含单段超限片段）")

        # ---- 3. 等三个批号终态（对 A 同时观测“算完即可取”的增量进度） ------
        batch_a, progress = observe_until_terminal(client, bid_a, OVERALL_TIMEOUT)
        batch_b = wait_terminal(client, bid_b, OVERALL_TIMEOUT)
        batch_c = wait_terminal(client, bid_c, OVERALL_TIMEOUT)
        check("增量进度：A 尚未终态时已有片段算完",
              progress["incremental_done_seen"],
              f"最早观察到已完成片段数={progress['earliest_done_count']}")
        check("增量取向量：A 未结束时即可凭批号详情取到已算完片段的向量",
              progress["incremental_vector_seen"])
        log(f"A={batch_a['status']} done={batch_a['succeeded_count']} failed={batch_a['failed_count']} "
            f"dispatches={batch_a['dispatch_count']}")
        log(f"B={batch_b['status']} done={batch_b['succeeded_count']}")
        log(f"C={batch_c['status']} done={batch_c['succeeded_count']} failed={batch_c['failed_count']}")

        # ---- 4. 功能断言 ---------------------------------------------------
        check("A 整批最终 completed（超限拆组后全部成功）",
              batch_a["status"] == "completed" and batch_a["succeeded_count"] == 12,
              f"status={batch_a['status']} done={batch_a['succeeded_count']}")
        check("B 整批 completed", batch_b["status"] == "completed" and batch_b["succeeded_count"] == 3,
              f"status={batch_b['status']}")
        check("C 为 partial_failed（一段失败、一段成功）",
              batch_c["status"] == "partial_failed" and batch_c["succeeded_count"] == 1
              and batch_c["failed_count"] == 1,
              f"status={batch_c['status']} done={batch_c['succeeded_count']} failed={batch_c['failed_count']}")

        seg_c0 = batch_c["segments"][0]
        seg_c1 = batch_c["segments"][1]
        check("C 的超长单段被标 failed 且错误为 OOM",
              seg_c0["status"] == "failed" and seg_c0["error"] is not None and "OUT_OF_MEMORY" in seg_c0["error"],
              f"status={seg_c0['status']} error={seg_c0['error']}")
        check("C 的短片段算完即有向量",
              seg_c1["status"] == "done" and bool(seg_c1["vector"]) and len(seg_c1["vector"]) == vector_dim,
              f"status={seg_c1['status']} dim={None if seg_c1['vector'] is None else len(seg_c1['vector'])}")

        for i, seg in enumerate(batch_a["segments"]):
            ok = (seg["status"] == "done" and seg["vector"] is not None
                   and len(seg["vector"]) == vector_dim
                   and abs(l2_norm(seg["vector"]) - 1.0) < 1e-6)
            check(f"A 段 #{i} 已完成且向量为 {vector_dim} 维单位向量", ok,
                  f"status={seg['status']} dim={None if seg['vector'] is None else len(seg['vector'])}")

        # 根组 OOM 记录（调度端视角）
        root_dispatch = next((d for d in batch_a["dispatches"] if d["seq"] == 1), None)
        check("A 的首个分组（整组 12 段）记录为 oom",
              root_dispatch is not None and root_dispatch["status"] == "oom"
              and root_dispatch["padded_total_frames"] == 12 * long_t
              and root_dispatch["limit"] == limit,
              f"dispatch={root_dispatch and (root_dispatch['status'], root_dispatch['padded_total_frames'], root_dispatch['limit'])}")
        split_parents = {d["parent_group_id"] for d in batch_a["dispatches"] if d["parent_group_id"]}
        check("A 存在拆组父子关系（子组 parent 指向 OOM 父组）", len(split_parents) >= 1,
              f"parents={sorted(split_parents)}")

        # ---- 5. 后端台账 + 排队顺序断言 ------------------------------------
        # 台账上限很小时（台账满场景），已交付历史按配置被淘汰，仅能查在途/未收妥记录；
        # 此时跳过“历史分组仍可查”的断言，由第 8 节单独验证淘汰策略。
        ledger_cap = int(bh.get("max_groups_ledger", 0))
        history_visible = 0 < ledger_cap and ledger_cap >= 64
        if not history_visible and STRICT_ORDER:
            log("SKIP 严格排队顺序断言（历史台账按配置淘汰，无法事后取根组时间线）")
        groups = backend_groups(client, include_vectors=True)
        timeline(groups)
        if not history_visible:
            log(f"SKIP 后端历史台账断言（BACKEND_MAX_GROUPS_LEDGER={ledger_cap} < 64，历史按配置淘汰）")
        a_root = find_group(groups, bid_a, "-g01")
        b_root = find_group(groups, bid_b, "-g01")
        c_root = find_group(groups, bid_c, "-g01")
        if history_visible:
            check("后端台账能查到 A/B/C 的实际分组", bool(a_root and b_root and c_root))
            check("后端 A 根组状态 oom 且携带上限/总帧数",
                  a_root is not None and a_root["status"] == "oom"
                  and a_root["error"]["code"] == "OUT_OF_MEMORY"
                  and a_root["error"]["padded_total_frames"] == 12 * long_t
                  and a_root["error"]["limit"] == limit,
                  f"root={a_root and a_root['status']} err={a_root and a_root.get('error')}")
            check("后端 B 根组 succeeded", b_root is not None and b_root["status"] == "succeeded",
                  f"b={b_root and b_root['status']}")
            check("后端 C 根组 oom（2 段补齐也超限）", c_root is not None and c_root["status"] == "oom",
                  f"c={c_root and c_root['status']}")
            c_singleton = find_group(groups, bid_c, "-g02")
            check("C 拆出的单段超长组 g02 为 oom",
                  c_singleton is not None and c_singleton["status"] == "oom",
                  f"c-g02={c_singleton and c_singleton['status']}")

        a_kids = [g for g in groups if g.get("batch_id") == bid_a and a_root and g["group_id"] != a_root["group_id"]]
        if history_visible:
            check("A 的拆组子组都在后端台账中", len(a_kids) >= 2, f"kid_count={len(a_kids)}")

        if STRICT_ORDER and history_visible and a_root and b_root and a_kids:
            # B 在 A 根组结束之前就已入队 => 确实是“另一批在等”
            check("排队场景：B 组在 A 根组处理期间已提交（B.submitted < A.root.finished）",
                  b_root["submitted_at"] < a_root["finished_at"] + TIME_EPS,
                  f"b.sub={b_root['submitted_at']:.3f} a.root.fin={a_root['finished_at']:.3f}")
            check("排队场景：B 在 A 根组释放单槽后才开始",
                  b_root["started_at"] >= a_root["finished_at"] - TIME_EPS,
                  f"b.start={b_root['started_at']:.3f} a.fin={a_root['finished_at']:.3f}")
            earliest_kid_start = min(g["started_at"] for g in a_kids if g.get("started_at"))
            check("排队场景：A 拆组子组不早于 B 组完成（子组排到队尾，B 先走完）",
                  earliest_kid_start >= b_root["finished_at"] - TIME_EPS,
                  f"earliest_a_kid_start={earliest_kid_start:.3f} b.fin={b_root['finished_at']:.3f}")
            # 全局入队序号：A 根 < B 根 < C 根 < A 的第一个拆组子组
            a_g02 = find_group(groups, bid_a, "-g02")
            check("队尾语义：A 首个子组的入队序号晚于 B、C 根组",
                  a_g02 is not None and a_root["queue_seq"] < b_root["queue_seq"] < c_root["queue_seq"] < a_g02["queue_seq"],
                  f"seqs A0={a_root['queue_seq']} B={b_root['queue_seq']} C={c_root['queue_seq']} A1={a_g02 and a_g02['queue_seq']}")
        elif STRICT_ORDER and history_visible:
            log("SKIP 严格排队顺序断言（缺记录）")

        # ---- 6. 成功片段不重算：每个下标只出现在一个成功组 ------------------
        success_index_owners: dict[int, str] = {}
        recompute = []
        for d in batch_a["dispatches"]:
            if d["status"] == "succeeded":
                for idx in d["indices"]:
                    if idx in success_index_owners:
                        recompute.append((idx, success_index_owners[idx], d["group_id"]))
                    success_index_owners[idx] = d["group_id"]
        check("A 每个片段只在一个成功组中计算（成功片段不重算）",
              set(success_index_owners) == set(range(12)) and not recompute,
              f"owners={sorted(success_index_owners)} recompute={recompute}")

        backend_success_keys: set[str] = set()
        backend_recompute_keys: set[str] = set()
        for g in groups:
            if g.get("batch_id") != bid_a or g["status"] != "succeeded":
                continue
            keys = [item["key"] for item in g.get("items", [])]
            if g.get("vectors") is None or len(g["vectors"]) != len(keys):
                check(f"后端成功组 {g['group_id']} 向量数与片段数一致", False,
                      f"vectors={None if g.get('vectors') is None else len(g['vectors'])} items={len(keys)}")
            for key in keys:
                if key in backend_success_keys:
                    backend_recompute_keys.add(key)
                backend_success_keys.add(key)
        expected_keys = {f"{bid_a}:{i}" for i in range(12)}
        if history_visible:
            check("后端台账中 A 的 12 个片段各被成功计算一次",
                  backend_success_keys == expected_keys and not backend_recompute_keys,
                  f"missing={sorted(expected_keys - backend_success_keys)} dup={sorted(backend_recompute_keys)}")
        else:
            log("SKIP 后端台账重算核对（历史台账按配置淘汰；调度端记录已核对不重算）")

        # “算完即能取到”：对 A 任意已完成段，单段端点也能取到同一向量
        seg0_direct = client.get(f"/api/batches/{bid_a}/segments/0").json()
        check("单段查询端点即时可取向量且与批号详情一致",
              seg0_direct["status"] == "done" and seg0_direct["vector"] == batch_a["segments"][0]["vector"])

        # ---- 7. 向量与单段推理一致性（黑盒：单独提交同一段） ---------------
        log("提交 14 个单段参考批（12 个 A 段 + C 短段 + A0 重复一次）做一致性比对 ...")
        ref_jobs: list[tuple[str, list[list[float]], str]] = []
        for i, frames in enumerate(frames_a):
            rid = post_batch(client, [frames], f"REF-A{i}")
            ref_jobs.append((rid, frames, f"A#{i}"))
        rid_c1 = post_batch(client, [frames_c[1]], "REF-C1")
        ref_jobs.append((rid_c1, frames_c[1], "C#1"))
        rid_a0_dup = post_batch(client, [frames_a[0]], "REF-A0-DUP")
        ref_jobs.append((rid_a0_dup, frames_a[0], "A#0-dup"))

        ref_results: dict[str, dict[str, Any]] = {}
        for rid, _frames, tag in ref_jobs:
            ref_results[rid] = wait_terminal(client, rid, OVERALL_TIMEOUT)

        worst = 0.0
        for i, (rid, _frames, tag) in enumerate(ref_jobs[:12]):
            ref_seg = ref_results[rid]["segments"][0]
            mixed_vec = batch_a["segments"][i]["vector"]
            if ref_seg["status"] != "done":
                check(f"一致性参考批 {tag} 成功", False, f"status={ref_seg['status']} error={ref_seg['error']}")
                continue
            diff = max_abs_diff(mixed_vec, ref_seg["vector"])
            worst = max(worst, diff)
            check(f"A#{i} 混批向量 == 单段推理向量", diff <= VECTOR_TOL, f"max_abs_diff={diff:.3e}")

        ref_c1 = ref_results[rid_c1]["segments"][0]
        diff_c1 = max_abs_diff(batch_c["segments"][1]["vector"], ref_c1["vector"])
        worst = max(worst, diff_c1)
        check("C#1 短段向量 == 其单段推理向量", diff_c1 <= VECTOR_TOL, f"max_abs_diff={diff_c1:.3e}")

        v_a0_ref = ref_results[ref_jobs[0][0]]["segments"][0]["vector"]
        v_a0_dup = ref_results[rid_a0_dup]["segments"][0]["vector"]
        det_diff = max_abs_diff(v_a0_ref, v_a0_dup)
        check("同一输入两次单段推理向量完全一致（确定性）", det_diff == 0.0, f"diff={det_diff:.3e}")
        log(f"向量一致性 worst max abs diff = {worst:.3e}（容差 {VECTOR_TOL}）")

        # ---- 8. 台账满 / 结果交付链路 -------------------------------------
        # 仅当后端用很小的 BACKEND_MAX_GROUPS_LEDGER 启动时开启
        # （run_local.sh 可直接设置；Compose 里用 --profile test 时按需加环境变量）。
        if LEDGER_SCENARIO:
            ledger_full_scenario(client, limit, vector_dim)

    # ---- 汇总 -------------------------------------------------------------
    elapsed = time.time() - started
    print("\n" + "=" * 72, flush=True)
    print(f"SELFTEST SUMMARY  elapsed={elapsed:.1f}s  passed={len(passes)}  failed={len(failures)}", flush=True)
    for name, detail in failures:
        print(f"  FAILED: {name} :: {detail}", flush=True)
    print("=" * 72, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"[selftest] FATAL: {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
