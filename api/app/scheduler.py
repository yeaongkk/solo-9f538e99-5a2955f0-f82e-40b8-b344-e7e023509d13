"""批号调度器：把一批片段编成组发给单槽后端，并在 OOM 时拆组重试。

关键规则（与需求一一对应）
--------------------------
1. 一个批号对应一个异步任务；初始把整批（≤12 段）作为一个组发出。
2. 调度端事先不知道后端帧数上限；只有收到后端 ``oom`` 终态才知道超限，
   响应里带 ``padded_total_frames`` 与 ``limit``。
3. OOM 且组内多于 1 段：按原序二等分拆成两个子组，**先连续提交两个子组**，
   它们会按提交顺序排到后端单槽 FIFO 的队尾（其他批号已在排队的组不受影响）。
4. OOM 且只剩 1 段：该段永久标记 ``failed``（单段仍超限）。
5. 只有 ``succeeded`` 组里的片段会被标记 done 并写入向量；拆组只覆盖尚未
   成功的下标，因此成功片段绝不会重算；每个片段在整批中至多有一个成功组。
6. 片段状态/向量在算完的那一刻即写入 store，``GET /api/batches/{id}`` 可即时取到。
7. 取到终态结果后立即向后端 ``ack`` 确认收妥；后端在收妥前不会淘汰该记录，
   所以“结果交付链路”不会因台账条数上限而中断。查询返回 404（分组确实
   不可取回）时按 ``lost`` 终止等待并给出明确错误，批号不会永久停在处理中。
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from .backend_client import BackendClient, GroupNotFound
from .config import ApiSettings
from .store import Batch, BatchStore, Dispatch

logger = logging.getLogger("speech.scheduler")

TERMINAL_BACKEND_STATUSES = {"succeeded", "oom", "error"}


class Scheduler:
    def __init__(self, store: BatchStore, client: BackendClient, settings: ApiSettings) -> None:
        self.store = store
        self.client = client
        self.settings = settings
        self._tasks: set[asyncio.Task[None]] = set()

    # ---- 批号生命周期 -----------------------------------------------------
    def start_batch(self, batch: Batch) -> None:
        task = asyncio.create_task(self._run_batch(batch), name=f"batch-{batch.batch_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.client.aclose()

    async def _run_batch(self, batch: Batch) -> None:
        batch.status = "processing"
        logger.info("batch %s started with %d segments", batch.batch_id, len(batch.segments))
        try:
            await self._settle(batch, await self._submit(batch, list(range(len(batch.segments))), None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 调度侧兜底：避免批号永远停在 processing
            logger.exception("batch %s scheduler failure: %r", batch.batch_id, exc)
            for seg in batch.segments:
                if seg.status not in ("done", "failed"):
                    seg.status = "failed"
                    seg.error = f"SCHEDULER_ERROR: {exc!r}"
            # 让所有尚未落地的分发记录收敛为 error，台账里不会残留 submitted
            for dispatch in batch.dispatches:
                if dispatch.status in ("submitted", "running"):
                    dispatch.status = "error"
                    dispatch.finished_at = time.time()
                    dispatch.error = {
                        "code": "SCHEDULER_ERROR",
                        "message": repr(exc),
                    }
        finally:
            done = batch.succeeded_count
            failed = batch.failed_count
            if failed == 0:
                batch.status = "completed"
            elif done > 0:
                batch.status = "partial_failed"
            else:
                batch.status = "failed"
            batch.finished_at = time.time()
            logger.info(
                "batch %s finished: status=%s done=%d failed=%d dispatches=%d",
                batch.batch_id, batch.status, done, failed, len(batch.dispatches),
            )

    # ---- 只读查询同步 -----------------------------------------------------
    async def sync_batch(self, batch: Batch) -> None:
        """把尚未终态的分发记录与后端台账对齐，供值班员凭批号查询。

        只读：不拆分、不重试、不写向量。即使调度任务意外缺失，排队中/计算中
        的组也能通过批号看到真实状态，批号不会“一直显示处理中”。
        """
        pending = [d for d in batch.dispatches if d.status in ("submitted", "running")]
        if not pending:
            return
        try:
            metas = await self.client.get_groups_meta([d.group_id for d in pending])
        except Exception as exc:  # 后端不可达时查询照常返回已有快照
            logger.warning("sync batch %s failed: %r", batch.batch_id, exc)
            return
        changed = False
        for dispatch in pending:
            meta = metas.get(dispatch.group_id)
            if meta is None:
                continue
            if meta.get("status") == "lost":
                dispatch.status = "lost"
                dispatch.finished_at = time.time()
                dispatch.error = {
                    "code": "GROUP_LOST",
                    "message": f"后端分组 {dispatch.group_id} 已不在台账中，无法取回结果",
                }
                changed = True
            elif dispatch.status == "submitted" and meta.get("status") == "running":
                dispatch.status = "running"
                changed = True
            if meta.get("padded_total_frames") is not None:
                dispatch.padded_total_frames = meta["padded_total_frames"]
            if meta.get("limit") is not None:
                dispatch.limit = meta["limit"]
            if not dispatch.acked and meta.get("acked"):
                dispatch.acked = True
        if changed:
            logger.info("batch %s dispatch status synced from backend", batch.batch_id)

    # ---- 分组提交与结果等待 ----------------------------------------------
    def _mark_group_lost(self, batch: Batch, dispatch: Dispatch, code: str, detail: str) -> None:
        """提交阶段失败：该组覆盖的片段判失败，批号可正常收敛。"""
        dispatch.status = "lost"
        dispatch.finished_at = time.time()
        dispatch.error = {
            "code": code,
            "message": f"分组 {dispatch.group_id} 未能交付：{detail}",
            "group_id": dispatch.group_id,
        }
        for idx in dispatch.indices:
            seg = batch.segments[idx]
            if seg.status != "done":
                seg.status = "failed"
                seg.error = f"{code}: {detail}"
        logger.error("batch %s dispatch %s delivery failed: %s %s",
                     batch.batch_id, dispatch.group_id, code, detail)

    async def _submit(
        self,
        batch: Batch,
        indices: list[int],
        parent_group_id: str | None,
    ) -> Dispatch:
        seq = batch.next_seq()
        group_id = f"{batch.batch_id}-g{seq:02d}"
        dispatch = Dispatch(
            seq=seq,
            group_id=group_id,
            indices=list(indices),
            parent_group_id=parent_group_id,
            submitted_at=time.time(),
            status="submitted",
        )
        batch.dispatches.append(dispatch)

        items = [
            {"key": f"{batch.batch_id}:{idx}", "frames": batch.segments[idx].frames}
            for idx in indices
        ]
        await self._submit_with_retry(batch, dispatch, items)
        if dispatch.status == "lost":
            return dispatch

        for idx in indices:
            seg = batch.segments[idx]
            seg.attempts += 1
            seg.group_id = group_id
            if seg.status != "done":
                seg.status = "running"
        logger.info(
            "batch %s dispatch %s indices=%s parent=%s",
            batch.batch_id, group_id, indices, parent_group_id,
        )
        return dispatch

    async def _submit_with_retry(
        self,
        batch: Batch,
        dispatch: Dispatch,
        items: list[dict[str, Any]],
    ) -> None:
        """向后端提交分组。

        入队语义：后端返回 2xx 即已受理（幂等，同 group_id 重复提交返回原记录）；
        只有连接失败/超时（无法确认是否已受理）才按幂等语义安全重试，
        重试窗口与轮询一致；后端已受理的组在调度端看不到时（超时但已入队）
        会照常按序执行，恢复后凭原 group_id 取回结果。
        4xx（请求体被拒）不重试，直接判该组不可交付。
        """
        group_id = dispatch.group_id
        deadline = time.time() + self.settings.backend_retry_window
        last_error: str = ""
        attempt = 0
        while True:
            try:
                await self.client.submit_group(group_id, batch.batch_id, items)
                return
            except GroupNotFound:  # 提交接口不会返回 404；防御性处理
                self._mark_group_lost(batch, dispatch, "GROUP_LOST", "后端分组不可取回")
                return
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code < 500:
                    self._mark_group_lost(
                        batch, dispatch, "SUBMIT_REJECTED",
                        f"{exc.response.status_code}: {exc.response.text[:200]}",
                    )
                    return
                last_error = repr(exc)
            except httpx.HTTPError as exc:
                last_error = repr(exc)
            if time.time() >= deadline:
                self._mark_group_lost(
                    batch, dispatch, "BACKEND_UNAVAILABLE",
                    f"{self.settings.backend_retry_window:.0f}s 内未能确认提交：{last_error}",
                )
                return
            attempt += 1
            backoff = min(
                self.settings.poll_interval * (2 ** min(attempt, 6)),
                max(self.settings.poll_interval, 2.0),
            )
            logger.warning(
                "submit %s not accepted (%s); retry %d in %.2fs",
                group_id, last_error, attempt, backoff,
            )
            await asyncio.sleep(backoff)

    async def _wait_terminal(self, dispatch: Dispatch) -> dict[str, Any]:
        """轮询后端分组终态。

        * 传输层抖动（超时/连接失败/5xx）：在 ``BACKEND_RETRY_WINDOW`` 内重试，
          不改变分组语义；后端恢复后凭原 group_id 照常取到结果（分段取向量）；
        * 404：分组在后端台账中不可取回 —— 明确终止，避免批号永久处理中。
        """
        deadline = time.time() + self.settings.backend_retry_window
        while True:
            try:
                record = await self.client.get_group(dispatch.group_id)
            except GroupNotFound:
                dispatch.finished_at = time.time()
                dispatch.latency_s = dispatch.finished_at - dispatch.submitted_at
                dispatch.status = "lost"
                dispatch.error = {
                    "code": "GROUP_LOST",
                    "message": (
                        f"后端分组 {dispatch.group_id} 已不在台账中，无法取回结果；"
                        "请检查后端台账保留策略与调度端确认(ack)是否生效"
                    ),
                    "group_id": dispatch.group_id,
                }
                logger.error(
                    "batch %s group %s lost: backend has no record for it",
                    dispatch.group_id.split("-g")[0], dispatch.group_id,
                )
                return {"status": "lost", "error": dispatch.error}
            except httpx.HTTPError as exc:
                if time.time() >= deadline:
                    dispatch.finished_at = time.time()
                    dispatch.latency_s = dispatch.finished_at - dispatch.submitted_at
                    dispatch.status = "lost"
                    dispatch.error = {
                        "code": "BACKEND_UNAVAILABLE",
                        "message": (
                            f"后端 {self.settings.backend_retry_window:.0f}s 内不可达，"
                            f"分组 {dispatch.group_id} 结果未取回"
                        ),
                        "group_id": dispatch.group_id,
                        "last_error": repr(exc),
                    }
                    logger.error(
                        "batch %s group %s backend unavailable past retry window: %r",
                        dispatch.group_id.split("-g")[0], dispatch.group_id, exc,
                    )
                    return {"status": "lost", "error": dispatch.error}
                logger.warning("poll %s backend error: %r; retrying", dispatch.group_id, exc)
                await asyncio.sleep(self.settings.poll_interval)
                continue
            status = record.get("status")
            if status in TERMINAL_BACKEND_STATUSES:
                dispatch.finished_at = time.time()
                dispatch.latency_s = dispatch.finished_at - dispatch.submitted_at
                return record
            await asyncio.sleep(self.settings.poll_interval)

    async def _ack(self, dispatch: Dispatch) -> None:
        """结果已落地调度端后，向后端确认收妥，解除该记录的交付保持。"""
        try:
            await self.client.ack_group(dispatch.group_id)
            dispatch.acked = True
        except (GroupNotFound, httpx.HTTPError) as exc:
            # ack 失败不影响已落地的结果；记录告警，后端仍会在自动宽限期后转为历史
            logger.warning("ack %s failed: %r", dispatch.group_id, exc)

    # ---- 结果落地 + OOM 拆组递归 -----------------------------------------
    async def _settle(self, batch: Batch, dispatch: Dispatch) -> None:
        record = await self._wait_terminal(dispatch)
        status = record.get("status")
        dispatch.padded_total_frames = record.get("padded_total_frames")
        dispatch.limit = record.get("limit")

        if status == "succeeded":
            dispatch.status = "succeeded"
            # 先确认收妥再落地向量：保证后端记录在调度端写入前不会转为可淘汰历史，
            # 交付链路没有“取到结果但未落盘”的空窗
            await self._ack(dispatch)
            vectors = record.get("vectors") or []
            vector_dim = record.get("vector_dim")
            # 后端返回的 vectors 与提交 items（即 indices 顺序）逐一对齐
            if len(vectors) != len(dispatch.indices):
                raise RuntimeError(
                    f"group {dispatch.group_id} vector count {len(vectors)} "
                    f"!= segment count {len(dispatch.indices)}"
                )
            for idx, vector in zip(dispatch.indices, vectors):
                seg = batch.segments[idx]
                seg.status = "done"
                seg.vector = list(vector)
                seg.vector_dim = vector_dim
                seg.error = None
                seg.succeeded_group_id = dispatch.group_id
            logger.info(
                "batch %s group %s succeeded for indices=%s frames=%s",
                batch.batch_id, dispatch.group_id, dispatch.indices,
                dispatch.padded_total_frames,
            )
            return

        error = record.get("error") or {"code": "BACKEND_ERROR", "message": f"status={status}"}
        dispatch.error = error

        if status == "lost":
            # 结果已不可取回：该组覆盖的片段全部失败，批号立即收敛，不再无限轮询
            for idx in dispatch.indices:
                seg = batch.segments[idx]
                if seg.status != "done":
                    seg.status = "failed"
                    seg.error = f"{error.get('code', 'GROUP_LOST')}: {error.get('message', '')}"
            return

        if status == "oom":
            dispatch.status = "oom"
            # OOM 明细已取到，父组结果消费完毕，确认收妥
            await self._ack(dispatch)
            logger.warning(
                "batch %s group %s OOM indices=%s total=%s limit=%s",
                batch.batch_id, dispatch.group_id, dispatch.indices,
                error.get("padded_total_frames"), error.get("limit"),
            )
        else:
            dispatch.status = "error"
            await self._ack(dispatch)
            logger.error(
                "batch %s group %s backend error: %s",
                batch.batch_id, dispatch.group_id, error,
            )

        # 单段组仍失败（OOM 或后端错误）=> 该段失败，不再拆分
        if len(dispatch.indices) == 1:
            idx = dispatch.indices[0]
            seg = batch.segments[idx]
            seg.status = "failed"
            code = error.get("code", status.upper())
            message = error.get("message", str(error))
            seg.error = f"{code}: {message}"
            return

        # 多段组失败：按原序二等分拆成两个子组。
        # 先按顺序把两个子组都提交到后端，保证它们作为一组排到单槽队尾，
        # 且左子组先于右子组入队；随后并发等待两个子组的终态。
        mid = len(dispatch.indices) // 2
        left_indices = dispatch.indices[:mid]
        right_indices = dispatch.indices[mid:]
        left_dispatch = await self._submit(batch, left_indices, dispatch.group_id)
        right_dispatch = await self._submit(batch, right_indices, dispatch.group_id)
        await asyncio.gather(
            self._settle(batch, left_dispatch),
            self._settle(batch, right_dispatch),
        )
