"""调度器结果交付链路单测：轮询中断/恢复、404、重试窗口、提交重试、OOM 拆组。

用假后端（实现 BackendClient 的同名方法）在进程内确定性地模拟：
  * 轮询路径暂时不可达（连接失败）后恢复；
  * 分组记录取不到（404）不再无限轮询；
  * 不可达超过重试窗口时批号仍收敛（不永久 processing）；
  * 提交失败后按幂等重试；
  * OOM 后左右子组按序提交、全部片段拿到向量；收妥后 ack。

运行（在仓库根目录）：
    PYTHONPATH=api python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import asyncio
import pathlib
import sys
import unittest

import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
# api/app 与 backend/app 同名，标准 discover 会先导入 backend/app；
# 这里以独立包名加载 api/app，避免与 backend 的包缓存冲突。
_API_APP_DIR = ROOT / "api" / "app"
_API_PKG = "api_app_under_test"
if _API_PKG not in sys.modules:
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        _API_PKG, _API_APP_DIR / "__init__.py",
        submodule_search_locations=[str(_API_APP_DIR)],
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_API_PKG] = _module
    _spec.loader.exec_module(_module)  # type: ignore[union-attr]

from api_app_under_test.backend_client import GroupNotFound  # noqa: E402
from api_app_under_test.config import ApiSettings  # noqa: E402
from api_app_under_test.scheduler import Scheduler  # noqa: E402
from api_app_under_test.store import BatchStore  # noqa: E402


class FakeBackend:
    """内存假后端：FIFO 语义 + 可注入的轮询/提交故障。"""

    def __init__(self, limit: int = 100, vector_dim: int = 8) -> None:
        self.limit = limit
        self.vector_dim = vector_dim
        self.groups: dict[str, dict] = {}
        self.order: list[str] = []
        self.submit_calls = 0
        self.ack_calls: list[str] = []
        #: 接下来 N 次 get_group 抛连接错误（模拟网络中断）
        self.poll_failures = 0
        #: 接下来 N 次 submit_group 抛连接错误
        self.submit_failures = 0
        #: 为 True 时 get_group 对不存在的分组抛 GroupNotFound（默认行为）
        self.running_polls = 2  # 每组先返回 running 的次数

    async def submit_group(self, group_id: str, batch_id: str, items: list[dict]) -> dict:
        self.submit_calls += 1
        if self.submit_failures > 0:
            self.submit_failures -= 1
            raise httpx.ConnectError("submit path down")
        if group_id in self.groups:  # 幂等
            return self.groups[group_id]
        lengths = [len(item["frames"]) for item in items]
        total = len(lengths) * max(lengths) if lengths else 0
        rec = {
            "group_id": group_id,
            "batch_id": batch_id,
            "status": "queued",
            "items": items,
            "lengths": lengths,
            "padded_total_frames": total,
            "limit": self.limit,
            "vector_dim": self.vector_dim,
            "vectors": None,
            "error": None,
            "_polls": 0,
        }
        if total > self.limit:
            rec["status"] = "oom"
            rec["error"] = {
                "code": "OUT_OF_MEMORY",
                "message": "padded total over limit",
                "padded_total_frames": total,
                "limit": self.limit,
            }
        self.groups[group_id] = rec
        self.order.append(group_id)
        return rec

    def _vector(self, item_index: int) -> list[float]:
        return [float(item_index + 1)] * self.vector_dim

    async def get_group(self, group_id: str) -> dict:
        if self.poll_failures > 0:
            self.poll_failures -= 1
            raise httpx.ConnectError("poll path down")
        rec = self.groups.get(group_id)
        if rec is None:
            raise GroupNotFound(group_id)
        rec["_polls"] += 1
        if rec["status"] == "queued" and rec["_polls"] > self.running_polls:
            rec["status"] = "running"
        elif rec["status"] == "running":
            rec["status"] = "succeeded"
            rec["vectors"] = [self._vector(i) for i in range(len(rec["items"]))]
            rec["vector_dim"] = self.vector_dim
        return rec

    async def ack_group(self, group_id: str) -> dict:
        rec = self.groups[group_id]
        rec["acked"] = True
        self.ack_calls.append(group_id)
        return rec

    async def get_groups_meta(self, group_ids: list[str]) -> dict[str, dict]:
        return {
            gid: self.groups.get(gid, {"group_id": gid, "status": "lost"})
            for gid in group_ids
        }

    async def aclose(self) -> None:
        pass


def make_settings(**overrides) -> ApiSettings:
    base = dict(
        host="127.0.0.1",
        port=8000,
        backend_url="http://fake:8001",
        poll_interval=0.01,
        backend_request_timeout=5.0,
        backend_retry_window=10.0,
        max_segments=12,
    )
    base.update(overrides)
    return ApiSettings(**base)


def frames(t: int, d: int = 4, value: float = 1.0) -> list[list[float]]:
    return [[value] * d for _ in range(t)]


class SchedulerDeliveryTests(unittest.IsolatedAsyncioTestCase):
    def _scheduler(self, backend: FakeBackend, **settings) -> tuple[Scheduler, BatchStore]:
        store = BatchStore()
        return Scheduler(store, backend, make_settings(**settings)), store  # type: ignore[arg-type]

    async def _wait_batch(self, batch, timeout: float = 3.0) -> None:
        end = asyncio.get_running_loop().time() + timeout
        while batch.status not in ("completed", "partial_failed", "failed"):
            if asyncio.get_running_loop().time() > end:
                raise AssertionError(f"batch {batch.batch_id} stuck in {batch.status}")
            await asyncio.sleep(0.01)

    async def test_poll_outage_then_recovery_keeps_batch_and_delivers_vectors(self) -> None:
        """轮询中断期间照常领批号/排队；恢复后凭原批号逐段取到向量。"""
        backend = FakeBackend(limit=1000)
        scheduler, store = self._scheduler(backend, poll_interval=0.01, backend_retry_window=10.0)
        from api_app_under_test.models import SegmentIn

        segs = [SegmentIn(id=f"s{i}", frames=frames(2)) for i in range(3)]

        backend.poll_failures = 100  # 前 100 次轮询都断网
        batch_a = store.create(segs)
        scheduler.start_batch(batch_a)
        await asyncio.sleep(0.05)
        # 中断期间：批号可查、状态仍 processing，分发记录可查（submitted/running）
        self.assertEqual(batch_a.status, "processing")
        self.assertTrue(all(d.status in ("submitted", "running") for d in batch_a.dispatches))
        # 中断期间提交新批：仍能领到批号并进入队列
        batch_b = store.create([SegmentIn(id="n0", frames=frames(2))])
        scheduler.start_batch(batch_b)
        self.assertIn(batch_b.batch_id, [b.batch_id for b in store.list()])
        await self._wait_batch(batch_a, timeout=5.0)
        await self._wait_batch(batch_b, timeout=5.0)
        self.assertEqual(batch_a.status, "completed")
        self.assertEqual(batch_b.status, "completed")
        for seg in batch_a.segments:
            self.assertEqual(seg.status, "done")
            self.assertIsNotNone(seg.vector)
            self.assertEqual(len(seg.vector), backend.vector_dim)
        self.assertTrue(all(d.acked for d in batch_a.dispatches))
        self.assertIn(batch_a.dispatches[0].group_id, backend.ack_calls)

    async def test_group_404_terminates_instead_of_polling_forever(self) -> None:
        backend = FakeBackend(limit=1000)
        scheduler, store = self._scheduler(backend, poll_interval=0.005, backend_retry_window=10.0)
        from api_app_under_test.models import SegmentIn

        batch = store.create([SegmentIn(id="x", frames=frames(2))])
        scheduler.start_batch(batch)
        # 等该组在被取走前就消失（模拟台账错误淘汰）；持续清除以防重试提交重建
        for _ in range(200):
            backend.groups.clear()
            if batch.dispatches and batch.dispatches[0].status == "lost":
                break
            await asyncio.sleep(0.002)
        await self._wait_batch(batch, timeout=2.0)
        self.assertEqual(batch.status, "failed")
        self.assertIn("GROUP_LOST", batch.segments[0].error or "")
        self.assertEqual(batch.dispatches[0].status, "lost")

    async def test_retry_window_exhausted_converges(self) -> None:
        backend = FakeBackend(limit=1000)
        scheduler, store = self._scheduler(backend, poll_interval=0.005, backend_retry_window=0.05)
        from api_app_under_test.models import SegmentIn

        batch = store.create([SegmentIn(id="x", frames=frames(2))])
        backend.poll_failures = 10_000
        scheduler.start_batch(batch)
        await self._wait_batch(batch, timeout=2.0)
        self.assertEqual(batch.status, "failed")
        self.assertIn("BACKEND_UNAVAILABLE", batch.segments[0].error or "")

    async def test_submit_failures_retried_then_delivered(self) -> None:
        backend = FakeBackend(limit=1000)
        scheduler, store = self._scheduler(backend, poll_interval=0.01, backend_retry_window=5.0)
        from api_app_under_test.models import SegmentIn

        batch = store.create([SegmentIn(id="x", frames=frames(2))])
        backend.submit_failures = 4
        scheduler.start_batch(batch)
        await self._wait_batch(batch, timeout=5.0)
        self.assertEqual(batch.status, "completed")
        self.assertGreaterEqual(backend.submit_calls, 5)
        self.assertEqual(batch.segments[0].status, "done")

    async def test_oom_split_submits_children_in_order_and_all_succeed(self) -> None:
        backend = FakeBackend(limit=40)  # 10 段 × 10 帧 = 100 > 40，单段 10 <= 40
        scheduler, store = self._scheduler(backend, poll_interval=0.005, backend_retry_window=5.0)
        from api_app_under_test.models import SegmentIn

        segs = [SegmentIn(id=f"s{i}", frames=frames(10)) for i in range(10)]
        batch = store.create(segs)
        scheduler.start_batch(batch)
        await self._wait_batch(batch, timeout=5.0)
        self.assertEqual(batch.status, "completed")
        self.assertEqual(batch.succeeded_count, 10)
        # 子组按左、右顺序提交（原序），拆组覆盖全部未成功下标
        submitted = [d for d in batch.dispatches]
        self.assertEqual(submitted[0].indices, list(range(10)))
        self.assertEqual(submitted[1].indices, list(range(0, 5)))
        self.assertEqual(submitted[2].indices, list(range(5, 10)))
        for d in submitted:
            self.assertTrue(d.acked)
        self.assertEqual(len(backend.order), len(set(backend.order)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
