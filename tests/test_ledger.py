"""后端单槽队列/台账单测：台账条数上限只淘汰已交付历史，结果交付保持。

运行（在仓库根目录）：
    PYTHONPATH=backend python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import asyncio
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import BackendSettings  # noqa: E402
from app.models import GroupItemIn  # noqa: E402
from app.queue import GroupLedger  # noqa: E402


def make_settings(ledger_size: int, grace: float, delay: float = 0.0) -> BackendSettings:
    return BackendSettings(
        host="127.0.0.1",
        port=8001,
        max_padded_frames=100,
        process_delay_seconds=delay,
        vector_dim=8,
        engine_seed=1,
        max_groups_ledger=ledger_size,
        ack_grace_seconds=grace,
    )


def one_item(key: str, frames: int = 2) -> GroupItemIn:
    return GroupItemIn(key=key, frames=[[1.0] * 4 for _ in range(frames)])


class LedgerRetentionTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, ledger: GroupLedger, gids: list[str]) -> None:
        ledger.start()
        for gid in gids:
            ledger.submit([one_item(gid)], group_id=gid)
        # 等队列排空
        while ledger.queue_depth > 0 or ledger.busy:
            await asyncio.sleep(0.005)
        await ledger.stop()

    async def test_queued_and_running_records_survive_ledger_cap(self) -> None:
        """台账上限 2、同时在途 4 组：排队/计算中的记录不能被挤掉。"""
        ledger = GroupLedger(make_settings(ledger_size=2, grace=0.0, delay=0.12))
        ledger.start()
        gids = [f"g{i:02d}" for i in range(1, 5)]
        for gid in gids:
            ledger.submit([one_item(gid)], group_id=gid)
        # 第一组处理中，其余排队
        await asyncio.sleep(0.05)
        await asyncio.sleep(0.05)
        for gid in gids:
            self.assertIn(gid, [r.group_id for r in ledger.list_records()],
                           f"{gid} 在排队/计算中时被台账挤掉")
        while ledger.queue_depth > 0 or ledger.busy:
            await asyncio.sleep(0.005)
        await ledger.stop()

    async def test_unacked_terminal_result_survives_until_ack(self) -> None:
        """终态结果在调度端 ack 之前一直可查；ack 后按条数淘汰最旧的历史。"""
        ledger = GroupLedger(make_settings(ledger_size=1, grace=10_000.0))
        await self._run(ledger, ["g01", "g02"])
        # _run 已停掉 worker；为后续提交重新启动
        ledger.start()
        self.assertIsNotNone(ledger.get("g01"))
        self.assertIsNotNone(ledger.get("g02"))
        # 再提交 g03 用于触发重新计数
        ledger.submit([one_item("g03")], group_id="g03")
        while ledger.queue_depth > 0 or ledger.busy:
            await asyncio.sleep(0.005)
        await ledger.stop()
        # 三个终态结果都未 ack：都保留，不会被上限 1 挤掉
        for gid in ("g01", "g02", "g03"):
            self.assertTrue(ledger.get(gid).pending_delivery)
        # 调度端收妥 g01、g02 后它们成为可淘汰历史；g03 仍未收妥不可淘汰
        ledger.ack("g01")
        ledger.ack("g02")
        # 已交付历史 2 条 > 上限 1：最旧的 g01 淘汰，g02 暂时留下
        self.assertIsNone(ledger.get("g01"))
        self.assertIsNotNone(ledger.get("g02"))
        self.assertIsNotNone(ledger.get("g03"))
        ledger.ack("g03")  # 至此交付 2 条，最旧的 g02 淘汰
        self.assertIsNone(ledger.get("g02"))
        self.assertIsNotNone(ledger.get("g03"))

    async def test_ack_keeps_result_queryable_until_cap_exceeded(self) -> None:
        ledger = GroupLedger(make_settings(ledger_size=3, grace=10_000.0))
        await self._run(ledger, [f"g{i:02d}" for i in range(1, 6)])
        for i in range(1, 6):
            ledger.ack(f"g{i:02d}")
        # 上限 3：只保留最近的 3 条已交付历史，最旧的被淘汰
        remaining = [r.group_id for r in ledger.list_records()]
        self.assertEqual(remaining, ["g03", "g04", "g05"])

    async def test_auto_delivery_grace_releases_unacked_records(self) -> None:
        ledger = GroupLedger(make_settings(ledger_size=1, grace=0.02))
        await self._run(ledger, ["g01", "g02", "g03"])
        await asyncio.sleep(0.05)  # 超过自动交付宽限期
        remaining = [r.group_id for r in ledger.list_records()]
        self.assertEqual(remaining, ["g03"])

    async def test_limit_zero_means_unbounded(self) -> None:
        ledger = GroupLedger(make_settings(ledger_size=0, grace=0.0))
        await self._run(ledger, [f"g{i:02d}" for i in range(1, 4)])
        for i in range(1, 4):
            ledger.ack(f"g{i:02d}")
        self.assertEqual(len(ledger.list_records()), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
