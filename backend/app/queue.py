"""后端单槽 FIFO 队列与分组台账。

* 所有分组先进入 asyncio.Queue，由**唯一** worker 串行处理（单槽）。
* 每个分组处理前等待可配置的 ``process_delay_seconds``（模拟推理延迟）。
* 处理时先按“段数 × 组内最长帧数”计算补齐总帧数；超过
  ``max_padded_frames`` 则整组标记为 ``oom``，不产生任何向量。
* 处理生成的结果（向量或 OOM 明细）在**调度端收妥之前**一直保留，
  不参与台账条数淘汰；台账淘汰只作用于已交付的历史终态记录
  （``BACKEND_MAX_GROUPS_LEDGER`` 只限制这类记录）。
* 台账保留每个分组实际收到的片段、尺寸、时间线、结果向量与错误，
  供 ``GET /groups`` 核查“后端实际收到的分组和结果”。
"""
from __future__ import annotations

import asyncio
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any

from . import engine
from .config import BackendSettings
from .models import GroupItemIn


STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_SUCCEEDED = "succeeded"
STATUS_OOM = "oom"
STATUS_ERROR = "error"

TERMINAL_STATUSES = {STATUS_SUCCEEDED, STATUS_OOM, STATUS_ERROR}

#: 无调度端确认的自动交付延迟（秒）。调度端在取到终态结果后应调用
#: ``POST /groups/{id}/ack`` 显式确认收妥；未确认的记录在终态经过该延迟后
#: 自动视为历史记录，可参与条数淘汰。设为 0 表示立即按历史处理。
_DEFAULT_ACK_GRACE_SECONDS = 30.0


@dataclass
class GroupRecord:
    group_id: str
    batch_id: str | None
    queue_seq: int
    items: list[GroupItemIn]
    status: str = STATUS_QUEUED
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    lengths: list[int] = field(default_factory=list)
    t_max: int = 0
    padded_total_frames: int | None = None
    limit: int | None = None
    vector_dim: int | None = None
    delay_seconds: float = 0.0
    vectors: list[list[float]] | None = None
    error: dict[str, Any] | None = None
    #: 调度端是否已确认收妥结果；收妥后才允许作为历史记录被淘汰
    acked: bool = False
    acked_at: float | None = None
    #: 终态时间（供没有显式 ack 时计算自动交付宽限期）
    terminal_at: float | None = None

    @property
    def latency_s(self) -> float | None:
        if self.started_at is not None and self.finished_at is not None:
            return self.finished_at - self.started_at
        return None

    @property
    def pending_delivery(self) -> bool:
        """结果尚未被调度端收妥：终态但既无 ack、也未过自动交付宽限期。"""
        if self.status not in TERMINAL_STATUSES:
            return True
        if self.acked:
            return False
        grace = self.ack_grace_seconds
        return self.terminal_at is None or (time.time() - self.terminal_at) < grace

    #: 由 ledger 在创建记录时设置；dataclass 字段的默认值即宽限期
    ack_grace_seconds: float = _DEFAULT_ACK_GRACE_SECONDS

    def summary_items(self) -> list[dict[str, Any]]:
        return [
            {
                "key": item.key,
                "frame_count": len(item.frames),
                "feature_dim": len(item.frames[0]) if item.frames else 0,
            }
            for item in self.items
        ]

    def to_dict(self, include_vectors: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "group_id": self.group_id,
            "batch_id": self.batch_id,
            "status": self.status,
            "queue_seq": self.queue_seq,
            "items": self.summary_items(),
            "lengths": self.lengths,
            "t_max": self.t_max,
            "group_size": len(self.items),
            "padded_total_frames": self.padded_total_frames,
            "limit": self.limit,
            "vector_dim": self.vector_dim,
            "delay_seconds": self.delay_seconds,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "latency_s": self.latency_s,
            "error": self.error,
            "acked": self.acked,
            "acked_at": self.acked_at,
            "pending_delivery": self.pending_delivery,
        }
        if include_vectors:
            data["vectors"] = self.vectors
        return data


@dataclass
class _Job:
    record: GroupRecord


class GroupLedger:
    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._records: dict[str, GroupRecord] = {}
        self._order: list[str] = []
        self._queue_seq = 0
        self._worker_task: asyncio.Task[None] | None = None
        self._busy = False
        self._ack_grace_seconds = settings.ack_grace_seconds

    # ---- 生命周期 ---------------------------------------------------------
    def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker_loop(), name="backend-single-worker")

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    # ---- 接单 -------------------------------------------------------------
    def submit(
        self,
        items: list[GroupItemIn],
        group_id: str | None = None,
        batch_id: str | None = None,
    ) -> GroupRecord:
        gid = group_id or f"G-{uuid.uuid4().hex[:12]}"
        existing = self._records.get(gid)
        if existing is not None:
            # 幂等：同一 group_id 重复提交直接返回原记录
            return existing

        self._queue_seq += 1
        record = GroupRecord(
            group_id=gid,
            batch_id=batch_id,
            queue_seq=self._queue_seq,
            items=items,
            limit=self.settings.max_padded_frames,
            vector_dim=self.settings.vector_dim,
            delay_seconds=self.settings.process_delay_seconds,
            ack_grace_seconds=self._ack_grace_seconds,
        )
        self._records[gid] = record
        self._order.append(gid)
        self._trim_ledger()
        self._queue.put_nowait(_Job(record=record))
        return record

    def ack(self, group_id: str) -> GroupRecord | None:
        """调度端确认收妥终态结果；确认后才允许该记录作为历史被淘汰。"""
        record = self._records.get(group_id)
        if record is None:
            return None
        if not record.acked:
            record.acked = True
            record.acked_at = time.time()
            self._trim_ledger()
        return record

    def _trim_ledger(self) -> None:
        """只淘汰“已交付的历史记录”，排队中/处理中/结果未被收妥的记录一律保留。

        已交付 = 显式 ack 过，或终态后已超过自动交付宽限期。
        这样即使台账条数上限小于同时在途的分组数，正在计算的分组与
        尚未取走的终态结果也不会被挤掉，调度端总能凭 group_id 取回结果。
        """
        if self.settings.max_groups_ledger <= 0:
            # 上限 <= 0 视为不限制条数（避免 0 导致所有结果立即不可见）
            return
        delivered = sorted(
            (
                gid
                for gid in self._order
                if gid in self._records and not self._records[gid].pending_delivery
            ),
            key=lambda gid: self._records[gid].queue_seq,
        )
        excess = len(delivered) - self.settings.max_groups_ledger
        if excess <= 0:
            return
        for gid in delivered[:excess]:
            if gid in self._records and not self._records[gid].pending_delivery:
                self._order.remove(gid)
                self._records.pop(gid, None)

    # ---- 查询 -------------------------------------------------------------
    def get(self, group_id: str) -> GroupRecord | None:
        # 顺带把已过宽限期的终态结果转为可淘汰历史（惰性清理，无需后台定时器）
        self._trim_ledger()
        return self._records.get(group_id)

    def list_records(
        self,
        batch_id: str | None = None,
        status: str | None = None,
    ) -> list[GroupRecord]:
        self._trim_ledger()
        records = [self._records[gid] for gid in self._order if gid in self._records]
        if batch_id is not None:
            records = [r for r in records if r.batch_id == batch_id]
        if status is not None:
            records = [r for r in records if r.status == status]
        return records

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def busy(self) -> bool:
        return self._busy

    def stats(self) -> dict[str, int]:
        counts = {s: 0 for s in (STATUS_QUEUED, STATUS_RUNNING, STATUS_SUCCEEDED, STATUS_OOM, STATUS_ERROR)}
        for record in self._records.values():
            counts[record.status] = counts.get(record.status, 0) + 1
        return {"total": len(self._records), "queue_depth": self.queue_depth, "busy": int(self._busy), **counts}

    # ---- 单槽 worker ------------------------------------------------------
    async def _worker_loop(self) -> None:
        while True:
            job = await self._queue.get()
            record = job.record
            try:
                await self._process(record)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # 兜底：单组异常不拖垮 worker
                record.status = STATUS_ERROR
                record.finished_at = time.time()
                record.terminal_at = record.finished_at
                record.error = {
                    "code": "WORKER_ERROR",
                    "message": repr(exc),
                    "traceback": traceback.format_exc(limit=4),
                }
            finally:
                self._busy = False
                self._queue.task_done()
                # 终态结果经过交付宽限期后转为历史，按条数上限淘汰
                self._trim_ledger()

    async def _process(self, record: GroupRecord) -> None:
        record.status = STATUS_RUNNING
        record.started_at = time.time()
        self._busy = True

        # 可配置处理延迟：对每个分组统一生效，保证排队/等待行为可观测
        if self.settings.process_delay_seconds > 0:
            await asyncio.sleep(self.settings.process_delay_seconds)

        lengths = [len(item.frames) for item in record.items]
        record.lengths = lengths
        record.t_max = max(lengths) if lengths else 0
        total = engine.padded_total_frames(lengths)
        record.padded_total_frames = total
        limit = self.settings.max_padded_frames
        record.limit = limit

        if total > limit:
            # 整组内存不足：不计算任何向量，由调度端决定拆组或判失败
            record.status = STATUS_OOM
            record.finished_at = time.time()
            record.terminal_at = record.finished_at
            record.error = {
                "code": "OUT_OF_MEMORY",
                "message": (
                    f"补齐后总帧数 {total}（{len(lengths)} 段 × 最长 {record.t_max} 帧）"
                    f"超过后端上限 {limit}"
                ),
                "padded_total_frames": total,
                "limit": limit,
                "group_size": len(lengths),
                "t_max": record.t_max,
            }
            return

        # CPU 密集计算放到线程，避免阻塞事件循环（状态轮询保持响应）
        segment_frames = [item.frames for item in record.items]
        vectors = await asyncio.to_thread(
            engine.embed_segments,
            segment_frames,
            self.settings.vector_dim,
            self.settings.engine_seed,
        )
        record.vectors = [row.tolist() for row in vectors]
        record.status = STATUS_SUCCEEDED
        record.finished_at = time.time()
        record.terminal_at = record.finished_at
