"""后端单槽 FIFO 队列与分组台账。

* 所有分组先进入 asyncio.Queue，由**唯一** worker 串行处理（单槽）。
* 每个分组处理前等待可配置的 ``process_delay_seconds``（模拟推理延迟）。
* 处理时先按“段数 × 组内最长帧数”计算补齐总帧数；超过
  ``max_padded_frames`` 则整组标记为 ``oom``，不产生任何向量。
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

    @property
    def latency_s(self) -> float | None:
        if self.started_at is not None and self.finished_at is not None:
            return self.finished_at - self.started_at
        return None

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
        )
        self._records[gid] = record
        self._order.append(gid)
        self._trim_ledger()
        self._queue.put_nowait(_Job(record=record))
        return record

    def _trim_ledger(self) -> None:
        max_kept = self.settings.max_groups_ledger
        while len(self._order) > max_kept:
            old_id = self._order.pop(0)
            self._records.pop(old_id, None)

    # ---- 查询 -------------------------------------------------------------
    def get(self, group_id: str) -> GroupRecord | None:
        return self._records.get(group_id)

    def list_records(
        self,
        batch_id: str | None = None,
        status: str | None = None,
    ) -> list[GroupRecord]:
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
                record.error = {
                    "code": "WORKER_ERROR",
                    "message": repr(exc),
                    "traceback": traceback.format_exc(limit=4),
                }
            finally:
                self._busy = False
                self._queue.task_done()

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
