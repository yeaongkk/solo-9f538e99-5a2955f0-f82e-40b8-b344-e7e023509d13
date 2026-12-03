"""批号与片段状态的内存存储（样例实现）。

每个批号保存：
* 按提交原序排列的片段状态（pending/running/done/failed + 向量）；
* 调度端发出的全部分组记录（含父子拆组关系、OOM 信息），用于核对
  “调度端实际发出了哪些分组”。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from .models import BatchOut, BatchSummaryOut, DispatchOut, SegmentIn, SegmentOut


@dataclass
class Segment:
    index: int
    client_id: str | None
    frames: list[list[float]]
    frame_count: int
    feature_dim: int
    status: str = "pending"  # pending | running | done | failed
    vector: list[float] | None = None
    vector_dim: int | None = None
    error: str | None = None
    group_id: str | None = None
    succeeded_group_id: str | None = None
    attempts: int = 0


@dataclass
class Dispatch:
    seq: int
    group_id: str
    indices: list[int]
    parent_group_id: str | None = None
    status: str = "submitted"  # submitted | running | succeeded | oom | error | lost
    submitted_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    latency_s: float | None = None
    padded_total_frames: int | None = None
    limit: int | None = None
    error: dict | None = None
    #: 调度端是否已向后端确认收妥该组结果（ack 失败时记录原因）
    acked: bool = False


@dataclass
class Batch:
    batch_id: str
    created_at: float
    segments: list[Segment]
    status: str = "queued"  # queued | processing | completed | partial_failed | failed
    dispatches: list[Dispatch] = field(default_factory=list)
    finished_at: float | None = None
    _seq: int = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    @property
    def succeeded_count(self) -> int:
        return sum(1 for s in self.segments if s.status == "done")

    @property
    def failed_count(self) -> int:
        return sum(1 for s in self.segments if s.status == "failed")

    def order_labels(self) -> list[str]:
        return [s.client_id or f"#{s.index}" for s in self.segments]


class BatchStore:
    def __init__(self) -> None:
        self._batches: dict[str, Batch] = {}

    def create(self, request_segments: list[SegmentIn]) -> Batch:
        batch_id = f"B-{uuid.uuid4().hex[:12]}"
        segments = [
            Segment(
                index=i,
                client_id=seg.id,
                frames=seg.frames,
                frame_count=len(seg.frames),
                feature_dim=len(seg.frames[0]),
            )
            for i, seg in enumerate(request_segments)
        ]
        batch = Batch(batch_id=batch_id, created_at=time.time(), segments=segments)
        self._batches[batch_id] = batch
        return batch

    def get(self, batch_id: str) -> Batch | None:
        return self._batches.get(batch_id)

    def list(self) -> list[Batch]:
        return sorted(self._batches.values(), key=lambda b: b.created_at, reverse=True)


# ---- 序列化（返回 pydantic 响应模型）-------------------------------------

def segment_to_out(seg: Segment) -> SegmentOut:
    return SegmentOut(
        index=seg.index,
        id=seg.client_id,
        status=seg.status,
        frame_count=seg.frame_count,
        feature_dim=seg.feature_dim,
        vector_dim=seg.vector_dim,
        vector=seg.vector,
        group_id=seg.group_id,
        succeeded_group_id=seg.succeeded_group_id,
        attempts=seg.attempts,
        error=seg.error,
    )


def dispatch_to_out(d: Dispatch) -> DispatchOut:
    return DispatchOut(
        seq=d.seq,
        group_id=d.group_id,
        indices=list(d.indices),
        parent_group_id=d.parent_group_id,
        status=d.status,
        submitted_at=d.submitted_at,
        finished_at=d.finished_at,
        latency_s=d.latency_s,
        padded_total_frames=d.padded_total_frames,
        limit=d.limit,
        error=d.error,
        acked=d.acked,
    )


def batch_to_out(batch: Batch) -> BatchOut:
    return BatchOut(
        batch_id=batch.batch_id,
        status=batch.status,
        created_at=batch.created_at,
        finished_at=batch.finished_at,
        segment_count=len(batch.segments),
        succeeded_count=batch.succeeded_count,
        failed_count=batch.failed_count,
        dispatch_count=len(batch.dispatches),
        segments=[segment_to_out(s) for s in batch.segments],
        dispatches=[dispatch_to_out(d) for d in batch.dispatches],
    )


def batch_to_summary(batch: Batch) -> BatchSummaryOut:
    return BatchSummaryOut(
        batch_id=batch.batch_id,
        status=batch.status,
        created_at=batch.created_at,
        finished_at=batch.finished_at,
        segment_count=len(batch.segments),
        succeeded_count=batch.succeeded_count,
        failed_count=batch.failed_count,
        dispatch_count=len(batch.dispatches),
    )
