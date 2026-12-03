"""调度 API 的 Pydantic 模型与 OpenAPI 示例。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

#: /docs 里展示的最小可试示例（3 帧 × 4 维）
_EXAMPLE_SEGMENT = {
    "id": "speech-001",
    "frames": [
        [0.12, -0.34, 0.56, 0.08],
        [0.21, -0.29, 0.41, 0.15],
        [0.05, -0.18, 0.33, 0.22],
    ],
}


class SegmentIn(BaseModel):
    """一段语音的帧特征：``frames`` 为 T×D 的二维浮点矩阵。"""

    id: str | None = Field(
        default=None,
        max_length=128,
        description="客户端可选片段标识；缺省时用提交顺序的序号 0..N-1",
        examples=["speech-001"],
    )
    frames: list[list[float]] = Field(
        ...,
        min_length=1,
        description="帧特征矩阵，形状 (帧数 T, 特征维 D)；同批各段 D 必须一致",
        examples=[[[0.1, 0.2], [0.3, 0.4]]],
    )

    @model_validator(mode="after")
    def _validate_frames(self) -> "SegmentIn":
        dim = len(self.frames[0])
        if dim == 0:
            raise ValueError("特征维度 D 必须 >= 1")
        for row in self.frames:
            if len(row) != dim:
                raise ValueError("同一段内所有帧的特征维度必须一致")
        return self


class BatchSubmitRequest(BaseModel):
    """一次提交：最多 12 段语音的帧特征，成功后返回批号。"""

    segments: list[SegmentIn] = Field(
        ...,
        min_length=1,
        max_length=12,
        description="语音片段列表，1..12 段；返回的进度按此数组原序排列",
        json_schema_extra={"example": {"segments": [_EXAMPLE_SEGMENT]}},
    )

    @model_validator(mode="after")
    def _check_shared_feature_dim(self) -> "BatchSubmitRequest":
        dims = {len(seg.frames[0]) for seg in self.segments}
        if len(dims) != 1:
            raise ValueError("同一批所有片段的帧特征维度 D 必须一致")
        return self


class BatchCreated(BaseModel):
    batch_id: str = Field(..., description="批号，凭此查询进度")
    status: str = "queued"
    segment_count: int
    order: list[str] = Field(..., description="各段的标识：客户端 id 或 #序号，保持提交原序")


class SegmentOut(BaseModel):
    index: int = Field(..., description="提交时的原始序号（0 起），即原序位置")
    id: str | None = Field(default=None, description="客户端提供的片段 id")
    status: str = Field(..., description="pending | running | done | failed")
    frame_count: int
    feature_dim: int
    vector_dim: int | None = None
    vector: list[float] | None = Field(default=None, description="算完即可取到的定长向量")
    group_id: str | None = Field(default=None, description="最近一次分发到后端的分组ID")
    succeeded_group_id: str | None = Field(default=None, description="产出该向量的后端分组ID")
    attempts: int = Field(default=0, description="被分发的次数（OOM 拆组会增加）")
    error: str | None = None


class DispatchOut(BaseModel):
    seq: int
    group_id: str
    indices: list[int]
    parent_group_id: str | None = None
    status: str = Field(
        ...,
        description="submitted | succeeded | oom | error | lost（lost=后端已无该组记录，结果不可取回）",
    )
    submitted_at: float | None = None
    finished_at: float | None = None
    latency_s: float | None = None
    padded_total_frames: int | None = None
    limit: int | None = None
    error: dict[str, Any] | None = None
    acked: bool = Field(default=False, description="后端是否已确认收妥该组结果")


class BatchOut(BaseModel):
    batch_id: str
    status: str = Field(..., description="queued | processing | completed | partial_failed | failed")
    created_at: float
    finished_at: float | None = None
    segment_count: int
    succeeded_count: int
    failed_count: int
    dispatch_count: int
    segments: list[SegmentOut]
    dispatches: list[DispatchOut] = []


class BatchSummaryOut(BaseModel):
    batch_id: str
    status: str
    created_at: float
    finished_at: float | None = None
    segment_count: int
    succeeded_count: int
    failed_count: int
    dispatch_count: int
