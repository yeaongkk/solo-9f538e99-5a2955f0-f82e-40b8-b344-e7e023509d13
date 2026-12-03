"""后端 HTTP 请求/响应模型。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class GroupItemIn(BaseModel):
    """分组中的一段语音：key 由调度端给出（组内/全局可追踪），frames 为 T×D。"""

    key: str = Field(..., min_length=1, max_length=256, description="片段标识，结果按此对齐")
    frames: list[list[float]] = Field(..., min_length=1, description="帧特征矩阵 T×D")

    @model_validator(mode="after")
    def _check_frames(self) -> "GroupItemIn":
        dim = len(self.frames[0])
        if dim == 0:
            raise ValueError("特征维度 D 必须 >= 1")
        for row in self.frames:
            if len(row) != dim:
                raise ValueError("同一段内所有帧的特征维度必须一致")
        for row in self.frames:
            for value in row:
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError("帧特征不能包含 NaN/Inf")
        return self


class GroupSubmitIn(BaseModel):
    """调度端提交的一个分组（最多 12 段；拆组后的子组更小）。"""

    group_id: str | None = Field(default=None, max_length=128, description="调度端指定的分组ID；缺省由后端生成")
    batch_id: str | None = Field(default=None, max_length=128, description="所属批号，便于台账关联")
    items: list[GroupItemIn] = Field(..., min_length=1, max_length=12)


class GroupOut(BaseModel):
    group_id: str
    batch_id: str | None = None
    status: str
    queue_seq: int
    items: list[dict[str, Any]] = []
    lengths: list[int] = []
    t_max: int = 0
    group_size: int = 0
    padded_total_frames: int | None = None
    limit: int | None = None
    vector_dim: int | None = None
    delay_seconds: float = 0.0
    submitted_at: float | None = None
    started_at: float | None = None
    finished_at: float | None = None
    latency_s: float | None = None
    vectors: list[list[float]] | None = None
    error: dict[str, Any] | None = None
    acked: bool = False
    acked_at: float | None = None
    pending_delivery: bool = False


class GroupListOut(BaseModel):
    count: int
    groups: list[GroupOut]
