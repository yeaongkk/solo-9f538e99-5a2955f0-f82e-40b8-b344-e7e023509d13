"""独立运行的 NumPy 样例后端（FastAPI + 单槽队列）。

启动：
    uvicorn app.main:app --host 0.0.0.0 --port 8001
文档：http://localhost:8001/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Query
from fastapi.responses import RedirectResponse

from .config import settings
from .models import GroupListOut, GroupOut, GroupSubmitIn
from .queue import GroupLedger


@asynccontextmanager
async def lifespan(app: FastAPI):
    ledger = GroupLedger(settings)
    ledger.start()
    app.state.ledger = ledger
    try:
        yield
    finally:
        await ledger.stop()


app = FastAPI(
    title="NumPy 语音向量样例后端",
    version="1.0.0",
    description=(
        "独立 HTTP 后端：接收分组帧特征，按组内最长片段补齐后用 NumPy 计算定长向量。\n\n"
        "- 单槽 FIFO 队列，串行处理；\n"
        "- 补齐总帧数（段数 × 最长帧数）超过 `BACKEND_MAX_PADDED_FRAMES` 时整组返回 `oom`；\n"
        "- 每组分处理延迟由 `BACKEND_PROCESS_DELAY_SECONDS` 控制；\n"
        "- 结果在调度端收妥（`POST /groups/{group_id}/ack`，或终态后超过\n"
        "  `BACKEND_ACK_GRACE_SECONDS`）之前一直可查，台账条数上限只约束已交付的历史。"
    ),
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["meta"])
async def health() -> dict:
    ledger: GroupLedger = app.state.ledger
    return {
        "status": "ok",
        "service": "numpy-vector-backend",
        "host": settings.host,
        "port": settings.port,
        "max_padded_frames": settings.max_padded_frames,
        "process_delay_seconds": settings.process_delay_seconds,
        "vector_dim": settings.vector_dim,
        "engine_seed": settings.engine_seed,
        "max_groups_ledger": settings.max_groups_ledger,
        "ack_grace_seconds": settings.ack_grace_seconds,
        "queue": ledger.stats(),
    }


@app.post("/groups", response_model=GroupOut, status_code=202, tags=["groups"],
          summary="提交一个分组到单槽队列")
async def submit_group(payload: GroupSubmitIn) -> dict:
    ledger: GroupLedger = app.state.ledger
    record = ledger.submit(
        items=payload.items,
        group_id=payload.group_id,
        batch_id=payload.batch_id,
    )
    # 重复提交同一 group_id 时返回既有记录（可能已在处理/完成）
    return record.to_dict(include_vectors=False)


@app.get("/groups", response_model=GroupListOut, tags=["groups"],
         summary="查看后端实际收到的全部分组台账与结果")
async def list_groups(
    batch_id: str | None = Query(default=None, description="按批号过滤"),
    status: str | None = Query(default=None, description="按状态过滤：queued/running/succeeded/oom/error"),
    include_vectors: bool = Query(default=False, description="是否在列表中内联向量"),
) -> dict:
    ledger: GroupLedger = app.state.ledger
    records = ledger.list_records(batch_id=batch_id, status=status)
    return {
        "count": len(records),
        "groups": [r.to_dict(include_vectors=include_vectors) for r in records],
    }


@app.post("/groups/{group_id}/ack", response_model=GroupOut, tags=["groups"],
          summary="调度端确认收妥该分组结果（确认后记录才可能作为历史被淘汰）")
async def ack_group(group_id: str) -> dict:
    ledger: GroupLedger = app.state.ledger
    record = ledger.ack(group_id)
    if record is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=f"group {group_id} not found")
    return record.to_dict(include_vectors=True)


@app.get("/groups/{group_id}", response_model=GroupOut, tags=["groups"],
         summary="查询单个分组状态与结果向量")
async def get_group(group_id: str) -> dict:
    ledger: GroupLedger = app.state.ledger
    record = ledger.get(group_id)
    if record is None:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=f"group {group_id} not found")
    return record.to_dict(include_vectors=True)
