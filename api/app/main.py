"""FastAPI 推理调度 API。

运行：
    uvicorn app.main:app --host 0.0.0.0 --port 8000
文档：http://localhost:8000/docs

流程：
    POST /api/batches  -> 提交 ≤12 段帧特征，立即返回批号
    后台 Scheduler     -> 组发给 NumPy 后端；OOM 拆组重试、子组排队尾
    GET  /api/batches/{id}            -> 按原序查每段进度与已算完的向量
    GET  /api/backend/groups          -> 代理查询后端实际收到的分组与结果
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse

from .backend_client import BackendClient
from .config import settings
from .models import BatchCreated, BatchOut, BatchSubmitRequest, BatchSummaryOut, SegmentOut
from .scheduler import Scheduler
from .store import BatchStore, batch_to_out, batch_to_summary, segment_to_out

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("speech.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = BackendClient(settings.backend_url, settings.backend_request_timeout)
    store = BatchStore()
    scheduler = Scheduler(store, client, settings)
    app.state.client = client
    app.state.store = store
    app.state.scheduler = scheduler
    logger.info("api ready; backend=%s max_segments=%d", settings.backend_url, settings.max_segments)
    try:
        yield
    finally:
        await scheduler.shutdown()


app = FastAPI(
    title="语音检索 · 帧特征批量向量推理 API",
    version="1.0.0",
    lifespan=lifespan,
    description=(
        "语音检索批量算向量的调度端。\n\n"
        "1. 在 **POST /api/batches** 一次提交最多 **12** 段语音的帧特征（T×D），领取批号；\n"
        "2. 调度端把片段编组发给独立的 NumPy 后端，后端按组内最长片段补齐后算定长向量；\n"
        "3. 补齐总帧数超过后端上限时整组 OOM，调度端自动按原序拆组重试，子组排到后端单槽队尾；\n"
        "4. 单段仍超限才把该段标为 failed；成功片段不重算，向量与单段推理一致；\n"
        "5. 用 **GET /api/batches/{batch_id}** 按原序查进度，某段算完即可取到向量；\n"
        "6. 用 **GET /api/backend/groups** 核查后端实际收到的分组、时间线与结果。"
    ),
)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["meta"], summary="API 与后端连通性")
async def health() -> dict:
    client: BackendClient = app.state.client
    try:
        backend_health = await client.health()
        return {
            "status": "ok",
            "service": "speech-vector-api",
            "backend_url": settings.backend_url,
            "backend_reachable": True,
            "backend": backend_health,
        }
    except Exception as exc:  # 后端未就绪时 /health 仍返回 200 但标明降级，便于编排等待
        return {
            "status": "degraded",
            "service": "speech-vector-api",
            "backend_url": settings.backend_url,
            "backend_reachable": False,
            "error": repr(exc),
        }


# ---------------- 批号 / 进度 ----------------


@app.post(
    "/api/batches",
    response_model=BatchCreated,
    status_code=202,
    tags=["batches"],
    summary="提交最多 12 段语音帧特征，领取批号",
)
async def create_batch(request: BatchSubmitRequest) -> BatchCreated:
    store: BatchStore = app.state.store
    scheduler: Scheduler = app.state.scheduler
    if len(request.segments) > settings.max_segments:
        # 模型层 max_length=12 已拦截；这里保留配置兜底
        raise HTTPException(status_code=422, detail=f"单次最多 {settings.max_segments} 段")
    batch = store.create(request.segments)
    scheduler.start_batch(batch)
    logger.info("created batch %s with %d segments", batch.batch_id, len(batch.segments))
    return BatchCreated(
        batch_id=batch.batch_id,
        status="queued",
        segment_count=len(batch.segments),
        order=batch.order_labels(),
    )


@app.get(
    "/api/batches",
    response_model=list[BatchSummaryOut],
    tags=["batches"],
    summary="列出最近的批号",
)
async def list_batches() -> list[BatchSummaryOut]:
    store: BatchStore = app.state.store
    return [batch_to_summary(b) for b in store.list()]


@app.get(
    "/api/batches/{batch_id}",
    response_model=BatchOut,
    tags=["batches"],
    summary="凭批号按原序查进度与每段向量（含排队/计算中的分组）",
)
async def get_batch(batch_id: str) -> BatchOut:
    store: BatchStore = app.state.store
    scheduler: Scheduler = app.state.scheduler
    batch = store.get(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"batch {batch_id} not found")
    # 只读同步：把尚未落地的分发记录与后端台账对齐（queued/running/终态），
    # 让值班员凭批号就能看到排队与计算中的组；不触发拆分或重试。
    await scheduler.sync_batch(batch)
    return batch_to_out(batch)


@app.get(
    "/api/batches/{batch_id}/segments/{index}",
    response_model=SegmentOut,
    tags=["batches"],
    summary="取批号中指定序号片段的状态与向量",
)
async def get_segment(batch_id: str, index: int) -> SegmentOut:
    store: BatchStore = app.state.store
    batch = store.get(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"batch {batch_id} not found")
    if index < 0 or index >= len(batch.segments):
        raise HTTPException(status_code=404, detail=f"segment index {index} out of range")
    return segment_to_out(batch.segments[index])


@app.get(
    "/api/batches/{batch_id}/dispatches",
    tags=["batches"],
    summary="查调度端为该批号发出的分组/拆组记录（含排队/计算中状态）",
)
async def get_batch_dispatches(batch_id: str) -> dict:
    store: BatchStore = app.state.store
    scheduler: Scheduler = app.state.scheduler
    batch = store.get(batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail=f"batch {batch_id} not found")
    await scheduler.sync_batch(batch)
    out = batch_to_out(batch)
    return {"batch_id": batch_id, "dispatch_count": len(out.dispatches), "dispatches": out.dispatches}


# ---------------- 后端台账代理（核查后端实际收到的分组与结果） ----------------


@app.get(
    "/api/backend/health",
    tags=["backend-inspect"],
    summary="代理查询后端健康/配置（含帧数上限与延迟）",
)
async def backend_health() -> dict:
    client: BackendClient = app.state.client
    try:
        return await client.health()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"backend unreachable: {exc!r}") from exc


@app.get(
    "/api/backend/groups",
    tags=["backend-inspect"],
    summary="代理查询后端实际收到的全部分组与结果",
)
async def backend_list_groups(
    batch_id: str | None = Query(default=None),
    status: str | None = Query(default=None),
    include_vectors: bool = Query(default=False),
) -> dict:
    client: BackendClient = app.state.client
    try:
        return await client.list_groups(
            batch_id=batch_id, status=status, include_vectors=include_vectors
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"backend unreachable: {exc!r}") from exc


@app.get(
    "/api/backend/groups/{group_id}",
    tags=["backend-inspect"],
    summary="代理查询后端单个分组的完整记录（含向量）",
)
async def backend_get_group(group_id: str) -> dict:
    client: BackendClient = app.state.client
    try:
        return await client.get_group(group_id)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            raise HTTPException(status_code=404, detail=f"backend group {group_id} not found") from exc
        raise HTTPException(status_code=502, detail=f"backend error: {exc.response.text}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"backend unreachable: {exc!r}") from exc
