"""调度 API 配置。调度端**不知道**后端的帧数上限，上限只在后端 OOM 响应中得知。"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


@dataclass(frozen=True)
class ApiSettings:
    host: str
    port: int
    #: 后端 HTTP 基址（Compose 内为 http://backend:8001）
    backend_url: str
    #: 轮询后端分组结果的间隔（秒）
    poll_interval: float
    #: 调用后端的 HTTP 超时（秒）
    backend_request_timeout: float
    #: 后端暂时不可达时，提交/轮询的最长重试窗口（秒）；超过才判定该组失败，
    #: 避免批号永久停在处理中
    backend_retry_window: float
    #: 单次提交最多段数（与需求一致：12）
    max_segments: int


settings = ApiSettings(
    host=_env_str("API_HOST", "0.0.0.0"),
    port=_env_int("API_PORT", 8000),
    backend_url=_env_str("BACKEND_URL", "http://backend:8001").rstrip("/"),
    poll_interval=_env_float("SCHEDULER_POLL_INTERVAL", 0.15),
    backend_request_timeout=_env_float("BACKEND_REQUEST_TIMEOUT", 10.0),
    backend_retry_window=_env_float("BACKEND_RETRY_WINDOW", 300.0),
    max_segments=_env_int("API_MAX_SEGMENTS", 12),
)
