"""后端配置：全部来自环境变量，便于 Docker Compose 与本地直跑复用同一套契约。"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return float(value)


@dataclass(frozen=True)
class BackendSettings:
    host: str
    port: int
    #: 补齐后允许的总帧数上限 = 组内段数 * 组内最长片段帧数；超过即整组 OOM
    max_padded_frames: int
    #: 每个分组在单槽 worker 上的处理延迟（秒），模拟推理耗时
    process_delay_seconds: float
    #: 输出定长向量维度
    vector_dim: int
    #: 确定性投影矩阵种子（同 D/V/seed 永远得到同一投影）
    engine_seed: int
    #: 内存中保留的“已交付历史”分组记录条数（排队中/处理中/结果未收妥的记录不计入此限额）
    max_groups_ledger: int
    #: 调度端未显式 ack 时，终态结果自动视为已交付的宽限期（秒）；
    #: 0 表示终态即刻转为历史（仍以显式 ack 为首选路径）
    ack_grace_seconds: float


def load_settings() -> BackendSettings:
    return BackendSettings(
        host=_env_str("BACKEND_HOST", "0.0.0.0"),
        port=_env_int("BACKEND_PORT", 8001),
        max_padded_frames=_env_int("BACKEND_MAX_PADDED_FRAMES", 4096),
        process_delay_seconds=_env_float("BACKEND_PROCESS_DELAY_SECONDS", 0.1),
        vector_dim=_env_int("BACKEND_VECTOR_DIM", 32),
        engine_seed=_env_int("BACKEND_ENGINE_SEED", 20261202),
        max_groups_ledger=_env_int("BACKEND_MAX_GROUPS_LEDGER", 1000),
        ack_grace_seconds=_env_float("BACKEND_ACK_GRACE_SECONDS", 30.0),
    )


settings = load_settings()
