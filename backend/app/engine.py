"""确定性 NumPy 定长向量引擎（样例后端的核心计算）。

业务语义
--------
* 一次分组包含若干段语音的帧特征，每段形状 ``(T_i, D)``，``D`` 相同。
* 组内按最长片段 ``T_max`` 零填充，得到 ``(G, T_max, D)`` 的补齐张量；
  补齐后的总帧数定义为 ``G * T_max``，由队列层据此判定内存上限。
* 用 mask 做合法帧的均值池化（补齐帧不参与），再经过固定种子的确定性
  线性投影 + tanh + L2 归一化，得到 ``(G, V)`` 的定长向量。

一致性保证
----------
填充帧为 0 且被 mask 排除；每段的池化、投影、归一化都按行独立执行，
投影使用与单段推理完全相同的 1D@2D  matvec 路径。因此同一段无论单独
推理还是混在更长片段的组里，产出向量在浮点容差内（实践中逐位）一致。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

#: 向量归一化时的分母下限，避免零向量除零
_NORM_EPS = 1e-12


def padded_total_frames(lengths: Sequence[int]) -> int:
    """补齐后的总帧数 = 段数 × 组内最长帧数。"""
    if not lengths:
        return 0
    return len(lengths) * max(lengths)


def _projection_matrix(d_in: int, d_out: int, seed: int) -> np.ndarray:
    """由 (输入维, 输出维, 种子) 确定性生成缩放高斯投影矩阵。"""
    rng = np.random.default_rng(int(seed) + d_in * 7919 + d_out * 104729)
    w = rng.standard_normal((d_in, d_out), dtype=np.float64)
    # 缩放使投影后方差与维度解耦，tanh 不会大面积饱和
    w *= 1.0 / np.sqrt(d_in)
    return w


def _as_float_arrays(segments: Sequence[Sequence[Sequence[float]]]) -> list[np.ndarray]:
    arrays: list[np.ndarray] = []
    expected_dim: int | None = None
    for idx, seg in enumerate(segments):
        arr = np.asarray(seg, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"segment[{idx}] 必须是二维帧特征 (T, D)，实际 ndim={arr.ndim}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"segment[{idx}] 帧特征不能为空")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"segment[{idx}] 帧特征包含 NaN/Inf")
        if expected_dim is None:
            expected_dim = arr.shape[1]
        elif arr.shape[1] != expected_dim:
            raise ValueError(
                f"segment[{idx}] 特征维度 {arr.shape[1]} 与首段维度 {expected_dim} 不一致"
            )
        arrays.append(arr)
    if not arrays:
        raise ValueError("至少需要一段语音特征")
    return arrays


def embed_segments(
    segments: Sequence[Sequence[Sequence[float]]],
    vector_dim: int = 32,
    seed: int = 20261202,
) -> np.ndarray:
    """对一个分组计算定长向量，返回 shape ``(G, vector_dim)`` 的 float64 数组。"""
    if vector_dim <= 0:
        raise ValueError("vector_dim 必须为正整数")

    arrays = _as_float_arrays(segments)
    g = len(arrays)
    d_in = arrays[0].shape[1]
    lengths = [int(a.shape[0]) for a in arrays]
    t_max = max(lengths)

    # 1) 按组内最长片段补齐（零填充），并构造合法帧 mask
    padded = np.zeros((g, t_max, d_in), dtype=np.float64)
    mask = np.zeros((g, t_max), dtype=np.float64)
    for i, arr in enumerate(arrays):
        t_i = lengths[i]
        padded[i, :t_i, :] = arr
        mask[i, :t_i] = 1.0

    # 2) masked mean pooling：补齐帧权重为 0，不影响各段均值
    counts = mask.sum(axis=1)                       # (G,)
    pooled = (padded * mask[:, :, None]).sum(axis=1) / counts[:, None]  # (G, D)

    # 3) 确定性投影 + tanh；按行 matvec，保证与单段调用同一条数值路径
    w = _projection_matrix(d_in, vector_dim, seed)  # (D, V)
    activated = np.empty((g, vector_dim), dtype=np.float64)
    for i in range(g):
        activated[i] = np.tanh(pooled[i] @ w)

    # 4) L2 归一化，得到检索用定长向量
    norms = np.linalg.norm(activated, axis=1, keepdims=True)  # (G, 1)
    vectors = activated / np.maximum(norms, _NORM_EPS)
    return vectors


def embed_one(
    frames: Sequence[Sequence[float]],
    vector_dim: int = 32,
    seed: int = 20261202,
) -> np.ndarray:
    """单段推理入口：等价于 ``embed_segments([frames])[0]``。"""
    return embed_segments([frames], vector_dim=vector_dim, seed=seed)[0]
