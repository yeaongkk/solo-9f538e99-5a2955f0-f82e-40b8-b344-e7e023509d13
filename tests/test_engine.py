"""NumPy 引擎单测：定长输出、确定性、补齐不改变单段向量、上限帧数核算。

运行（在仓库根目录）：
    PYTHONPATH=backend python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import engine  # noqa: E402


def rng_frames(seed: int, t: int, d: int) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((t, d)).astype(np.float64).tolist()


class EngineTests(unittest.TestCase):
    D = 8
    V = 32
    SEED = 20261202

    def test_output_shape_dim_and_norm(self) -> None:
        segs = [rng_frames(1, 10, self.D), rng_frames(2, 20, self.D)]
        vecs = engine.embed_segments(segs, vector_dim=self.V, seed=self.SEED)
        self.assertEqual(vecs.shape, (2, self.V))
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-12)

    def test_deterministic_across_calls(self) -> None:
        seg = rng_frames(7, 37, self.D)
        v1 = engine.embed_one(seg, self.V, self.SEED)
        v2 = engine.embed_one(seg, self.V, self.SEED)
        np.testing.assert_array_equal(v1, v2)

    def test_group_vector_matches_single_inference(self) -> None:
        # 典型长短混批：A0 很长，其余很短；组内会补齐到最长
        long_seg = rng_frames(100, 500, self.D)
        shorts = [rng_frames(200 + i, 20 + i, self.D) for i in range(11)]
        group = [long_seg] + shorts

        group_vecs = engine.embed_segments(group, self.V, self.SEED)
        for i, seg in enumerate(group):
            single = engine.embed_one(seg, self.V, self.SEED)
            diff = float(np.abs(group_vecs[i] - single).max())
            # 掩码池化 + 按行 matvec 路径下应高度一致（实践中逐位相同）
            self.assertLess(diff, 1e-12, msg=f"segment {i} max abs diff {diff}")
            if i == 0:
                exact = np.array_equal(group_vecs[i], single)
                print(f"[consistency] long segment exact bitwise match: {exact}, maxdiff={diff:.3e}")

    def test_padding_does_not_drag_short_segment(self) -> None:
        short = rng_frames(5, 13, self.D)
        longer = rng_frames(9, 99, self.D)
        v_short_alone = engine.embed_one(short, self.V, self.SEED)
        v_short_in_group = engine.embed_segments([short, longer], self.V, self.SEED)[0]
        np.testing.assert_allclose(v_short_in_group, v_short_alone, atol=1e-12)

    def test_padded_total_frames_accounting(self) -> None:
        self.assertEqual(engine.padded_total_frames([10, 20, 30]), 3 * 30)
        self.assertEqual(engine.padded_total_frames([500]), 500)
        self.assertEqual(engine.padded_total_frames([]), 0)
        # 与后端 OOM 判定同口径：12 段、最长 500 => 6000
        self.assertEqual(engine.padded_total_frames([500] + [20] * 11), 6000)

    def test_dimension_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            engine.embed_segments([rng_frames(1, 4, 8), rng_frames(2, 4, 16)], self.V, self.SEED)

    def test_nan_rejected(self) -> None:
        bad = [[[0.1, float("nan")], [0.2, 0.3]]]
        with self.assertRaises(ValueError):
            engine.embed_segments(bad, self.V, self.SEED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
