"""Terrain triangles around a tile, split along each cell's diagonal."""
from __future__ import annotations

import math

import numpy as np

F = np.float32


def gather_box(x: int, y: int, tile: float, pad: float):
    """The collection box: tile + ``pad``, clamped at 0, then grown by 10 % of its width.
    """
    x0, z0 = max(0.0, x * tile - pad), max(0.0, y * tile - pad)
    x1, z1 = (x + 1) * tile + pad, (y + 1) * tile + pad
    m = (x1 - x0) * 0.1
    return x0 - m, z0 - m, x1 + m, z1 + m


def terrain_triangles(heights: np.ndarray, cell: float, box) -> np.ndarray:
    x0, z0, x1, z1 = box
    n = math.ceil((x1 - x0) / cell)
    i = np.arange(int(x0 / cell), int(x0 / cell) + n + 1)
    j = np.arange(int(z0 / cell), int(z0 / cell) + n + 1)
    H, W = heights.shape
    ii, jj = np.meshgrid(i, j, indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()

    def pt(a, b):
        h = heights[np.clip(b, 0, H - 1), np.clip(a, 0, W - 1)]
        return np.stack([a * F(cell), h, b * F(cell)], -1).astype(F)
    p00, p10, p01, p11 = pt(ii, jj), pt(ii + 1, jj), pt(ii, jj + 1), pt(ii + 1, jj + 1)
    return np.concatenate([np.stack([p00, p10, p01], 1), np.stack([p10, p11, p01], 1)])
