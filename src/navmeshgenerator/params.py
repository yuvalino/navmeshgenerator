"""Generation parameters."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

F = np.float32

@dataclass
class LinkType:
    """One class of ``GenParams >> Links``: a kind of jump or climb to look for."""
    name: str = ""
    index: int = 0
    length: float = 1.5
    height: float = 1.2
    drop_min: float = 0.0
    drop_max: float = 0.0
    min_center: float = 0.0
    agent_height: float = 1.5
    max_step: float = 0.45
    radius: float = 0.3
    flags: int = 0
    area: int = 48


@dataclass
class Params:
    """What the data server reports about the world; with sensible defaults."""
    tile: float = 50.0
    width: int = 0
    depth: int = 0
    #: cells per tile side for each detail level
    sizes: tuple[int, ...] = (200, 500, 500)
    ch: float = 0.1
    stand: float = 1.5
    crouch: float = 1.0
    prone: float = 0.5
    diameter: float = 0.6
    max_step: float = 0.45
    max_slope: float = 60.0
    filter_islands: bool = True
    seed: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sea_level: float = 0.6
    deep_water: float = 1.3
    max_error: float = 0.3
    links: list[LinkType] = field(default_factory=list)


def _ceil(a: float, b: float) -> int:
    return int(math.ceil(F(F(a) / F(b))))


class Grid:
    """Cell counts derived from the parameters for one detail level (0..2)."""

    def __init__(self, p: Params, level: int):
        self.level = level
        self.size = p.sizes[level]
        self.cs = F(F(p.tile) / F(self.size))
        self.ch = F(p.ch)
        self.stand = _ceil(p.stand, p.ch)
        self.crouch = _ceil(p.crouch, p.ch) - 2
        self.prone = _ceil(p.prone, p.ch) - 2
        self.climb = _ceil(p.max_step, p.ch)
        self.radius = _ceil(p.diameter / 2, self.cs)
        self.deep = _ceil(p.deep_water, p.ch)
        self.sea = _ceil(p.sea_level, p.ch)
        self.max_edge = 120
        self.max_error = float(F(F(p.max_error) / self.cs))
        self.max_yerror = 8.0
        inv = F(F(1) / self.cs)
        self.min_region = int(F(inv * inv))
        self.merge_region = 400
        self.border = max(10, self.radius - int(F(F(-3.0) / self.cs)))
        self.width = self.size + 2 * self.border
