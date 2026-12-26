"""Generation parameters, read from ``CfgWorlds >> <world> >> Navmesh`` in a world's config."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

F = np.float32

AREAS = {"terrain": 1, "water": 2, "waterdeep": 3, "watersea": 4, "waterdeepsea": 5, "building": 8,
         "dooropened": 12, "doorclosed": 13, "ladder": 15, "crawl": 16, "crouch": 17, "jump": 48}
FLAGS = {"none": 0, "all": 0xFFFF, "walk": 1, "disabled": 2, "door": 4, "inside": 8, "swim": 16, "swimsea": 32,
         "ladder": 64, "jumpover": 128, "jumpdown": 256, "jump": 384, "climb": 512, "crawl": 1024, "crouch": 2048}


def area_id(name: str) -> int:
    n = name.lower()
    m = re.fullmatch(r"jump(\d+)", n)
    if m:
        # ids are stored as 48 + n
        return 48 + int(m[1])
    if n not in AREAS:
        raise ValueError(f"invalid navmesh area type {name!r}")
    return AREAS[n]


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
    tile: float = 50.0
    cell_sizes: tuple[float, float, float] = (0.25, 0.1, 0.1)
    ch: float = 0.1
    stand: float = 1.5
    crouch: float = 1.0
    prone: float = 0.5
    diameter: float = 0.6
    max_step: float = 0.45
    max_slope: float = 60.0
    filter_islands: bool = True
    seed: tuple[float, float, float] | None = None
    #: height below which ground counts as deep sea
    sea_level: float = 0.6
    links: list[LinkType] = field(default_factory=list)

    @classmethod
    def from_config(cls, navmesh) -> "Params":
        """From a parsed ``class Navmesh`` (a pyarma ``ConfigClass``)."""
        def get(c, k, d):
            v = c.lookup(k) if hasattr(c, "lookup") else c.get(k)
            return d if v is None else v
        p = cls()
        g = get(navmesh, "GenParams", None)
        if g is None:
            return p
        p.tile = float(get(g, "tileWidth", p.tile))
        p.cell_sizes = tuple(float(get(g, f"cellSize{i + 1}", p.cell_sizes[i])) for i in range(3))
        p.filter_islands = bool(int(get(g, "filterIsolatedIslands", 1)))
        seed = get(g, "seedPosition", None)
        if seed:
            p.seed = tuple(float(v) for v in seed[:3])
        a = get(g, "Agent", None)
        if a is not None:
            p.stand = float(get(a, "standHeight", p.stand))
            p.crouch = float(get(a, "crouchHeight", p.crouch))
            p.prone = float(get(a, "proneHeight", p.prone))
            p.diameter = float(get(a, "diameter", p.diameter))
            p.max_step = float(get(a, "maxStepHeight", p.max_step))
            p.max_slope = float(get(a, "maxSlope", p.max_slope))
        ls = get(g, "Links", None)
        for i, (name, c) in enumerate(_classes(ls)):
            fl = 0
            for f in get(c, "flags", []) or []:
                fl |= FLAGS[str(f).lower()]
            p.links.append(LinkType(
                name, i, float(get(c, "jumpLength", 1.5)), float(get(c, "jumpHeight", 1.2)),
                float(get(c, "jumpDropdownMin", 0)), float(get(c, "jumpDropdownMax", 0)),
                float(get(c, "minCenterHeight", 0)), float(get(c, "agentHeight", p.stand)),
                float(get(c, "maxStepHeight", p.max_step)), float(get(c, "agentDiameter", p.diameter)) / 2,
                fl, area_id(str(get(c, "areaType", "jump0")))))
        return p


def _classes(c):
    """``(name, class)`` pairs of a config class, in file order."""
    return [] if c is None else list(c.classes())


def _ceil(a: float, b: float) -> int:
    return int(math.ceil(F(F(a) / F(b))))


class Grid:
    """Cell counts derived from the parameters for one detail level (0..2)."""

    def __init__(self, p: Params, level: int):
        self.level = level
        self.size = _ceil(p.tile, p.cell_sizes[level])
        self.cs = F(F(p.tile) / F(self.size))
        self.ch = F(p.ch)
        self.stand = _ceil(p.stand, p.ch)
        self.crouch = _ceil(p.crouch, p.ch) - 2
        self.prone = _ceil(p.prone, p.ch) - 2
        self.climb = _ceil(p.max_step, p.ch)
        self.radius = _ceil(p.diameter / 2, self.cs)
        self.deep = _ceil(1.3, p.ch)
        self.sea = _ceil(p.sea_level, p.ch)
        self.max_edge = 120
        self.max_error = float(F(F(0.3) / self.cs))
        self.max_yerror = 8.0
        inv = F(F(1) / self.cs)
        self.min_region = int(F(inv * inv))
        self.merge_region = 400
        self.border = max(10, self.radius - int(F(F(-3.0) / self.cs)))
        self.width = self.size + 2 * self.border
