"""Builds one navmesh tile from grouped triangles."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import regions, voxel
from .detour import Tile, make_tile
from .mesh import PolyMesh, build_contours
from .params import Grid, Params

F = np.float32
TERRAIN, SOLID, UNOCCLUDED, TREE, POND, ROADWAY, BUILDING, BUILDING_ROADWAY, DOOR_OPEN, DOOR_CLOSED, HIDDEN, LADDER, \
    OVERHANG = range(13)
#: working area of every geometry group
GROUP_AREA = {TERRAIN: 1, SOLID: 7, UNOCCLUDED: 6, TREE: 10, POND: 2, ROADWAY: 9, BUILDING: 8, BUILDING_ROADWAY: 11,
              DOOR_OPEN: 12, DOOR_CLOSED: 13, HIDDEN: 14, LADDER: 15, OVERHANG: 18}


@dataclass
class Part:
    """A separately tracked piece of geometry: a tree, a door panel in one state, a hideable wall."""
    tris: np.ndarray
    object: int = 0
    door: int = 0
    enabled: bool = True


@dataclass
class TileGeometry:
    """Triangles ``[n, 3, 3]`` per group, plus separately tracked parts."""
    tris: dict[int, np.ndarray] = field(default_factory=dict)
    parts: dict[int, list[Part]] = field(default_factory=dict)
    ladders: list[tuple] = field(default_factory=list)

    @property
    def level(self) -> int:
        """0 bare terrain, 1 with objects, 2 with buildings."""
        used = [g for g, t in self.tris.items() if len(t)] + [g for g, p in self.parts.items() if p]
        lv = 0
        for g in used:
            if g in (SOLID, UNOCCLUDED, TREE, OVERHANG):
                lv = max(lv, 1)
            elif g >= BUILDING:
                lv = 2
        return lv

    def yrange(self) -> tuple[float, float]:
        a = [t for t in self.tris.values() if len(t)] + [p.tris for ps in self.parts.values() for p in ps if len(p.tris)]
        return float(min(t[..., 1].min() for t in a)), float(max(t[..., 1].max() for t in a))


def _walkable(tris, area, slope):
    e0 = tris[:, 1] - tris[:, 0]
    e1 = tris[:, 2] - tris[:, 0]
    n = np.cross(e0, e1)
    # stored triangles wind clockwise seen from above, hence the sign
    with np.errstate(invalid="ignore", divide="ignore"):
        ny = -n[:, 1] / np.linalg.norm(n, axis=1)
    return np.where(ny > math.cos(math.radians(slope)), area, 0).astype(np.uint8)


def build_tile(x: int, y: int, geo: TileGeometry, p: Params, *, debug: dict | None = None) -> Tile | None:
    """Run the whole pipeline for tile ``(x, y)``."""
    g = Grid(p, geo.level)
    y0, y1 = geo.yrange()
    pad = F(F(g.border) * g.cs)
    t = F(p.tile)
    bmin = np.array([F(x) * t, y0, F(y) * t], F)
    bmax = np.array([F(x + 1) * t, y1, F(y + 1) * t], F)
    hf = voxel.Heightfield(g.width, g.width, bmin - np.array([pad, 0, pad], F), bmax + np.array([pad, 0, pad], F), g.cs, g.ch)

    ter = geo.tris.get(TERRAIN)
    if ter is not None and len(ter):
        hf.rasterize(ter, _walkable(ter, 1, p.max_slope))
    if g.border > 10:
        voxel.terrain_mode_filter(hf.w, hf.h, hf.head, hf.area, g.border)

    counter = 0
    ntrees = 0
    for grp in range(1, 13):
        area = GROUP_AREA[grp]
        tris = geo.tris.get(grp)
        parts = geo.parts.get(grp, [])
        if grp == TREE:
            ntrees = len(parts)
            for k, part in enumerate(parts):
                hf.rasterize(part.tris, area, mode=2, sub=k, threshold=g.climb | g.stand << 16)
        elif grp in (DOOR_OPEN, DOOR_CLOSED, HIDDEN):
            for part in parts:
                cols = hf.columns(part.tris)
                if grp == HIDDEN:
                    if len(hf.smin) - hf.state[0] < len(cols) + 1:
                        hf._alloc(len(hf.smin) * 2 + len(cols))
                    voxel.mark_part(hf.w, hf.head, hf.smin, hf.smax, hf.area, hf.sub, hf.nxt, hf.state, cols, area, counter)
                else:
                    voxel.mark_door(hf.w, hf.head, hf.smin, hf.smax, hf.area, hf.sub, hf.nxt, cols, area, counter)
                counter += 1
        elif tris is None or not len(tris):
            continue
        elif grp == POND:
            hf.rasterize(tris, 2, mode=3, threshold=g.climb)
            hf.rasterize(tris, 3, mode=3, threshold=g.deep)
        elif grp == OVERHANG:
            hf.rasterize(tris, area)
        elif grp != LADDER:
            hf.rasterize(tris, _walkable(tris, area, p.max_slope))

    voxel.filter_height(hf.w, hf.h, hf.head, hf.smin, hf.smax, hf.area, hf.nxt, g.prone, g.crouch, g.stand)
    voxel.filter_low_hanging(hf.w, hf.h, hf.head, hf.smax, hf.area, hf.sub, hf.nxt, g.climb)
    voxel.filter_ledges(hf.w, hf.h, hf.head, hf.smin, hf.smax, hf.area, hf.nxt, g.stand, g.climb)

    chf = voxel.Compact(hf, g.prone, g.climb)
    obstacles = _mark_areas(chf, g, bmin, bmax, ntrees)
    if not chf.area.any():
        return None

    links = None
    if p.links or geo.ladders:
        from .links import build_links
        links = build_links(hf, chf, g, p, geo.ladders)

    minarea = np.full(64, g.min_region, np.int64)
    minarea[[10, 12, 13, 14]] = 0x7FFFFFFF
    chf.border = g.border
    dist, maxd = regions.distance_field(chf.w, chf.h, chf.cidx, chf.ccnt, chf.con, chf.area, chf.sub)
    reg, _ = regions.build_regions(chf.w, chf.h, chf.cidx, chf.ccnt, chf.con, chf.area, chf.sub, dist, maxd, g.border,
                                   minarea, g.merge_region)
    cont = build_contours(chf, reg, g.max_error, g.max_yerror, g.max_edge)
    mesh = PolyMesh(cont, g.size, g.size)
    if debug is not None:
        debug.update(hf=hf, chf=chf, reg=reg, contours=cont, mesh=mesh, grid=g, links=links)
    if not len(mesh.polys):
        return None
    inner = F(F(g.border) * g.cs)
    tb0 = chf.bmin + np.array([inner, 0, inner], F)
    tb1 = chf.bmax - np.array([inner, 0, inner], F)
    out = make_tile(x, y, tb0, tb1, mesh, g, p, links, obstacles)
    _attach_parts(out, mesh, geo)
    return out


def _mark_areas(chf, g: Grid, bmin, bmax, ntrees: int):
    lo = (int(F(bmin[0] - chf.bmin[0]) / g.cs), int(F(F(-520) - chf.bmin[1]) / g.ch), int(F(bmin[2] - chf.bmin[2]) / g.cs))
    lo = (0, lo[1], 0)
    hi = (chf.w - 1, int(F(F(g.sea) * g.ch - chf.bmin[1]) / g.ch), chf.h - 1)
    if hi[1] >= 0:
        voxel.mark_box(chf.w, chf.h, chf.cidx, chf.ccnt, chf.y, chf.area, *lo, *hi, 5)
    keep = np.zeros(256, np.bool_)
    keep[[12, 13, 14]] = True
    door_r = int(F(F(g.radius) * F(0.8)))
    for area, r in ((13, door_r), (12, door_r), (14, g.radius), (16, g.radius)):
        voxel.dilate_area(chf.con, chf.area, chf.sub, area, r, keep)
    source = np.zeros(256, np.bool_)
    source[[0, 10, 11, 12, 13, 14]] = True
    obst = voxel.resolve_obstacles(chf.w, chf.h, chf.cidx, chf.ccnt, chf.con, chf.y, chf.area, chf.sub, chf.bmin,
                                   g.cs, g.ch, ntrees, source, 2.0, 3.0)
    voxel.erode(chf.con, chf.area, g.radius)
    voxel.finish_areas(chf.w, chf.h, chf.cidx, chf.ccnt, chf.sh, chf.area)
    return obst


def _attach_parts(tile: Tile, mesh: PolyMesh, geo: TileGeometry) -> None:
    from .detour import FLAG_DISABLED, PART, PARTPOLY
    parts = [(grp, q) for grp in (DOOR_OPEN, DOOR_CLOSED, HIDDEN) for q in geo.parts.get(grp, [])]
    if not parts:
        return
    rec = np.zeros(len(parts), PART)
    polys: list[tuple[int, int]] = []
    for k, (grp, q) in enumerate(parts):
        area = GROUP_AREA[grp]
        ids = np.flatnonzero((mesh.area == area) & (mesh.sub == k))
        if not q.enabled:
            tile.polys["flags"][ids] |= FLAG_DISABLED
        rec[k] = (q.object, q.door, len(polys) if len(ids) else -1)
        for n, i in enumerate(ids):
            polys.append((int(i), len(polys) + 1 if n + 1 < len(ids) else -1))
    tile.parts = rec
    tile.part_polys = np.array(polys, PARTPOLY) if polys else np.zeros(0, PARTPOLY)
