"""Collects the triangles of a tile from a terrain: ground, objects, doors and ponds."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .params import Params
from .terrain import gather_box, terrain_triangles
from .tile import (BUILDING, BUILDING_ROADWAY, DOOR_CLOSED, DOOR_OPEN, POND, ROADWAY, SOLID, TERRAIN, TREE, Part,
                   TileGeometry)

F = np.float32
NO_TRIS = np.zeros((0, 3, 3), F)
BUSHES = {"bushsoft", "bushhard"}
TREES = {"treesoft", "treehard"}


@dataclass
class Door:
    """Door panels of one animation, closed and open, in model space."""
    open_id: int
    closed_id: int
    closed: np.ndarray
    opened: np.ndarray


@dataclass
class ModelGeometry:
    """Navigation-relevant triangles of a model, relative to its bounding centre."""
    kind: str = ""                                  # skip | solid | tree | pond | building
    radius: float = 0.0
    solid: np.ndarray = field(default_factory=lambda: NO_TRIS)
    roadway: np.ndarray = field(default_factory=lambda: NO_TRIS)
    doors: list[Door] = field(default_factory=list)
    water: bool = False
    placement: str = ""                             # slope | slopex | slopez | slopelandcontact
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, F))
    contacts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), F))


def _tris(lod, keep=None) -> np.ndarray:
    if lod is None or not lod.triangle_count:
        return NO_TRIS
    idx = lod.indices.astype(np.int64)
    if keep is not None:
        idx = idx[keep]
    return lod.positions[idx].astype(F)


def _component_faces(lod) -> np.ndarray:
    """Faces that belong to a ``ComponentNN`` selection; only convex components collide."""
    idx = lod.indices.astype(np.int64)
    keep = np.zeros(len(idx), bool)
    for name, sel in lod.selections.items():
        if name.lower().startswith("component"):
            v = np.zeros(len(lod.positions), bool)
            v[sel] = True
            keep |= v[idx].all(1)
    return keep


def _rotate(pts, a, b, angle):
    """Rotate points about the axis a->b (left-handed)."""
    k = (b - a) / (np.linalg.norm(b - a) or 1.0)
    v = pts - a
    c, s = math.cos(angle), math.sin(angle)
    return (v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)).astype(F) + a


class ModelLibrary:
    """Loads and caches :class:`ModelGeometry` by model path."""

    def __init__(self, fs, doors: dict[str, list[str]] | None = None):
        self.fs = fs
        self.doors = door_index(fs) if doors is None else doors
        self.cache: dict[str, ModelGeometry] = {}
        self.errors: dict[str, str] = {}

    def get(self, path: str) -> ModelGeometry:
        key = path.lower().lstrip("\\/")
        g = self.cache.get(key)
        if g is None:
            try:
                g = self._load(key)
            except Exception as e:                       # a broken model must not stop a whole map
                self.errors[key] = f"{type(e).__name__}: {e}"
                g = ModelGeometry("skip")
            self.cache[key] = g
        return g

    def _load(self, key: str, depth: int = 0) -> ModelGeometry:
        m = self.fs.read_model(key)
        geo = m.find_lod("geometry")
        cls = str((geo.properties if geo is not None else {}).get("class", "")).lower()
        if cls in BUSHES or geo is None or (cls == 'road' and not geo.triangle_count):
            return ModelGeometry("skip")
        c = np.asarray(m.bounding_center, F)
        out = ModelGeometry({"house": "building", "vehicle": "building", "pond": "pond"}.get(cls, "tree" if cls in TREES else "solid"))
        out.radius = float(m.info.get("bounding_sphere") or max(np.linalg.norm(np.abs(np.asarray(b) - c)) for b in m.bbox()))
        out.center = c
        out.placement = str(geo.properties.get("placement", "")).lower()
        if not out.placement.startswith("slope") and int(m.info.get("or_hints") or 0) & 0xF00 == 0x800:
            out.placement = "slope"
        lc = m.find_lod("land_contact")
        if lc is not None:
            out.contacts = lc.positions[:4].astype(F) - c
        building = out.kind == "building"
        moving = np.zeros(len(geo.indices), bool)
        if building:
            for door, mask in self._doors(m, geo, self.doors.get(key)):
                moving |= mask
                door.closed, door.opened = door.closed - c, door.opened - c
                out.doors.append(door)
        # Geometry without mass does not collide (power_pole_wood5, misc_haybale_decayed, some furniture).
        massless = "mass" in m.info and float(m.info["mass"] or 0.0) == 0.0
        out.solid = NO_TRIS if massless else _tris(geo, ~moving & _component_faces(geo)) - c
        road = m.find_lod("roadway")
        out.roadway = _tris(road) - c
        # stream beds are houses with a water roadway; the whole LOD then acts as a pond surface
        out.water = road is not None and any("water" in x.texture.lower().rsplit("\\", 1)[-1] for x in road.sections)
        if building:
            if depth < 3:
                self._proxies(geo, out, depth)
        return out

    def _proxies(self, geo, out: ModelGeometry, depth: int) -> None:
        solid, road = [out.solid], [out.roadway]
        for p in geo.proxies:
            path = p.name.lower().lstrip("\\/")
            path += "" if path.endswith(".p3d") else ".p3d"
            if not self.fs.exists(path):
                continue
            sub = self.get(path)
            if sub.kind in ("skip", "pond"):
                continue
            pc = np.asarray(self.fs.read_model(path).bounding_center, F)
            t = np.asarray(p.transform, F)
            solid.append((sub.solid + pc) @ t[:3] + t[3])        # proxy transforms are centre-relative
            if len(sub.roadway):
                road.append((sub.roadway + pc) @ t[:3] + t[3])        # proxy transforms are centre-relative
        out.solid, out.roadway = np.concatenate(solid).astype(F), np.concatenate(road).astype(F)

    @staticmethod
    def _doors(m, geo, doors):
        bones = {b[0].lower() for b in (m.info.get("skeleton") or {}).get("bones", [])}
        sel = {k.lower(): v for k, v in geo.selections.items()}
        mem = m.find_lod("memory")
        axes = {k.lower(): v for k, v in mem.selections.items()} if mem is not None else {}
        # The wings of a twin door share an animation source, hence a door id, but are parts of their own.
        groups: dict[str, list[dict]] = {}
        for a in m.info.get("animations") or []:
            src = str(a.get("source") or a["name"]).lower()
            if "door" in src or "door" in a["name"].lower():
                groups.setdefault(src, []).append(a)
        order = {c: k for k, c in enumerate(doors)} if doors else {c: k for k, c in enumerate(groups)}
        comp = _component_faces(geo)
        taken = np.zeros(len(geo.indices), bool)
        for src, anims in groups.items():
            n = order.get(src)
            if n is None:
                continue
            for a in anims:
                name = a["name"].lower()
                if name not in sel or name not in bones:
                    continue
                verts = np.zeros(len(geo.positions), bool)
                verts[sel[name]] = True
                mask = verts[geo.indices.astype(np.int64)].all(1) & comp & ~taken
                if mask.any():
                    taken |= mask
                    shut = _tris(geo, mask)
                    yield Door(2 * n, 2 * n + 1, shut, _animate(shut, a, axes.get(name + "_axis"), mem)), mask


def door_index(fs) -> dict[str, list[str]]:
    """Animation sources of ``class Doors`` per model path, in config order.

    The game numbers doors by that order, so it has to be right for doors to open the right polygons.
    """
    from pyarma.core import config
    out: dict[str, list[str]] = {}
    for path in fs.list(""):
        if path.lower().rsplit("\\", 1)[-1] not in ("config.cpp", "config.bin"):
            continue
        data = fs.read(path)
        if b"doors" not in data.lower():
            continue
        try:
            vehicles = config.parse(data, fs, path).get("CfgVehicles")
        except Exception:                                # not every config on a work drive is complete
            continue
        for _, c in vehicles.classes() if vehicles is not None else ():
            model, doors = c.lookup("model"), c.lookup("Doors")
            if model and hasattr(doors, "classes"):
                out[str(model).lower().lstrip("\\/")] = [str(d.lookup("component") or n).lower() for n, d in doors.classes()]
    return out


def _animate(tris, a: dict, axis, mem) -> np.ndarray:
    """Triangles of one panel at the end of its animation."""
    if axis is None or len(axis) < 2 or "range" not in a:
        return tris
    p, q = (mem.positions[axis[k]].astype(np.float64) for k in (0, 1))
    lo, hi = a["range"]
    if a["type"].startswith("rotation"):
        return _rotate(tris.reshape(-1, 3).astype(np.float64), p, q, hi - lo).reshape(-1, 3, 3).astype(F)
    if a["type"].startswith("translation"):
        return (tris + (q - p) * (hi - lo)).astype(F)
    return tris


def settle(world, g: ModelGeometry, t: np.ndarray) -> np.ndarray:
    """Shear an object to the ground.

    World files store these objects upright.  Only y changes: ``y += sx * x + sz * z`` around the
    object, with the slope from the terrain or from a line/plane through its land contact points.
    """
    if not g.placement.startswith("slope"):
        return t
    org = t[3] - g.center @ t[:3]
    org_y = float(org[1])
    x, z = float(t[3, 0]), float(t[3, 2])
    if g.placement == "slopelandcontact":
        n = len(g.contacts)
        if not 1 <= n <= 3:
            return t
        p = (g.contacts @ t[:3] + t[3]).astype(np.float64)
        h = np.asarray(world.height_at(p[:, 0], p[:, 2]), np.float64)
        sx = sz = 0.0
        if n == 2:
            d = p[0] - p[1]
            k = (h[0] - h[1]) / (d[0] ** 2 + d[2] ** 2)
            sx, sz = k * d[0], k * d[2]
        elif n == 3:
            a, b = p[0] - p[1], p[2] - p[1]
            det = a[0] * b[2] - b[0] * a[2]
            if abs(det) > 1e-9:
                sx = ((h[0] - h[1]) * b[2] - (h[2] - h[1]) * a[2]) / det
                sz = ((h[2] - h[1]) * a[0] - (h[0] - h[1]) * b[0]) / det
    else:
        sx, sz = (float(v) for v in world.slope_at(x, z))
        if g.placement in ("slopex", "slopez"):
            ax = t[0] if g.placement == "slopex" else t[2]
            k = ax[0] * sx + ax[2] * sz
            sx, sz = ax[0] * k, ax[2] * k
    out = t.copy()
    out[:3, 1] += t[:3, 0] * F(sx) + t[:3, 2] * F(sz)
    if g.placement == "slopelandcontact":
        off = org_y - float(world.height_at(float(org[0]), float(org[2])))
        out[3, 1] += off + h[0] - float(g.contacts[0] @ out[:3, 1] + out[3, 1])
    else:
        out[3, 1] += org_y - float(out[3, 1] - g.center @ out[:3, 1])
    return out


def object_id(pos, wrp_id: int, cell: float) -> int:
    """The 64-bit id of a map object; the game uses it to find the polygons of a door."""
    return 1 << 63 | int(pos[2] // cell) << 43 | int(pos[0] // cell) << 23 | (wrp_id & 0x7FFFFF)


class Scene:
    """A terrain plus its objects, ready to be cut into tiles."""

    def __init__(self, world, fs, params: Params | None = None, doors: dict | None = None):
        self.world, self.params = world, params or Params()
        self.models = ModelLibrary(fs, doors)
        o = world.objects
        self.mat = o["transform"].astype(F)
        self.model = o["model"]
        self.ids = o["id"].astype(np.uint32)
        #: size of the land grid that object ids are based on
        self.land_cell = float(world.meta.get("land_cell_size") or 50.0)
        self._bucket()

    @property
    def tiles(self) -> tuple[int, int]:
        w, d = self.world.size
        return int(w / self.params.tile), int(d / self.params.tile)

    def _bucket(self, cell: float = 50.0) -> None:
        w, d = self.world.size
        self._cell = cell
        self._nx, self._nz = int(w / cell) + 2, int(d / cell) + 2
        pos = self.mat[:, 3]
        cx = np.clip((pos[:, 0] / cell).astype(np.int64), 0, self._nx - 1)
        cz = np.clip((pos[:, 2] / cell).astype(np.int64), 0, self._nz - 1)
        key = cx + cz * self._nx
        self._order = np.argsort(key, kind="stable")
        self._start = np.searchsorted(key[self._order], np.arange(self._nx * self._nz + 1))

    def _near(self, box, margin: float = 60.0) -> np.ndarray:
        """Objects positioned within ``margin`` of the box, in file order."""
        c = self._cell
        x0, x1 = (int(np.clip(v // c, 0, self._nx - 1)) for v in (box[0] - margin, box[2] + margin))
        z0, z1 = (int(np.clip(v // c, 0, self._nz - 1)) for v in (box[1] - margin, box[3] + margin))
        rows = [self._order[self._start[x0 + z * self._nx]:self._start[x1 + 1 + z * self._nx]] for z in range(z0, z1 + 1)]
        return np.sort(np.concatenate(rows)) if rows else np.zeros(0, np.int64)

    def geometry(self, x: int, y: int) -> TileGeometry:
        """All geometry of tile ``(x, y)``."""
        p = self.params
        box = gather_box(x, y, p.tile, 14.0)
        geo = TileGeometry({TERRAIN: terrain_triangles(self.world.heights, self.world.cell_size, box)})
        acc: dict[int, list[np.ndarray]] = {}
        for i in self._near(box):
            g = self.models.get(self.world.models[self.model[i]])
            if g.kind == "skip":
                continue
            t = self.mat[i]
            if self.world.transform_space == "origin":
                t = t.copy()
                t[3] += g.center @ t[:3]
            r = g.radius * float(np.linalg.norm(t[0]))
            dx = max(box[0] - t[3, 0], 0.0, t[3, 0] - box[2])
            dz = max(box[1] - t[3, 2], 0.0, t[3, 2] - box[3])
            if dx * dx + dz * dz > r * r:
                continue
            t = settle(self.world, g, t)

            def place(tris):
                # reversed winding
                return (tris[:, ::-1] @ t[:3] + t[3]).astype(F)
            if g.kind == "tree":
                geo.parts.setdefault(TREE, []).append(Part(place(g.solid)))
                continue
            building = g.kind == "building"
            if len(g.solid):
                acc.setdefault(BUILDING if building else SOLID, []).append(place(g.solid))
            if len(g.roadway):
                acc.setdefault(POND if g.kind == "pond" or g.water else BUILDING_ROADWAY if building else ROADWAY, []).append(place(g.roadway))
            oid = object_id(self.mat[i][3], int(self.ids[i]), self.land_cell)
            for d in g.doors:
                geo.parts.setdefault(DOOR_OPEN, []).append(Part(place(d.opened), oid, d.open_id))
                geo.parts.setdefault(DOOR_CLOSED, []).append(Part(place(d.closed), oid, d.closed_id))
        for k, v in acc.items():
            geo.tris[k] = np.concatenate(v)
        return geo
