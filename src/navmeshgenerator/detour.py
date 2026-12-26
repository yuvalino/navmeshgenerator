"""Detour tile data and DayZ's ``navmesh.nm`` container (TESM v9)."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

HEADER = struct.Struct("<4s14i10fi")            # dtMeshHeader v12: v7 plus the extra block's size
TILE_MAGIC = b"VAND"
TILE_VERSION = 12
FILE_MAGIC = b"TESM"
FILE_VERSION = 9
POLY_BITS = 20
TILE_BITS = 28
NULL_LINK = 0xFFFFFFFF

POLY = np.dtype([("first", "<u4"), ("v", "<u2", 6), ("nei", "<u2", 6), ("flags", "<u2"), ("nv", "u1"), ("at", "u1")])
LINK = np.dtype([("ref", "<u8"), ("next", "<u4"), ("edge", "u1"), ("side", "u1"), ("bmin", "u1"), ("bmax", "u1")])
BVNODE = np.dtype([("bmin", "<u2", 3), ("bmax", "<u2", 3), ("i", "<i4")])
OFFMESH = np.dtype([("pos", "<f4", 6), ("height", "<f4"), ("one", "<f4"), ("rad", "<f4"), ("poly", "<u2"),
                    ("bidir", "u1"), ("side", "u1"), ("user", "<u4")])
PART = np.dtype([("object", "<u8"), ("door", "<u4"), ("first", "<i4")])
PARTPOLY = np.dtype([("poly", "<u4"), ("next", "<i4")])
assert (POLY.itemsize, LINK.itemsize, BVNODE.itemsize, OFFMESH.itemsize, PART.itemsize) == (32, 16, 16, 44, 16)

AREA_FLAGS = {1: 1, 6: 1, 7: 1, 9: 1, 14: 1, 2: 17, 4: 17, 3: 16, 5: 32, 8: 9, 12: 5, 13: 5, 16: 1024, 17: 2048}
FLAG_DISABLED = 2
FLAG_ISOLATED = 0x8000


def _empty(dt):
    return field(default_factory=lambda: np.zeros(0, dt))


@dataclass
class Tile:
    x: int
    y: int
    bmin: np.ndarray
    bmax: np.ndarray
    verts: np.ndarray                      # (n, 3) float32
    polys: np.ndarray                      # POLY
    bv: np.ndarray = _empty(BVNODE)
    offmesh: np.ndarray = _empty(OFFMESH)
    parts: np.ndarray = _empty(PART)
    part_polys: np.ndarray = _empty(PARTPOLY)
    obstacles: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), "<f4"))
    links: np.ndarray = _empty(LINK)
    max_links: int = 0
    height: float = 1.5
    radius: float = 0.3
    climb: float = 0.45
    quant: float = 4.0
    ref: int = 0

    @property
    def ground(self) -> int:
        """Number of ordinary (not off-mesh) polygons."""
        return len(self.polys) - len(self.offmesh)

    @property
    def areas(self) -> np.ndarray:
        return self.polys["at"] & 63

    def to_bytes(self) -> bytes:
        extra = (struct.pack("<2I", len(self.parts), len(self.part_polys)) + self.parts.tobytes()
                 + self.part_polys.tobytes() + struct.pack("<I", len(self.obstacles))
                 + np.asarray(self.obstacles, "<f4").tobytes())
        links = np.zeros(self.max_links, LINK)
        links[: len(self.links)] = self.links
        h = HEADER.pack(TILE_MAGIC, TILE_VERSION, self.x, self.y, 0, 0, len(self.polys), len(self.verts),
                        self.max_links, 0, 0, 0, len(self.bv), len(self.offmesh), self.ground,
                        self.height, self.radius, self.climb, *map(float, self.bmin), *map(float, self.bmax),
                        self.quant, len(extra))
        return b"".join((h, np.asarray(self.verts, "<f4").tobytes(), self.polys.tobytes(), links.tobytes(),
                         self.bv.tobytes(), self.offmesh.tobytes(), extra))

    @classmethod
    def from_bytes(cls, t: bytes, ref: int = 0) -> "Tile":
        h = HEADER.unpack_from(t)
        if h[0] != TILE_MAGIC or h[1] != TILE_VERSION:
            raise ValueError(f"not a v{TILE_VERSION} tile: {h[0]!r} v{h[1]}")
        x, y, _, _, npoly, nvert, nlink, nd, _, _, nbv, noff = h[2:14]
        if nd:
            raise ValueError("detail meshes are not used by DayZ")
        p = HEADER.size

        def take(dt, n):
            nonlocal p
            a = np.frombuffer(t, dt, n, p).copy()
            p += a.nbytes
            return a
        verts = take("<f4", nvert * 3).reshape(-1, 3)
        polys, links, bv, off = take(POLY, npoly), take(LINK, nlink), take(BVNODE, nbv), take(OFFMESH, noff)
        np_, nq = struct.unpack_from("<2I", t, p)
        p += 8
        parts, pp = take(PART, np_), take(PARTPOLY, nq)
        no, = struct.unpack_from("<I", t, p)
        p += 4
        obst = take("<f4", no * 4).reshape(-1, 4)
        return cls(x, y, np.array(h[18:21], "<f4"), np.array(h[21:24], "<f4"), verts, polys, bv, off, parts, pp, obst,
                   links, nlink, h[15], h[16], h[17], h[24], ref)


class NavMesh:
    """The whole ``navmesh.nm``: read lazily from disk, or assembled from tiles."""

    def __init__(self, width: int, depth: int, tile: float = 50.0, origin=(0.0, 0.0, 0.0)):
        self.width, self.depth, self.tile, self.origin = width, depth, tile, tuple(origin)
        self.max_tiles = width * depth
        self.max_polys = 1 << POLY_BITS
        self.tiles: list[Tile | None] = [None] * self.max_tiles
        self._mm = None

    @classmethod
    def open(cls, path) -> "NavMesh":
        mm = np.memmap(path, np.uint8, "r")
        magic, ver, n, w, d, ox, oy, oz, tw, th, mt, mp = struct.unpack("<4s4I5f2I", bytes(mm[:48]))
        if magic != FILE_MAGIC or ver != FILE_VERSION:
            raise ValueError(f"not a TESM v{FILE_VERSION} navmesh: {magic!r} v{ver}")
        self = cls(w, d, tw, (ox, oy, oz))
        self.max_tiles, self.max_polys = mt, mp
        self._mm = mm
        self._base = 48 + 4 * mt
        self._off = np.frombuffer(mm[48:self._base], "<u4").astype(np.int64)
        self._index = None
        return self

    def __len__(self) -> int:
        return self.max_tiles

    def tile_at_index(self, i: int) -> Tile | None:
        if self._mm is None:
            return self.tiles[i]
        if self._off[i] == NULL_LINK:
            return None
        o = self._base + int(self._off[i])
        ref, size, _ = struct.unpack("<Q2I", bytes(self._mm[o:o + 16]))
        return Tile.from_bytes(bytes(self._mm[o + 16:o + 16 + size]), ref)

    def get(self, x: int, y: int) -> Tile | None:
        """Tile by grid position."""
        if self._mm is None:
            return self.tiles[x + y * self.width]
        if self._index is None:
            self._index = {}
            for i, o in enumerate(self._off):
                if o != NULL_LINK:
                    q = self._base + int(o) + 24
                    self._index[struct.unpack("<2i", bytes(self._mm[q:q + 8]))] = i
        i = self._index.get((x, y))
        return None if i is None else self.tile_at_index(i)

    def save(self, path) -> int:
        """Write the file; returns its size."""
        blobs = [t.to_bytes() if t is not None and len(t.polys) else None for t in self.tiles]
        off, pos = [], 0
        for b in blobs:
            off.append(NULL_LINK if b is None else pos)
            pos += 0 if b is None else len(b) + 16
        if pos >= NULL_LINK:
            raise ValueError("navmesh is over 4 GB, which the format cannot address")
        with open(path, "wb") as f:
            f.write(struct.pack("<4s4I5f2I", FILE_MAGIC, FILE_VERSION, sum(b is not None for b in blobs), self.width,
                                self.depth, *self.origin, self.tile, self.tile, self.max_tiles, self.max_polys))
            f.write(np.array(off, "<u4").tobytes())
            for i, b in enumerate(blobs):
                if b is not None:
                    f.write(struct.pack("<Q2I", tile_ref(i), len(b), 0) + b)
            return f.tell()


def tile_ref(index: int, salt: int = 1) -> int:
    return ((salt << TILE_BITS) | index) << POLY_BITS


def bv_tree(verts_cells, polys, cs, ch) -> np.ndarray:
    """Detour's bounding-volume tree over the ground polygons (2n nodes, unused ones zero)."""
    n = len(polys)
    ok = polys >= 0
    v = verts_cells[np.where(ok, polys, 0)]
    lo = np.where(ok[..., None], v, 1 << 30).min(1)
    hi = np.where(ok[..., None], v, -1).max(1)
    f = np.float32(np.float32(ch) / np.float32(cs))
    lo[:, 1] = np.floor(lo[:, 1].astype(np.float32) * f)
    hi[:, 1] = np.ceil(hi[:, 1].astype(np.float32) * f)
    out = np.zeros(2 * n, BVNODE)
    cur = 0

    def rec(ids):
        nonlocal cur
        me = cur
        cur += 1
        a, b = lo[ids].min(0), hi[ids].max(0)
        out[me]["bmin"], out[me]["bmax"] = a, b
        if len(ids) == 1:
            out[me]["i"] = ids[0]
            return
        ext = b - a
        axis = 0
        if ext[1] > ext[0]:
            axis = 1
        if ext[2] > ext[axis]:
            axis = 2
        ids = ids[np.argsort(lo[ids, axis], kind="stable")]
        k = len(ids) // 2
        rec(ids[:k])
        rec(ids[k:])
        out[me]["i"] = -(cur - me)
    if n:
        rec(np.arange(n))
    return out


def _side(p, bmin, bmax) -> int:
    code = (p[0] >= bmax[0]) | (p[2] >= bmax[2]) << 1 | (p[0] < bmin[0]) << 2 | (p[2] < bmin[2]) << 3
    return {1: 0, 3: 1, 2: 2, 6: 3, 4: 4, 12: 5, 8: 6, 9: 7}.get(int(code), 0xFF)


def make_tile(x, y, bmin, bmax, mesh, grid, params, links=None, obstacles=None) -> Tile:
    """dtCreateNavMeshData.  ``links`` is a list of dicts from :mod:`navmeshgenerator.links`."""
    cs, ch = np.float32(grid.cs), np.float32(grid.ch)
    bmin = np.asarray(bmin, np.float32)
    bmax = np.asarray(bmax, np.float32)
    verts = bmin + mesh.verts.astype(np.float32) * np.array([cs, ch, cs], np.float32)
    n = len(mesh.polys)
    keep = []
    inside = 0                              # link ends in this tile; each needs a link there and back
    if links:
        lo = verts[:, 1].min() - np.float32(params.max_step)
        hi = verts[:, 1].max() + np.float32(params.max_step)
        for l in links:
            s0, s1 = _side(l["pos"][:3], bmin, bmax), _side(l["pos"][3:], bmin, bmax)
            if s0 == 0xFF and not lo <= l["pos"][1] <= hi:
                s0 = 0
            inside += (s0 == 0xFF) + (s1 == 0xFF)
            if s0 == 0xFF:
                keep.append((l, s1))
    m = len(keep)
    polys = np.zeros(n + m, POLY)
    ok = mesh.polys >= 0
    polys["v"][:n] = np.where(ok, mesh.polys, 0)
    polys["nei"][:n] = mesh.nei
    polys["nv"][:n] = ok.sum(1)
    polys["at"][:n] = mesh.area
    polys["flags"][:n] = [AREA_FLAGS.get(a, 0) for a in mesh.area.tolist()]
    con = np.zeros(m, OFFMESH)
    extra_v = np.zeros((2 * m, 3), np.float32)
    for k, (l, side) in enumerate(keep):
        extra_v[2 * k], extra_v[2 * k + 1] = l["pos"][:3], l["pos"][3:]
        q = polys[n + k]
        q["v"][:2] = len(verts) + 2 * k, len(verts) + 2 * k + 1
        q["nv"], q["flags"], q["at"] = 2, l["flags"], l["area"] | 0x40
        con[k] = (l["pos"], l["height"], 1.0, l["rad"], n + k, l["bidir"], side, l["user"])
    nlinks = int(ok.sum() + 2 * ((mesh.nei & 0x8000) != 0).sum() + 2 * inside)
    return Tile(x, y, bmin, bmax, np.concatenate([verts, extra_v]), polys, bv_tree(mesh.verts, mesh.polys, cs, ch), con,
                obstacles=np.zeros((0, 4), "<f4") if obstacles is None else obstacles, max_links=nlinks,
                height=params.stand, radius=params.diameter / 2, climb=params.max_step, quant=float(np.float32(1) / cs))
