"""Links tiles together (dtNavMesh::addTile) and flags isolated islands."""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .detour import FLAG_ISOLATED, LINK, NULL_LINK, NavMesh, Tile, tile_ref

NIL = np.uint32(NULL_LINK)
_NEIGH = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


@njit(cache=True)
def _init(polys, links, free, ref):
    n = len(links)
    for i in range(n):
        links[i].ref = 0
        links[i].next = i + 1 if i + 1 < n else NIL
        links[i].edge = 0
        links[i].side = 0
        links[i].bmin = 0
        links[i].bmax = 0
    free[0] = 0 if n else NIL
    for i in range(len(polys)):
        p = polys[i]
        p.first = NIL
        if p["at"] >> 6 == 1:
            continue
        for j in range(np.int64(p.nv) - 1, -1, -1):
            nei = np.int64(p.nei[j])
            if nei == 0 or nei & 0x8000:
                continue
            _link(p, links, free, ref | np.uint64(nei - 1), j, 0xFF, 0, 0)


@njit(cache=True)
def _link(p, links, free, ref, edge, side, bmin, bmax):
    k = free[0]
    if k == NIL:
        return False
    l = links[k]
    free[0] = l.next
    l.ref = ref
    l.edge = edge
    l.side = side
    l.bmin = bmin
    l.bmax = bmax
    l.next = p.first
    p.first = k
    return True


@njit(cache=True)
def _portals(verts, polys, links, free, tverts, tpolys, tref, side, climb):
    """connectExtLinks: portals of one tile side to the facing side of a neighbour."""
    opp = (side + 4) & 7
    ax = 2 if side in (0, 4) else 0
    want = 0x8000 | opp
    cand = []
    cand.append((0, 0))
    cand.pop()
    for i in range(len(tpolys)):
        for j in range(np.int64(tpolys[i].nv)):
            if tpolys[i].nei[j] == want:
                cand.append((i, j))
    for i in range(len(polys)):
        p = polys[i]
        nv = np.int64(p.nv)
        for j in range(nv):
            if p.nei[j] != (0x8000 | side):
                continue
            va = verts[p.v[j]]
            vb = verts[p.v[(j + 1) % nv]]
            a0, a1 = (va, vb) if va[ax] < vb[ax] else (vb, va)
            n = 0
            last = -1
            for c in cand:
                if c[0] == last or n >= 4:
                    continue
                q = tpolys[c[0]]
                vc = tverts[q.v[c[1]]]
                vd = tverts[q.v[(c[1] + 1) % np.int64(q.nv)]]
                if abs(va[2 - ax] - vc[2 - ax]) > 0.01:
                    continue
                b0, b1 = (vc, vd) if vc[ax] < vd[ax] else (vd, vc)
                lo = max(a0[ax] + 0.01, b0[ax] + 0.01)
                hi = min(a1[ax] - 0.01, b1[ax] - 0.01)
                if lo > hi:
                    continue
                ad = (a1[1] - a0[1]) / (a1[ax] - a0[ax])
                bd = (b1[1] - b0[1]) / (b1[ax] - b0[ax])
                d0 = (b0[1] + bd * (lo - b0[ax])) - (a0[1] + ad * (lo - a0[ax]))
                d1 = (b0[1] + bd * (hi - b0[ax])) - (a0[1] + ad * (hi - a0[ax]))
                t2 = (climb * 2) ** 2
                if not (d0 * d1 < 0 or d0 * d0 <= t2 or d1 * d1 <= t2):
                    continue
                m0 = max(a0[ax], b0[ax])
                m1 = min(a1[ax], b1[ax])
                t0 = (m0 - va[ax]) / (vb[ax] - va[ax])
                t1 = (m1 - va[ax]) / (vb[ax] - va[ax])
                if t0 > t1:
                    t0, t1 = t1, t0
                _link(p, links, free, tref | np.uint64(c[0]), j, side,
                      int(min(1.0, max(0.0, t0)) * 255.0), int(min(1.0, max(0.0, t1)) * 255.0))
                last = c[0]
                n += 1


@njit(cache=True)
def _closest(verts, p, c, out):
    """Closest point on a polygon; True when ``c`` lies over it."""
    n = np.int64(p.nv)
    inside = False
    best = 3.4e38
    j = n - 1
    for i in range(n):
        a = verts[p.v[j]]
        b = verts[p.v[i]]
        if (b[2] > c[2]) != (a[2] > c[2]) and c[0] < (a[0] - b[0]) * (c[2] - b[2]) / (a[2] - b[2]) + b[0]:
            inside = not inside
        dx = b[0] - a[0]
        dz = b[2] - a[2]
        l = dx * dx + dz * dz
        t = ((c[0] - a[0]) * dx + (c[2] - a[2]) * dz) / l if l > 0 else 0.0
        t = min(1.0, max(0.0, t))
        d = (a[0] + dx * t - c[0]) ** 2 + (a[2] + dz * t - c[2]) ** 2
        if d < best:
            best = d
            out[0] = a[0] + dx * t
            out[1] = a[1] + (b[1] - a[1]) * t
            out[2] = a[2] + dz * t
        j = i
    if inside:
        out[0] = c[0]
        out[2] = c[2]
        a = verts[p.v[0]]
        for i in range(1, n - 1):
            b = verts[p.v[i]]
            d = verts[p.v[i + 1]]
            v0x, v0z = d[0] - a[0], d[2] - a[2]
            v1x, v1z = b[0] - a[0], b[2] - a[2]
            v2x, v2z = c[0] - a[0], c[2] - a[2]
            den = v0x * v1z - v0z * v1x
            if abs(den) < 1e-6:
                continue
            u = (v1z * v2x - v1x * v2z) / den
            v = (v0x * v2z - v0z * v2x) / den
            if u >= -1e-4 and v >= -1e-4 and u + v <= 1.0001:
                out[1] = a[1] + (d[1] - a[1]) * u + (b[1] - a[1]) * v
                break
    return inside


@njit(cache=True)
def nearest_poly(verts, polys, ground, bv, bmin, quant, c, ext, climb, out):
    """Nearest ground polygon within ``ext`` of ``c``, or -1."""
    lo = np.empty(3)
    hi = np.empty(3)
    for k in range(3):
        lo[k] = min(65535.0, max(0.0, (c[k] - ext[k] - bmin[k]) * quant))
        hi[k] = min(65535.0, max(0.0, (c[k] + ext[k] - bmin[k]) * quant))
    qlo = (int(lo[0]) & 0xFFFE, int(lo[1]) & 0xFFFE, int(lo[2]) & 0xFFFE)
    qhi = (int(hi[0] + 1) | 1, int(hi[1] + 1) | 1, int(hi[2] + 1) | 1)
    best = 3.4e38
    r = -1
    pt = np.empty(3)
    i = 0
    n = len(bv)
    while i < n:
        nd = bv[i]
        over = True
        for k in range(3):
            if qlo[k] > nd.bmax[k] or qhi[k] < nd.bmin[k]:
                over = False
        leaf = nd.i >= 0
        if leaf and over and nd.i < ground:
            ins = _closest(verts, polys[nd.i], c, pt)
            if ins:
                d = abs(c[1] - pt[1]) - climb
                d = d * d if d > 0 else 0.0
            else:
                d = (c[0] - pt[0]) ** 2 + (c[1] - pt[1]) ** 2 + (c[2] - pt[2]) ** 2
            if d < best:
                best = d
                r = nd.i
                out[0] = pt[0]
                out[1] = pt[1]
                out[2] = pt[2]
        i += 1 if over or leaf else -nd.i
        if n and i > 0 and i < n and bv[i].i == 0 and bv[i].bmax[0] == 0 and bv[i].bmax[2] == 0:
            break                                           # unused tail of the 2n-node array
    return r


@njit(cache=True)
def _offmesh(cons, tverts, tpolys, tlinks, tfree, tref, base, end, verts, polys, links, free, ref, ground, bv, bmin, quant,
             climb, side):
    """Land the off-mesh connections of tile ``t`` that end in this tile.

    ``end`` 0 links start points (baseOffMeshLinks), 1 links end points (connectExtOffMeshLinks).
    """
    want = 0xFF if side < 0 else (side + 4) & 7
    pt = np.empty(3)
    for k in range(len(cons)):
        c = cons[k]
        p = tpolys[c.poly]
        if end:
            if c.side != want or p.first == NIL:
                continue
        pos = c.pos[3 * end:3 * end + 3]
        r = nearest_poly(verts, polys, ground, bv, bmin, quant, pos, np.array([c.rad, climb, c.rad]), climb, pt)
        if r < 0 or (pt[0] - pos[0]) ** 2 + (pt[2] - pos[2]) ** 2 > c.rad * c.rad:
            continue
        v = tverts[p.v[end]]
        v[0] = pt[0]
        v[1] = pt[1]
        v[2] = pt[2]
        _link(p, tlinks, tfree, ref | np.uint64(r), end, want if end else 0xFF, 0, 0)
        if end == 0 or c.bidir & 1:
            _link(polys[r], links, free, tref | np.uint64(c.poly), 0xFF, 0xFF if side < 0 else side, 0, 0)


def connect(nav: NavMesh, progress=None) -> None:
    """Rebuild every link of the mesh."""
    n = len(nav.tiles)
    free = [np.zeros(1, np.uint32) for _ in range(n)]
    refs = [np.uint64(tile_ref(i)) for i in range(n)]
    done = np.zeros(n, bool)

    def land(ti, t: Tile, i, s: Tile, end, side):
        if len(t.offmesh):
            _offmesh(t.offmesh, t.verts, t.polys, t.links, free[ti], refs[ti], 0, end, s.verts, s.polys, s.links, free[i], refs[i],
                     s.ground, s.bv, s.bmin, s.quant, s.climb, side)
    for i, t in enumerate(nav.tiles):
        if t is None:
            continue
        t.links = np.zeros(t.max_links, LINK)
        _init(t.polys, t.links, free[i], refs[i])
        land(i, t, i, t, 0, -1)
        land(i, t, i, t, 1, -1)
        done[i] = True
        for side, (dx, dy) in enumerate(_NEIGH):
            x, y = t.x + dx, t.y + dy
            if not (0 <= x < nav.width and 0 <= y < nav.depth):
                continue
            j = x + y * nav.width
            o = nav.tiles[j]
            if o is None or not done[j]:
                continue
            if side % 2 == 0:
                _portals(t.verts, t.polys, t.links, free[i], o.verts, o.polys, refs[j], side, t.climb)
                _portals(o.verts, o.polys, o.links, free[j], t.verts, t.polys, refs[i], (side + 4) & 7, o.climb)
            land(j, o, i, t, 1, side)
            land(i, t, j, o, 1, (side + 4) & 7)
        if progress and i % 2000 == 0:
            progress(i, n)


def find_poly(nav: NavMesh, pos, reach: float = 10.0):
    """``(tile index, poly)`` under a map position, or the nearest within ``reach``; None if there is none.

    The height is ignored: worlds give their seed position without one.
    """
    best = None
    cx, cy = int(pos[0] // nav.tile), int(pos[2] // nav.tile)
    out = np.empty(3)
    c = np.asarray(pos, np.float64)
    for y in range(max(cy - 1, 0), min(cy + 2, nav.depth)):
        for x in range(max(cx - 1, 0), min(cx + 2, nav.width)):
            i = x + y * nav.width
            t = nav.tiles[i]
            for k in range(t.ground if t is not None else 0):
                _closest(t.verts, t.polys[k], c, out)
                d = math.hypot(out[0] - c[0], out[2] - c[2])
                if d <= reach and (best is None or d < best[0]):
                    best = d, i, k
    return None if best is None else best[1:]


@njit(cache=True)
def _flood(start, base, first, lbase, lref, lnext, seen):
    stack = [start]
    seen[start] = True
    count = 1
    while len(stack):
        n = stack.pop()
        t = np.searchsorted(base, n, side="right") - 1
        k = first[n]
        while k != NIL:
            r = lref[lbase[t] + k]
            if r:
                q = base[(r >> np.uint64(20)) & np.uint64(0xFFFFFFF)] + np.int64(r & np.uint64(0xFFFFF))
                if not seen[q]:
                    seen[q] = True
                    count += 1
                    stack.append(q)
            k = lnext[lbase[t] + k]
    return count


def filter_islands(nav: NavMesh, seed) -> tuple[int, int] | None:
    """Flag every polygon that cannot be reached from ``seed`` with 0x8000.

    Returns ``(reachable, total)``, or None when there is no mesh at the seed (nothing is changed then).
    """
    at = find_poly(nav, seed)
    if at is None:
        return None
    ts = nav.tiles
    np_ = np.array([0 if t is None else len(t.polys) for t in ts], np.int64)
    nl = np.array([0 if t is None else len(t.links) for t in ts], np.int64)
    base = np.concatenate([[0], np.cumsum(np_)])
    lbase = np.concatenate([[0], np.cumsum(nl)])
    live = [t for t in ts if t is not None]
    first = np.concatenate([t.polys["first"] for t in live])
    lref = np.concatenate([t.links["ref"] for t in live])
    lnext = np.concatenate([t.links["next"] for t in live])
    seen = np.zeros(len(first), np.bool_)
    n = _flood(int(base[at[0]] + at[1]), base, first, lbase, lref, lnext, seen)
    for i, t in enumerate(ts):
        if t is not None:
            t.polys["flags"][~seen[base[i]:base[i + 1]]] |= FLAG_ISOLATED
    return int(n), len(seen)
