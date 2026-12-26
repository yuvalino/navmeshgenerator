"""Contours and polygon mesh (Recast's rcBuildContours / rcBuildPolyMesh, DayZ flavour).

Differences from stock Recast:

* contour simplification also bounds the *height* error;
* borders between different sub-areas count as area borders;
* tile-border vertices are never removed.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .regions import BORDER

BORDER_VERTEX = 0x10000
AREA_BORDER = 0x20000
REG_MASK = 0xFFFF
NVP = 6


@njit(cache=True)
def _corner(con, y, reg, area, i, d):
    ch = y[i]
    dp = (d + 1) & 3
    r0 = reg[i] | (np.int64(area[i]) << 16)
    r1 = np.int64(0)
    r2 = np.int64(0)
    r3 = np.int64(0)
    a = con[i, d]
    if a >= 0:
        ch = max(ch, y[a])
        r1 = reg[a] | (np.int64(area[a]) << 16)
        b = con[a, dp]
        if b >= 0:
            ch = max(ch, y[b])
            r2 = reg[b] | (np.int64(area[b]) << 16)
    a = con[i, dp]
    if a >= 0:
        ch = max(ch, y[a])
        r3 = reg[a] | (np.int64(area[a]) << 16)
        b = con[a, d]
        if b >= 0:
            ch = max(ch, y[b])
            r2 = reg[b] | (np.int64(area[b]) << 16)
    rs = (r0, r1, r2, r3)
    border = False
    for j in range(4):
        a_ = rs[j]
        b_ = rs[(j + 1) & 3]
        c_ = rs[(j + 2) & 3]
        d_ = rs[(j + 3) & 3]
        if (a_ & b_ & BORDER) and a_ == b_ and not ((c_ | d_) & BORDER) and (c_ >> 16) == (d_ >> 16) and a_ and b_ and c_ and d_:
            border = True
            break
    return ch, border


@njit(cache=True)
def _walk(x, z, i, con, y, reg, area, sub, flags, out):
    """Trace one contour; returns the number of points written to ``out[:, 4]``."""
    d = 0
    while not (flags[i] & (1 << d)):
        d += 1
    sd = d
    si = i
    a0 = area[i]
    s0 = sub[i]
    n = 0
    for _ in range(40000):
        if flags[i] & (1 << d):
            px = x
            pz = z
            py, bv = _corner(con, y, reg, area, i, d)
            if d == 0:
                pz += 1
            elif d == 1:
                px += 1
                pz += 1
            elif d == 2:
                px += 1
            r = 0
            k = con[i, d]
            ab = False
            if k >= 0:
                r = reg[k]
                ab = area[k] != a0 or sub[k] != s0
            if bv:
                r |= BORDER_VERTEX
            if ab:
                r |= AREA_BORDER
            out[n, 0] = px
            out[n, 1] = py
            out[n, 2] = pz
            out[n, 3] = r
            n += 1
            flags[i] &= ~(1 << d)
            d = (d + 1) & 3
        else:
            k = con[i, d]
            if k < 0:
                return n
            x += (-1, 0, 1, 0)[d]
            z += (0, 1, 0, -1)[d]
            i = k
            d = (d + 3) & 3
        if i == si and d == sd:
            break
    return n


@njit(cache=True)
def _simplify(pts, pn, max_err, max_yerr, max_edge, out):
    """Simplify ``pts[:pn]`` into ``out``; returns the vertex count."""
    n = 0
    has = False
    for i in range(pn):
        if pts[i, 3] & REG_MASK:
            has = True
            break
    if has:
        for i in range(pn):
            j = (i + 1) % pn
            a = pts[i, 3]
            b = pts[j, 3]
            if (a & REG_MASK) != (b & REG_MASK) or ((a ^ b) & AREA_BORDER):
                out[n, 0] = pts[i, 0]
                out[n, 1] = pts[i, 1]
                out[n, 2] = pts[i, 2]
                out[n, 3] = i
                n += 1
    if n == 0:
        ll = 0
        ur = 0
        for i in range(pn):
            if pts[i, 0] < pts[ll, 0] or (pts[i, 0] == pts[ll, 0] and pts[i, 2] < pts[ll, 2]):
                ll = i
            if pts[i, 0] > pts[ur, 0] or (pts[i, 0] == pts[ur, 0] and pts[i, 2] > pts[ur, 2]):
                ur = i
        for q in (ll, ur):
            out[n, 0] = pts[q, 0]
            out[n, 1] = pts[q, 1]
            out[n, 2] = pts[q, 2]
            out[n, 3] = q
            n += 1
    F = np.float32
    e2 = F(F(max_err) * F(max_err))
    y2 = F(F(max_yerr) * F(max_yerr))
    i = 0
    while i < n:
        ii = (i + 1) % n
        ax, ay, az, ai = out[i, 0], out[i, 1], out[i, 2], out[i, 3]
        bx, by, bz, bi = out[ii, 0], out[ii, 1], out[ii, 2], out[ii, 3]
        maxd = F(0)
        maxy = F(0)
        mi = -1
        yi = -1
        if bx > ax or (bx == ax and bz > az):
            cinc = 1
            ci = (ai + cinc) % pn
            end = bi
        else:
            cinc = pn - 1
            ci = (bi + cinc) % pn
            end = ai
            ax, bx = bx, ax
            ay, by = by, ay
            az, bz = bz, az
        r = pts[ci, 3]
        if (r & REG_MASK) == 0 or (r & (AREA_BORDER | BORDER_VERTEX)):
            pqx = F(bx - ax)
            pqz = F(bz - az)
            dd = F(F(pqx * pqx) + F(pqz * pqz))
            while ci != end:
                t = F(F(pqx * F(pts[ci, 0] - ax)) + F(pqz * F(pts[ci, 2] - az)))
                if dd > 0:
                    t = F(t / dd)
                t = F(0) if t < 0 else (F(1) if t > 1 else t)
                ex = F(F(F(ax) + F(t * pqx)) - F(pts[ci, 0]))
                ez = F(F(F(az) + F(t * pqz)) - F(pts[ci, 2]))
                dist = F(F(ex * ex) + F(ez * ez))
                if dist > maxd:
                    maxd = dist
                    mi = ci
                ey = F(F(pts[ci, 1]) - F(F(F(by - ay) * t) + F(ay)))
                ey = F(ey * ey)
                if ey > maxy:
                    maxy = ey
                    yi = ci
                ci = (ci + cinc) % pn
        ins = -1
        if mi != -1 and maxd > e2:
            ins = mi
        elif yi != -1 and maxy > y2:
            ins = yi
            pts[yi, 3] |= AREA_BORDER | BORDER_VERTEX
        if ins >= 0:
            for q in range(n, i + 1, -1):
                out[q] = out[q - 1]
            out[i + 1, 0] = pts[ins, 0]
            out[i + 1, 1] = pts[ins, 1]
            out[i + 1, 2] = pts[ins, 2]
            out[i + 1, 3] = ins
            n += 1
        else:
            i += 1
    if max_edge > 0:
        i = 0
        while i < n:
            ii = (i + 1) % n
            ax, az, ai = out[i, 0], out[i, 2], out[i, 3]
            bx, bz, bi = out[ii, 0], out[ii, 2], out[ii, 3]
            ins = -1
            if (pts[(ai + 1) % pn, 3] & REG_MASK) == 0:
                dx = bx - ax
                dz = bz - az
                if dx * dx + dz * dz > max_edge * max_edge:
                    m = bi - ai if bi >= ai else bi + pn - ai
                    if m > 1:
                        if bx > ax or (bx == ax and bz > az):
                            ins = (ai + m // 2) % pn
                        else:
                            ins = (ai + (m + 1) // 2) % pn
            if ins >= 0:
                for q in range(n, i + 1, -1):
                    out[q] = out[q - 1]
                out[i + 1, 0] = pts[ins, 0]
                out[i + 1, 1] = pts[ins, 1]
                out[i + 1, 2] = pts[ins, 2]
                out[i + 1, 3] = ins
                n += 1
            else:
                i += 1
    for i in range(n):
        q = out[i, 3]
        out[i, 3] = (pts[(q + 1) % pn, 3] & (REG_MASK | AREA_BORDER)) | (pts[q, 3] & BORDER_VERTEX)
    # drop zero-length segments
    i = 0
    while i < n:
        j = (i + 1) % n
        if out[i, 0] == out[j, 0] and out[i, 2] == out[j, 2]:
            for q in range(i, n - 1):
                out[q] = out[q + 1]
            n -= 1
        else:
            i += 1
    return n


@njit(cache=True)
def _signed_area(v):
    a = 0
    j = len(v) - 1
    for i in range(len(v)):
        a += v[i, 0] * v[j, 2] - v[j, 0] * v[i, 2]
        j = i
    return (a + 1) // 2 if a + 1 >= 0 else -((-(a + 1)) // 2)


@njit(cache=True)
def _area2(a, b, c):
    return (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])


@njit(cache=True)
def _eq(a, b):
    return a[0] == b[0] and a[2] == b[2]


@njit(cache=True)
def _between(a, b, c):
    if _area2(a, b, c) != 0:
        return False
    if a[0] != b[0]:
        return a[0] <= c[0] <= b[0] or a[0] >= c[0] >= b[0]
    return a[2] <= c[2] <= b[2] or a[2] >= c[2] >= b[2]


@njit(cache=True)
def _iprop(a, b, c, d):
    p = _area2(a, b, c)
    q = _area2(a, b, d)
    r = _area2(c, d, a)
    s = _area2(c, d, b)
    if p == 0 or q == 0 or r == 0 or s == 0:
        return False
    return ((p < 0) != (q < 0)) and ((r < 0) != (s < 0))


@njit(cache=True)
def _inter(a, b, c, d):
    return _iprop(a, b, c, d) or _between(a, b, c) or _between(a, b, d) or _between(c, d, a) or _between(c, d, b)


@njit(cache=True)
def _in_cone4(pi, pi1, pin1, pj):
    if _area2(pin1, pi, pi1) <= 0:
        return _area2(pi, pj, pin1) < 0 and _area2(pj, pi, pi1) < 0
    return not (_area2(pi, pj, pi1) <= 0 and _area2(pj, pi, pin1) <= 0)


@njit(cache=True)
def _hits(d0, d1, skip, v):
    n = len(v)
    for k in range(n):
        k1 = (k + 1) % n
        if skip == k or skip == k1:
            continue
        p0 = v[k]
        p1 = v[k1]
        if _eq(d0, p0) or _eq(d1, p0) or _eq(d0, p1) or _eq(d1, p1):
            continue
        if _inter(d0, d1, p0, p1):
            return True
    return False


def _merge_holes(outline: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    """Splice hole contours into their outline through the shortest visible diagonals."""
    items = []
    for hv in holes:
        k = 0
        for i in range(1, len(hv)):
            if hv[i, 0] < hv[k, 0] or (hv[i, 0] == hv[k, 0] and hv[i, 2] < hv[k, 2]):
                k = i
        items.append((int(hv[k, 0]), int(hv[k, 2]), k, hv))
    items.sort(key=lambda t: (t[0], t[1]))
    for n, (_, _, k, hv) in enumerate(items):
        idx, best = _hole_link(outline, hv, k, _stack([t[3] for t in items[n + 1:]]))
        if idx < 0:
            continue
        a = np.concatenate([np.roll(outline, -idx, 0), outline[idx:idx + 1]])
        b = np.concatenate([np.roll(hv, -best, 0), hv[best:best + 1]])
        outline = np.ascontiguousarray(np.concatenate([a, b]))
    return outline


def _stack(vs):
    if not vs:
        return np.zeros((0, 4), np.int64), np.zeros(1, np.int64)
    return np.concatenate(vs), np.cumsum([0] + [len(v) for v in vs])


@njit(cache=True)
def _hole_link(outline, hole, best, rest):
    pts, off = rest
    nh = len(hole)
    no = len(outline)
    dist = np.empty(no, np.int64)
    for _ in range(nh):
        corner = hole[best]
        m = 0
        vs = np.empty(no, np.int64)
        for j in range(no):
            if _in_cone4(outline[j], outline[(j + 1) % no], outline[(j - 1) % no], corner):
                dx = outline[j, 0] - corner[0]
                dz = outline[j, 2] - corner[2]
                vs[m] = j
                dist[m] = dx * dx + dz * dz
                m += 1
        order = np.argsort(dist[:m], kind="mergesort")
        for q in order:
            j = vs[q]
            pt = outline[j]
            bad = _hits(pt, corner, j, outline)
            if not bad:
                bad = _hits(pt, corner, -1, hole)
            k = 0
            while not bad and k < len(off) - 1:
                bad = _hits(pt, corner, -1, pts[off[k]:off[k + 1]])
                k += 1
            if not bad:
                return j, best
        best = (best + 1) % nh
    return -1, best


@njit(cache=True)
def _trace_all(w, h, cidx, ccnt, con, y, reg, area, sub, border, max_err, max_yerr, max_edge):
    n = len(y)
    flags = np.zeros(n, np.uint8)
    for i in range(n):
        if reg[i] == 0 or (reg[i] & BORDER):
            continue
        f = 0
        for d in range(4):
            k = con[i, d]
            if k >= 0 and reg[k] == reg[i]:
                f |= 1 << d
        flags[i] = f ^ 0xF
    raw = np.empty((40001, 4), np.int64)
    simp = np.empty((80004, 4), np.int64)
    verts = np.empty((4096, 4), np.int64)
    nv = 0
    meta = np.empty((256, 5), np.int64)       # start, count, region, area, sub
    nm = 0
    for z in range(h):
        for x in range(w):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                if flags[i] == 0 or flags[i] == 0xF:
                    flags[i] = 0
                    continue
                r = reg[i]
                if r == 0 or (r & BORDER):
                    continue
                pn = _walk(x, z, i, con, y, reg, area, sub, flags, raw)
                sn = _simplify(raw, pn, max_err, max_yerr, max_edge, simp)
                if sn < 3:
                    continue
                while nv + sn > len(verts):
                    t = np.empty((len(verts) * 2, 4), np.int64)
                    t[:nv] = verts[:nv]
                    verts = t
                if nm == len(meta):
                    t = np.empty((len(meta) * 2, 5), np.int64)
                    t[:nm] = meta
                    meta = t
                for q in range(sn):
                    verts[nv + q, 0] = simp[q, 0] - border
                    verts[nv + q, 1] = simp[q, 1]
                    verts[nv + q, 2] = simp[q, 2] - border
                    verts[nv + q, 3] = simp[q, 3]
                meta[nm, 0] = nv
                meta[nm, 1] = sn
                meta[nm, 2] = r
                meta[nm, 3] = area[i]
                meta[nm, 4] = sub[i]
                nv += sn
                nm += 1
    return verts[:nv], meta[:nm]


def build_contours(chf, reg, max_err, max_yerr, max_edge):
    """List of ``(vertices[n, 4], region, area, sub)`` with holes merged into their outlines."""
    v, meta = _trace_all(chf.w, chf.h, chf.cidx, chf.ccnt, chf.con, chf.y, reg, chf.area, chf.sub,
                         chf.border, max_err, max_yerr, max_edge)
    cont = [[v[s:s + n], int(r), int(a), int(sb)] for s, n, r, a, sb in meta.tolist()]
    holes: dict[int, list[int]] = {}
    outline: dict[int, int] = {}
    for i, c in enumerate(cont):
        if _signed_area(c[0]) < 0:
            holes.setdefault(c[1], []).append(i)
        else:
            outline[c[1]] = i
    for r, hs in holes.items():
        o = outline.get(r)
        if o is None:
            continue
        cont[o][0] = _merge_holes(np.ascontiguousarray(cont[o][0]), [cont[k][0] for k in hs])
        for k in hs:
            cont[k][0] = cont[k][0][:0]
    return cont


# --- polygon mesh ------------------------------------------------------------------------------


@njit(cache=True)
def _left(a, b, c):
    return _area2(a, b, c) < 0


@njit(cache=True)
def _left_on(a, b, c):
    return _area2(a, b, c) <= 0


@njit(cache=True)
def _diagonal(i, j, n, v, idx, loose):
    pi = v[idx[i]]
    pj = v[idx[j]]
    p1 = v[idx[(i + 1) % n]]
    pm = v[idx[(i - 1) % n]]
    if loose:
        if _left_on(pm, pi, p1):
            ok = _left_on(pi, pj, pm) and _left_on(pj, pi, p1)
        else:
            ok = not (_left_on(pi, pj, p1) and _left_on(pj, pi, pm))
    else:
        if _left_on(pm, pi, p1):
            ok = _left(pi, pj, pm) and _left(pj, pi, p1)
        else:
            ok = not (_left_on(pi, pj, p1) and _left_on(pj, pi, pm))
    if not ok:
        return False
    for k in range(n):
        k1 = (k + 1) % n
        if k == i or k1 == i or k == j or k1 == j:
            continue
        a = v[idx[k]]
        b = v[idx[k1]]
        if _eq(pi, a) or _eq(pj, a) or _eq(pi, b) or _eq(pj, b):
            continue
        if (_iprop(pi, pj, a, b) if loose else _inter(pi, pj, a, b)):
            return False
    return True


@njit(cache=True)
def _triangulate(v, tris):
    n = len(v)
    idx = np.arange(n)
    ear = np.zeros(n, np.bool_)
    nt = 0
    for i in range(n):
        ear[(i + 1) % n] = _diagonal(i, (i + 2) % n, n, v, idx, False)
    while n > 3:
        best = -1
        mi = -1
        for i in range(n):
            if ear[(i + 1) % n]:
                a = v[idx[i]]
                b = v[idx[(i + 2) % n]]
                l = (b[0] - a[0]) ** 2 + (b[2] - a[2]) ** 2
                if best < 0 or l < best:
                    best = l
                    mi = i
        if mi == -1:
            for i in range(n):
                if _diagonal(i, (i + 2) % n, n, v, idx, True):
                    a = v[idx[i]]
                    b = v[idx[(i + 2) % n]]
                    l = (b[0] - a[0]) ** 2 + (b[2] - a[2]) ** 2
                    if best < 0 or l < best:
                        best = l
                        mi = i
            if mi == -1:
                return -nt
        i = mi
        i1 = (i + 1) % n
        i2 = (i + 2) % n
        tris[nt, 0] = idx[i]
        tris[nt, 1] = idx[i1]
        tris[nt, 2] = idx[i2]
        nt += 1
        n -= 1
        for k in range(i1, n):
            idx[k] = idx[k + 1]
            ear[k] = ear[k + 1]
        if i1 >= n:
            i1 = 0
        i = (i1 - 1) % n
        ear[i] = _diagonal((i - 1) % n, i1, n, v, idx, False)
        ear[i1] = _diagonal(i, (i1 + 1) % n, n, v, idx, False)
    tris[nt, 0] = idx[0]
    tris[nt, 1] = idx[1]
    tris[nt, 2] = idx[2]
    return nt + 1


@njit(cache=True)
def _uleft(a, b, c):
    return (np.int64(b[0]) - a[0]) * (np.int64(c[2]) - a[2]) - (np.int64(c[0]) - a[0]) * (np.int64(b[2]) - a[2]) < 0


@njit(cache=True)
def _merge_value(pa, pb, v):
    na = 0
    while na < NVP and pa[na] >= 0:
        na += 1
    nb = 0
    while nb < NVP and pb[nb] >= 0:
        nb += 1
    if na + nb - 2 > NVP:
        return -1, 0, 0
    ea = -1
    eb = -1
    for i in range(na):
        a0 = pa[i]
        a1 = pa[(i + 1) % na]
        if a0 > a1:
            a0, a1 = a1, a0
        for j in range(nb):
            b0 = pb[j]
            b1 = pb[(j + 1) % nb]
            if b0 > b1:
                b0, b1 = b1, b0
            if a0 == b0 and a1 == b1:
                ea = i
                eb = j
                break
    if ea < 0:
        return -1, 0, 0
    if not _uleft(v[pa[(ea - 1) % na]], v[pa[ea]], v[pb[(eb + 2) % nb]]):
        return -1, 0, 0
    if not _uleft(v[pb[(eb - 1) % nb]], v[pb[eb]], v[pa[(ea + 2) % na]]):
        return -1, 0, 0
    a = v[pa[ea]]
    b = v[pa[(ea + 1) % na]]
    return (a[0] - b[0]) ** 2 + (a[2] - b[2]) ** 2, ea, eb


@njit(cache=True)
def _contour_polys(cv, vert_ids, mesh_v):
    """Triangulate one contour and greedily merge the triangles into convex polygons."""
    tris = np.empty((len(cv), 3), np.int64)
    nt = _triangulate(cv, tris)
    if nt < 0:
        nt = -nt
    polys = np.full((max(nt, 1), NVP), -1, np.int64)
    n = 0
    for t in range(nt):
        a = vert_ids[tris[t, 0]]
        b = vert_ids[tris[t, 1]]
        c = vert_ids[tris[t, 2]]
        if a != b and a != c and b != c:
            polys[n, 0] = a
            polys[n, 1] = b
            polys[n, 2] = c
            n += 1
    if n == 0:
        return polys[:0]
    while True:
        best = 0
        ba = 0
        bb = 0
        be = 0
        bf = 0
        for j in range(n - 1):
            for k in range(j + 1, n):
                val, ea, eb = _merge_value(polys[j], polys[k], mesh_v)
                if val > best:
                    best = val
                    ba = j
                    bb = k
                    be = ea
                    bf = eb
        if best <= 0:
            break
        pa = polys[ba]
        pb = polys[bb]
        na = 0
        while na < NVP and pa[na] >= 0:
            na += 1
        nb = 0
        while nb < NVP and pb[nb] >= 0:
            nb += 1
        tmp = np.full(NVP, -1, np.int64)
        m = 0
        for i in range(na - 1):
            tmp[m] = pa[(be + 1 + i) % na]
            m += 1
        for i in range(nb - 1):
            tmp[m] = pb[(bf + 1 + i) % nb]
            m += 1
        polys[ba] = tmp
        polys[bb] = polys[n - 1]
        n -= 1
    return polys[:n]


@njit(cache=True)
def _add_verts(cv, mesh_v, nv, first, nxt):
    ids = np.empty(len(cv), np.int64)
    for i in range(len(cv)):
        x, y, z = cv[i, 0], cv[i, 1], cv[i, 2]
        b = (0x8DA6B343 * x + 0xCB1AB31F * z) & 4095
        q = first[b]
        while q >= 0:
            if mesh_v[q, 0] == x and abs(mesh_v[q, 1] - y) <= 2 and mesh_v[q, 2] == z:
                break
            q = nxt[q]
        if q < 0:
            q = nv
            nv += 1
            mesh_v[q, 0] = x
            mesh_v[q, 1] = y
            mesh_v[q, 2] = z
            nxt[q] = first[b]
            first[b] = q
        ids[i] = q
    return ids, nv


@njit(cache=True)
def _adjacency(polys, v, w, h):
    """Neighbour poly index + 1, ``0x8000 | side`` on tile edges, else 0 (Detour's encoding)."""
    n = len(polys)
    nei = np.zeros((n, NVP), np.int64)
    nv = 0
    for i in range(n):
        for j in range(NVP):
            nv = max(nv, polys[i, j] + 1)
    first = np.full(nv, -1, np.int64)
    ed = np.empty((n * NVP, 6), np.int64)
    nx = np.empty(n * NVP, np.int64)
    ne = 0
    for i in range(n):
        for j in range(NVP):
            a = polys[i, j]
            if a < 0:
                break
            b = polys[i, 0] if j + 1 >= NVP or polys[i, j + 1] < 0 else polys[i, j + 1]
            if a < b:
                ed[ne] = np.array([a, b, i, j, i, 0])
                nx[ne] = first[a]
                first[a] = ne
                ne += 1
    for i in range(n):
        for j in range(NVP):
            a = polys[i, j]
            if a < 0:
                break
            b = polys[i, 0] if j + 1 >= NVP or polys[i, j + 1] < 0 else polys[i, j + 1]
            if a > b:
                e = first[b]
                while e >= 0:
                    if ed[e, 1] == a and ed[e, 2] == ed[e, 4]:
                        ed[e, 4] = i
                        ed[e, 5] = j
                        break
                    e = nx[e]
    for e in range(ne):
        if ed[e, 2] != ed[e, 4]:
            nei[ed[e, 2], ed[e, 3]] = ed[e, 4] + 1
            nei[ed[e, 4], ed[e, 5]] = ed[e, 2] + 1
    for i in range(n):
        for j in range(NVP):
            a = polys[i, j]
            if a < 0:
                break
            if nei[i, j]:
                continue
            b = polys[i, 0] if j + 1 >= NVP or polys[i, j + 1] < 0 else polys[i, j + 1]
            if v[a, 0] == 0 and v[b, 0] == 0:
                nei[i, j] = 0x8000 | 4
            elif v[a, 2] == h and v[b, 2] == h:
                nei[i, j] = 0x8000 | 2
            elif v[a, 0] == w and v[b, 0] == w:
                nei[i, j] = 0x8000
            elif v[a, 2] == 0 and v[b, 2] == 0:
                nei[i, j] = 0x8000 | 6
    return nei


class PolyMesh:
    """``verts[n, 3]`` in cells, ``polys[m, 6]`` (-1 padded), ``nei`` in Detour encoding."""

    def __init__(self, contours, w: int, h: int):
        total = sum(len(c[0]) for c in contours if len(c[0]) >= 3)
        v = np.zeros((max(total, 1), 3), np.int64)
        first = np.full(4096, -1, np.int64)
        nxt = np.full(max(total, 1), -1, np.int64)
        nv = 0
        polys, area, sub, reg = [], [], [], []
        for cv, r, a, sb in contours:
            if len(cv) < 3:
                continue
            cv = np.ascontiguousarray(cv)
            ids, nv = _add_verts(cv, v, nv, first, nxt)
            p = _contour_polys(cv, ids, v)
            polys.append(p)
            area += [a] * len(p)
            sub += [sb] * len(p)
            reg += [r] * len(p)
        self.verts = v[:nv]
        self.polys = np.concatenate(polys) if polys else np.zeros((0, NVP), np.int64)
        self.area = np.array(area, np.uint8)
        self.sub = np.array(sub, np.int64)
        self.reg = np.array(reg, np.int64)
        self.nei = _adjacency(self.polys, self.verts, w, h) if len(self.polys) else self.polys.copy()
