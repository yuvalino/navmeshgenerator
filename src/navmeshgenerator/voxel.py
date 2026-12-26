"""Voxel stage: solid heightfield, its filters, the compact heightfield and area marking.

This is the Recast algorithm, adapted for DayZ.  Kernels are numba-compiled and work on plain arrays:

Heightfield  ``head[w*h]`` -> index of the lowest span of a column, and span pools
             ``smin, smax, area, sub, nxt`` linked from bottom to top.
Compact      ``cidx, ccnt [w*h]`` and per-span ``y, h, reg, area, sub, con[n, 4]``.
"""
from __future__ import annotations

import numpy as np
from numba import njit

SPAN_MAX = 0x1FFF
NOCON = 63
DX = np.array([-1, 0, 1, 0], np.int32)
DZ = np.array([0, 1, 0, -1], np.int32)
F = np.float32


class Heightfield:
    """Solid heightfield; ``bmin``/``bmax`` include the border."""

    def __init__(self, w: int, h: int, bmin, bmax, cs: float, ch: float):
        self.w, self.h = w, h
        self.bmin = np.asarray(bmin, F)
        self.bmax = np.asarray(bmax, F)
        self.cs, self.ch = F(cs), F(ch)
        self.head = np.full(w * h, -1, np.int32)
        self.state = np.array([0, -1], np.int64)        # spans used, free list
        self._alloc(w * h * 2)

    def _alloc(self, n: int) -> None:
        old = getattr(self, "smin", None)
        for name, dt in (("smin", np.int32), ("smax", np.int32), ("area", np.uint8), ("sub", np.uint16), ("nxt", np.int32)):
            a = np.zeros(n, dt)
            if old is not None:
                prev = getattr(self, name)
                a[: len(prev)] = prev
            setattr(self, name, a)

    def rasterize(self, tris, areas, mode: int = 0, sub: int = 0, threshold: int = 0) -> None:
        """Rasterise ``tris[n, 3, 3]``.

        mode 0 adds solid spans; 2 re-marks the floor spans a volume stands on; 3 marks spans at
        least ``threshold`` cells under the surface (water).
        """
        tris = np.ascontiguousarray(tris, dtype=F).reshape(-1, 3, 3)
        areas = np.broadcast_to(np.asarray(areas, np.uint8), len(tris)).copy()
        start = 0
        while start < len(tris):
            start = _rasterize(self.w, self.h, self.bmin, self.bmax, self.cs, self.ch, self.head, self.smin,
                               self.smax, self.area, self.sub, self.nxt, self.state, tris, areas, start, mode, sub, threshold)
            if start < len(tris):
                self._alloc(len(self.smin) * 2)

    def columns(self, tris) -> np.ndarray:
        """One merged ``[x, z, ymin, ymax]`` interval per column touched by a set of triangles."""
        tris = np.ascontiguousarray(tris, dtype=F).reshape(-1, 3, 3)
        return _columns(self.w, self.h, self.bmin, self.bmax, self.cs, self.ch, tris)


@njit(cache=True)
def _divide(inp, nin, o1, o2, x, axis, d):
    """Split a polygon at ``x``; ``d`` is scratch space (this runs per cell, so nothing may allocate)."""
    for i in range(nin):
        d[i] = np.float32(x - inp[i, axis])
    m = 0
    n = 0
    j = nin - 1
    for i in range(nin):
        ina = d[j] >= 0
        inb = d[i] >= 0
        if ina != inb:
            s = np.float32(d[j] / np.float32(d[j] - d[i]))
            for k in range(3):
                v = np.float32(inp[j, k] + np.float32(np.float32(inp[i, k] - inp[j, k]) * s))
                o1[m, k] = v
                o2[n, k] = v
            m += 1
            n += 1
            if d[i] > 0:
                o1[m, 0] = inp[i, 0]
                o1[m, 1] = inp[i, 1]
                o1[m, 2] = inp[i, 2]
                m += 1
            elif d[i] < 0:
                o2[n, 0] = inp[i, 0]
                o2[n, 1] = inp[i, 1]
                o2[n, 2] = inp[i, 2]
                n += 1
        else:
            if d[i] >= 0:
                o1[m, 0] = inp[i, 0]
                o1[m, 1] = inp[i, 1]
                o1[m, 2] = inp[i, 2]
                m += 1
                if d[i] != 0:
                    j = i
                    continue
            o2[n, 0] = inp[i, 0]
            o2[n, 1] = inp[i, 1]
            o2[n, 2] = inp[i, 2]
            n += 1
        j = i
    return m, n


@njit(cache=True)
def _add_span(ci, lo, hi, area, thr, head, smin, smax, sarea, sub, nxt, state):
    if state[1] >= 0:
        s = state[1]
        state[1] = nxt[s]
    else:
        s = state[0]
        state[0] += 1
    prev = -1
    cur = head[ci]
    while cur >= 0:
        if smin[cur] > hi:
            break
        if smax[cur] < lo:
            prev = cur
            cur = nxt[cur]
            continue
        if smin[cur] < lo:
            lo = smin[cur]
        if smax[cur] > hi:
            hi = smax[cur]
        if abs(hi - smax[cur]) <= thr and sarea[cur] > area:
            area = sarea[cur]
        n = nxt[cur]
        nxt[cur] = state[1]
        state[1] = cur
        if prev >= 0:
            nxt[prev] = n
        else:
            head[ci] = n
        cur = n
    smin[s] = lo
    smax[s] = hi
    sarea[s] = area
    sub[s] = 0
    if prev >= 0:
        nxt[s] = nxt[prev]
        nxt[prev] = s
    else:
        nxt[s] = head[ci]
        head[ci] = s


@njit(cache=True)
def _clampi(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


@njit(cache=True)
def _rasterize(w, h, bmin, bmax, cs, ch, head, smin, smax, sarea, sub, nxt, state, tris, areas, start, mode, subv, thr):
    ics = np.float32(np.float32(1) / cs)
    ich = np.float32(np.float32(1) / ch)
    by = np.float32(bmax[1] - bmin[1])
    a = np.empty((12, 3), np.float32)
    b = np.empty((12, 3), np.float32)
    row = np.empty((12, 3), np.float32)
    p1 = np.empty((12, 3), np.float32)
    p2 = np.empty((12, 3), np.float32)
    d = np.empty(12, np.float32)
    cap = len(smin)
    for t in range(start, len(tris)):
        if mode == 0 and cap - state[0] < w * h + 16:
            # worst case one span per column: keep that much head room
            return t
        T = tris[t]
        skip = False
        for k in range(3):
            lo = min(T[0, k], T[1, k], T[2, k])
            hi = max(T[0, k], T[1, k], T[2, k])
            if hi < bmin[k] or lo > bmax[k]:
                skip = True
        if skip:
            continue
        zlo = min(T[0, 2], T[1, 2], T[2, 2])
        zhi = max(T[0, 2], T[1, 2], T[2, 2])
        z0 = _clampi(int(np.float32(np.float32(zlo - bmin[2]) * ics)), -1, h - 1)
        z1 = _clampi(int(np.float32(np.float32(zhi - bmin[2]) * ics)), 0, h - 1)
        a[:3] = T
        nin = 3
        for z in range(z0, z1 + 1):
            cz = np.float32(np.float32(bmin[2] + np.float32(np.float32(z) * cs)) + cs)
            nrow, nrest = _divide(a, nin, row, p1, cz, 2, d)
            a, p1 = p1, a
            nin = nrest
            if nrow < 3 or z < 0:
                continue
            xlo = row[0, 0]
            xhi = row[0, 0]
            for i in range(1, nrow):
                xlo = min(xlo, row[i, 0])
                xhi = max(xhi, row[i, 0])
            x0 = int(np.float32(np.float32(xlo - bmin[0]) * ics))
            x1 = int(np.float32(np.float32(xhi - bmin[0]) * ics))
            if x1 < 0 or x0 >= w:
                continue
            x0 = _clampi(x0, -1, w - 1)
            x1 = _clampi(x1, 0, w - 1)
            n2 = nrow
            for x in range(x0, x1 + 1):
                cx = np.float32(np.float32(bmin[0] + np.float32(np.float32(x) * cs)) + cs)
                nc, n2 = _divide(row, n2, b, p2, cx, 0, d)
                row, p2 = p2, row
                if nc < 3 or x < 0:
                    continue
                lo = b[0, 1]
                hi = b[0, 1]
                for i in range(1, nc):
                    lo = min(lo, b[i, 1])
                    hi = max(hi, b[i, 1])
                lo = np.float32(lo - bmin[1])
                hi = np.float32(hi - bmin[1])
                if hi < 0 or lo > by:
                    continue
                if lo < 0:
                    lo = np.float32(0)
                if hi > by:
                    hi = by
                ilo = _clampi(int(np.floor(np.float32(lo * ich))), 0, SPAN_MAX)
                ihi = _clampi(int(np.ceil(np.float32(hi * ich))), ilo + 1, SPAN_MAX)
                ci = x + z * w
                if mode == 0:
                    _add_span(ci, ilo, ihi, areas[t], 1, head, smin, smax, sarea, sub, nxt, state)
                elif mode == 2:
                    # thr packs walkable climb | walkable height << 16
                    climb = thr & 0xFFFF
                    height = thr >> 16
                    s = head[ci]
                    while s >= 0:
                        if smin[s] > ihi or climb + smax[s] >= ihi:
                            break
                        if (smax[s] < ihi) if smax[s] >= ilo else (ilo < smax[s] + height):
                            sub[s] = subv
                            sarea[s] = areas[t]
                        s = nxt[s]
                elif mode == 3:
                    s = head[ci]
                    while s >= 0 and smin[s] < ihi:
                        if thr + smin[s] <= ilo and areas[t] > sarea[s]:
                            sarea[s] = areas[t]
                        s = nxt[s]
    return len(tris)


@njit(cache=True)
def _columns(w, h, bmin, bmax, cs, ch, tris):
    ics = np.float32(np.float32(1) / cs)
    ich = np.float32(np.float32(1) / ch)
    by = np.float32(bmax[1] - bmin[1])
    lo_g = np.full(w * h, 1 << 30, np.int32)
    hi_g = np.full(w * h, -1, np.int32)
    order = []
    order.append(0)
    a = np.empty((12, 3), np.float32)
    b = np.empty((12, 3), np.float32)
    row = np.empty((12, 3), np.float32)
    p1 = np.empty((12, 3), np.float32)
    p2 = np.empty((12, 3), np.float32)
    d = np.empty(12, np.float32)
    for t in range(len(tris)):
        T = tris[t]
        skip = False
        for k in range(3):
            if max(T[0, k], T[1, k], T[2, k]) < bmin[k] or min(T[0, k], T[1, k], T[2, k]) > bmax[k]:
                skip = True
        if skip:
            continue
        z0 = _clampi(int((min(T[0, 2], T[1, 2], T[2, 2]) - bmin[2]) * ics), 0, h - 1)
        z1 = _clampi(int((max(T[0, 2], T[1, 2], T[2, 2]) - bmin[2]) * ics), 0, h - 1)
        a[:3] = T
        nin = 3
        for z in range(z0, z1 + 1):
            cz = np.float32(np.float32(bmin[2] + np.float32(np.float32(z) * cs)) + cs)
            nrow, nin = _divide(a, nin, row, p1, cz, 2, d)
            a, p1 = p1, a
            if nrow < 3:
                continue
            x0 = _clampi(int((row[:nrow, 0].min() - bmin[0]) * ics), 0, w - 1)
            x1 = _clampi(int((row[:nrow, 0].max() - bmin[0]) * ics), 0, w - 1)
            n2 = nrow
            for x in range(x0, x1 + 1):
                cx = np.float32(np.float32(bmin[0] + np.float32(np.float32(x) * cs)) + cs)
                nc, n2 = _divide(row, n2, b, p2, cx, 0, d)
                row, p2 = p2, row
                if nc < 3:
                    continue
                if b[:nc, 0].min() < bmin[0] or b[:nc, 2].min() < bmin[2]:
                    continue
                lo = np.float32(b[:nc, 1].min() - bmin[1])
                hi = np.float32(b[:nc, 1].max() - bmin[1])
                if hi < 0 or lo > by:
                    continue
                ilo = _clampi(int(np.floor(max(np.float32(0), lo) * ich)), 0, SPAN_MAX)
                ihi = _clampi(int(np.ceil(min(by, hi) * ich)), ilo + 1, SPAN_MAX)
                c = x + z * w
                if hi_g[c] < 0:
                    order.append(c)
                lo_g[c] = min(lo_g[c], ilo)
                hi_g[c] = max(hi_g[c], ihi)
    out = np.empty((len(order) - 1, 4), np.int32)
    for i in range(1, len(order)):
        c = order[i]
        out[i - 1, 0] = c % w
        out[i - 1, 1] = c // w
        out[i - 1, 2] = lo_g[c]
        out[i - 1, 3] = hi_g[c]
    return out


@njit(cache=True)
def mark_door(w, head, smin, smax, sarea, sub, nxt, cols, area, subv):
    """Mark walkable spans from the floor under a door panel up to its top."""
    for k in range(len(cols)):
        c = cols[k, 0] + cols[k, 1] * w
        s = head[c]
        if s < 0:
            continue
        cur = s
        while cur >= 0 and smin[cur] <= cols[k, 2]:
            s = cur
            cur = nxt[cur]
        while s >= 0:
            if smax[s] >= cols[k, 3]:
                break
            if sarea[s]:
                if sarea[s] == area and sub[s] == subv:
                    break
                sub[s] = subv
                sarea[s] = area
            s = nxt[s]


@njit(cache=True)
def mark_part(w, head, smin, smax, sarea, sub, nxt, state, cols, area, subv):
    """Mark spans touching a hideable part, or add the part as a solid span."""
    for k in range(len(cols)):
        c = cols[k, 0] + cols[k, 1] * w
        lo, hi = cols[k, 2], cols[k, 3]
        s = head[c]
        hit = False
        while s >= 0:
            if smin[s] > hi or smax[s] + 1 >= hi:
                break
            if (smax[s] - 1 < hi) if smax[s] >= lo else (lo < smax[s] + 1):
                hit = True
                sub[s] = subv
                sarea[s] = area
            s = nxt[s]
        if not hit:
            _add_span(c, lo, hi, area, 1, head, smin, smax, sarea, sub, nxt, state)


@njit(cache=True)
def terrain_mode_filter(w, h, head, sarea, border):
    """A 21x21 mode filter over the lowest span's area.

    It ignores the null area when counting, and only terrain has been rasterised at this point, so it comes down to:
    walkable if anything within 10 cells is.
    """
    src = np.zeros(w * h, np.uint8)
    full = True
    for i in range(w * h):
        if head[i] >= 0 and sarea[head[i]]:
            src[i] = 1
        else:
            full = False
    if full:
        return
    cols = np.zeros(w, np.int32)            # walkable cells per column within the 21 rows
    for z in range(border - 10, border + 10):
        for x in range(w):
            cols[x] += src[x + z * w]
    for z in range(border, h - border):
        for x in range(w):
            cols[x] += src[x + (z + 10) * w]
        c = 0
        for x in range(border - 10, border + 10):
            c += cols[x]
        for x in range(border, w - border):
            c += cols[x + 10]
            s = head[x + z * w]
            if s >= 0:
                sarea[s] = 1 if c else 0
            c -= cols[x - 10]
        for x in range(w):
            cols[x] -= src[x + (z - 10) * w]


AREA_OVERHANG = 18      # "WallWithHole": clearance under it selects crawl / crouch instead of blocking


@njit(cache=True)
def filter_height(w, h, head, smin, smax, sarea, nxt, prone, crouch, stand):
    for c in range(w * h):
        s = head[c]
        while s >= 0:
            n = nxt[s]
            if n >= 0:
                gap = smin[n] - smax[s]
                if sarea[n] == AREA_OVERHANG:
                    if gap <= prone:
                        sarea[s] = 0
                    elif gap <= crouch:
                        sarea[s] = 16
                    elif gap <= stand:
                        sarea[s] = 17
                elif gap <= stand:
                    sarea[s] = 0
            s = n


@njit(cache=True)
def filter_low_hanging(w, h, head, smax, sarea, sub, nxt, climb):
    for c in range(w * h):
        s = head[c]
        prev = -1
        prev_walk = False
        prev_area = 0
        prev_sub = 0
        while s >= 0:
            walk = sarea[s] != 0
            if not walk and prev_walk and abs(smax[s] - smax[prev]) <= climb:
                sarea[s] = prev_area
                sub[s] = prev_sub
            prev_sub = sub[s]
            prev_area = sarea[s]
            prev_walk = walk
            prev = s
            s = nxt[s]


@njit(cache=True)
def filter_ledges(w, h, head, smin, smax, sarea, nxt, height, climb):
    """rcFilterLedgeSpans, but terrain (area 1) is exempt."""
    out = sarea                          # in place
    for z in range(h):
        for x in range(w):
            s = head[x + z * w]
            while s >= 0:
                if sarea[s] > 1:
                    bot = smax[s]
                    top = smin[nxt[s]] if nxt[s] >= 0 else 0xFFFF
                    minh = 0xFFFF
                    amin = bot
                    amax = bot
                    for d in range(4):
                        nx = x + DX[d]
                        nz = z + DZ[d]
                        if nx < 0 or nz < 0 or nx >= w or nz >= h:
                            minh = min(minh, -climb - bot)
                            continue
                        n = head[nx + nz * w]
                        nbot = -climb
                        ntop = smin[n] if n >= 0 else 0xFFFF
                        if min(top, ntop) - max(bot, nbot) > height:
                            minh = min(minh, nbot - bot)
                        while n >= 0:
                            nbot = smax[n]
                            ntop = smin[nxt[n]] if nxt[n] >= 0 else 0xFFFF
                            if min(top, ntop) - max(bot, nbot) > height:
                                minh = min(minh, nbot - bot)
                                if abs(nbot - bot) <= climb:
                                    amin = min(amin, nbot)
                                    amax = max(amax, nbot)
                            n = nxt[n]
                    if minh < -climb or amax - amin > climb:
                        out[s] = 0
                s = nxt[s]


class Compact:
    """Compact heightfield."""

    def __init__(self, hf: Heightfield, height: int, climb: int):
        self.w, self.h = hf.w, hf.h
        self.cs, self.ch = hf.cs, hf.ch
        self.bmin = hf.bmin.copy()
        self.bmax = hf.bmax.copy()
        self.bmax[1] += F(height) * hf.ch
        self.height, self.climb = height, climb
        self.border = 0
        (self.cidx, self.ccnt, self.y, self.sh, self.area, self.sub) = _compact(
            hf.w, hf.h, hf.head, hf.smin, hf.smax, hf.area, hf.sub, hf.nxt)
        self.n = len(self.y)
        self.con = _connect(self.w, self.h, self.cidx, self.ccnt, self.y, self.sh, height, climb)


@njit(cache=True)
def _compact(w, h, head, smin, smax, sarea, sub, nxt):
    n = 0
    for c in range(w * h):
        s = head[c]
        while s >= 0:
            if sarea[s]:
                n += 1
            s = nxt[s]
    cidx = np.zeros(w * h, np.int32)
    ccnt = np.zeros(w * h, np.int32)
    y = np.zeros(n, np.int32)
    hh = np.zeros(n, np.int32)
    ar = np.zeros(n, np.uint8)
    sb = np.zeros(n, np.uint16)
    i = 0
    for c in range(w * h):
        cidx[c] = i
        s = head[c]
        while s >= 0:
            if sarea[s]:
                bot = smax[s]
                top = smin[nxt[s]] if nxt[s] >= 0 else 0xFFFF
                y[i] = bot
                hh[i] = _clampi(top - bot, 0, 255)
                ar[i] = sarea[s]
                sb[i] = sub[s]
                i += 1
            s = nxt[s]
        ccnt[c] = i - cidx[c]
    return cidx, ccnt, y, hh, ar, sb


@njit(cache=True)
def _connect(w, h, cidx, ccnt, y, sh, height, climb):
    """con[i, d] = index of the neighbouring span, or -1."""
    con = np.full((len(y), 4), -1, np.int32)
    for z in range(h):
        for x in range(w):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                for d in range(4):
                    nx = x + DX[d]
                    nz = z + DZ[d]
                    if nx < 0 or nz < 0 or nx >= w or nz >= h:
                        continue
                    nc = nx + nz * w
                    for k in range(cidx[nc], cidx[nc] + ccnt[nc]):
                        bot = max(y[i], y[k])
                        top = min(y[i] + sh[i], y[k] + sh[k])
                        if top - bot >= height and abs(y[k] - y[i]) <= climb:
                            if k - cidx[nc] < NOCON:
                                con[i, d] = k
                                break
    return con


@njit(cache=True)
def mark_box(w, h, cidx, ccnt, y, area, x0, y0, z0, x1, y1, z1, value):
    if x1 < 0 or x0 >= w or z1 < 0 or z0 >= h:
        return
    for z in range(max(z0, 0), min(z1, h - 1) + 1):
        for x in range(max(x0, 0), min(x1, w - 1) + 1):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                if y0 <= y[i] <= y1 and area[i]:
                    area[i] = value


@njit(cache=True)
def _chamfer(con, dist, a, b, carry):
    """Two-pass chamfer distance in place; carries the source's ``a`` and ``b`` labels if asked."""
    n = len(dist)
    for back in range(2):
        for k in range(n):
            i = n - 1 - k if back else k
            for d in ((2, 1) if back else (0, 3)):
                ai = con[i, d]
                if ai < 0:
                    continue
                v = min(dist[ai] + 2, 255)
                if v < dist[i]:
                    dist[i] = v
                    if carry:
                        a[i] = a[ai]
                        b[i] = b[ai]
                bi = con[ai, (d + 3) & 3]
                if bi >= 0:
                    v = min(dist[bi] + 3, 255)
                    if v < dist[i]:
                        dist[i] = v
                        if carry:
                            a[i] = a[bi]
                            b[i] = b[bi]


@njit(cache=True)
def dilate_area(con, area, sub, value, radius, keep):
    """Grow ``value`` by ``radius`` cells over every area not flagged in ``keep``."""
    n = len(area)
    dist = np.full(n, 255, np.int32)
    any_ = False
    for i in range(n):
        if area[i] == value:
            dist[i] = 0
            any_ = True
    if not any_:
        return
    a = np.zeros(n, np.int32)
    b = sub.astype(np.int32)
    _chamfer(con, dist, a, b, True)
    for i in range(n):
        if not keep[area[i]] and dist[i] <= 2 * radius:
            area[i] = value
            sub[i] = b[i]


@njit(cache=True)
def erode(con, area, radius):
    n = len(area)
    dist = np.full(n, 255, np.int32)
    for i in range(n):
        if area[i] == 0:
            dist[i] = 0
            continue
        c = 0
        for d in range(4):
            if con[i, d] >= 0 and area[con[i, d]] != 0:
                c += 1
        if c != 4:
            dist[i] = 0
    lab = np.zeros(1, np.int32)
    _chamfer(con, dist, lab, lab, False)
    for i in range(n):
        if dist[i] < 2 * radius:
            area[i] = 0


@njit(cache=True)
def resolve_obstacles(w, h, cidx, ccnt, con, y, area, sub, bmin, cs, ch, count, source, max_gap, max_size):
    """Turn small isolated trunks into avoidance circles; leave the others as holes.

    A trunk becomes a circle when nothing blocking is within ``2 * max_gap`` and it is at most
    ``max_size`` wide.  Returns ``[x, y, z, radius]`` rows.
    """
    n = len(area)
    dist = np.full(n, 255, np.int32)
    a = np.empty(n, np.int32)
    b = np.empty(n, np.int32)
    for i in range(n):
        a[i] = area[i]
        b[i] = sub[i]
        if source[area[i]]:
            dist[i] = 0
    _chamfer(con, dist, a, b, True)
    mind = np.full(max(count, 1), 0xFFFF, np.int64)
    for i in range(n):
        if a[i] != 10:
            continue
        for d in range(4):
            k = con[i, d]
            if k < 0:
                v = dist[i]
            elif a[k] == a[i] and b[k] == b[i]:
                continue
            else:
                v = dist[i] + dist[k]
            if v < mind[b[i]]:
                mind[b[i]] = v
    thr = int(np.float32(np.float32(max_gap + max_gap) / cs))
    acc = np.zeros((max(count, 1), 8), np.int64)
    acc[:, 4] = w
    acc[:, 5] = h
    for z in range(h):
        for x in range(w):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                if area[i] == 10 and mind[b[i]] > thr:
                    o = acc[sub[i]]
                    o[0] += 1
                    o[1] += x
                    o[2] += y[i]
                    o[3] += z
                    o[4] = min(o[4], x)
                    o[5] = min(o[5], z)
                    o[6] = max(o[6], x)
                    o[7] = max(o[7], z)
    for k in range(count):
        if acc[k, 0]:
            size = max(acc[k, 6] - acc[k, 4], acc[k, 7] - acc[k, 5]) + 1
            if size <= int(np.float32(max_size / cs)):
                acc[k, 4] = size
            else:
                mind[k] = 0
                acc[k, 0] = 0
    for i in range(n):
        if area[i] == 10:
            area[i] = 1 if mind[b[i]] > thr else 0
            sub[i] = 0
    out = np.empty((count, 4), np.float32)
    m = 0
    for k in range(count):
        c = acc[k, 0]
        if c:
            out[m, 0] = (acc[k, 1] / c + 0.5) * cs + bmin[0]
            out[m, 1] = (acc[k, 2] / c + 0.5) * ch + bmin[1]
            out[m, 2] = (acc[k, 3] / c + 0.5) * cs + bmin[2]
            out[m, 3] = acc[k, 4] * cs * 0.5
            m += 1
    return out[:m]


@njit(cache=True)
def finish_areas(w, h, cidx, ccnt, sh, area):
    """Fold the working areas into the final ones; roofless building floors become terrain."""
    for i in range(len(area)):
        if area[i] == 7 or area[i] == 9:
            area[i] = 1
        elif area[i] == 11:
            area[i] = 8
    for c in range(w * h):
        if ccnt[c]:
            i = cidx[c] + ccnt[c] - 1
            if area[i] == 8 and sh[i] == 255:
                area[i] = 1
