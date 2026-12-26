"""Automatic jump/climb links (off-mesh connections) and ladders.

Based on Mikko Mononen's "automatic annotations" idea: take the
area-border edges of a monotone partition, slide the agent's jump arc across each one in both
directions, and keep the runs where the arc is free of solid spans.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import regions
from .mesh import AREA_BORDER, build_contours

F = np.float32
WATER_LO, WATER_HI = 2, 6           # areas a jump may not touch
LADDER_AREA, LADDER_FLAG = 15, 0x40


def build_links(hf, chf, g, p, ladders) -> list[dict]:
    out = [{"pos": np.concatenate([a, b]).astype(F), "height": 0.0, "rad": 1.0, "flags": LADDER_FLAG, "area": LADDER_AREA,
            "bidir": 1, "user": 0} for a, b in ladders]
    if not p.links:
        return out
    edges = _edges(chf, g, p)
    if not len(edges):
        return out
    for l in p.links:
        samples = _trajectory(l, float(chf.cs))
        length = 2 * l.radius + l.length
        segs = _sample(edges, samples, F(length), F(l.length), F(l.max_step), F(l.drop_min), F(l.drop_max), F(l.min_center),
                       F(l.radius), chf.w, chf.h, chf.cidx, chf.ccnt, chf.y, chf.area, hf.head, hf.smin, hf.smax, hf.area,
                       hf.nxt, hf.bmin, F(hf.cs), F(hf.ch))
        _pair(segs, F(chf.cs))
        out += _emit(segs, l)
    return out


def _edges(chf, g, p) -> np.ndarray:
    """Centre lines of gaps between facing area borders, ``[n, 2, 3]``."""
    minarea = np.full(64, g.min_region, np.int64)
    minarea[[10, 12, 13, 14]] = 0x7FFFFFFF
    reg, _ = regions.build_regions_monotone(chf.w, chf.h, chf.cidx, chf.ccnt, chf.con, chf.area, chf.sub, 1, minarea,
                                            g.merge_region)
    chf.border = 1
    cont = build_contours(chf, reg, g.max_error, g.max_yerror, g.max_edge)
    org = chf.bmin + np.array([chf.cs, 0, chf.cs], F)
    raw = []
    for v, *_ in cont:
        if not len(v):
            continue
        pts = np.stack([v[:, 0] * chf.cs + org[0], (v[:, 1] + 2) * chf.ch + org[1], v[:, 2] * chf.cs + org[2]], 1).astype(F)
        prev = np.roll(np.arange(len(v)), 1)
        for i, j in enumerate(prev):
            if v[j, 3] & AREA_BORDER and ((pts[j] - pts[i]) ** 2).sum() >= 1.5:
                raw.append((pts[i], pts[j]))
    if not raw:
        return np.zeros((0, 2, 3), F)
    raw = np.array(raw, F)
    depth = min(3.0, min(max(p.diameter * 3, l.length) for l in p.links))
    return _midlines(raw, F(depth), F(1.0), F(chf.cs))


@njit(cache=True)
def _midlines(edges, depth, height, cs):
    n = len(edges)
    out = np.empty((n, 2, 3), np.float32)
    m = 0
    lim = math.cos(2.3561945)
    hit = np.empty((64, 5), np.float32)       # edge, t0, t1, zmin, zmax
    grp = np.empty(64, np.int32)
    for e in range(n):
        P = edges[e, 0]
        Q = edges[e, 1]
        D = Q - P
        L2 = D[0] * D[0] + D[1] * D[1] + D[2] * D[2]
        L = math.sqrt(L2)
        d = D / L
        pl = math.sqrt(d[2] * d[2] + d[0] * d[0])
        if pl < 1e-7:
            continue
        px = d[2] / pl
        pz = -d[0] / pl
        nh = 0
        for k in range(n):
            a = edges[k, 0] - P
            b = edges[k, 1] - P
            s0 = np.array([a[0] * d[0] + px * a[2], a[1] + d[1] * a[0], d[2] * a[0] + pz * a[2]], np.float64)
            s1 = np.array([b[0] * d[0] + px * b[2], b[1] + d[1] * b[0], d[2] * b[0] + pz * b[2]], np.float64)
            lo = np.array([0.0, -height * 0.5, 0.0], np.float64)
            hi = np.array([L, height * 0.5, depth], np.float64)
            t0 = 0.0
            t1 = 3.4e38
            ok = True
            for q in range(3):
                dd = s1[q] - s0[q]
                if abs(dd) >= 1e-6:
                    u = (lo[q] - s0[q]) / dd
                    v = (hi[q] - s0[q]) / dd
                    if u > v:
                        u, v = v, u
                    t0 = max(t0, u)
                    t1 = min(t1, v)
                    if t0 > t1:
                        ok = False
                        break
                elif lo[q] > s0[q] or s0[q] > hi[q]:
                    ok = False
                    break
            if not ok or t0 > 1 or t1 < 0:
                continue
            ex = edges[k, 1, 0] - edges[k, 0, 0]
            ez = edges[k, 1, 2] - edges[k, 0, 2]
            el = math.sqrt(ex * ex + ez * ez)
            if el < 1e-7:
                continue
            if (ex * d[0] + ez * d[2]) / el > lim or nh >= 64:
                continue
            hit[nh, 0] = k
            hit[nh, 1] = min(1.0, t0)
            hit[nh, 2] = min(1.0, t1)
            hit[nh, 3] = min(s0[2], s1[2])
            hit[nh, 4] = max(s0[2], s1[2])
            grp[nh] = 0
            nh += 1
        ng = 0
        for i in range(nh):
            if grp[i]:
                continue
            ng += 1
            grp[i] = ng
            for j in range(i + 1, nh):
                if hit[i, 3] - cs <= cs + hit[j, 4] and hit[j, 3] - cs <= cs + hit[i, 4]:
                    grp[j] = ng
        best = 0.0
        for q in range(1, min(ng, 32) + 1):
            umin = 10.0
            umax = -10.0
            pmin = np.zeros(3, np.float32)
            pmax = np.zeros(3, np.float32)
            for i in range(nh):
                if grp[i] != q:
                    continue
                k = int(hit[i, 0])
                for t in (hit[i, 1], hit[i, 2]):
                    pt = edges[k, 0] + (edges[k, 1] - edges[k, 0]) * t
                    r = pt - P
                    s = (r[0] * D[0] + r[1] * D[1] + r[2] * D[2]) / L2
                    s = min(1.0, max(0.0, s))
                    if s < umin:
                        umin = s
                        pmin = pt
                    if s > umax:
                        umax = s
                        pmax = pt
            if umin <= umax:
                a = P + D * np.float32(umin)
                b = P + D * np.float32(umax)
                a = a + (pmin - a) * np.float32(0.5)
                b = b + (pmax - b) * np.float32(0.5)
                l2 = ((b - a) ** 2).sum()
                if l2 > best:
                    best = l2
                    out[m, 0] = a
                    out[m, 1] = b
        if best > 0:
            m += 1
    return out[:m].copy()


def _trajectory(l, cs: float) -> np.ndarray:
    """Samples ``[x, y, ymin, ymax]`` of the box swept along the jump."""
    length = 2 * l.radius + l.length
    n = int(math.ceil(F(F(length) / F(cs))))
    s = np.zeros((n, 4), F)
    s[:, 0] = np.arange(n) * F(cs)
    s[:, 1] = l.height
    s[s[:, 0] < F(l.radius), 1] = l.max_step
    s[(s[:, 0] >= F(length - l.radius)) & (s[:, 0] >= F(l.radius)), 1] = l.drop_min
    for i in range(n):
        lo = max(s[i, 0] - F(l.radius), s[0, 0])
        hi = min(s[i, 0] + F(l.radius), s[-1, 0])
        w = s[(s[:, 0] >= lo) & (s[:, 0] < hi), 1]
        s[i, 2] = min(s[i, 1], w.min()) if len(w) else s[i, 1]
        s[i, 3] = (max(s[i, 1], w.max()) if len(w) else s[i, 1]) + l.agent_height
    return s


@njit(cache=True)
def _floor(x, yv, z, w, h, cidx, ccnt, y, area, bmin, cs, ch):
    ix = int(math.floor((x - bmin[0]) / cs))
    iz = int(math.floor((z - bmin[2]) / cs))
    if ix < 0 or iz < 0 or ix >= w or iz >= h:
        return False, np.float32(0)
    best = np.float32(3.4e38)
    r = np.float32(0)
    ok = False
    c = ix + iz * w
    for i in range(cidx[c], cidx[c] + ccnt[c]):
        if area[i]:
            fy = np.float32(np.float32(y[i]) * ch + bmin[1])
            d = abs(yv - fy)
            if d < best:
                best = d
                r = fy
                ok = True
    return ok, r


@njit(cache=True)
def _top(p, w, h, head, smax, nxt, bmin, cs, ch):
    ix = int((p[0] - bmin[0]) / cs)
    iz = int((p[2] - bmin[2]) / cs)
    if ix < 0 or iz < 0 or ix >= w or iz >= h:
        return
    s = head[ix + iz * w]
    best = np.float32(3.4e38)
    r = p[1]
    y0 = p[1]
    while s >= 0:
        fy = np.float32(np.float32(smax[s]) * ch + bmin[1])
        if abs(y0 - fy) < best:
            best = abs(y0 - fy)
            r = fy
        s = nxt[s]
    p[1] = r


@njit(cache=True)
def _sample(edges, tr, length, jump, step, dmin, dmax, center, radius, w, h, cidx, ccnt, y, area, head, smin, smax, sarea,
            nxt, bmin, cs, ch):
    """Free runs along every edge: rows of ``A0 A1 B0 B1 (xyz each), height, state``."""
    out = np.zeros((64, 14), np.float32)
    m = 0
    nt = len(tr)
    for e in range(2 * len(edges)):
        P = edges[e >> 1, 0]
        E = edges[e >> 1, 1] - P
        L = np.float32(math.sqrt(E[0] * E[0] + E[1] * E[1] + E[2] * E[2]))
        sg = np.float32(-1.0 if e & 1 else 1.0)
        dx = E[0] / L if L >= 1.1920929e-07 else E[0]
        dz = E[2] / L if L >= 1.1920929e-07 else E[2]
        nx = dz * sg
        nz = -dx * sg
        q = np.float32(math.sqrt(nx * nx + nz * nz))
        if q < 1.1920929e-07:
            continue
        nx /= q
        nz /= q
        half = length * np.float32(0.5)
        ns = int(math.ceil(L / cs))
        if ns <= 0:
            continue
        dt = np.float32(0) if ns == 1 else np.float32(1) / np.float32(ns - 1)
        state = np.ones(ns, np.int32)
        hgt = np.zeros(ns, np.float32)
        for i in range(ns):
            t = np.float32(i) * dt
            ax = P[0] - nx * half + E[0] * t
            az = P[2] - nz * half + E[2] * t
            bx = P[0] + nx * half + E[0] * t
            bz = P[2] + nz * half + E[2] * t
            ey = P[1] + E[1] * t
            ok, ha = _floor(ax, ey, az, w, h, cidx, ccnt, y, area, bmin, cs, ch)
            if not ok or ha > dmin + step + ey or ey - (step - dmax) > ha:
                continue
            y0 = ha + ch
            v = y0 + tr[nt - 1, 2]
            ok, hb = _floor(bx, ey, bz, w, h, cidx, ccnt, y, area, bmin, cs, ch)
            if not ok or hb > step + v or v - dmin + dmax - step > hb:
                continue
            y1 = hb + ch
            mn = 10000
            mx = 0
            last = 0
            st = 0
            for k in range(nt):
                u = np.float32(k) / np.float32(nt)
                x = ax + (bx - ax) * u
                z = az + (bz - az) * u
                yy = y0 + (y1 - y0) * u
                ix = int((x - bmin[0]) / cs)
                iz = int((z - bmin[2]) / cs)
                inside = ix >= 0 and iz >= 0 and ix < w and iz < h
                c = ix + iz * w
                if inside and (k == 0 or k == nt - 1) and ccnt[c]:
                    if WATER_LO <= area[cidx[c]] <= WATER_HI:
                        st = 2
                        break
                if inside and head[c] >= 0:
                    s = head[c]
                    prev = -1
                    last = 0
                    lo = int((yy + tr[k, 2] - bmin[1]) / ch)
                    hi = int((yy + tr[k, 3] - bmin[1]) / ch)
                    while s >= 0:
                        if smin[s] > hi:
                            break
                        last = smax[s]
                        if lo <= smax[s] and hi >= smin[s]:
                            st = 1
                            break
                        prev = s
                        s = nxt[s]
                    if st:
                        break
                    if prev >= 0 and WATER_LO <= sarea[prev] <= WATER_HI:
                        st = 2
                        break
                mx = max(mx, last)
                mn = min(mn, last)
            if st == 0:
                top = mx if center >= 0 else mn
                hh = np.float32(top + 1) * ch + bmin[1] - ey
                hgt[i] = hh
                if (center >= 0 and center > hh) or (center < 0 and hh > center):
                    st = 1
            state[i] = st
        need = int(math.ceil((radius + radius) / cs))
        run = -1
        for i in range(ns + 1):
            free = i < ns and state[i] == 0
            if run < 0:
                if free:
                    run = i
            elif not free:
                if i - run > need:
                    if m == len(out):
                        big = np.zeros((2 * m, 14), np.float32)
                        big[:m] = out
                        out = big
                    t0 = np.float32(run) * dt
                    t1 = np.float32(i - 1) * dt
                    for q2 in range(4):
                        s2 = np.float32(-0.5 if q2 < 2 else 0.5) * jump
                        t = t1 if q2 & 1 else t0
                        r = out[m, 3 * q2:3 * q2 + 3]
                        r[0] = P[0] + nx * s2 + E[0] * t
                        r[1] = P[1] + E[1] * t
                        r[2] = P[2] + nz * s2 + E[2] * t
                        _top(r, w, h, head, smax, nxt, bmin, cs, ch)
                    out[m, 12] = hgt[i - 1]
                    out[m, 13] = 1
                    m += 1
                run = -1
    return out[:m].copy()


@njit(cache=True)
def _d2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


@njit(cache=True)
def _pair(s, cs):
    """Fold a run and its mirror image into one two-way link (state 2)."""
    lim = (cs * 5) ** 2
    for i in range(len(s)):
        if not s[i, 13]:
            continue
        for j in range(i + 1, len(s)):
            if not s[j, 13]:
                continue
            a, b = s[i], s[j]
            if _d2(a[0:3], b[6:9]) < lim and _d2(a[3:6], b[9:12]) < lim and _d2(a[6:9], b[0:3]) < lim and _d2(a[9:12], b[3:6]) < lim:
                if _d2(a[0:3], a[3:6]) <= _d2(b[0:3], b[3:6]):
                    a[13] = 0
                    b[13] = 2
                else:
                    a[13] = 2
                    a[12] = b[12]
                    b[13] = 0
                break


def _emit(segs, l) -> list[dict]:
    """Spread links two metres apart along every run."""
    out = []
    two = 2 * l.radius
    for s in segs:
        if not s[13]:
            continue
        d = s[3:6] - s[0:3]
        n = float(np.linalg.norm(d))
        if n <= 0:
            continue
        if 2 * two <= n:
            free = n - 2 * two
            pos = (free - 2 * math.floor(free * 0.5)) * 0.5 + two
        else:
            free, pos = 0.0, n * 0.5
        extra = int(free * 0.5)
        rad = pos if extra == 0 else 1.0
        for _ in range(extra + 1):
            off = d * F(pos / n)
            out.append({"pos": np.concatenate([s[0:3] + off, s[6:9] + off]).astype(F), "height": float(s[12]), "rad": rad,
                        "flags": l.flags, "area": l.area, "bidir": int(s[13] != 1), "user": l.index})
            pos += 2.0
            rad = 1.0
    return out
