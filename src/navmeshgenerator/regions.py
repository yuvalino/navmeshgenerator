"""Distance field, watershed / monotone regions and region merging.

Matches Recast 1.6 except that spans must agree on area *and* sub-area to join, and the minimum
region size is given per area.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from numba.typed import List

from .voxel import DX, DZ

BORDER = 0x8000


@njit(cache=True)
def distance_field(w, h, cidx, ccnt, con, area, sub):
    n = len(area)
    src = np.full(n, 0xFFFF, np.int32)
    for i in range(n):
        c = 0
        for d in range(4):
            k = con[i, d]
            if k >= 0 and area[k] == area[i] and sub[k] == sub[i]:
                c += 1
        if c != 4:
            src[i] = 0
    for back in range(2):
        for q in range(n):
            i = n - 1 - q if back else q
            for d in ((2, 1) if back else (0, 3)):
                k = con[i, d]
                if k < 0:
                    continue
                if src[k] + 2 < src[i]:
                    src[i] = src[k] + 2
                k2 = con[k, (d + 3) & 3]
                if k2 >= 0 and src[k2] + 3 < src[i]:
                    src[i] = src[k2] + 3
    maxd = 0
    for i in range(n):
        maxd = max(maxd, src[i])
    dst = np.empty(n, np.int32)
    for i in range(n):
        cd = src[i]
        if cd <= 2:
            dst[i] = cd
            continue
        s = cd
        for d in range(4):
            k = con[i, d]
            if k >= 0:
                s += src[k]
                k2 = con[k, (d + 1) & 3]
                s += src[k2] if k2 >= 0 else cd
            else:
                s += cd * 2
        dst[i] = (s + 5) // 9
    return dst, maxd


@njit(cache=True)
def _paint(x0, x1, z0, z1, rid, w, cidx, ccnt, area, reg):
    for z in range(z0, z1):
        for x in range(x0, x1):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                if area[i]:
                    reg[i] = rid


@njit(cache=True)
def _paint_border(w, h, border, cidx, ccnt, area, reg):
    if border <= 0:
        return 1
    bw = min(w, border)
    bh = min(h, border)
    _paint(0, bw, 0, h, 1 | BORDER, w, cidx, ccnt, area, reg)
    _paint(w - bw, w, 0, h, 2 | BORDER, w, cidx, ccnt, area, reg)
    _paint(0, w, 0, bh, 3 | BORDER, w, cidx, ccnt, area, reg)
    _paint(0, w, h - bh, h, 4 | BORDER, w, cidx, ccnt, area, reg)
    return 5


@njit(cache=True)
def _expand(max_iter, level, dist, con, area, sub, reg, rdist, stack, m):
    """Grow regions into ``stack[:m]``; consumed entries become -1."""
    dr = np.empty(m, np.int32)
    dd = np.empty(m, np.int32)
    di = np.empty(m, np.int32)
    it = 0
    for j in range(m):
        if stack[j] >= 0 and reg[stack[j]]:
            stack[j] = -1
    while m > 0:
        failed = 0
        nd = 0
        for j in range(m):
            i = stack[j]
            if i < 0:
                failed += 1
                continue
            r = reg[i]
            d2 = 0xFFFF
            for d in range(4):
                k = con[i, d]
                if k < 0 or area[k] != area[i] or sub[k] != sub[i]:
                    continue
                if reg[k] > 0 and not (reg[k] & BORDER) and rdist[k] + 2 < d2:
                    r = reg[k]
                    d2 = rdist[k] + 2
            if r:
                stack[j] = -1
                di[nd] = i
                dr[nd] = r
                dd[nd] = d2
                nd += 1
            else:
                failed += 1
        for q in range(nd):
            reg[di[q]] = dr[q]
            rdist[di[q]] = dd[q]
        if failed == m:
            break
        if level > 0:
            it += 1
            if it >= max_iter:
                break


@njit(cache=True)
def _flood(i, level, r, dist, con, area, sub, reg, rdist, stack):
    a = area[i]
    sb = sub[i]
    stack[0] = i
    sp = 1
    reg[i] = r
    rdist[i] = 0
    lev = level - 2 if level >= 2 else 0
    count = 0
    while sp:
        sp -= 1
        c = stack[sp]
        ar = 0
        for d in range(4):
            k = con[c, d]
            if k < 0 or area[k] != a or sub[k] != sb:
                continue
            nr = reg[k]
            if nr & BORDER:
                continue
            if nr and nr != r:
                ar = nr
                break
            k2 = con[k, (d + 1) & 3]
            if k2 >= 0 and area[k2] == a and sub[k2] == sb:
                nr = reg[k2]
                if nr and nr != r:
                    ar = nr
                    break
        if ar:
            reg[c] = 0
            continue
        count += 1
        for d in range(4):
            k = con[c, d]
            if k < 0 or area[k] != a or sub[k] != sb:
                continue
            if dist[k] >= lev and reg[k] == 0:
                reg[k] = r
                rdist[k] = 0
                if sp >= len(stack):
                    bigger = np.empty(len(stack) * 2, np.int32)
                    bigger[:sp] = stack[:sp]
                    stack = bigger
                stack[sp] = k
                sp += 1
    return count > 0, stack


@njit(cache=True)
def build_regions(w, h, cidx, ccnt, con, area, sub, dist, maxd, border, min_area, merge_area):
    """Watershed partitioning; returns the region of every span and the highest region id."""
    n = len(area)
    reg = np.zeros(n, np.int32)
    rdist = np.zeros(n, np.int32)
    level = (maxd + 1) & 0xFFFE
    rid = _paint_border(w, h, border, cidx, ccnt, area, reg)
    fstack = np.empty(4096, np.int32)
    # spans bucketed once by dist >> 1 in cell order, which is what sorting per 8 levels yields
    top = (level >> 1) + 2
    buckets = np.zeros(top + 2, np.int64)
    for i in range(n):
        if area[i]:
            buckets[min(dist[i] >> 1, top) + 1] += 1
    for q in range(1, top + 2):
        buckets[q] += buckets[q - 1]
    order = np.empty(buckets[top + 1], np.int32)
    fill = buckets.copy()
    for i in range(n):
        if area[i]:
            q = min(dist[i] >> 1, top)
            order[fill[q]] = i
            fill[q] += 1
    sid = -1
    stack = np.empty(0, np.int32)
    work = np.empty(4096, np.int32)
    first = True
    while level > 0:
        level = level - 2 if level >= 2 else 0
        sid = (sid + 1) & 7
        lv = level >> 1
        if lv <= top:
            new = order[buckets[lv]:buckets[lv + 1]]
        else:
            new = order[:0]
        m = 0
        k = len(new) + len(stack)
        if len(work) < k:
            work = np.empty(k, np.int32)
        if sid == 0:
            # start of a group of 8 levels: everything unassigned so far, in cell order.  That is this level's bucket
            # and the left-overs, and any deeper bucket on the very first pass.
            if first:
                first = False
                for i in range(n):
                    if area[i] and (dist[i] >> 1) >= lv:
                        if m == len(work):
                            work = np.concatenate((work, np.empty(max(m, 1024), np.int32)))
                        work[m] = i
                        m += 1
            else:
                for i in new:
                    if reg[i] == 0:
                        work[m] = i
                        m += 1
                a = m
                for i in stack:
                    if i >= 0 and reg[i] == 0:
                        work[m] = i
                        m += 1
                if a < m:
                    work[:m] = np.sort(work[:m])
        else:
            # own level first, then what the previous level left over
            for i in new:
                if reg[i] == 0:
                    work[m] = i
                    m += 1
            for i in stack:
                if i >= 0 and reg[i] == 0:
                    work[m] = i
                    m += 1
        stack = work[:m].copy()
        _expand(8, level, dist, con, area, sub, reg, rdist, stack, len(stack))
        for j in range(len(stack)):
            i = stack[j]
            if i >= 0 and reg[i] == 0:
                ok, fstack = _flood(i, level, rid, dist, con, area, sub, reg, rdist, fstack)
                if ok:
                    if rid == 0x7FFF:
                        raise ValueError("region id overflow")
                    rid += 1
    m = 0
    tmp = np.empty(n, np.int32)
    for i in range(n):
        if area[i] and reg[i] == 0:
            tmp[m] = i
            m += 1
    _expand(64, 0, dist, con, area, sub, reg, rdist, tmp, m)
    maxreg = _merge_filter(w, h, cidx, ccnt, con, area, sub, reg, rid, min_area, merge_area)
    return reg, maxreg


@njit(cache=True)
def build_regions_monotone(w, h, cidx, ccnt, con, area, sub, border, min_area, merge_area):
    n = len(area)
    reg = np.zeros(n, np.int32)
    rid = _paint_border(w, h, border, cidx, ccnt, area, reg)
    for z in range(border, h - border):
        prev = np.zeros(rid + 1, np.int32)
        sweeps = np.zeros((256, 3), np.int32)      # id, samples, neighbour
        s = 1
        for x in range(border, w - border):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                if not area[i]:
                    continue
                p = 0
                k = con[i, 0]
                if k >= 0 and not (reg[k] & BORDER) and area[k] == area[i] and sub[k] == sub[i]:
                    p = reg[k]
                if not p:
                    p = s
                    s += 1
                    if p >= len(sweeps):
                        t = np.zeros((len(sweeps) * 2, 3), np.int32)
                        t[: len(sweeps)] = sweeps
                        sweeps = t
                    sweeps[p, 0] = p
                    sweeps[p, 1] = 0
                    sweeps[p, 2] = 0
                k = con[i, 3]
                if k >= 0 and reg[k] and not (reg[k] & BORDER) and area[k] == area[i] and sub[k] == sub[i]:
                    nr = reg[k]
                    if not sweeps[p, 2] or sweeps[p, 2] == nr:
                        sweeps[p, 2] = nr
                        sweeps[p, 1] += 1
                        prev[nr] += 1
                    else:
                        sweeps[p, 2] = 0xFFFF
                reg[i] = p
        for i in range(1, s):
            nb = sweeps[i, 2]
            if nb != 0xFFFF and nb != 0 and prev[nb] == sweeps[i, 1]:
                sweeps[i, 0] = nb
            else:
                sweeps[i, 0] = rid
                rid += 1
        for x in range(border, w - border):
            c = x + z * w
            for i in range(cidx[c], cidx[c] + ccnt[c]):
                if 0 < reg[i] < s:
                    reg[i] = sweeps[reg[i], 0]
    maxreg = _merge_filter(w, h, cidx, ccnt, con, area, sub, reg, rid, min_area, merge_area)
    return reg, maxreg


@njit(cache=True)
def _solid_edge(con, reg, i, d):
    k = con[i, d]
    return (reg[k] if k >= 0 else 0) != reg[i]


@njit(cache=True)
def _region_contour(con, reg, i, d, out):
    start = i
    sd = d
    k = con[i, d]
    cur = reg[k] if k >= 0 else 0
    out.append(np.int32(cur))
    for _ in range(40000):
        if _solid_edge(con, reg, i, d):
            k = con[i, d]
            r = reg[k] if k >= 0 else 0
            if r != cur:
                cur = r
                out.append(np.int32(cur))
            d = (d + 1) & 3
        else:
            i = con[i, d]
            if i < 0:
                return
            d = (d + 3) & 3
        if start == i and sd == d:
            break
    _dedupe(out)


@njit(cache=True)
def _dedupe(l):
    j = 0
    while j < len(l) and len(l) > 1:
        if l[j] == l[(j + 1) % len(l)]:
            l.pop(j)
        else:
            j += 1


@njit(cache=True)
def _merge_filter(w, h, cidx, ccnt, con, area, sub, reg, nreg_in, min_area, merge_area):
    nreg = nreg_in + 1
    count = np.zeros(nreg, np.int64)
    rid = np.arange(nreg).astype(np.int32)
    ra = np.zeros(nreg, np.int32)
    rs = np.zeros(nreg, np.int32)
    overlap = np.zeros(nreg, np.bool_)
    traced = np.zeros(nreg, np.bool_)
    conns = List()
    floors = List()
    for _ in range(nreg):
        a = List()
        a.append(np.int32(0))
        a.pop()
        conns.append(a)
        b = List()
        b.append(np.int32(0))
        b.pop()
        floors.append(b)
    for c in range(w * h):
        for i in range(cidx[c], cidx[c] + ccnt[c]):
            r = reg[i]
            if r == 0 or r >= nreg:
                continue
            count[r] += 1
            for j in range(cidx[c], cidx[c] + ccnt[c]):
                if i == j:
                    continue
                f = reg[j]
                if f == 0 or f >= nreg:
                    continue
                if f == r:
                    overlap[r] = True
                if np.int32(f) not in floors[r]:
                    floors[r].append(np.int32(f))
            if traced[r]:
                continue
            ra[r] = area[i]
            rs[r] = sub[i]
            for d in range(4):
                if _solid_edge(con, reg, i, d):
                    _region_contour(con, reg, i, d, conns[r])
                    traced[r] = True
                    break
    # drop small islands that do not reach the tile border
    seen = np.zeros(nreg, np.bool_)
    for i in range(nreg):
        if rid[i] == 0 or count[i] == 0 or seen[i]:
            continue
        stack = [i]
        trace = [i]
        trace.pop()
        seen[i] = True
        total = 0
        border = False
        while len(stack):
            q = stack.pop()
            total += count[q]
            trace.append(q)
            for v in conns[q]:
                if v & BORDER:
                    border = True
                    continue
                if seen[v] or rid[v] == 0:
                    continue
                stack.append(int(v))
                seen[v] = True
        if total < min_area[ra[i]] and not border:
            for q in trace:
                count[q] = 0
                rid[q] = 0
    # merge small regions into their smallest compatible neighbour
    while True:
        merged = 0
        for i in range(nreg):
            if rid[i] == 0 or overlap[i] or count[i] == 0:
                continue
            if count[i] > merge_area:
                at_edge = len(conns[i]) == 0
                for v in conns[i]:
                    if v == 0:
                        at_edge = True
                        break
                if len(conns[i]) and at_edge:
                    continue
            small = 0xFFFFFFF
            mid = rid[i]
            for v in conns[i]:
                if v & BORDER:
                    continue
                if rid[v] == 0 or overlap[v]:
                    continue
                if count[v] < small and _can_merge(i, v, ra, rs, rid, conns, floors) and _can_merge(v, i, ra, rs, rid, conns, floors):
                    small = count[v]
                    mid = rid[v]
            if mid == rid[i]:
                continue
            old = rid[i]
            if _merge(mid, i, rid, count, conns, floors):
                for j in range(nreg):
                    if rid[j] == 0:
                        continue
                    if rid[j] == old:
                        rid[j] = mid
                    _replace(conns[j], floors[j], old, mid)
                merged += 1
        if merged == 0:
            break
    gen = 0
    remap = np.zeros(nreg, np.int32)
    done = np.zeros(nreg, np.bool_)
    for i in range(nreg):
        r = rid[i]
        if r and not done[r]:
            gen += 1
            done[r] = True
            remap[r] = gen
    for i in range(len(reg)):
        if not (reg[i] & BORDER):
            reg[i] = remap[rid[reg[i]]]
    return gen


@njit(cache=True)
def _replace(cl, fl, old, new):
    ch = False
    for q in range(len(cl)):
        if cl[q] == old:
            cl[q] = np.int32(new)
            ch = True
    for q in range(len(fl)):
        if fl[q] == old:
            fl[q] = np.int32(new)
    if ch:
        _dedupe(cl)


@njit(cache=True)
def _can_merge(a, b, ra, rs, rid, conns, floors):
    if ra[a] != ra[b] or rs[a] != rs[b]:
        return False
    n = 0
    for v in conns[a]:
        if v == rid[b]:
            n += 1
    if n > 1:
        return False
    for v in floors[a]:
        if v == rid[b]:
            return False
    return True


@njit(cache=True)
def _merge(a, b, rid, count, conns, floors):
    ac = conns[a]
    bc = conns[b]
    ia = -1
    ib = -1
    for q in range(len(ac)):
        if ac[q] == rid[b]:
            ia = q
            break
    if ia < 0:
        return False
    for q in range(len(bc)):
        if bc[q] == rid[a]:
            ib = q
            break
    if ib < 0:
        return False
    new = List()
    for q in range(len(ac) - 1):
        new.append(ac[(ia + 1 + q) % len(ac)])
    for q in range(len(bc) - 1):
        new.append(bc[(ib + 1 + q) % len(bc)])
    if len(new) == 0:
        new.append(np.int32(0))
        new.pop()
    _dedupe(new)
    conns[a] = new
    for v in floors[b]:
        if v not in floors[a]:
            floors[a].append(v)
    count[a] += count[b]
    count[b] = 0
    bc.clear()
    return True
