"""Compare generated tiles with a shipped navmesh.  usage: compare_tiles.py WORLD COUNT [obj|bld|all] [seed]"""
import collections, sys, time
import numpy as np
from pyarma.core.vfs import FileSystem
from pyarma.core.wrp import read_wrp
from navmeshgenerator.detour import NavMesh
from navmeshgenerator.scene import Scene
from navmeshgenerator.tile import build_tile

name, count, what = sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "all"
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
world = read_wrp(f"P:/DZ/worlds/{name}/world/{name}.wrp")
fs = FileSystem(); fs.mount_dir("P:/")
nm = NavMesh.open(f"P:/DZ/worlds/{name}/navmesh/navmesh.nm")
sc = Scene(world, fs)

def area2d(t):
    out = collections.Counter()
    for q in t.polys[:t.ground]:
        v = t.verts[q["v"][:q["nv"]]].astype(float)
        out[int(q["at"]) & 63] += abs(np.sum(v[:, 0] * np.roll(v[:, 2], -1) - np.roll(v[:, 0], -1) * v[:, 2])) / 2
    return out

tot = collections.Counter(); ref = collections.Counter(); n = same = 0; ious = []
t0 = time.time()
for i in np.random.default_rng(seed).permutation(len(nm)):
    t = nm.tile_at_index(int(i))
    bld = bool({8, 12, 13} & set(t.areas.tolist()))
    if t.quant == 4.0 or (what == "obj" and bld) or (what == "bld" and not bld):
        continue
    if not (0 < t.x < nm.width - 1 and 0 < t.y < nm.depth - 1):
        continue
    s = time.time()
    geo = sc.geometry(t.x, t.y)
    o = build_tile(t.x, t.y, geo, sc.params)
    a = collections.Counter(map(tuple, t.verts[: len(t.verts) - 2 * len(t.offmesh)].round(2).tolist()))
    b = collections.Counter(map(tuple, o.verts[: len(o.verts) - 2 * len(o.offmesh)].round(2).tolist()))
    common = sum((a & b).values()); f1 = 2 * common / (sum(a.values()) + sum(b.values()))
    ious.append(f1); same += f1 == 1; n += 1
    A, B = area2d(t), area2d(o)
    print((t.x, t.y), f"polys {t.ground}/{o.ground} verts {sum(a.values())}/{sum(b.values())} f1 {f1:.3f} ymin {t.bmin[1]:.2f}/{o.bmin[1]:.2f} ymax {t.bmax[1]:.2f}/{o.bmax[1]:.2f}",
          "obst", len(t.obstacles), len(o.obstacles), "area", {k: (round(A[k]), round(B[k])) for k in sorted(set(A) | set(B))}, f"{time.time()-s:.1f}s", flush=True)
    if n >= count:
        break
print(f"{n} tiles, exact {same}, mean vertex F1 {np.mean(ious):.3f}, {time.time()-t0:.0f}s, model errors {len(sc.models.errors)} {list(sc.models.errors.items())[:3]}")
