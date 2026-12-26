"""Compare generated jump links with a shipped navmesh.  usage: compare_links.py WORLD COUNT"""
import collections, sys
import numpy as np
from pyarma.core import config
from pyarma.core.vfs import FileSystem
from pyarma.core.wrp import read_wrp
from navmeshgenerator.detour import NavMesh
from navmeshgenerator.params import Params
from navmeshgenerator.scene import Scene
from navmeshgenerator.tile import build_tile

name, count = sys.argv[1], int(sys.argv[2])
cfg = config.load(f"P:/DZ/worlds/{name}/world/config.cpp")
cls = next(c for k, c in cfg["CfgWorlds"].items() if hasattr(c, "get") and c.get("Navmesh") is not None)
p = Params.from_config(cls["Navmesh"])
if len(sys.argv) > 3: print(p)
world = read_wrp(f"P:/DZ/worlds/{name}/world/{name}.wrp")
fs = FileSystem(); fs.mount_dir("P:/")
nm = NavMesh.open(f"P:/DZ/worlds/{name}/navmesh/navmesh.nm")
sc = Scene(world, fs, p)
tot = collections.Counter(); n = 0; same_mesh = 0
for i in np.random.default_rng(2).permutation(len(nm)):
    t = nm.tile_at_index(int(i))
    if len(t.offmesh) < 5 or not (0 < t.x < nm.width - 1 and 0 < t.y < nm.depth - 1):
        continue
    o = build_tile(t.x, t.y, sc.geometry(t.x, t.y), p)
    A = [(int(q["user"]), q["pos"], int(q["bidir"]), float(q["rad"]), float(q["height"])) for q in t.offmesh]
    B = [(int(q["user"]), q["pos"], int(q["bidir"]), float(q["rad"]), float(q["height"])) for q in o.offmesh]
    used = set(); m = b = r = h = 0
    for u, pos, bi, rad, hh in A:
        for k, (u2, pos2, bi2, rad2, h2) in enumerate(B):
            if k in used or u != u2: continue
            # the shipped file holds start points snapped to the mesh, so compare in plan
            if np.abs(pos[[3, 5]] - pos2[[3, 5]]).max() < .15 and np.abs(pos[[0, 2]] - pos2[[0, 2]]).max() < .35:
                used.add(k); m += 1; b += bi == bi2; r += abs(rad - rad2) < .02; h += abs(hh - h2) < .02; break
    ca, cb = collections.Counter(a[0] for a in A), collections.Counter(x[0] for x in B)
    print((t.x, t.y), f"links {len(A)}/{len(B)} matched {m} dir {b} rad {r} height {h}", dict(sorted(ca.items())), dict(sorted(cb.items())))
    tot.update(ref=len(A), ours=len(B), matched=m, dir=b, rad=r, height=h); n += 1
    if n >= count: break
print(dict(tot), f"recall {tot['matched']/tot['ref']:.3f} precision {tot['matched']/max(tot['ours'],1):.3f}")
