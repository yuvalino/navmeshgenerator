"""Compare terrain-only tiles against a shipped navmesh."""
import sys, time
import numpy as np
from pyarma.core.wrp import read_wrp
from navmeshgenerator.detour import NavMesh
from navmeshgenerator.params import Grid, Params
from navmeshgenerator.terrain import gather_box, terrain_triangles
from navmeshgenerator.tile import TERRAIN, TileGeometry, build_tile

name, count = sys.argv[1], int(sys.argv[2])
world = read_wrp(f"P:/DZ/worlds/{name}/world/{name}.wrp", objects=False)
nm = NavMesh.open(f"P:/DZ/worlds/{name}/navmesh/navmesh.nm")
p = Params(sea_level=float(sys.argv[3]) if len(sys.argv) > 3 else 0.6)
rng = np.random.default_rng(1)
done = same = 0
for i in rng.permutation(len(nm)):
    t = nm.tile_at_index(int(i))
    if t.quant != 4.0:
        continue
    g = Grid(p, 0)
    t0 = time.time()
    geo = TileGeometry({TERRAIN: terrain_triangles(world.heights, world.cell_size, gather_box(t.x, t.y, 50, g.border))})
    o = build_tile(t.x, t.y, geo, p)
    a = sorted(map(tuple, t.verts.round(2).tolist())); b = sorted(map(tuple, o.verts.round(2).tolist())) if o else []
    ok = a == b
    same += ok; done += 1
    if not ok or done < 4:
        sa, sb = set(a), set(b)
        print((t.x, t.y), "OK " if ok else "DIFF", "polys", t.ground, o and o.ground, "verts", len(a), len(b), "common", len(sa & sb),
              "bmin", t.bmin, o and o.bmin, "bmax", t.bmax[1], o and o.bmax[1], "areas", np.bincount(t.areas).nonzero()[0], o and np.bincount(o.areas).nonzero()[0], f"{time.time()-t0:.2f}s")
    if done >= count:
        break
print("identical vertex sets:", same, "/", done)
