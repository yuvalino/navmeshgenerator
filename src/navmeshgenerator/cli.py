"""Command line: ``navmeshgenerator generate | info | compare``."""
from __future__ import annotations

import argparse
import collections
import sys
import time

import numpy as np

from .detour import NavMesh


def _generate(a) -> int:
    from .generate import DataError, generate, load_params, load_world
    params = load_params(a.config, a.world_name)
    if a.seed:
        params.seed = (a.seed[0], 0.0, a.seed[1])
    t = time.time()
    world = load_world(a.world)
    print(f"{a.world}: {world.size[0]:.0f} x {world.size[1]:.0f} m, {len(world.objects)} objects", flush=True)
    try:
        nav = generate(world, a.data, params, area=a.tiles, workers=a.workers, log=lambda s: print(s, flush=True))
    except DataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    n = nav.save(a.output)
    print(f"{a.output}: {n / 1e6:.1f} MB in {time.time() - t:.0f}s")
    return 1 if nav.errors else 0


def _info(a) -> int:
    nm = NavMesh.open(a.file)
    print(f"{nm.width} x {nm.depth} tiles of {nm.tile} m")
    c = collections.Counter()
    areas = collections.Counter()
    for i in range(0, len(nm), a.step):
        t = nm.tile_at_index(i)
        if t is None:
            c["empty"] += 1
            continue
        c.update(tiles=1, polys=t.ground, vertices=len(t.verts), links=len(t.offmesh), obstacles=len(t.obstacles),
                 parts=len(t.parts), isolated=int((t.polys["flags"] & 0x8000 != 0).sum()))
        c[f"cell {1 / t.quant:.2f} m"] += 1
        areas.update(t.areas.tolist())
    for k, v in c.items():
        print(f"  {k}: {v}")
    print("  polygons per area:", dict(sorted(areas.items())))
    return 0


def _compare(a) -> int:
    x, y = NavMesh.open(a.a), NavMesh.open(a.b)
    if (x.width, x.depth) != (y.width, y.depth):
        print("different dimensions")
        return 1
    n = same = missing = 0
    f1 = []
    for i in range(0, x.width * x.depth, a.step):
        s, t = x.get(i % x.width, i // x.width), y.get(i % x.width, i // x.width)
        if s is None or t is None:
            missing += s is not t
            continue
        n += 1
        k = [collections.Counter() if q is None else
             collections.Counter(map(tuple, q.verts[: len(q.verts) - 2 * len(q.offmesh)].round(2).tolist())) for q in (s, t)]
        common = sum((k[0] & k[1]).values())
        f = 2 * common / max(sum(k[0].values()) + sum(k[1].values()), 1)
        f1.append(f)
        same += f == 1
    print(f"{n} tiles compared, {same} with identical vertices ({100 * same / max(n, 1):.1f} %), mean vertex F1 {np.mean(f1 or [0]):.4f}; "
          f"{missing} tiles exist in only one file")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="navmeshgenerator", description="Generate DayZ navmesh.nm files without the game.")
    s = p.add_subparsers(dest="cmd", required=True)
    g = s.add_parser("generate", help="build a navmesh")
    g.add_argument("world", help=".wrp file, or a Terrain Builder project folder")
    g.add_argument("--config", required=True, help="the world's config.cpp / config.bin with class Navmesh")
    g.add_argument("--world-name", help="CfgWorlds class, if the config has several")
    g.add_argument("--data", action="append", default=None, help="game data: folder or PBO, repeatable (default P:\\)")
    g.add_argument("-o", "--output", default="navmesh.nm")
    g.add_argument("--tiles", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="only this block of tiles")
    g.add_argument("--seed", type=float, nargs=2, metavar=("X", "Z"),
                   help="point on the main land for the island filter (default: the config's seedPosition)")
    g.add_argument("--workers", type=int, help="processes (default: CPU count - 4)")
    g.set_defaults(f=_generate)
    i = s.add_parser("info", help="summarise a navmesh.nm")
    i.add_argument("file")
    i.add_argument("--step", type=int, default=1, help="read every Nth tile")
    i.set_defaults(f=_info)
    c = s.add_parser("compare", help="compare two navmeshes tile by tile")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--step", type=int, default=1, help="compare every Nth tile")
    c.set_defaults(f=_compare)
    a = p.parse_args(argv)
    if a.cmd == "generate" and not a.data:
        a.data = ["P:\\"]
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
