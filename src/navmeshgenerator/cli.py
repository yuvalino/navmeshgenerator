"""Command line."""
from __future__ import annotations

import argparse
import collections
import contextlib
import socket
import sys
import time

import numpy as np

from .detour import NavMesh


def compare(a, b, log=print) -> float:
    """Share of vertices two navmeshes have in common, over the tiles both contain."""
    x, y = NavMesh.open(a), NavMesh.open(b)
    f1 = []
    for i in range(x.width * x.depth):
        at = i % x.width, i // x.width
        s, t = x.get(*at), y.get(*at)
        if s is None or t is None:
            continue
        k = [collections.Counter(map(tuple, q.verts[: len(q.verts) - 2 * len(q.offmesh)].round(2).tolist())) for q in (s, t)]
        f1.append(2 * sum((k[0] & k[1]).values()) / max(sum(k[0].values()) + sum(k[1].values()), 1))
    f1 = np.array(f1 or [0.0])
    log(f"{len(f1)} tiles compared, {(f1 == 1).sum()} with identical vertices ({100 * (f1 == 1).mean():.1f} %), "
        f"mean vertex F1 {f1.mean():.4f}")
    return float(f1.mean())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="navmeshgenerator",
        description="Generates DayZ navigation meshes with the geometry of a running game: either start DayZDiag_x64.exe "
                    "-startNavmeshDataServer yourself, or let --world do it.")
    p.add_argument("save_path", help="where to save the navmesh")
    p.add_argument("-c", "--console", action="store_true", help="accepted for compatibility; there is no other mode")
    p.add_argument("-k", "--kill", action="store_true", help="close the game when the generation is completed")
    p.add_argument("-e", "--reconnect", type=int, default=0, metavar="N", help="connection retries, -1 for no limit")
    p.add_argument("-a", "--server_address", default="127.0.0.1", metavar="IP", help="address of the data server")
    p.add_argument("--world", metavar="NAME", help="start DayZDiag with this world (e.g. enoch), and close it afterwards")
    p.add_argument("--mod", action="append", default=[], metavar="FOLDER", help="mod to load with --world, repeatable")
    p.add_argument("--game", metavar="FOLDER", help="DayZ's folder (default: found through Steam)")
    p.add_argument("--tiles", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="only this block of tiles")
    p.add_argument("--sea-level", type=float, default=0.6, metavar="M",
                   help="ground below this height is deep sea (default 0.6, which reproduces the shipped maps; the game "
                        "itself reports the height of the waves at that moment)")
    p.add_argument("--workers", type=int, help="processes (default: CPU count - 4)")
    p.add_argument("--compare", metavar="FILE", help="compare the result with another navmesh")
    a = p.parse_args(argv)
    from .game import Game, GameError
    from .generate import generate
    from .server import PORT, DataServer, ServerError

    def log(s):
        print(s, flush=True)
    t = time.time()
    game = contextlib.nullcontext()
    try:
        if a.world:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", PORT)) == 0:
                    raise GameError("a data server is already running; leave out --world to use it")
            game = Game(a.world, a.game, a.mod, log)
        with game:
            if a.world:
                game.wait()
            with DataServer("127.0.0.1" if a.world else a.server_address, retries=a.reconnect,
                            log=log) as server:
                params = server.wait_for_world()
                params.sea_level = a.sea_level
                log(f"world of {params.width} x {params.depth} tiles, {len(params.links)} link types, "
                    f"ready after {time.time() - t:.0f}s")
                nav = generate(server, params, area=a.tiles, workers=a.workers, log=log)
                if a.kill and not a.world:
                    server.quit()
        size = nav.save(a.save_path)
        log(f"{a.save_path}: {size / 1e6:.1f} MB in {time.time() - t:.0f}s")
    except (ServerError, GameError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.compare:
        compare(a.save_path, a.compare, log)
    return 1 if nav.errors else 0


if __name__ == "__main__":
    sys.exit(main())
