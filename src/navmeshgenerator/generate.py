"""Builds a whole navmesh from a data server with a pool of processes."""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
import sys
import threading
import time

from .connect import connect, filter_islands
from .detour import NavMesh
from .params import Params
from .server import TILE_REPLY, DataServer, ServerError, parse_tile

_params: Params | None = None


def _init(params) -> None:
    global _params
    _params = params
    if sys.platform == "win32":
        # The game answers from a single thread; let it win against the workers.
        import ctypes
        BELOW_NORMAL = 0x4000
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), BELOW_NORMAL)


def _build(data: bytes):
    from .tile import build_tile
    x, y, geo = parse_tile(data)
    try:
        return x, y, build_tile(x, y, geo, _params), None
    except Exception as e:
        return x, y, None, f"{type(e).__name__}: {e}"


def generate(server: DataServer, params: Params, *, area=None, workers: int | None = None, log=print) -> NavMesh:
    """Build every tile, or only ``area`` = ``(x0, y0, x1, y1)``, upper bounds excluded."""
    nav = NavMesh(params.width, params.depth, params.tile)
    x0, y0, x1, y1 = area or (0, 0, nav.width, nav.depth)
    jobs = [(x, y) for y in range(max(y0, 0), min(y1, nav.depth)) for x in range(max(x0, 0), min(x1, nav.width))]
    if not jobs:
        raise ServerError(f"no tiles to build: the world has {nav.width} x {nav.depth}")
    workers = min(workers or max(1, (os.cpu_count() or 2) - 4), len(jobs))
    # tiles in work at any time; bounds how much geometry is held in memory
    room = threading.Semaphore(workers * 4)
    inbox: queue.Queue = queue.Queue()
    stop = threading.Event()

    def read():
        """Fetch tiles one by one.

        There is never more than one request under way, so a reply is always read completely before the next request,
        and nothing but reading happens on this thread.
        """
        try:
            for x, y in jobs:
                room.acquire()
                if stop.is_set():
                    return
                server.request_tile(x, y, params.tile)
                kind, data = server.receive()
                if kind != TILE_REPLY:
                    raise ServerError(f"expected a tile, got message {kind}")
                inbox.put(data)
            inbox.put(None)
        except Exception as e:
            inbox.put(e)

    def replies():
        while (item := inbox.get()) is not None:
            if isinstance(item, Exception):
                failure.append(item)
                return
            yield item

    failure: list[Exception] = []
    threading.Thread(target=read, daemon=True).start()
    errors = {}
    start = last = time.time()
    try:
        with mp.get_context("spawn").Pool(workers, _init, (params,)) as pool:
            for n, (x, y, tile, err) in enumerate(pool.imap_unordered(_build, replies()), 1):
                room.release()
                nav.tiles[x + y * nav.width] = tile
                if err:
                    errors[x, y] = err
                now = time.time()
                if now - last > 10 or n == len(jobs):
                    last = now
                    log(f"tiles {n}/{len(jobs)}  elapsed {now - start:.0f}s  remaining {(now - start) / n * (len(jobs) - n):.0f}s")
    finally:
        stop.set()
        room.release()
    if failure:
        raise failure[0]
    for (x, y), e in list(errors.items())[:20]:
        log(f"tile {x},{y} failed: {e}")
    if errors:
        log(f"{len(errors)} tile(s) failed")
    log("linking tiles")
    connect(nav)
    if params.filter_islands:
        r = filter_islands(nav, params.seed)
        if r is None:
            log(f"no navmesh at the seed position {params.seed}: isolated islands were not filtered")
        else:
            log(f"isolated islands: {r[1] - r[0]} of {r[1]} polygons cannot be reached from the seed")
    nav.errors = errors
    return nav
