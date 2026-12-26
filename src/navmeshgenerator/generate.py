"""Whole-map generation over a pool of processes."""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from .connect import connect, filter_islands
from .detour import NavMesh
from .params import Params
from .scene import Scene, door_index

_scene: Scene | None = None


def open_fs(mounts):
    """A pyarma FileSystem over data folders and PBOs; later mounts win."""
    from pyarma.core.vfs import FileSystem
    fs = FileSystem()
    for m in mounts:
        if os.path.isdir(m):
            fs.mount_dir(str(m))
        else:
            fs.mount(str(m))
    return fs


def load_world(path):
    """A binarized ``.wrp`` or a Terrain Builder project folder."""
    p = Path(path)
    if p.is_dir():
        from pyarma.core import tb
        return tb.load_project(str(p))
    from pyarma.core.wrp import read_wrp
    return read_wrp(str(p))


def load_params(path, world: str | None = None) -> Params:
    """Parameters from the ``class Navmesh`` of a world's config.cpp or config.bin."""
    from pyarma.core import config
    worlds = config.load(str(path)).get("CfgWorlds")
    if worlds is None:
        raise ValueError(f"{path}: no CfgWorlds")
    found = [(n, c) for n, c in worlds.classes() if c.get("Navmesh") is not None]
    if world:
        found = [(n, c) for n, c in found if n.lower() == world.lower()]
    if not found:
        raise ValueError(f"{path}: no world with a Navmesh class")
    return Params.from_config(found[0][1]["Navmesh"])


def _share(world, folder: Path, doors) -> None:
    """Spill the big arrays so that workers can map them instead of each holding a copy."""
    np.save(folder / "heights.npy", world.heights)
    np.save(folder / "objects.npy", world.objects)
    with open(folder / "world.pkl", "wb") as f:
        pickle.dump((world.cell_size, world.models, world.transform_space, world.meta.get("land_cell_size"), doors), f)


def _worker(folder: str, mounts, params) -> None:
    global _scene
    from pyarma.core.world import World
    p = Path(folder)
    cell, models, space, land, doors = pickle.loads((p / "world.pkl").read_bytes())
    w = World(cell_size=cell, heights=np.load(p / "heights.npy", mmap_mode="r"), models=models,
              objects=np.load(p / "objects.npy", mmap_mode="r"), transform_space=space, meta={"land_cell_size": land})
    _scene = Scene(w, open_fs(mounts), params, doors)


def _build(job):
    """``(x, y, tile, error, {model: error} newly met by this worker)``"""
    from .tile import build_tile
    x, y = job
    tile = err = None
    try:
        tile = build_tile(x, y, _scene.geometry(x, y), _scene.params)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    bad = dict(_scene.models.errors)
    _scene.models.errors.clear()
    return x, y, tile, err, bad


class DataError(RuntimeError):
    """The game data needed by the world could not be read."""


def generate(world, mounts, params: Params, *, area=None, workers: int | None = None, log=print) -> NavMesh:
    """Build a navmesh.  ``area`` limits it to tiles ``(x0, y0, x1, y1)``, upper bounds excluded."""
    w, d = (int(v / params.tile) for v in world.size)
    nav = NavMesh(w, d, params.tile)
    x0, y0, x1, y1 = area or (0, 0, w, d)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, d)
    jobs = [(x, y) for y in range(y0, y1) for x in range(x0, x1)]
    workers = workers or max(1, (os.cpu_count() or 2) - 4)
    workers = min(workers, max(1, len(jobs)))
    tmp = Path(tempfile.mkdtemp(prefix="navmesh_"))
    errors, models = {}, {}
    start = last = time.time()
    try:
        _share(world, tmp, door_index(open_fs(mounts)))
        # compile (or load the cached) kernels once before the pool starts
        _worker(str(tmp), mounts, params)
        used = np.unique(world.objects["model"])
        missing = [world.models[i] for i in used if not _scene.models.fs.exists(world.models[i])]
        if missing:
            log(f"{len(missing)} of {len(used)} models are missing from the data, for example {missing[0]}")
        if len(missing) * 10 > len(used):
            raise DataError(f"{len(missing)} of {len(used)} models were not found in {', '.join(map(str, mounts))}")
        _build(jobs[len(jobs) // 2])
        with mp.get_context("spawn").Pool(workers, _worker, (str(tmp), mounts, params)) as pool:
            for n, (x, y, tile, err, bad) in enumerate(pool.imap_unordered(_build, jobs, chunksize=8), 1):
                nav.tiles[x + y * w] = tile
                if err:
                    errors[x, y] = err
                models.update(bad)
                now = time.time()
                if now - last > 10 or n == len(jobs):
                    last = now
                    left = (now - start) / n * (len(jobs) - n)
                    log(f"tiles {n}/{len(jobs)}  elapsed {now - start:.0f}s  remaining {left:.0f}s")
    finally:
        global _scene
        _scene = None
        shutil.rmtree(tmp, ignore_errors=True)
    for (x, y), e in list(errors.items())[:20]:
        log(f"tile {x},{y} failed: {e}")
    if errors:
        log(f"{len(errors)} tile(s) failed")
    for m, e in list(models.items())[:20]:
        log(f"model skipped: {m}: {e}")
    if len(models) > 20:
        log(f"... and {len(models) - 20} more models")
    log("linking tiles")
    connect(nav)
    if params.filter_islands:
        seed = params.seed or (world.size[0] / 2, 0.0, world.size[1] / 2)
        seed = (seed[0], float(world.height_at(seed[0], seed[2])), seed[2])
        r = filter_islands(nav, seed)
        if r is None:
            log(f"no navmesh at the seed position {seed[0]:.0f}, {seed[2]:.0f}: isolated islands were not filtered")
        else:
            log(f"isolated islands: {r[1] - r[0]} of {r[1]} polygons cannot be reached from the seed")
    nav.errors = errors
    nav.model_errors = models
    return nav
