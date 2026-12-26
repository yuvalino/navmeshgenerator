"""Regression against the navmesh Bohemia ships for Livonia (needs extracted game data on P:)."""
import collections
from pathlib import Path

import pytest

ROOT = Path("P:/DZ/worlds/enoch")
pytestmark = [pytest.mark.data, pytest.mark.skipif(not (ROOT / "navmesh/navmesh.nm").exists(), reason="no game data")]


@pytest.fixture(scope="module")
def env():
    from navmeshgenerator.detour import NavMesh
    from navmeshgenerator.generate import load_params, load_world, open_fs
    from navmeshgenerator.scene import Scene
    p = load_params(ROOT / "world/config.cpp")
    return NavMesh.open(ROOT / "navmesh/navmesh.nm"), Scene(load_world(ROOT / "world/enoch.wrp"), open_fs(["P:\\"]), p)


def verts(t):
    return collections.Counter(map(tuple, t.verts[: len(t.verts) - 2 * len(t.offmesh)].round(2).tolist()))


def test_shipped_tiles_round_trip(env):
    from navmeshgenerator.detour import Tile
    for i in range(0, 65536, 2111):
        t = env[0].tile_at_index(i)
        assert Tile.from_bytes(t.to_bytes()).to_bytes() == t.to_bytes()


# trees and rocks; slope-placed trunks; buildings with doors and jump links
@pytest.mark.parametrize("x,y", [(136, 63), (112, 65), (245, 70), (140, 36), (179, 233), (175, 130), (21, 112), (210, 219)])
def test_tile_is_identical(env, x, y):
    from navmeshgenerator.tile import build_tile
    nm, sc = env
    ref, got = nm.get(x, y), build_tile(x, y, sc.geometry(x, y), sc.params)
    assert verts(got) == verts(ref)
    assert got.ground == ref.ground and len(got.obstacles) == len(ref.obstacles)
    assert collections.Counter(got.offmesh["user"].tolist()) == collections.Counter(ref.offmesh["user"].tolist())
