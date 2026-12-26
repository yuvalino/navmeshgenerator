"""Tests on made-up terrain: no game data needed."""
import numpy as np
import pytest

from navmeshgenerator.connect import connect, filter_islands
from navmeshgenerator.detour import FLAG_ISOLATED, NULL_LINK, NavMesh, Tile
from navmeshgenerator.params import Grid, LinkType, Params
from navmeshgenerator.tile import DOOR_CLOSED, SOLID, TERRAIN, TREE, Part, TileGeometry
from navmeshgenerator.tile import build_tile as _build_tile


def build_tile(x, y, geo, params):
    """Fill in what the server would send along with the triangles."""
    t = [*geo.tris.values(), *(q.tris for ps in geo.parts.values() for q in ps)]
    geo.ymin, geo.ymax = min(float(v[..., 1].min()) for v in t), max(float(v[..., 1].max()) for v in t)
    geo.level = 2 if DOOR_CLOSED in geo.parts else 1 if len(t) > 1 else 0
    return _build_tile(x, y, geo, params)


def ground(x, y, height=lambda x, z: 10.0, size=5.0):
    lo_x, lo_z = x * 50 - 25, y * 50 - 25
    n = int(100 / size)
    t = []
    for i in range(n):
        for j in range(n):
            p = [(lo_x + (i + a) * size, lo_z + (j + b) * size) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]
            v = [(a, height(a, b), b) for a, b in p]
            t += [(v[0], v[1], v[2]), (v[1], v[3], v[2])]
    return np.array(t, np.float32)


def box(x0, y0, z0, x1, y1, z1):
    c = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float32)
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    t = np.array([(c[a], c[b], c[d]) for q in f for a, b, d in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    out = t.mean(1) - c.mean(0)
    flip = (n * out).sum(1) > 0             # the generator expects inward winding
    t[flip] = t[flip][:, ::-1]
    return t


def area(tile, kind=1):
    s = 0.0
    for q in tile.polys[: tile.ground]:
        if q["at"] & 63 == kind:
            v = tile.verts[q["v"][: q["nv"]]].astype(float)
            s += abs(np.sum(v[:, 0] * np.roll(v[:, 2], -1) - np.roll(v[:, 0], -1) * v[:, 2])) / 2
    return s


def test_flat_tile_is_one_quad():
    t = build_tile(1, 1, TileGeometry({TERRAIN: ground(1, 1)}), Params())
    assert t.ground == 1 and len(t.verts) == 4
    assert t.verts[:, [0, 2]].min() == 50 and t.verts[:, [0, 2]].max() == 100
    assert t.quant == 4.0


def test_steep_slope_is_not_walkable():
    assert build_tile(1, 1, TileGeometry({TERRAIN: ground(1, 1, lambda x, z: 3 * x)}), Params()) is None


def test_deep_sea_area():
    t = build_tile(1, 1, TileGeometry({TERRAIN: ground(1, 1, lambda x, z: -5.0)}), Params())
    assert set(t.areas) == {5} and set(t.polys["flags"]) == {32}


def test_wall_leaves_a_hole_with_agent_clearance():
    # components are hollow, so keep the wall too thin for a "room" inside it
    geo = TileGeometry({TERRAIN: ground(1, 1), SOLID: box(65.05, 9, 74.85, 85.05, 13, 75.15)})
    t = build_tile(1, 1, geo, Params())
    assert t.quant == pytest.approx(10)
    assert area(t) == pytest.approx(2500 - 20.6 * 0.9, abs=3)


def test_low_step_does_not_block():
    geo = TileGeometry({TERRAIN: ground(1, 1), SOLID: box(70.05, 9, 70.05, 80.05, 10.3, 72.05)})
    assert area(build_tile(1, 1, geo, Params())) == pytest.approx(2500, abs=1)


def test_thin_trunk_becomes_obstacle_and_wide_one_a_hole():
    thin = TileGeometry({TERRAIN: ground(1, 1)}, {TREE: [Part(box(74.8, 9, 74.8, 75.2, 14, 75.2))]})
    t = build_tile(1, 1, thin, Params())
    assert len(t.obstacles) == 1 and area(t) == pytest.approx(2500, abs=1)
    x, _, z, r = t.obstacles[0]
    assert (x, z) == (pytest.approx(75, abs=.1), pytest.approx(75, abs=.1)) and .15 < r < .35
    wide = TileGeometry({TERRAIN: ground(1, 1)}, {TREE: [Part(box(73, 9, 73, 77, 14, 77))]})
    t = build_tile(1, 1, wide, Params())
    assert len(t.obstacles) == 0 and area(t) < 2490


def test_door_gets_its_own_polygons():
    geo = TileGeometry({TERRAIN: ground(1, 1)}, {DOOR_CLOSED: [Part(box(74, 9.5, 75, 76, 12, 75.1), 7, 1)]})
    t = build_tile(1, 1, geo, Params())
    ids = [int(q["poly"]) for q in t.part_polys]
    assert ids and set(t.areas[ids]) == {13} and set(t.polys["flags"][ids]) == {5}
    assert int(t.parts[0]["object"]) == 7 and int(t.parts[0]["first"]) == 0


def test_jump_links_cross_a_low_wall():
    p = Params(links=[LinkType("j", 0, 1.5, 0.5, 0.5, -0.5, 0.3, flags=128, area=48)])
    geo = TileGeometry({TERRAIN: ground(1, 1), SOLID: box(65, 9, 74.9, 85, 10.8, 75.1)})
    t = build_tile(1, 1, geo, p)
    assert len(t.offmesh) == 0                       # 0.8 m is too high for a 0.5 m jump
    p.links[0].height = 1.1
    t = build_tile(1, 1, geo, p)
    assert len(t.offmesh) >= 5
    for c in t.offmesh:
        assert (c["pos"][2] - 75) * (c["pos"][5] - 75) < 0 and c["height"] == pytest.approx(0.8, abs=.21)


def test_tile_bytes_round_trip():
    geo = TileGeometry({TERRAIN: ground(1, 1), SOLID: box(65, 9, 74.9, 85, 10.8, 75.1)},
                       {TREE: [Part(box(59.8, 9, 59.8, 60.2, 14, 60.2))]})
    b = build_tile(1, 1, geo, Params()).to_bytes()
    assert Tile.from_bytes(b).to_bytes() == b


def _mesh(wall=False):
    nav = NavMesh(3, 3)
    for y in range(3):
        for x in range(3):
            tris = {TERRAIN: ground(x, y)}
            if wall:
                tris[SOLID] = box(74, -5, -30, 76, 20, 180)
            nav.tiles[x + 3 * y] = build_tile(x, y, TileGeometry(tris), Params(sizes=(200, 200, 200)))
    connect(nav)
    return nav


def test_neighbouring_tiles_are_linked(tmp_path):
    nav = _mesh()
    k, sides = nav.tiles[4].polys[0]["first"], set()
    while k != NULL_LINK:
        sides.add(int(nav.tiles[4].links[k]["side"]))
        k = nav.tiles[4].links[k]["next"]
    assert sides == {0, 2, 4, 6}
    f = tmp_path / "a.nm"
    assert nav.save(f) == f.stat().st_size
    back = NavMesh.open(f)
    assert (back.width, back.depth, len(back)) == (3, 3, 9)
    assert back.get(2, 1).to_bytes() == nav.tiles[5].to_bytes()


def test_island_filter():
    nav = _mesh(wall=True)
    reach, total = filter_islands(nav, (20, 0, 75))      # worlds give no height
    assert 0 < reach < total
    for t in nav.tiles:
        for q in t.polys:
            cut = t.verts[q["v"][: q["nv"]], 0].mean() > 75
            assert bool(q["flags"] & FLAG_ISOLATED) == cut


def test_island_filter_needs_mesh_at_the_seed():
    assert filter_islands(NavMesh(3, 3), (75, 0, 75)) is None


def test_grid_constants():
    g = Grid(Params(), 0)
    assert (g.size, g.border, g.radius, g.climb, g.stand, g.prone) == (200, 14, 2, 5, 15, 3)
    g = Grid(Params(), 2)
    assert g.size == 500 and g.width == g.size + 2 * g.border
