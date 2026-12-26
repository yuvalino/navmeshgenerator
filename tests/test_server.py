"""The data server protocol, against a stand-in for DayZDiag."""
import itertools
import socket
import struct
import threading
import time

import numpy as np
import pytest
from test_synthetic import box, ground

from navmeshgenerator import cli
from navmeshgenerator.detour import NavMesh
from navmeshgenerator.server import VERSION, DataServer, ServerError

N = 4


def world(version=VERSION, waves=itertools.count()):
    link = struct.pack("<IIi8fHBBI", 3, 0, -1, 1.1, 1.5, .5, -.5, .3, 1.5, .45, .3, 128, 48, 0, 0)
    return (struct.pack("<i4f2i3f3I3f", version, 50 * N, 50 * N, 50, 50, N, N, .6 + next(waves) % 7 / 10, 1.3, .3, 1, 20, 1, 20, 10, 20)
            + struct.pack("<6f", 1.5, 1, .5, .6, .45, 60)
            + struct.pack("<I", 3) + b"".join(struct.pack("<2i2f", s, s, 50, 50) for s in (200, 200, 200))
            + struct.pack("<I", 1) + link)


#: what the game says until the mission has loaded
EMPTY = (struct.pack("<i4f2i3f3I3f", VERSION, 1000, 1000, 50, 50, 20, 20, .6, 1.3, .3, 1, 20, 1, 0, 0, 0)
         + struct.pack("<6f", 1.5, 1, .5, .6, .45, 60) + struct.pack("<2I", 0, 0))


def tile(x, y):
    tree = box(x * 50 + 24.8, 9, y * 50 + 24.8, x * 50 + 25.2, 14, y * 50 + 25.2)
    wall = box(x * 50 + 10.05, 9, y * 50 + 9.9, x * 50 + 30.05, 10.8, y * 50 + 10.1)
    out = struct.pack("<4I6f", x, y, 1, 3, x * 50, 9, y * 50, (x + 1) * 50, 14, (y + 1) * 50)
    for area, parts, tris in ((1, b"", ground(x, y)), (7, b"", wall), (10, struct.pack("<iQI", 0, 0, 0), tree)):
        v = np.asarray(tris, "<f4").reshape(-1, 3)
        out += struct.pack("<2I", area, len(parts) // 16) + parts + struct.pack("<I", len(v)) + v.tobytes()
    return out


class FakeDiag(threading.Thread):
    def __init__(self, version=VERSION, drop_after=None, loading=0, silent=False):
        super().__init__(daemon=True)
        self.s = socket.create_server(("127.0.0.1", 0))
        self.port = self.s.getsockname()[1]
        self.loading, self.silent = loading, silent
        self.version, self.drop_after, self.quit, self.boxes, self.overlapped = version, drop_after, False, {}, False

    def run(self):
        c, _ = self.s.accept()
        if self.silent:                     # what a connection from before the mission is worth
            c, self.dead = self.s.accept()[0], c
        f = c.makefile("rb")
        while head := f.read(4):
            m = f.read(struct.unpack("<I", head)[0])
            kind = struct.unpack_from("<I", m)[0]
            if kind == 1:
                self.quit = True
                break
            if kind == 2:
                self.loading -= 1
                r = struct.pack("<I", 4) + (EMPTY if self.loading >= 0 else world(self.version))
            else:
                if self.drop_after == len(self.boxes):
                    break
                x, y, *b = struct.unpack_from("<2I4f", m, 4)
                self.boxes[x, y] = b
                r = struct.pack("<I", 5) + tile(x, y)
            c.sendall(struct.pack("<I", len(r)) + r[:-4])
            # one request at a time
            time.sleep(.01)
            c.setblocking(False)
            try:
                self.overlapped |= bool(c.recv(1, socket.MSG_PEEK))
            except BlockingIOError:
                pass
            c.setblocking(True)
            c.sendall(r[-4:])
        f.close()
        c.close()


@pytest.fixture
def diag(monkeypatch):
    def start(**k):
        d = FakeDiag(**k)
        d.start()
        monkeypatch.setattr(DataServer.__init__, "__defaults__", ("127.0.0.1", d.port))
        return d
    return start


def test_world_parameters(diag):
    diag()
    with DataServer() as s:
        p = s.world()
    assert (p.width, p.depth, p.tile, p.sizes) == (N, N, 50, (200, 200, 200))
    assert p.seed == (20, 10, 20) and p.filter_islands
    l, = p.links
    assert (l.index, l.flags, l.area) == (3, 128, 48)
    assert (l.height, l.length, l.radius) == pytest.approx((1.1, 1.5, .3))


def test_command_line_builds_a_linked_mesh(diag, tmp_path, capsys):
    d = diag()
    out = tmp_path / "navmesh.nm"
    assert cli.main([str(out), "-c", "-k", "--workers", "2"]) == 0
    d.join(5)
    assert d.quit and not d.overlapped
    assert d.boxes[2, 1] == [100, 50, 150, 100]
    nm = NavMesh.open(out)
    assert (nm.width, nm.depth) == (N, N)
    for i in range(N * N):
        t = nm.tile_at_index(i)
        assert len(t.obstacles) == 1 and len(t.offmesh) >= 5
        assert set(t.offmesh["user"]) == {3}
        assert not (t.polys["flags"] & 0x8000).any()
    assert "MB in" in capsys.readouterr().out


def test_waits_until_the_mission_has_loaded(diag):
    diag(loading=3)
    with DataServer() as s:
        assert s.wait_for_world(poll=.01).width == N


def test_reconnects_when_the_old_connection_is_dead(diag):
    diag(silent=True)
    with DataServer() as s:
        assert s.wait_for_world(poll=.01, silence=.2).width == N


def test_world_without_navmesh_class_is_reported(diag):
    diag(loading=10**6)
    with DataServer() as s, pytest.raises(ServerError, match="class Navmesh"):
        s.wait_for_world(timeout=.1, poll=.01)


def test_other_version_is_refused(diag, tmp_path, capsys):
    diag(version=VERSION + 1)
    assert cli.main([str(tmp_path / "x.nm")]) == 2
    assert "version" in capsys.readouterr().err


def test_lost_connection_leaves_no_file(diag, tmp_path, capsys):
    diag(drop_after=3)
    out = tmp_path / "x.nm"
    assert cli.main([str(out), "--workers", "2"]) == 2
    assert not out.exists() and "disconnected" in capsys.readouterr().err


def test_missing_server():
    s = socket.create_server(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(ServerError):
        DataServer(port=port)
