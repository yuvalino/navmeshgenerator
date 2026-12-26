"""Client for the data server in ``DayZDiag_x64.exe -startNavmeshDataServer``.

Always read a reply completely before asking for the next one.
"""
from __future__ import annotations

import socket
import struct
import time
from dataclasses import replace

import numpy as np

from .params import LinkType, Params
from .tile import GROUP_AREA, LADDER, Part, TileGeometry

PORT = 36533
VERSION = 10
QUIT, WORLD, TILE, WORLD_REPLY, TILE_REPLY = 1, 2, 3, 4, 5
AREA_GROUP = {a: g for g, a in GROUP_AREA.items()}


class ServerError(RuntimeError):
    """The data server is missing, went away, or speaks another version."""


class VersionError(ServerError):
    pass


class DataServer:
    def __init__(self, host: str = "127.0.0.1", port: int = PORT, *, retries: int = 0, delay: float = 2.0, log=lambda s: None):
        """Connect; ``retries`` < 0 keeps trying for ever."""
        self.address = host, port
        self.retries, self.delay, self.log = retries, delay, log
        self._connect()

    def _connect(self) -> None:
        n = 0
        while True:
            try:
                self.sock = socket.create_connection(self.address, timeout=5)
                break
            except OSError as e:
                if n == self.retries:
                    raise ServerError(f"no data server at {self.address[0]}:{self.address[1]} ({e})") from None
                if n == 0:
                    self.log(f"waiting for the data server at {self.address[0]}:{self.address[1]}")
                n += 1
                time.sleep(self.delay)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self) -> None:
        self.sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def send(self, kind: int, payload: bytes = b"") -> None:
        try:
            self.sock.sendall(struct.pack("<2I", len(payload) + 4, kind) + payload)
        except OSError as e:
            raise ServerError(f"data server disconnected ({e})") from None

    def _read(self, n: int) -> bytes:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            try:
                k = self.sock.recv_into(view[got:])
            except OSError as e:
                raise ServerError(f"data server disconnected ({e})") from None
            if not k:
                raise ServerError("data server disconnected")
            got += k
        return bytes(buf)

    def receive(self) -> tuple[int, bytes]:
        size, = struct.unpack("<I", self._read(4))
        if size < 4:
            raise ServerError(f"bad message of {size} bytes")
        data = self._read(size)
        return struct.unpack_from("<I", data)[0], data[4:]

    def world(self) -> Params:
        self.send(WORLD)
        kind, data = self.receive()
        if kind != WORLD_REPLY:
            raise ServerError(f"expected world parameters, got message {kind}")
        return parse_world(data)

    def wait_for_world(self, timeout: float = 300.0, poll: float = 1.0, silence: float = 10.0) -> Params:
        """The world's parameters once it has loaded.

        Waits until a world with ``GenParams`` is reported twice the same, and connects again if no answer comes.
        """
        end = time.time() + timeout
        last, told = None, False
        while True:
            self.sock.settimeout(silence)
            try:
                p = self.world()
            except VersionError:
                raise
            except ServerError:
                p = None
            if p is None:
                self.close()
                time.sleep(poll)
                self._connect()
            elif p.links or any(p.seed):
                # the reported sea level moves with the waves
                if last and replace(p, sea_level=0) == replace(last, sea_level=0):
                    self.sock.settimeout(None)
                    return p
                last = p
            elif not told:
                self.log("waiting for the world to load")
                told = True
            if time.time() > end:
                raise ServerError(f"no world with a class Navmesh (with GenParams) in its config after {timeout:.0f} s")
            time.sleep(poll)

    def request_tile(self, x: int, y: int, size: float) -> None:
        """Ask for a tile; the reply comes through :meth:`receive`, before anything else is requested."""
        self.send(TILE, struct.pack("<2I4f", x, y, x * size, y * size, (x + 1) * size, (y + 1) * size))

    def quit(self) -> None:
        """Make the game exit."""
        self.send(QUIT)


def parse_world(data: bytes) -> Params:
    version, = struct.unpack_from("<i", data)
    if version != VERSION:
        raise VersionError(f"the data server has version {version}, this program knows {VERSION}")
    sx, sz, tw, th, nx, nz, sea, deep, error, _, _, islands, *seed = struct.unpack_from("<4f2i3f3I3f", data, 4)
    if tw != th:
        raise ServerError(f"tiles of {tw} x {th} m are not square")
    p = Params(tile=tw, sea_level=sea, deep_water=deep, max_error=error, filter_islands=bool(islands & 0xFF), seed=tuple(seed))
    p.width, p.depth = nx, nz
    p.stand, p.crouch, p.prone, p.diameter, p.max_step, p.max_slope = struct.unpack_from("<6f", data, 64)
    n, = struct.unpack_from("<I", data, 88)
    p.sizes = tuple(struct.unpack_from("<2i2f", data, 92 + 16 * i)[0] for i in range(n))
    at = 92 + 16 * n
    n, = struct.unpack_from("<I", data, at)
    for i in range(n):
        idx, _, _, height, length, dmin, dmax, center, agent, step, radius, flags, area = struct.unpack_from(
            "<I I i 8f H B", data, at + 4 + 52 * i)
        p.links.append(LinkType("", idx, length, height, dmin, dmax, center, agent, step, radius, flags, area))
    return p


def parse_tile(data: bytes) -> tuple[int, int, TileGeometry]:
    x, y, level, groups, *box = struct.unpack_from("<4I6f", data)
    at = 40
    g = TileGeometry(level=level, ymin=box[1], ymax=box[4])
    for _ in range(groups):
        area, parts = struct.unpack_from("<2I", data, at)
        at += 8
        rec = np.frombuffer(data, [("door", "<i4"), ("object", "<u8"), ("start", "<u4")], parts, at)
        at += rec.nbytes
        n, = struct.unpack_from("<I", data, at)
        v = np.frombuffer(data, "<f4", 3 * n, at + 4).reshape(-1, 3)
        at += 4 + v.nbytes
        group = AREA_GROUP.get(area & 0xFF)
        if group is None:
            raise ServerError(f"tile {x},{y}: unknown geometry type {area}")
        if group == LADDER:
            g.ladders = [(v[i], v[i + 1]) for i in range(0, n - 1, 2)]
        elif parts:
            ends = [*rec["start"][1:].tolist(), n]
            g.parts[group] = [Part(v[s:s + (e - s) // 3 * 3].reshape(-1, 3, 3), int(o), int(d))
                              for d, o, s, e in zip(rec["door"], rec["object"], rec["start"].tolist(), ends)]
        else:
            g.tris[group] = v[: n // 3 * 3].reshape(-1, 3, 3)
    return x, y, g
