<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/icon.png" />
  <img alt="navmeshgenerator" src="docs/images/icon.png" width="96" height="96" />
</picture>

# navmeshgenerator

**Build DayZ navigation meshes from Python - one command, no clicking.**

Starts the game, reads the world's geometry and writes a `navmesh.nm` that zombies and animals can walk on.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![Platform: Windows x64](https://img.shields.io/badge/platform-Windows%20x64-0078D6.svg)](#install)

[Install](#install) ·
[Use](#use) ·
[Offline version](https://github.com/yuvalino/navmeshgenerator/tree/offline) ·
[vwin](https://github.com/yuvalino/vwin)

</div>

A replacement for `NavMeshGenerator_x64.exe` from DayZ Tools. It gets its geometry from a running `DayZDiag_x64.exe`, and it
takes the same command line. Its output is the same too: for Livonia, 65,333 of its 65,536 tiles (99.7 %) have exactly the
vertices of the navmesh that Bohemia ships, and of 1,000 paths asked from the game 996 are the same with either file.

```
navmeshgenerator navmesh.nm --world enoch
```

That starts DayZDiag with the world, builds the navmesh and closes the game. All of Livonia takes 15 minutes.

## Install

Needs Windows, Python 3.10+, DayZ from Steam, and a running Steam.

```
uv venv --python 3.12
uv pip install -e .[dev]
```

This also installs [vwin](https://github.com/yuvalino/vwin), which lets DayZDiag run at full speed in the background while you
keep your mouse. It loads a DLL into the game, so this program only ever uses it on `DayZDiag_x64.exe`, which has no BattlEye.

## Use

```
navmeshgenerator SAVE_PATH --world NAME [--mod FOLDER]... [--game FOLDER]
navmeshgenerator SAVE_PATH [-c] [-k] [-e N] [-a IP]
```

The first form does everything itself. `NAME` is the class in `CfgWorlds`; load your own map with `--mod`. DayZ is
found through Steam, on any drive; `--game` names another folder. The map's config needs
a `class Navmesh` with `GenParams`: copy the one from ChernarusPlus and set `seedPosition[]` to a point on the main land mass.

The second form works like the DayZ Tools program, with a game that you started with `-startNavmeshDataServer`. **Wait until the mission has
loaded.** A connection made earlier can block the data server until the game is restarted.

| option | |
|---|---|
| `-k`, `--kill` | close the game afterwards |
| `-e N`, `--reconnect N` | connection retries, -1 for no limit |
| `-a IP`, `--server_address IP` | address of the data server |
| `-c`, `--console` | accepted for compatibility |
| `--tiles X0 Y0 X1 Y1` | build only this block of 50 m tiles |
| `--sea-level M` | see below; default 0.6 |
| `--workers N` | processes (default: CPU count - 4); 16 are enough to keep up with the game |
| `--compare FILE` | compare the result with another navmesh |

The data server listens on TCP port 36533 on all network interfaces without a password. Keep it behind your firewall.

## Good to know

* **Sea level.** Ground below 0.6 m counts as deep sea. `--sea-level` changes that.
* **Doors.** All door polygons are written as enabled.
* There is no window, and no `--remote` mode; all processes run on one machine.

The `offline` branch has a version that needs no game at all and reads the world file and models itself; it is less exact.

## Tests

`pytest`. The tests use a stand-in for the game's data server.

## License

[MIT](LICENSE)
