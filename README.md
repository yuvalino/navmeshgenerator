# navmeshgenerator (offline)

The `master` branch has a version that takes its geometry from DayZDiag. Use that one for a navmesh to ship: it is more exact.
This one needs no game.

Generates DayZ `navmesh.nm` files in Python, straight from a world file and extracted game data. Most tiles come out
identical to the ones that ship with the game.

## Install

Needs Python 3.10+ and [pyarma](https://github.com/yuvalino/pyarma) next to this folder.

```
uv venv --python 3.12
uv pip install -e ../pyarma -e .[dev]
```

## Use

```
navmeshgenerator generate P:\DZ\worlds\enoch\world\enoch.wrp --config P:\DZ\worlds\enoch\world\config.cpp -o navmesh.nm
navmeshgenerator info navmesh.nm
navmeshgenerator compare navmesh.nm P:\DZ\worlds\enoch\navmesh\navmesh.nm
```

* The world is a `.wrp`, or a Terrain Builder project folder that pyarma can read.
* `--config` is the config with the world's `class Navmesh`. Another map's config works too (Chernarus' is a good start);
  then set `--seed X Z` to a point on your main land mass.
* `--data` names the game data: a folder or a PBO, repeatable, later ones win. Default `P:\`.
* `--tiles X0 Y0 X1 Y1` builds one block of 50 m tiles, for quick tests.
* `--workers` sets the number of processes (default: CPU count - 4).

The build stops if more than a tenth of the world's models are missing, and lists models it had to skip.

To use the result, point the world's config at it:

```cpp
class Navmesh
{
	navmeshName = "\my\map\navmesh\navmesh.nm";
	filterIsolatedIslandsOnLoad = 1;
	visualiseOffset = 0;
	class GenParams { /* copy from ChernarusPlus, set seedPosition[] */ };
};
```

## Accuracy

Compared with the files Bohemia ships. "Identical" means every mesh vertex of the tile matches to the centimetre.

Random tiles that were not used while writing the program:

| tiles | Livonia identical | Livonia mean F1 | Chernarus identical | Chernarus mean F1 |
|---|---|---|---|---|
| bare terrain (400) | 375 | | 391 | |
| with trees, rocks, fences (120) | 117 | 0.999 | 103 | 0.916 |
| with buildings (120) | 64 | 0.965 | 50 | 0.889 |

F1 is the share of vertices the two meshes have in common. It punishes harmless shifts: most of the poor Chernarus tiles
only sit a few centimetres higher or lower because one more or one fewer distant object set the tile's lowest point.
Reproduce with `tools/compare_tiles.py enoch 120 bld 777` and `tools/compare_terrain.py enoch 400`.

All of Livonia (65,536 tiles) builds in 19 minutes with 22 processes, to 419 MB against Bohemia's 430 MB. In every seventh
tile of that build, 82.7 % were identical, with a mean F1 of 0.98. (That was before two
fixes to door numbering and region growing; the table above is newer.)

Rebuilding the links of shipped tiles gives the same links, apart from 8 in 72,000. The records that tie door polygons to
buildings are the same in 97 % of tiles that have doors. No generated file has been loaded in the game yet.

## Not done

* `class Navmesh` of buildings (`HideParts`, `TransformParts`, `generateWith*`), which only Nasdara's houses use: they get
  the default treatment. `WallWithHole` and `RockBase` objects are not told apart either.
* Ladders. The shipped Livonia, Chernarus and Sakhal files contain none either.
* Door polygons are all written as enabled.
* Terrain beyond the map edge repeats the edge instead of being synthesised, so the outermost tiles can differ by a few cm.

## Tests

`pytest` runs in seconds. Tests against shipped tiles need extracted Livonia data on `P:` and are skipped without it.
`tools/` holds the comparison scripts used during development.

## License

[MIT](LICENSE)
