import pytest

from navmeshgenerator import game
from navmeshgenerator.game import EXE, Game, GameError, find_game


def steam(tmp_path, monkeypatch, *libraries):
    main = tmp_path / "Steam"
    (main / "steamapps").mkdir(parents=True)
    entries = "".join(f'\t"{i}"\n\t{{\n\t\t"path"\t\t"{str(p).replace(chr(92), chr(92) * 2)}"\n\t}}\n' for i, p in enumerate(libraries))
    (main / "steamapps" / "libraryfolders.vdf").write_text('"libraryfolders"\n{\n' + entries + "}\n")
    monkeypatch.setattr(game, "steam_folders", lambda: [main])


def install(library):
    folder = library / "steamapps" / "common" / "DayZ"
    folder.mkdir(parents=True)
    (folder / EXE).touch()
    return folder


def test_finds_the_game_in_another_library(tmp_path, monkeypatch):
    other = tmp_path / "Other drive" / "SteamLibrary"
    steam(tmp_path, monkeypatch, tmp_path / "unplugged", other)
    folder = install(other)
    assert find_game() == folder


def test_game_not_installed(tmp_path, monkeypatch):
    steam(tmp_path, monkeypatch, tmp_path / "Library")
    with pytest.raises(GameError, match="--game"):
        find_game()


def test_wrong_folder_is_reported(tmp_path):
    with pytest.raises(GameError, match="--game"):
        Game("enoch", tmp_path)
