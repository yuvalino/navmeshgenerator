"""Starts DayZDiag as a data server, out of the user's way.

The game's frame rate limits the speed.  It runs slowly in the background, and grabs the mouse in front.  The vwin package makes it believe that it is in front while the real
pointer and focus stay untouched.  vwin loads a DLL into the process: that is fine for DayZDiag, which runs without
BattlEye, and must never be done to the normal game, hence the fixed file name.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

EXE = "DayZDiag_x64.exe"

#: a small window without vsync: rendering is only overhead here
VIDEO = """language="English";
adapter=-1;
Resolution_Bpp=32;
WinX=0;
WinY=0;
WindowWidth=640;
WindowHeight=480;
Windowed=1;
MSAA=0;
PostFX=0;
VSync=0;
FXAO=0;
AToC=0;
AnisoFilter=0;
TerrainDetail=0;
FXAA=0;
"""


#: An empty mission: no economy, loot, infected or player to load, to simulate, or to end up in the navmesh.
MISSION = """void main() {}

class NavmeshMission : Mission
{
	private float m_Time;
	private bool m_Ready;

	override void OnUpdate(float timeslice)
	{
		super.OnUpdate(timeslice);
		m_Time += timeslice;
		if (m_Ready || m_Time < 1)
			return;
		m_Ready = true;
		FileHandle f = OpenFile("$profile:navmesh_ready", FileMode.WRITE);
		FPrintln(f, "ready");
		CloseFile(f);
	}
}

Mission CreateCustomMission(string path)
{
	return new NavmeshMission();
}
"""


class GameError(RuntimeError):
    pass


def steam_folders() -> list[Path]:
    """Where Steam itself is installed, according to the registry."""
    import winreg
    out = []
    for root, key, name in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")):
        try:
            with winreg.OpenKey(root, key) as k:
                out.append(Path(winreg.QueryValueEx(k, name)[0]))
        except OSError:
            pass
    return out


def find_game() -> Path:
    """DayZ's folder, in whichever Steam library and on whichever drive it is."""
    libraries = []
    for steam in steam_folders():
        libraries.append(steam)
        try:
            text = (steam / "steamapps" / "libraryfolders.vdf").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        libraries += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', text)]
    for lib in libraries:
        folder = lib / "steamapps" / "common" / "DayZ"
        if (folder / EXE).is_file():
            return folder
    raise GameError(f"{EXE} is in none of the Steam libraries; name DayZ's folder with --game")


class Game:
    """A DayZDiag of our own with nothing but a world; terminated on exit."""

    def __init__(self, world: str, folder=None, mods=(), log=print):
        folder = Path(folder) if folder else find_game()
        exe = folder / EXE
        if not exe.is_file():
            raise GameError(f"{exe} not found; name the game's folder with --game")
        self.world, self.log = world, log
        self.temp = Path(tempfile.mkdtemp(prefix="navmesh_game_"))
        self.profile = self.temp / "profiles"
        # the game takes the world's name from the end of the mission's
        mission = self.temp / f"navmesh.{world}"
        try:
            mission.mkdir()
            (mission / "init.c").write_text(MISSION)
            user = self.profile / "Users" / os.environ.get("USERNAME", "Survivor")
            user.mkdir(parents=True)
            (user / "DayZ.cfg").write_text(VIDEO)
            args = ["-startNavmeshDataServer", "-window", "-noPause", "-noSplash", f"-profiles={self.profile}", f"-mission={mission}"]
            if mods:
                args.append("-mod=" + ";".join(str(Path(m).resolve()) for m in mods))
            try:
                import vwin
            except ImportError:
                log("vwin is not installed: keep the game window in front, or it slows down to 19 tiles/s")
                self.process = subprocess.Popen([str(exe), *args], cwd=folder)
            else:
                try:
                    self.process = vwin.launch(str(exe), args, allow=[EXE], cwd=str(folder))
                except vwin.VwinError as e:
                    raise GameError(f"could not start the game: {e}") from None
        except BaseException:
            shutil.rmtree(self.temp, ignore_errors=True)
            raise

    @property
    def running(self) -> bool:
        return self.process.poll() is None

    def wait(self, timeout: float = 300.0) -> None:
        """Until the world is up.  The data server must not be contacted earlier: it would never answer again."""
        self.log(f"starting DayZDiag with world {self.world}")
        end = time.time() + timeout
        while not (self.profile / "navmesh_ready").is_file():
            if not self.running:
                raise GameError(f"the game closed while loading {self.world}{self._last_error()}")
            if time.time() > end:
                raise GameError(f"the game did not load {self.world} within {timeout:.0f} s{self._last_error()}")
            time.sleep(0.25)

    def _last_error(self) -> str:
        logs = sorted(self.profile.glob("*.RPT"))
        lines = logs[-1].read_text(errors="replace").splitlines() if logs else []
        bad = [x.strip() for x in lines if "(E)" in x]
        return f"; last error in its log: {bad[-1]}" if bad else ""

    def close(self) -> None:
        # All replies are in by now; terminating is quicker than a shutdown.
        if self.running:
            self.process.kill()
            self.process.wait(30)
        shutil.rmtree(self.temp, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
