"""Installs, runs, updates and removes a finished EntheoLoom-Setup.exe, the way a person would, and checks each step.

    python try_setup.py SETUP.exe --shots FOLDER [--mesa FOLDER]

For GitHub Actions: it installs programs, downloads some starter loops and deletes user data, so NEVER run it on a
computer somebody uses (it refuses unless CI=true). It needs no checkout: only the setup file and this script. The
test itself uses pillow and playwright. `--mesa` is Mesa's software OpenGL: a build machine has no graphics card, so
without it only the friendly refusal can be seen. It is put beside python.exe for the test and is not in the setup file.
"""
import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import winreg
from ctypes import wintypes
from pathlib import Path

LOCAL = Path(os.environ["LOCALAPPDATA"])
APP, DATA = LOCAL / "Programs" / "EntheoLoom", LOCAL / "EntheoLoom"
PY, PYW = APP / "python" / "python.exe", APP / "python" / "pythonw.exe"
MENU = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/EntheoLoom"
DESK = Path(os.environ["USERPROFILE"]) / "Desktop" / "EntheoLoom.lnk"
UNINSTALL = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
SYSTEM = os.environ["SystemRoot"]
MESA = ("opengl32.dll", "libgallium_wgl.dll")
RESULTS = []
user32 = ctypes.WinDLL("user32")
user32.FindWindowW.restype = user32.GetDlgItem.restype = wintypes.HWND
user32.GetDlgItem.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND] + [ctypes.c_int] * 4 + [wintypes.UINT]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]


def clean_env():
    """What a PC without Python, git and ffmpeg has."""
    drop = ("PYTHON", "PIP", "FFMPEG", "GITHUB_", "RUNNER_", "ACTIONS_")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(drop)}
    env["PATH"] = os.pathsep.join([SYSTEM + r"\System32", SYSTEM, SYSTEM + r"\System32\Wbem", SYSTEM + r"\System32\WindowsPowerShell\v1.0"])
    env["ENTHEOLOOM_NO_DIALOGS"] = "1"
    if (APP / "python" / MESA[0]).is_file():
        env["PATH"] = str(APP / "python") + os.pathsep + env["PATH"]     # PyOpenGL looks for opengl32.dll on the PATH, before System32
    env["GALLIUM_DRIVER"] = "llvmpipe"                                   # Mesa: draw on the processor, not through Direct3D
    return env


def check(what, ok, detail=""):
    RESULTS.append((bool(ok), what, str(detail)[:300]))
    print(f"{'ok  ' if ok else 'FAIL'}  {what}  {str(detail)[:600]}", flush=True)
    return bool(ok)


def run(args, timeout=600, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, env=clean_env(), **kw)


def ours(*args):
    return run([APP / "entheoloom.cmd", *args])


def launcher(*args, timeout=90):
    """What the Start menu entries run, waiting for its exit code."""
    return run([PYW, "-I", "-m", "entheoloom.launcher", *args], timeout=timeout, cwd=str(APP / "app"))


def setup(exe, log, *more):
    t = time.time()
    r = run([exe, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", f"/LOG={log}", *more], timeout=1200)
    return r.returncode, time.time() - t


def uninstaller():
    return next(iter(sorted(APP.glob("unins*.exe"))), None)


def registered(root):
    """True when Windows' list of programs under that root (this user, or the whole machine) names EntheoLoom."""
    try:
        with winreg.OpenKey(root, UNINSTALL) as k:
            for i in range(winreg.QueryInfoKey(k)[0]):
                with winreg.OpenKey(k, winreg.EnumKey(k, i)) as e:
                    try:
                        if winreg.QueryValueEx(e, "DisplayName")[0] == "EntheoLoom":
                            return True
                    except OSError:
                        pass
    except OSError:
        pass
    return False


def user_environment():
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        return {n: v for n, v, _ in (winreg.EnumValue(k, i) for i in range(winreg.QueryInfoKey(k)[1]))}


def graphics_choice(value=None):
    """What Windows is told about which graphics chip our python.exe gets, or None. `value` sets it, as Windows Settings does."""
    key = r"Software\Microsoft\DirectX\UserGpuPreferences"
    try:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_READ | winreg.KEY_WRITE) as k:
            if value:
                winreg.SetValueEx(k, str(PY), 0, winreg.REG_SZ, value)
            return winreg.QueryValueEx(k, str(PY))[0]
    except OSError:
        return None


def windows():
    """[(handle, title, class)] of the visible windows."""
    out = []
    kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(h, _):
        if user32.IsWindowVisible(h):
            t, c = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(300)
            user32.GetWindowTextW(h, t, 300)
            user32.GetClassNameW(h, c, 300)
            out.append((h, t.value, c.value))
        return True
    user32.EnumWindows(kind(each), 0)
    return out


def rect_of(title):
    h, r = user32.FindWindowW(None, title), wintypes.RECT()
    return (r.left, r.top, r.right, r.bottom) if h and user32.GetWindowRect(h, ctypes.byref(r)) else None


def grab(folder, name):
    """A picture of the whole desktop."""
    try:
        from PIL import ImageGrab
        im = ImageGrab.grab(all_screens=True).convert("RGB")
        im.save(folder / f"{name}.png")
        return im
    except Exception as ex:                                            # noqa: BLE001  a picture is evidence, not a check
        print(f"      no picture {name}: {ex}")
        return None


def note():
    try:
        return json.loads((DATA / "state" / "entheoloom.run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def stage_log(n=2500):
    try:
        return (DATA / "logs" / "stage.log").read_text(encoding="utf-8", errors="replace")[-n:]
    except OSError:
        return "(no log)"


def wait(fn, secs, every=0.5):
    end = time.time() + secs
    while time.time() < end:
        v = fn()
        if v:
            return v
        time.sleep(every)
    return fn()


def api(url, path, body=None):
    base, token = url.split("/?k=")
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), method="GET" if body is None else "POST",
                                 headers={"X-Token": token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def open_from_menu():
    """The Start menu entry itself, opened by Windows."""
    subprocess.Popen(["cmd", "/c", "start", "", str(MENU / "EntheoLoom.lnk")], env=clean_env(), creationflags=0x08000000)


def started(secs=480):
    return wait(lambda: note().get("url"), secs)


def stopped(secs=40):
    return wait(lambda: not note(), secs)


def digest(folder):
    """{file: SHA-256} of the person's files (not the logs)."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*"))
            if p.is_file() and p.relative_to(folder).parts[0] != "logs"}


def answer(title, button, secs=90):
    """Presses a message box's button (1 OK, 6 Yes, 7 No) when the box appears. A thread; its result list fills then."""
    seen = []

    def look():
        end = time.time() + secs
        while time.time() < end:
            for h, t, c in windows():
                b = user32.GetDlgItem(h, button) if c == "#32770" and title in t else None
                if b:
                    time.sleep(1.0)
                    user32.PostMessageW(h, 0x0111, button, 0)           # WM_COMMAND
                    seen.append(t)
                    return
            time.sleep(0.25)
    threading.Thread(target=look, daemon=True).start()
    return seen


def put_mesa(folder):
    for n in MESA:
        shutil.copyfile(Path(folder) / n, APP / "python" / n)


def doctor():
    r = ours("doctor", "--json")
    try:
        return r.returncode, {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    except (ValueError, KeyError):
        print(r.stdout, r.stderr)
        return r.returncode, {}


# ------------------------------------------------------------------ the parts of the evening

def install(exe, shots):
    print("\n--- install")
    before = user_environment()
    code, secs = setup(exe, shots / "setup-1.log")
    check("the silent install ends well", code == 0, f"exit {code}, {secs:.0f} s")
    size = sum(p.stat().st_size for p in APP.rglob("*") if p.is_file()) / 1e6
    check("it is in the user's own programs folder", PY.is_file(), f"{size:.0f} MB on disk")
    names = ("EntheoLoom", "Close EntheoLoom", "EntheoLoom files", "Check this computer for EntheoLoom")
    check("Start menu and desktop entries are there", all((MENU / f"{n}.lnk").exists() for n in names) and DESK.exists())
    check("it is registered for this user only", registered(winreg.HKEY_CURRENT_USER) and not registered(winreg.HKEY_LOCAL_MACHINE))
    check("the user's PATH and environment are as before", user_environment() == before)
    check("Windows is asked for the faster graphics chip, for this program only", graphics_choice() == "GpuPreference=2;", graphics_choice())
    lic = APP / "licences"
    check("the licence texts are there", (lic / "ffmpeg" / "LICENSE.txt").is_file() and (lic / "EntheoLoom-LICENSE.txt").is_file(),
          ", ".join(sorted(p.name for p in lic.iterdir())))


def without_graphics():
    print("\n--- doctor, on a machine without a graphics card")
    print(ours("doctor").stdout)
    _code, rows = doctor()
    bad = [n for n, c in rows.items() if not c["ok"] and c["need"] == "required"]
    check("doctor misses nothing but OpenGL", rows and bad in ([], ["OpenGL 3.3"]), bad or "nothing missing")
    ff = rows.get("ffmpeg with Hap", {})
    check("the ffmpeg it uses is the bundled one, with Hap", ff.get("ok") and str(APP).lower() in ff["detail"].lower(), ff.get("detail"))
    r = run([PY, "-c", "import moderngl, glfw, numpy, PIL.Image, snappy, OpenGL.GL, soundcard, mido, rtmidi, link, SpoutGL, cv2, sys; print(sys.version)"])
    check("every bundled package loads", r.returncode == 0, (r.stdout + r.stderr).strip()[-300:])
    r = run([PY, "-c", "import numpy; from stage.livehands import model, track; f = model.find(); t = track.Tracker(model.read(f)); "
             "print(f.name, f.stat().st_size, t.see(numpy.zeros((480, 640, 3), numpy.uint8)))"])
    check("Live hands has its model and runs it, with no further step", r.returncode == 0 and "hand_landmarker.task 7819105 []" in r.stdout, (r.stdout + r.stderr).strip()[-300:])
    check("the hand model's licence is there", (APP / "licences" / "hand-landmarker" / "LICENSE.txt").is_file())
    stray = [p.name for p in APP.rglob("*.dll") if any(w in p.name.lower() for w in ("avcodec", "videoio_ffmpeg", "x265")) and p.parent != APP / "ffmpeg" / "bin"]
    check("there is one ffmpeg and no other copy of it", not stray, stray)
    gl = bool(rows.get("OpenGL 3.3", {}).get("ok"))
    if not gl:
        r = launcher(timeout=300)
        log = DATA / "logs" / "launcher.log"
        said = log.read_text(encoding="utf-8") if log.exists() else ""
        check("without OpenGL the person gets a plain sentence about the graphics driver", r.returncode == 1 and "graphics driver" in said, said[:200])
        print(stage_log(800))
        shutil.rmtree(DATA / "state", ignore_errors=True)                # that try was not the first run
    return gl


def import_a_video(shots):
    print("\n--- a video becomes a loop (bundled ffmpeg)")
    vid = shots / "in.mp4"
    pics = b"".join(bytes((x * 3 + i * 4) % 256 if c == 0 else (y * 2 + i * (c + 1)) % 256 for y in range(90) for x in range(160) for c in range(3))
                    for i in range(90))
    subprocess.run([str(APP / "ffmpeg" / "bin" / "ffmpeg.exe"), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x90", "-r", "15", "-i", "-",
                    "-vf", "scale=640:360", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid)], input=pics, env=clean_env(), check=True)
    r = ours("import", vid, "--bpm", "120", "--beats", "4", "--name", "colour bars", "--max-clips", "1")
    clips = json.loads(ours("library", "--json").stdout or "{}").get("clips", [])
    check("import works from an ordinary video", r.returncode == 0 and clips, [c["name"] for c in clips] or (r.stdout + r.stderr)[-300:])
    vid.unlink(missing_ok=True)
    shutil.rmtree(DATA / "library" / "clips", ignore_errors=True)        # empty again for the first steps


def first_steps(url, shots):
    """The first steps screen in a real browser, against the installed program and the real starter pack."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="msedge")
        page = b.new_page(viewport=dict(width=1280, height=800))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        card = page.locator(".wl")

        def click(name):
            card.get_by_role("button", name=name, exact=True).click()

        def has(words, secs):
            page.wait_for_function("(w) => { const e = document.querySelector('.wl'); return e && e.innerText.includes(w); }", arg=words, timeout=secs * 1000)

        def shot(name):
            page.screenshot(path=str(shots / f"{name}.png"))
        page.goto(url)
        page.wait_for_selector(".wl", timeout=60000)
        has("screen", 20)
        page.wait_for_timeout(800)
        shot("run-1-screen")
        check("the first steps open by themselves on a new installation", "1 OF 3" in card.inner_text().upper(), card.inner_text()[:200].replace("\n", " / "))
        click("Next")
        has("free loops", 60)
        shot("run-2-offer")
        check("the real starter pack is offered with its size", "GB to download" in card.inner_text(), card.inner_text()[60:300].replace("\n", " / "))
        click("Download the loops")
        has("enough to start with", 300)
        shot("run-2-running")
        click("Cancel the download")
        has("Download stopped", 60)
        shot("run-2-stopped")
        n = len(list((DATA / "library" / "clips").iterdir()))
        check("real loops arrived and the download stopped when asked", n >= 4 and not list((DATA / "library").glob(".starter-*")), f"{n} loops")
        click("Next")
        has("Play some music", 10)
        click("Play a show")
        has("Playing.", 30)
        page.wait_for_timeout(1000)
        shot("run-3-playing")
        click("Done")
        page.wait_for_timeout(25000)
        shot("run-4-panel")
        check("the panel ran without a script error", not errors, errors)
        b.close()


def picture_moves(shots):
    """The output window shows more than one colour, and it changes."""
    h = user32.FindWindowW(None, "Stage output")
    if not h:
        return False, "no window"
    user32.SetWindowPos(h, -1, 0, 0, 0, 0, 0x13)                         # in front; same place, same size, no focus
    time.sleep(1.0)
    r, a = rect_of("Stage output"), grab(shots, "desktop-playing")
    time.sleep(2.5)
    b = grab(shots, "desktop-playing-later")
    if a is None or b is None:
        return False, "no picture of the desktop"
    from PIL import ImageChops, ImageStat
    box = (max(r[0], 0) + 12, max(r[1], 0) + 45, min(r[2], a.width) - 12, min(r[3], a.height) - 60)
    pa, pb = a.crop(box), b.crop(box)
    spread, moved = sum(ImageStat.Stat(pa).stddev) / 3, sum(ImageStat.Stat(ImageChops.difference(pa, pb)).mean) / 3
    return spread > 4 and moved > 0.3, f"spread {spread:.1f}, movement {moved:.2f}, window {r}"


def play(shots):
    print("\n--- first start, from the Start menu (software OpenGL: slow, but the real program)")
    before = {w[0] for w in windows()}                                   # the build machine's own agent has a console open
    open_from_menu()
    url = started()
    if not check("it starts and has a panel", url, "" if url else stage_log(600)):
        return
    time.sleep(4)
    consoles = [w[1:] for w in windows() if w[0] not in before and w[2] in ("ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS")]
    check("no console window is left on the screen", not consoles, consoles or [w[1] for w in windows() if w[1] and w[0] not in before])
    check("the picture has its window", rect_of("Stage output"), rect_of("Stage output"))
    grab(shots, "desktop-started")
    try:
        first_steps(url, shots)
    except Exception as ex:                                              # noqa: BLE001
        check("the first steps can be walked through", False, ex)
    ok, detail = picture_moves(shots)
    check("a show is playing: the picture is there and moves", ok, detail)

    home = rect_of("Stage output")
    api(url, "/api/cmd", [dict(cmd="output_place", op="try", display=0)])
    time.sleep(2)
    d = api(url, "/api/live")["outputs"]["place"]["displays"][0]
    whole = (d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"])
    check("a tried screen is filled", wait(lambda: rect_of("Stage output") == whole, 10), f"{rect_of('Stage output')} of {whole}")
    grab(shots, "desktop-full-screen")
    check("and given back by itself when nobody keeps it", wait(lambda: rect_of("Stage output") == home, 45), f"{rect_of('Stage output')}, before {home}")
    api(url, "/api/cmd", [dict(cmd="output_place", op="identify")])
    time.sleep(3.0)
    grab(shots, "desktop-numbers")
    check("the number window appears", rect_of("Screen 1"), rect_of("Screen 1"))

    r = launcher()
    check("a second double-click opens the panel, not a second program", r.returncode == 0 and note().get("url") == url, f"exit {r.returncode}")
    api(url, "/api/cmd", [dict(cmd="show_save", name="my first show")])
    time.sleep(2)
    r = launcher("--stop")
    check("the Close entry closes it", r.returncode == 0 and stopped(), f"exit {r.returncode}")
    print(stage_log())


def update(exe, shots, gl, mesa):
    print("\n--- update over it")
    mine = DATA / "library" / "clips" / "mine"
    mine.mkdir(parents=True, exist_ok=True)
    (mine / "note.txt").write_text("a loop of my own")
    (DATA / "state").mkdir(exist_ok=True)
    old = APP / "app" / "stage" / "left_over.py"
    old.write_text("raise SystemExit('old code')")
    if gl:
        open_from_menu()
        check("it plays while the update starts", started(), "" if note() else stage_log(600))
        time.sleep(3)
    loops = digest(DATA / "library" / "clips")
    code, secs = setup(exe, shots / "setup-2.log")
    check("the update ends well", code == 0, f"exit {code}, {secs:.0f} s")
    check("the running show was closed first", not note(), note())
    setup(exe, shots / "setup-2b.log", "/MERGETASKS=!fastgraphics")
    check("unticked, the graphics choice is taken back", graphics_choice() is None, graphics_choice())
    graphics_choice("GpuPreference=1;")
    setup(exe, shots / "setup-2c.log", "/MERGETASKS=fastgraphics")
    check("a choice made in Windows Settings is left alone", graphics_choice() == "GpuPreference=1;", graphics_choice())
    check("old program files are gone", not old.exists() and not (APP / "python" / "opengl32.dll").exists())
    check("the person's loops are unchanged", loops and digest(DATA / "library" / "clips") == loops, f"{len(loops)} files")
    if not gl:
        return
    shows = [p.name for p in (DATA / "state" / "shows").glob("*")] if (DATA / "state" / "shows").is_dir() else []
    check("the saved show is still there", shows, shows)
    if mesa:
        put_mesa(mesa)
    open_from_menu()
    url = started()
    check("it starts after the update and does not show the first steps again", url and api(url, "/api/welcome")["pending"] is False)
    r = launcher("--stop")
    check("and closes again", r.returncode == 0 and stopped())


def uninstall_silently():
    print("\n--- uninstall")
    kept = digest(DATA)
    run([uninstaller(), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
    gone = wait(lambda: not APP.exists(), 90)
    check("the program folder is gone", gone, [str(p) for p in APP.rglob("*")][:8] if APP.exists() else "")
    check("the graphics choice is gone", graphics_choice() is None, graphics_choice())
    check("its entries are gone", not MENU.exists() and not DESK.exists() and not registered(winreg.HKEY_CURRENT_USER))
    check("the person's files are all there, unchanged", kept and digest(DATA) == kept, f"{len(kept)} files")


def uninstall_by_hand(exe, shots):
    for button, word in ((7, "No"), (6, "Yes")):
        print(f"\n--- uninstall by hand, answering {word}")
        setup(exe, shots / "setup-3.log")
        files = digest(DATA)
        first = answer("Uninstall", 6)                                   # "are you sure you want to remove EntheoLoom?"
        p = subprocess.Popen([str(uninstaller()), "/NORESTART"], env=clean_env())
        check("Windows' own question comes first", wait(lambda: first, 60), first)
        wait(lambda: not PY.exists(), 120)
        time.sleep(3)
        grab(shots, f"uninstall-question-{word.lower()}")
        second = answer("Uninstall", button)
        check("then the question about the person's files", wait(lambda: second, 60), second)
        time.sleep(4)
        answer("Uninstall", 1, 20)                                       # "was successfully removed"
        time.sleep(5)
        now = digest(DATA) if DATA.exists() else None
        check(f"{word} {'keeps' if word == 'No' else 'deletes'} the person's files", now == files and files if word == "No" else now is None,
              f"{len(files)} files before, {len(now) if now else 0} after")
        if p.poll() is None:
            p.kill()


def finish(shots):
    good = sum(r[0] for r in RESULTS)
    lines = [f"| {'ok' if ok else '**FAILED**'} | {what} | {d.replace('|', '/').replace(chr(10), ' ')} |" for ok, what, d in RESULTS]
    table = "\n".join([f"### EntheoLoom setup file: {good} of {len(RESULTS)} checks passed", "", "| | check | detail |", "|---|---|---|", *lines, ""])
    (shots / "results.md").write_text(table, encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(table)
    print(f"\n{good} of {len(RESULTS)} checks passed")
    return 0 if good == len(RESULTS) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("setup")
    ap.add_argument("--shots", required=True)
    ap.add_argument("--mesa")
    a = ap.parse_args()
    if os.environ.get("CI") != "true":
        raise SystemExit("this installs, runs and deletes things: it is for a throwaway build machine only")
    exe, shots = Path(a.setup).resolve(), Path(a.shots).resolve()
    shots.mkdir(parents=True, exist_ok=True)
    try:
        check("nothing of EntheoLoom is on this machine yet", not APP.exists() and not DATA.exists())
        install(exe, shots)
        gl = without_graphics()
        import_a_video(shots)
        if a.mesa and not gl:
            put_mesa(a.mesa)
            code, rows = doctor()
            gl = check("with Mesa's software OpenGL doctor is content", code == 0, rows.get("OpenGL 3.3", {}).get("detail"))
        if gl:
            play(shots)
        else:
            print("      this machine has no OpenGL 3.3: Stage itself was not started")
        update(exe, shots, gl, a.mesa)
        uninstall_silently()
        uninstall_by_hand(exe, shots)
    except Exception as ex:                                              # noqa: BLE001  the table so far is still worth having
        import traceback
        traceback.print_exc()
        check("the trial ran to its end", False, f"{type(ex).__name__}: {ex}")
    return finish(shots)


if __name__ == "__main__":
    sys.exit(main())
