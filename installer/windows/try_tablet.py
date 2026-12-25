"""Unpacks the tablet zip and uses it as a person would, and checks each step: start, map, slow down, the speed test, nothing left outside.

    python try_tablet.py EntheoLoom-Tablet-X.zip --shots FOLDER --mesa FOLDER

For GitHub Actions only (it refuses unless CI=true). Mesa draws in software there, so this shows that things work, never how fast.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RESULTS = []


def check(name, ok, more=""):
    RESULTS.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'}  {name}{'  ' + str(more) if more != '' else ''}", flush=True)


def digest(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def wait(fn, secs):
    end = time.time() + secs
    while time.time() < end:
        try:
            v = fn()
        except (OSError, ValueError, KeyError):
            v = None
        if v:
            return v
        time.sleep(0.5)
    return None


def api(url, path, body=None):
    base, token = url.split("/?k=")
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers={"X-Token": token, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"{}")


def main():
    if os.environ.get("CI") != "true":
        raise SystemExit("this is for a throw-away build machine only")
    ap = argparse.ArgumentParser()
    ap.add_argument("zip", type=Path)
    ap.add_argument("--shots", type=Path, required=True)
    ap.add_argument("--mesa", type=Path, required=True)
    a = ap.parse_args()
    a.shots.mkdir(parents=True, exist_ok=True)
    local = Path(os.environ["LOCALAPPDATA"])
    # an EntheoLoom that is already there, with things of the person in it
    other = local / "EntheoLoom"
    (other / "library" / "clips" / "mine").mkdir(parents=True, exist_ok=True)
    (other / "library" / "clips" / "mine" / "mine.mov").write_bytes(b"the person's own loop")
    (other / "state").mkdir(exist_ok=True)
    (other / "state" / "settings.json").write_text('{"version": 1}', encoding="utf-8")
    before = digest(other)

    home = Path.cwd() / "a tablet's folder"
    with zipfile.ZipFile(a.zip) as z:
        z.extractall(home)
    top = home / "EntheoLoom-Tablet"
    names = sorted(p.name for p in top.iterdir())
    check("what a person sees after unpacking", names == ["1 Start EntheoLoom.cmd", "2 Start with a phone.cmd", "3 Speed test.cmd", "START HERE.html", "pictures", "program"], names)
    for n in ("opengl32.dll", "libgallium_wgl.dll"):
        shutil.copyfile(a.mesa / n, top / "program" / "python" / n)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "PIP", "GITHUB_", "RUNNER_", "ACTIONS_"))}
    # PyOpenGL looks for OpenGL along PATH: here it must meet Mesa as well, on a real computer it finds the one of Windows
    env.update(PATH=rf"{top}\program\python;{os.environ['SystemRoot']}\System32;{os.environ['SystemRoot']}", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="4")
    mine = top / "my files"

    def start(cmd, *args, log):
        return subprocess.Popen(["cmd", "/c", str(top / cmd), *args], env=env, stdin=subprocess.DEVNULL, stdout=open(a.shots / log, "wb"), stderr=subprocess.STDOUT)

    p = start("1 Start EntheoLoom.cmd", "--no-browser", "--test-tone", "110", log="start.txt")
    url = wait(lambda: json.loads((mine / "state" / "entheoloom.run.json").read_text("utf-8")).get("url"), 240)
    print((a.shots / "start.txt").read_text("utf-8", "replace")[-2500:])
    check("it starts", url)
    if url:
        live = lambda: api(url, "/api/live")                    # noqa: E731
        s = wait(lambda: live() if live().get("lean", {}).get("active") else None, 60) or {}
        check("in Lean Mode for the tablet", s.get("lean", {}).get("preset") == "venue11", s.get("lean", {}).get("preset"))
        lib = api(url, "/api/library?limit=9")
        check("three test loops are there without internet", lib.get("total") == 3, lib.get("total"))
        page(url, a.shots, live)
        wait(lambda: live()["lean"]["mapping"]["level"] >= 1 or live()["lean"]["mapping"].get("fps"), 60)
        m = live()["lean"]["mapping"]
        check("the speed is said in words", m["on"] and "pictures a second" in m["words"], m)
        try:
            api(url, "/api/cmd", [dict(cmd="automap", op="scan", agree=True)])
        except OSError:
            pass
        time.sleep(1.5)
        auto = live()["mapping"]["auto"]
        check("the camera stays locked without the person's yes", auto["permit"]["on"] is False and auto["running"] is None, auto)
        r = subprocess.run([str(top / "program" / "entheoloom.cmd"), "stop"], env=env, capture_output=True, text=True, timeout=120)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            pass
        check("it stops", p.poll() is not None, r.stdout.strip()[-200:])
    if p.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    check("the mapping is saved in its own folder", (mine / "state" / "mapping.json").is_file())

    was = digest(mine)
    report = a.shots.resolve() / "speed-test.txt"
    t = time.time()
    p = start("3 Speed test.cmd", "--no-questions", "--quick", "--out", str(report), log="speed.txt")
    try:
        p.wait(900)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    print((a.shots / "speed.txt").read_text("utf-8", "replace")[-7000:])
    text = report.read_text("utf-8") if report.is_file() else ""
    check("the speed test ends by itself with a text file", "PART 1" in text, f"{time.time() - t:.0f} s")
    check("a mapped stage was really drawn", any("flat" in x and "not measured" not in x for x in text.split("NUMBERS")[0].splitlines()))
    low = text.lower()
    names = [n for n in (os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")) if n]
    check("nothing personal is in it", text and ":\\" not in text and not any(n.lower() in low for n in names))
    check("it left nothing behind", digest(mine) == was and not list(Path(os.environ["TEMP"]).glob("entheoloom_speed_*")))
    check("the EntheoLoom that was there before is untouched", digest(other) == before)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")
    return 0 if all(RESULTS) else 1


def page(url, shots, live):
    """The touch page of the package itself, at the tablet's size, with a finger."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="msedge")
        ctx = b.new_context(viewport=dict(width=1366, height=768), has_touch=True)
        pg = ctx.new_page()
        bad = []
        pg.on("pageerror", lambda e: bad.append(str(e)))
        pg.goto(url + "&phone=1")
        pg.get_by_role("button", name="MAP THE WALL").wait_for(timeout=60000)
        pg.wait_for_timeout(1500)
        pg.screenshot(path=str(shots / "tablet-first-page.png"))
        pg.get_by_role("button", name="MAP THE WALL").tap()
        pg.get_by_role("button", name="+ Four corners").tap()
        ok = wait(lambda: live()["mapping"]["outputs"][0]["surfaces"] == 1, 30)
        pg.wait_for_timeout(2500)
        pg.screenshot(path=str(shots / "tablet-map.png"))
        check("a surface is made by touch", ok and not bad, bad)
        pg.get_by_role("button", name="Done").tap()
        pg.get_by_role("button", name="PLAY A SHOW").tap()
        n = wait(lambda: sum(1 for v in (live()["transport"].get("playing") or {}).values() if v), 90)
        pg.wait_for_timeout(3000)
        pg.screenshot(path=str(shots / "tablet-show.png"))
        loaded = wait(lambda: live()["health"]["cache"]["clips"], 30)
        check("one tap plays a show with the test loops", n and loaded, f"{n} playing, {loaded} in the graphics memory")
        b.close()


if __name__ == "__main__":
    sys.exit(main())
