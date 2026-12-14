"""Build Sculta scenes into .glb models for EntheoLoom, check them, and install them into a library.

    python -m shape_forge.build                      # build every scenes/*.sculta into out/, with previews, and check
    python -m shape_forge.build city_street          # one scene
    python -m shape_forge.build --install LIBRARY    # also copy the checked models into LIBRARY/models

Sculta (GPL-3.0) is a separate program, pinned in package.json and run through Node; nothing of it is copied into
the models it makes.
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCULTA = ROOT / "node_modules" / "sculta-3d" / "bin" / "sculta.mjs"
RUNNER = ROOT / "tools" / "sculta_run.mjs"        # Sculta's own engine; also reads the files load() names
SCENES = ROOT / "scenes"
OUT = ROOT / "out"


class BuildError(RuntimeError):
    pass


def node():
    exe = shutil.which("node")
    if not exe:
        raise BuildError("Node.js is not installed (Sculta runs through Node: https://nodejs.org)")
    if not SCULTA.exists():
        raise BuildError("Sculta is not installed here: run `npm ci` in the shape-forge folder")
    return exe


def hint_for(message):
    """A next step for Sculta errors a scan typically hits, or ""."""
    if re.search(r"non-manifold|WT=false|\bB=[1-9]", message):
        return ("hint: a scanned or imported mesh is usually open or self-intersecting; heal it with "
                "`| remesh(voxel_size=...)` right after load(), and again after cuts and adds")
    return ""


def run_sculta(src, out, render=None, timeout=300):
    """Evaluate a Sculta-Pipe script strictly into `out` (.glb) with every named part and its own materials;
    optionally a 4-view preview PNG. Files named in load("...") are read relative to the shape-forge folder.
    Raises BuildError."""
    cmd = [node(), str(RUNNER), "--out", str(Path(out).resolve())]
    if render:
        cmd += ["--render", str(Path(render).resolve())]
    cmd.append(str(Path(src).resolve()))
    Path(out).unlink(missing_ok=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                       cwd=str(ROOT))
    if r.returncode != 0 or not Path(out).exists():
        msg = (r.stderr or r.stdout)[-2000:]
        hint = hint_for(msg)
        raise BuildError(f"sculta failed on {Path(src).name} (exit {r.returncode}):\n{msg}" + (f"\n{hint}" if hint else ""))
    return r.stdout


def build(names=None, install=None, previews=True):
    from .check import check_model
    from .scene import read_header

    OUT.mkdir(exist_ok=True)
    srcs = sorted(SCENES.glob("*.sculta"))
    if names:
        srcs = [s for s in srcs if s.stem in set(names)]
        missing = set(names) - {s.stem for s in srcs}
        if missing:
            raise BuildError(f"no scene named {', '.join(sorted(missing))} in {SCENES}")
    results = []
    for src in srcs:
        out = OUT / f"{src.stem}.glb"
        run_sculta(src, out, render=OUT / f"{src.stem}.png" if previews else None)
        report = check_model(out, read_header(src))
        results.append((src.stem, report))
        print(f"{src.stem}: {report.summary()}")
    bad = [n for n, r in results if not r.ok]
    if bad:
        raise BuildError(f"failed the checks: {', '.join(bad)}")
    if install:
        dest = Path(install) / "models"
        dest.mkdir(parents=True, exist_ok=True)
        for name, _ in results:
            shutil.copy2(OUT / f"{name}.glb", dest / f"{name}.glb")
        print(f"installed {len(results)} model(s) into {dest}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="scene names (default: all)")
    ap.add_argument("--install", metavar="LIBRARY", help="copy checked models into LIBRARY/models")
    ap.add_argument("--no-previews", action="store_true")
    a = ap.parse_args(argv)
    try:
        build(a.names, a.install, previews=not a.no_previews)
    except BuildError as ex:
        print(ex, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
