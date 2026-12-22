"""`entheoloom isf`: list and check the library's ISF shaders, and add the free starter set.

    entheoloom isf [list]            what is in the library's isf folder, and the reason for each file that cannot be used
    entheoloom isf check [FILE ...]  try them out: does it compile, does it draw, what does a frame cost
    entheoloom isf starter           copy the bundled free shaders (MIT, by Vidvox and others) into the library
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from . import isf as _isf

STARTER = Path(__file__).resolve().parent / "isf_starter"


def install_starter(library, only=None, force=False):
    """Copy the bundled shaders into <library>/isf/starter. (copied, already there, names not in the set)."""
    to = Path(library) / _isf.FOLDER / "starter"
    have = {p.stem.lower(): p for p in sorted(STARTER.glob("*.fs"))}
    want = [w.strip().lower() for w in only] if only else list(have)
    done, there = [], []
    for w in want:
        src = have.get(w)
        if src is None:
            continue
        for p in (src, src.with_suffix(".vs")):
            if not p.is_file():
                continue
            q = to / p.name
            if q.exists() and not force:
                if p is src:
                    there.append(p.stem)
                continue
            to.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
            if p is src:
                done.append(p.stem)
    if done:
        for note in ("LICENSE.txt", "CREDITS.md"):              # the licence asks to travel with the files
            shutil.copyfile(STARTER / note, to / note)
    return done, there, [w for w in want if w not in have]


def rows(folder, files=(), runner=None):
    """One dict a file: {file, name, kind, controls, credit, ok, reason?} and, with a runner, what the check found."""
    good, bad = _isf.scan(folder)
    pick = lambda rel: not files or any(f.lower() in (rel.lower(), Path(rel).stem.lower(), Path(rel).name.lower()) for f in files)   # noqa: E731
    out = [dict(file=b["file"], name=b["name"], kind="?", ok=False, reason=b["reason"]) for b in bad if pick(b["file"])]
    for s in good:
        rel = s.path.relative_to(folder).as_posix()
        if not pick(rel):
            continue
        r = dict(file=rel, name=s.name, kind=s.kind, controls=len(s.params), credit=s.credit, ok=True)
        if s.kind == "transition":
            r.update(ok=False, reason="ISF transitions are not supported yet")
        elif runner is not None:
            r.update(runner.check(rel))
        out.append(r)
    return sorted(out, key=lambda r: r["file"].lower())


def _parse(argv):
    common = argparse.ArgumentParser(add_help=False)               # these may stand before or after the word
    common.add_argument("--library", required=True, help="the loop library folder (its isf folder holds the shaders)")
    common.add_argument("--json", action="store_true", help="print a list a program can read")
    ap = argparse.ArgumentParser(prog="entheoloom isf", description="ISF shaders (Interactive Shader Format) as effects and generators.",
                                 epilog="Every form also takes --library FOLDER and --json.")
    sub = ap.add_subparsers(dest="what")
    sub.add_parser("list", help="the shaders and the files that cannot be used")
    c = sub.add_parser("check", help="compile and draw each one, and time it")
    c.add_argument("files", nargs="*", help="only these (default: all)")
    s = sub.add_parser("starter", help="copy the bundled free shaders into the library")
    s.add_argument("--only", default="", help="names, separated by commas")
    s.add_argument("--force", action="store_true", help="also replace files that are there already")
    s.add_argument("--list", action="store_true", dest="show", help="only say what is in the set")
    if any(a in ("-h", "--help") for a in argv):
        ap.parse_args(argv)
    o, rest = common.parse_known_args(argv)
    return ap.parse_args(rest, o)


def main(argv=None, runner=None):
    o = _parse(list(sys.argv[1:] if argv is None else argv))
    folder = Path(o.library) / _isf.FOLDER
    if o.what == "starter":
        if o.show:
            for s in _isf.scan(STARTER)[0]:
                print(f"  {s.label:<28} {s.kind:<10} {s.credit}")
            return 0
        done, there, unknown = install_starter(o.library, [x for x in o.only.split(",") if x.strip()], o.force)
        print(f"Added {len(done)} ISF shaders to {folder / 'starter'}" + (f" ({len(there)} already there)" if there else "") + ".")
        for u in unknown:
            print(f"  not in the set: {u}")
        if done:
            print("If Stage is open, press Refresh next to ISF shaders in the Sources tab.")
        return 1 if unknown else 0
    if o.what == "check":
        if runner is None:
            from .isf_check import Runner
            runner = Runner(folder)
        try:
            got = rows(folder, o.files, runner)
        finally:
            runner.close()
    else:
        got = rows(folder)
    if o.json:
        print(json.dumps(dict(folder=str(folder), shaders=got), indent=2))
    elif not got:
        print(f"No ISF shaders in {folder}. Put .fs files there, or run:  entheoloom isf starter")
    else:
        w = max(len(r["file"]) for r in got)
        for r in got:
            note = "" if r["ok"] else "NOT USED: " + r["reason"]
            if r["ok"] and "ms" in r:
                note = f"ok, {r['ms']:.1f} ms a frame at 1280x720" + (", BLANK at its default settings" if r.get("blank") else "")
            elif r["ok"]:
                note = f"{r['controls']} controls" + (f", {r['credit']}" if r["credit"] else "")
            print(f"  {r['file']:<{w}}  {r['kind']:<10}  {note}")
        bad = sum(not r["ok"] for r in got)
        print(f"{len(got)} files, {len(got) - bad} usable" + (f", {bad} not" if bad else "") + ".")
    return 1 if o.what == "check" and (not got or any(not r["ok"] for r in got)) else 0
