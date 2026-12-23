"""Harvesting from inside Stage (stage.bake.job) and putting a set into the grid (engine command `loopset`). No graphics card, no real bake."""
import io
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import loopsets as LS  # noqa: E402
from stage.bake import cli, harvest as H, job as J  # noqa: E402


class Fake:
    def __init__(self, a, **kw):
        self.a, self.kw = a, kw
        self.stdout = io.StringIO("blocks-corner-120-small: 120 pictures, 23 MB, 9 s\nset: blocks-corner-120\n")

    def wait(self):
        return 0

    def poll(self):
        return 0


def ask(**kw):
    return cli.validate_cmd(dict(cmd="bake", op="harvest", scene="blocks-corner", **kw))


def test_it_runs_beside_the_show_and_tells_what_it_made(tmp_path):
    seen, new = [], []
    j = J.HarvestJob(tmp_path, after=lambda: new.append(1), popen=lambda a, **kw: seen.append(Fake(a, **kw)) or seen[-1])
    j.command(ask(bpm=140, beats=8))
    end = time.time() + 5
    while j.state()["active"] and time.time() < end:
        time.sleep(0.01)
    assert j.state()["made"] == ["blocks-corner-120-small"] and not j.state()["failed"] and new
    a = seen[0].a
    assert a[a.index("scene") + 1] == "blocks-corner" and "140.0" in a and str(tmp_path) in a


@pytest.mark.parametrize("bad", [dict(size="huge"), dict(bpm=5), dict(bpm=True), dict(beats=7)])
def test_nonsense_is_refused_before_anything_starts(bad):
    with pytest.raises(ValueError):
        ask(**bad)
    with pytest.raises(ValueError, match="no such scene"):
        cli.validate_cmd(dict(cmd="bake", op="harvest", scene="../x"))


def test_never_in_lean_mode_and_not_during_a_show_unless_told(tmp_path):
    none = lambda *a, **k: pytest.fail("nothing may start")      # noqa: E731
    with pytest.raises(ValueError, match="stronger graphics card"):
        J.HarvestJob(tmp_path, lean=lambda: True, popen=none).command(ask(anyway=True))
    j = J.HarvestJob(tmp_path, busy=lambda: "the Full show is running", popen=none)
    with pytest.raises(ValueError, match="could make the show stutter"):
        j.command(ask())


def test_a_set_goes_into_the_grid_as_ordinary_commands(tmp_path):
    from stage.engine import Engine

    class Quiet:
        def features(self):
            return {k: 0.0 for k in ("level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset", "kick_n", "snare_n", "hat_n", "onset_n")}
    e = Engine(tmp_path / "lib", tmp_path / "state", analyzer=Quiet())
    try:
        LS.write(e.library_root, H.the_set("hands", dict(base="b", accent="a", hands="h")))
        assert [d["id"] for d in e.list_loopsets()] == ["hands-120"] and e.list_loopsets()[0]["missing"] == 3
        got = []
        e.submit, real = (lambda c, source=None, who=None: got.append(c) or len(got)), e.submit
        real.__func__(e, dict(cmd="loopset", id="hands-120"))
        assert [c["cmd"] for c in got].count("slot_from_library") == 3 and got[-1]["cmd"] == "launch_cell" and any(c["cmd"] == "driver_add" for c in got)
        got.clear()
        real.__func__(e, dict(cmd="loopset", id="nope"))
        assert got == [dict(cmd="loopset", steps=0, error="no such set")]
    finally:
        e.close()
