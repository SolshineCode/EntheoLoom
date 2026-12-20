"""Long clips in the sidecar: the optional `kind` and `playback` fields, compatible both ways."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar as sc  # noqa: E402

DOC = Path(__file__).resolve().parents[2] / "loopkit" / "FORMAT.md"


def old_clip(**over):
    d = sc.new_sidecar(video="a.mov", width=64, height=32, fps=30, frames=120, beats=8, codec="hap")
    d.update(over)
    return d


def long_clip(**pb):
    play = dict(mode="loop", protect=True,
                natural_loop=dict(verdict="match", score=1.1, accel=0.9, stall=False, wrap=0.8, crossfade_frames=0))
    play.update(pb)
    return sc.new_sidecar(video="a.mov", width=64, height=32, fps=30, frames=900, beats=60, codec="hap",
                          kind="long", playback=play)


def test_old_sidecar_has_no_kind_and_reads_as_a_beat_loop():
    d = old_clip()
    assert "kind" not in d and "playback" not in d
    assert sc.kind_of(d) == "loop"
    assert sc.playback_of(d) == {"mode": "loop", "protect": False, "natural_loop": None}


def test_long_sidecar_round_trips_and_is_idempotent():
    d = long_clip()
    assert d["kind"] == "long"
    assert d["playback"]["mode"] == "loop" and d["playback"]["protect"] is True
    assert d["playback"]["natural_loop"]["verdict"] == "match"
    assert sc.validate(sc.validate(d)) == d
    assert sc.kind_of(d) == "long"


def test_long_defaults_protect_on():
    d = sc.new_sidecar(video="a.mov", width=64, height=32, fps=30, frames=900, beats=60, codec="hap", kind="long")
    assert sc.playback_of(d)["protect"] is True and sc.playback_of(d)["mode"] == "once_hold"


def test_bad_optional_long_fields_are_dropped_not_fatal():
    d = old_clip(kind="spaghetti", playback={"mode": "sideways", "protect": "yes", "natural_loop": {"verdict": 3}})
    v = sc.validate(d)
    assert "kind" not in v
    assert v["playback"] == {"mode": "loop", "protect": False, "natural_loop": None}
    assert sc.validate(old_clip(playback=7)).get("playback") is None


def test_old_reader_keeps_the_new_fields(tmp_path):
    """An older reader keeps unknown top-level keys unchanged; simulate one by validating with the new fields
    treated as unknown (they are plain JSON) and check they survive a save and load."""
    d = long_clip()
    p = tmp_path / "a.loop.json"
    sc.save(p, d)
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["kind"] == "long" and raw["playback"]["protect"] is True
    for k in ("kind", "playback"):
        assert k not in sc.FIELDS            # not a v1 required field: an old reader's FIELDS list does not change
    assert sc.load(p) == d


def test_format_doc_describes_long_clips():
    text = DOC.read_text(encoding="utf-8")
    assert "## Long clips" in text
    for f in sc.OPTIONAL_FIELDS:
        assert f"`{f}`" in text
    for m in sc.PLAYBACK_MODES:
        assert f"`{m}`" in text
