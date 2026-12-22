"""Key points decide the clip's tempo: replacement of the entered BPM, keeping it, restoring it, the beat map editing and CLI."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar as sc  # noqa: E402
from loopkit import vision as vz  # noqa: E402

FPS, FRAMES = 24, 192              # 8 s


def make_clip(tmp_path, beats=10):
    d = tmp_path / "clips" / "c"
    d.mkdir(parents=True)
    sp = d / "c.loop.json"
    sc.save(sp, sc.new_sidecar(video="c.mov", width=160, height=96, fps=FPS, frames=FRAMES, beats=beats, codec="hap"))
    return sp


def norm(beats_idx, grid=16, backend="local", strength=0.9):
    T = FRAMES / FPS / grid
    evs = [dict(t=round(k * T, 4), frame=int(round(k * T * FPS)), label=f"e{k}", kind="impact", strength=strength, refined=True) for k in beats_idx]
    return dict(backend=backend, model="m", title="t", description="", tags=[], events=evs)


def patch(monkeypatch, n):
    monkeypatch.setattr(vz, "analyze_video", lambda video, backend, bpm, ffmpeg, *a, **k: vz.vision_block(n, bpm, 24.0, 0))
    monkeypatch.setattr(vz, "make_backend", lambda name, model=None, **k: type("B", (), dict(name=name, model="m"))())


def test_key_points_replace_the_entered_bpm_and_keep_the_old_one(tmp_path, monkeypatch):
    sp = make_clip(tmp_path, beats=10)                         # entered: 10 beats in 8 s = 75 BPM
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    blk = vz.annotate_clip(sp, "local", ffmpeg="ff")
    d = sc.load(sp)
    assert d["beats"] == 16 and abs(d["bpm"] - 120.0) < 1e-6 and d["bpm_source"] == "key-points"
    assert d["beats_entered"] == 10 and abs(d["bpm_entered"] - 75.0) < 1e-6
    assert d["beatmap"]["bpm"] == 120.0 and d["beatmap"]["beats"] == 16 and len(d["beatmap"]["points"]) == 6
    assert d["beatmap"]["tempo"]["usable"] is True and d["beatmap"]["confirmed"] is False
    assert blk["bpm"] == 120.0 and blk["beat_events"][0]["snap"] in (1, 2)      # events re-snapped on the new tempo
    assert max(abs(p["residual_ms"]) for p in d["beatmap"]["points"]) < 60


def test_keep_bpm_keeps_the_entered_tempo(tmp_path, monkeypatch):
    sp = make_clip(tmp_path, beats=10)
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    vz.annotate_clip(sp, "local", ffmpeg="ff", keep_bpm=True)
    d = sc.load(sp)
    assert d["beats"] == 10 and "bpm_entered" not in d and d["bpm_source"] == "entered"
    assert d["beatmap"]["bpm"] == 75.0 and "kept" in d["beatmap"]["tempo"]["reason"].lower()
    reason = d["beatmap"]["tempo"]["reason"]
    assert "--" not in reason and reason.startswith("kept your entered tempo"), reason      # UI wording, no CLI flag


def test_few_or_unclear_points_keep_the_entered_tempo_and_say_why(tmp_path, monkeypatch):
    sp = make_clip(tmp_path, beats=10)
    patch(monkeypatch, norm((3, 9, 12)))
    vz.annotate_clip(sp, "local", ffmpeg="ff")
    d = sc.load(sp)
    assert d["beats"] == 10 and "at least 4" in d["beatmap"]["tempo"]["reason"]


def test_restore_bpm_puts_the_entered_one_back(tmp_path, monkeypatch):
    sp = make_clip(tmp_path, beats=10)
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    vz.annotate_clip(sp, "local", ffmpeg="ff")
    assert vz.restore_bpm(sp) is True
    d = sc.load(sp)
    assert d["beats"] == 10 and abs(d["bpm"] - 75.0) < 1e-6 and d["bpm_source"] == "entered" and "bpm_entered" not in d
    assert d["beatmap"]["bpm"] == 75.0 and d["vision"]["bpm"] == 75.0
    assert vz.restore_bpm(sp) is False


def test_reanalysis_does_not_lose_the_original_entered_bpm(tmp_path, monkeypatch):
    sp = make_clip(tmp_path, beats=10)
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    vz.annotate_clip(sp, "local", ffmpeg="ff")
    vz.annotate_clip(sp, "local", ffmpeg="ff")
    assert sc.load(sp)["beats_entered"] == 10


def test_set_beatmap_edits_points_confirms_and_resnaps(tmp_path, monkeypatch):
    sp = make_clip(tmp_path, beats=10)
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    vz.annotate_clip(sp, "local", ffmpeg="ff")
    bm = vz.set_beatmap(sp, points=[dict(frame=12, snap_beat=1), dict(frame=48, snap_beat=5, label="mine")])
    assert [p["frame"] for p in bm["points"]] == [12, 48] and bm["points"][1]["snap_beat"] == 5.0 and bm["source"] == "edited"
    assert vz.set_beatmap(sp, confirm=True)["confirmed"] is True
    bm = vz.set_beatmap(sp, bpm=90.0)                                         # re-snap on another tempo: beats follow
    d = sc.load(sp)
    assert bm["bpm"] == 90.0 and d["beats"] == 12 and d["beats_entered"] == 10
    with pytest.raises(ValueError):
        vz.set_beatmap(make_clip(tmp_path / "x"), confirm=True)               # nothing analysed


def test_clear_removes_the_beatmap_too(tmp_path, monkeypatch):
    sp = make_clip(tmp_path)
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    vz.annotate_clip(sp, "local", ffmpeg="ff")
    assert vz.clear_clip(sp) and "beatmap" not in sc.load(sp) and "vision" not in sc.load(sp)


def test_cli_keep_restore_and_beatmap_flags(tmp_path, monkeypatch, capsys):
    sp = make_clip(tmp_path, beats=10)
    patch(monkeypatch, norm((1, 3, 4, 7, 9, 12)))
    assert vz.main([str(sp), "--write", "--keep-bpm"]) == 0
    assert sc.load(sp)["beats"] == 10
    assert vz.main([str(sp), "--write"]) == 0 and sc.load(sp)["beats"] == 16
    out = capsys.readouterr().out
    assert "120" in out and "75" in out                                         # the summary names both tempos
    assert vz.main([str(sp), "--beatmap"]) == 0
    assert "snap" in capsys.readouterr().out.lower()
    assert vz.main([str(sp), "--beatmap", "--drop", "12", "--confirm", "--write"]) == 0
    bm = sc.load(sp)["beatmap"]
    assert all(p["frame"] != 12 for p in bm["points"]) and bm["confirmed"] is True
    assert vz.main([str(sp), "--beatmap", "--add", "30:2", "--write"]) == 0
    assert any(p["frame"] == 30 and p["snap_beat"] == 2.0 for p in sc.load(sp)["beatmap"]["points"])
    assert vz.main([str(sp), "--restore-bpm"]) == 0 and sc.load(sp)["beats"] == 10
