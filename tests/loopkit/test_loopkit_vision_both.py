"""Vision events: the `both` backend, the consent gate for anything that leaves the computer, show/clear, and the CLI."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar as sc  # noqa: E402
from loopkit import vision as vz  # noqa: E402


def ev(frame, kind="impact", strength=0.9, label="x", fps=24.0):
    return dict(t=round(frame / fps, 4), frame=frame, label=label, kind=kind, strength=strength, refined=True)


def norm(frames, backend, **kw):
    return dict(backend=backend, model="m", title=f"t-{backend}", description="", tags=[], events=[ev(f, **kw) for f in frames])


def make_clip(tmp_path, frames=120):
    d = tmp_path / "clips" / "c"
    d.mkdir(parents=True)
    data = sc.new_sidecar(video="c.mov", width=160, height=96, fps=24, frames=frames, beats=4, codec="hap")
    sp = d / "c.loop.json"
    sc.save(sp, data)
    return sp


def test_parse_backend_knows_both():
    assert vz.parse_backend("both") == "both" and vz.parse_backend("BOTH") == "both"
    assert vz.BACKENDS == ("off", "local", "agy", "both")


def test_external_backends_need_consent():
    assert vz.sends_frames_out("agy") and vz.sends_frames_out("both") and not vz.sends_frames_out("local")
    vz.check_consent("local", False)                                   # local never needs it
    for b in ("agy", "both"):
        with pytest.raises(vz.ConsentError) as e:
            vz.check_consent(b, False)
        assert "external" in str(e.value).lower() and "confirm" in str(e.value).lower()
        vz.check_consent(b, True)
        vz.check_consent(b, False, interactive=True)                   # a person at a terminal named it themselves
    assert issubclass(vz.ConsentError, ValueError)


def test_agreement_of_two_blocks():
    a = vz.vision_block(norm([30, 60, 90], "agy"), 120.0, 24.0)
    b = vz.vision_block(norm([31, 62, 110], "local"), 120.0, 24.0)
    g = vz.agreement(a, b)
    assert g["compared"] == 3 and g["within_0_25s"] == 2 and g["within_0_5s"] == 2 and g["same_anchor"] in (True, False)
    assert vz.agreement(a, vz.failed_block("local", "m", "x")) is None


def test_annotate_both_records_both_results_and_agreement(tmp_path, monkeypatch):
    sp = make_clip(tmp_path)
    made = {}

    def fake_video(video, backend, bpm, ffmpeg, downbeat_frame=0, circular=False, workdir=None):
        made[backend.name] = True
        return vz.vision_block(norm([30, 60] if backend.name == "local" else [31, 61, 100], backend.name), bpm, 24.0, 0)
    monkeypatch.setattr(vz, "analyze_video", fake_video)
    monkeypatch.setattr(vz, "make_backend", lambda name, model=None, **k: type("B", (), dict(name=name, model="m"))())
    steps = []
    blk = vz.annotate_clip(sp, "both", ffmpeg="ff", progress=steps.append)
    assert made == {"local": True, "agy": True}
    assert blk["backend"] == "agy" and blk["other"]["backend"] == "local" and blk["agreement"]["compared"] >= 1
    assert any("local" in s for s in steps) and any("agy" in s.lower() or "gemini" in s.lower() for s in steps)
    on_disk = sc.load(sp)["vision"]
    assert on_disk["other"]["backend"] == "local" and on_disk["agreement"]["within_0_25s"] == 2


def test_both_when_agy_fails_keeps_the_local_result_as_primary(tmp_path, monkeypatch):
    sp = make_clip(tmp_path)

    def fake_video(video, backend, bpm, ffmpeg, *a, **k):
        return vz.failed_block("agy", "", "agy not found") if backend.name == "agy" else vz.vision_block(norm([30], "local"), bpm, 24.0, 0)
    monkeypatch.setattr(vz, "analyze_video", fake_video)
    monkeypatch.setattr(vz, "make_backend", lambda name, model=None, **k: type("B", (), dict(name=name, model="m"))())
    blk = vz.annotate_clip(sp, "both", ffmpeg="ff")
    assert blk["backend"] == "local" and blk["status"] == "ok" and blk["other"]["status"] == "failed" and blk["agreement"] is None


def test_sidecar_validates_other_and_agreement_and_refuses_nesting():
    a = vz.vision_block(norm([30, 60], "agy"), 120.0, 24.0)
    b = vz.vision_block(norm([31], "local"), 120.0, 24.0)
    base = sc.new_sidecar(video="a.mov", width=160, height=96, fps=24, frames=120, beats=4, codec="hap")
    good = dict(a, other=b, agreement=vz.agreement(a, b))
    assert sc.validate({**base, "vision": good})["vision"]["other"]["backend"] == "local"
    with pytest.raises(ValueError):
        sc.validate({**base, "vision": dict(a, other=good)})
    with pytest.raises(ValueError):
        sc.validate({**base, "vision": dict(a, agreement={"compared": "many"})})


def test_clear_and_show(tmp_path):
    sp = make_clip(tmp_path)
    d = sc.load(sp)
    d["vision"] = vz.vision_block(norm([30], "local"), 120.0, 24.0)
    sc.save(sp, d)
    assert vz.show_clip(sp)["backend"] == "local"
    assert vz.clear_clip(sp) is True and "vision" not in sc.load(sp)
    assert vz.show_clip(sp) is None and vz.clear_clip(sp) is False


def test_cli_flags_and_consent(tmp_path, monkeypatch, capsys):
    sp = make_clip(tmp_path)
    d = sc.load(sp)
    d["vision"] = vz.vision_block(norm([30], "local"), 120.0, 24.0)
    sc.save(sp, d)
    assert vz.main([str(sp), "--show"]) == 0 and "local" in capsys.readouterr().out
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert vz.main([str(sp), "--backend", "agy", "--write"]) == 2                       # an agent or a script: needs the flag
    assert "confirm" in capsys.readouterr().err.lower()
    assert vz.main([str(sp), "--backend", "both"]) == 2
    called = []
    monkeypatch.setattr(vz, "annotate_clip", lambda sp_, b, **k: called.append((b, k.get("write"))) or vz.failed_block("agy", "", "x"))
    assert vz.main([str(sp), "--backend", "both", "--confirm-external", "--write"]) == 0 and called == [("both", True)]
    assert vz.main([str(sp), "--clear"]) == 0 and "vision" not in sc.load(sp)


def test_ingest_cli_accepts_both_and_gates_external(tmp_path, monkeypatch, capsys):
    from loopkit import ingest as ing
    ap = ing.build_parser()
    assert ap.parse_args(["x.mp4", "--vision-events", "both"]).vision_events == "both"
    assert ap.parse_args(["x.mp4", "--confirm-external"]).confirm_external is True
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert ing.main(["x.mp4", "--vision-events", "agy"]) == 2
    assert "confirm" in capsys.readouterr().err.lower()
