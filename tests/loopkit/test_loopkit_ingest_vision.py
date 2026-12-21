"""Opt-in vision events at ingest: off by default, never fails the import, recorded in the additive `vision` field."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loopkit import ingest as ing  # noqa: E402
from loopkit import vision as vz  # noqa: E402
from test_loopkit_ingest import needs_ffmpeg  # noqa: E402
from test_loopkit_ingest_motion import pulse_source  # noqa: E402


class FakeBackend:
    name, model = "local", "fake-model"

    def run(self, sheets, cands, fps, n, **k):
        f = sheets[0]["frames"][len(sheets[0]["frames"]) // 2]
        return dict(title="Pulses", description="a flash on the beat", tags=["flash"],
                    events=[dict(frame=f, label="flash", kind="impact", strength=0.9)])


def test_cli_option_is_off_by_default_and_documents_the_external_send():
    ap = ing.build_parser()
    assert ap.parse_args(["x.mp4"]).vision_events == "off"
    assert ap.parse_args(["x.mp4", "--vision-events", "agy"]).vision_events == "agy"
    with pytest.raises(SystemExit):
        ap.parse_args(["x.mp4", "--vision-events", "cloud"])
    h = " ".join(ap.format_help().split())
    assert "--vision-events" in h and "EXTERNAL" in h and "off by default" in h


def test_a_bad_backend_name_is_refused_before_any_work(tmp_path):
    with pytest.raises(ValueError):
        ing.ingest(tmp_path / "nope.mp4", tmp_path / "lib", vision_events="cloud")


@needs_ffmpeg
def test_default_ingest_writes_no_vision_and_never_calls_a_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(vz, "make_backend", lambda *a, **k: pytest.fail("a backend was made without being asked"))
    src = pulse_source(tmp_path, 90)
    out = ing.ingest(src, tmp_path / "lib", name="p", beat_lengths=(4,), codec="h264_intra", max_clips=1)
    assert "vision" not in out[0].sidecar


@needs_ffmpeg
def test_vision_events_local_stores_the_block_with_beats_and_an_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(vz, "make_backend", lambda name, model=None, **k: FakeBackend())
    src = pulse_source(tmp_path, 90)
    out = ing.ingest(src, tmp_path / "lib", name="p", bpm=90, beat_lengths=(4,), codec="h264_intra", max_clips=1,
                     vision_events="local")
    v = out[0].sidecar["vision"]
    assert v["status"] == "ok" and v["title"] == "Pulses" and v["events"] and v["beat_events"]
    assert v["anchor"] and 0.0 <= v["anchor"]["phase_beats"] < 1.0
    on_disk = json.loads(next((tmp_path / "lib" / "clips").glob("*/*.loop.json")).read_text(encoding="utf-8"))
    assert on_disk["vision"]["backend"] == "local"


@needs_ffmpeg
def test_a_failing_backend_never_fails_the_ingest(tmp_path, monkeypatch):
    class Boom(FakeBackend):
        def run(self, *a, **k):
            raise vz.VisionError("Ollama is not running")
    monkeypatch.setattr(vz, "make_backend", lambda *a, **k: Boom())
    src = pulse_source(tmp_path, 90)
    out = ing.ingest(src, tmp_path / "lib", name="p", bpm=90, beat_lengths=(4,), codec="h264_intra", max_clips=1,
                     vision_events="agy")
    assert out and out[0].sidecar["vision"]["status"] == "failed" and "Ollama" in out[0].sidecar["vision"]["note"]


@needs_ffmpeg
def test_an_unreachable_local_model_is_recorded_not_raised(tmp_path, monkeypatch):
    def dead(url, body, timeout):
        raise OSError("connection refused")
    real = vz.LocalBackend
    monkeypatch.setattr(vz, "make_backend", lambda name, model=None, **k: real(model or vz.DEFAULT_MODEL, post=dead))
    src = pulse_source(tmp_path, 90)
    assert ing.main([str(src), "--library", str(tmp_path / "lib"), "--name", "q", "--bpm", "90", "--beats", "4",
                     "--codec", "h264_intra", "--max-clips", "1", "--vision-events", "local"]) == 0
    d = json.loads(next((tmp_path / "lib" / "clips").glob("*/*.loop.json")).read_text(encoding="utf-8"))
    assert d["vision"]["status"] == "failed" and "connection refused" in d["vision"]["note"]
