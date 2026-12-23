"""loopkit.vision: opt-in upload-time "vision events" (a vision model labels the key moments of a clip, tied to the
beat grid). Pure functions and fake backends: no model, no network, no ffmpeg."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from loopkit import sidecar as sc  # noqa: E402
from loopkit import vision as vz  # noqa: E402


def flash_gray(n=120, fps=24, flashes=(30, 90), cut=None, size=(18, 32)):
    """Gray frames: a dim slowly moving field, a bright flash at each `flashes` frame, an optional hard cut."""
    out = np.zeros((n,) + size, np.float32)
    for i in range(n):
        out[i] = 60 + 10 * np.sin(i / 9.0)
        if cut is not None and i >= cut:
            out[i] = 200 - 10 * np.sin(i / 9.0)
        for f in flashes:
            if i == f:
                out[i] = 255
            elif i == f + 1:
                out[i] = 140
    return out


# ---------------------------------------------------------------- candidates

def test_candidates_find_flashes_and_cuts_and_are_bounded():
    c = vz.candidates(flash_gray(), 24.0)
    frames = [x["frame"] for x in c]
    assert any(abs(f - 30) <= 1 for f in frames) and any(abs(f - 90) <= 1 for f in frames)
    assert len(c) <= vz.MAX_CANDIDATES
    assert all(0.0 <= x["score"] <= 1.0 and 0 <= x["frame"] < 120 for x in c)
    assert all(abs(x["t"] - x["frame"] / 24.0) < 1e-4 for x in c)
    cut = vz.candidates(flash_gray(flashes=(), cut=60), 24.0)
    top = max(cut, key=lambda x: x["score"])
    assert abs(top["frame"] - 60) <= 1 and top["hint"] == "transition"


def test_candidates_of_a_smooth_clip_still_offer_something():
    n = 173
    g = np.zeros((n, 18, 32), np.float32)
    for i in range(n):
        g[i] = 30 + 90 * np.sin(np.pi * i / n) ** 2 + np.arange(32)[None, :] * (i / n)
    c = vz.candidates(g, 24.0)
    assert c, "a clip with no sharp peaks must still give the model something to rank"
    assert all(x["hint"] in vz.HINTS for x in c)


def test_candidates_of_a_tiny_or_still_clip_are_empty_not_an_error():
    assert vz.candidates(np.zeros((3, 4, 4), np.float32), 24.0) == []
    assert vz.candidates(np.full((60, 4, 4), 7.0, np.float32), 24.0) == []


def test_loop_seam_candidate_only_for_loops():
    g = flash_gray(flashes=())
    assert not any(x["hint"] == "loop-seam" for x in vz.candidates(g, 24.0, circular=False))
    assert any(x["hint"] == "loop-seam" and x["frame"] == 0 for x in vz.candidates(g, 24.0, circular=True))


# ---------------------------------------------------------------- frame sampling

def test_select_frames_is_adaptive_sorted_unique_and_capped():
    cands = vz.candidates(flash_gray(n=300, flashes=(40, 120, 200)), 24.0)
    idx = vz.select_frames(300, cands)
    assert idx == sorted(set(idx)) and idx[0] == 0 and idx[-1] == 299
    assert vz.MIN_SAMPLES <= len(idx) <= vz.MAX_SAMPLES
    for want in (40, 120, 200):                     # extra frames around the peaks
        assert any(abs(i - want) <= 1 for i in idx)
    assert len(vz.select_frames(300, cands, max_samples=20)) <= 20


def test_select_frames_short_clip_takes_every_frame():
    assert vz.select_frames(5, []) == [0, 1, 2, 3, 4]
    assert vz.select_frames(0, []) == []


def test_contact_sheets_are_jpegs_with_a_bounded_size():
    frames = {i: np.full((90, 160, 3), 20 * (i % 10), np.uint8) for i in range(0, 30, 2)}
    sheets = vz.contact_sheets(frames, 24.0, marks={4})
    assert len(sheets) == 2 and all(s["jpeg"][:2] == b"\xff\xd8" for s in sheets)     # 15 frames, 12 to a sheet
    assert sheets[0]["frames"] == list(range(0, 24, 2)) and sheets[1]["frames"] == [24, 26, 28]
    assert all(len(s["jpeg"]) < vz.MAX_SHEET_BYTES for s in sheets)


# ---------------------------------------------------------------- reading a model's answer

def test_normalize_keeps_good_events_refines_to_motion_and_drops_bad_ones():
    cands = [dict(frame=31, t=31 / 24, score=0.9, hint="peak")]
    raw = dict(title="  A glowing cube  ", description="x" * 400, tags=["Cube", "glow", "cube", 5, "a" * 99],
               events=[dict(frame=30, label="Flash", kind="impact", strength=1.4),
                       dict(frame=999, label="out of range", kind="peak", strength=0.5),
                       dict(frame=70, label="slow", kind="nonsense", strength="high"),
                       dict(label="no time")])
    out = vz.normalize(raw, 120, 24.0, cands, backend="local", model="m")
    assert out["backend"] == "local" and out["model"] == "m" and out["title"] == "A glowing cube"
    assert len(out["description"]) <= vz.MAX_TEXT
    assert out["tags"] == ["cube", "glow"]
    ev = out["events"]
    assert [e["frame"] for e in ev] == [31, 70]                    # 30 snapped to the nearby motion peak, 999 dropped
    assert ev[0]["strength"] == 1.0 and ev[0]["kind"] == "impact" and ev[0]["refined"] is True
    assert ev[1]["kind"] == "peak" and 0.0 <= ev[1]["strength"] <= 1.0 and ev[1]["refined"] is False
    assert all(abs(e["t"] - e["frame"] / 24.0) < 1e-3 for e in ev)


def test_normalize_accepts_seconds_and_caps_events():
    raw = dict(events=[dict(t_seconds=i * 0.25, label=f"e{i}", kind="peak", strength=0.5) for i in range(60)])
    out = vz.normalize(raw, 400, 24.0, [], backend="agy", model="gemini")
    assert len(out["events"]) <= vz.MAX_EVENTS
    assert out["events"][1]["frame"] == 6 and out["events"][1]["t"] == pytest.approx(0.25, abs=0.03)


def test_normalize_merges_events_closer_than_the_minimum_gap_keeping_the_stronger():
    raw = dict(events=[dict(frame=30, label="a", kind="peak", strength=0.4), dict(frame=31, label="b", kind="impact", strength=0.9)])
    out = vz.normalize(raw, 120, 24.0, [], backend="local", model="m")
    assert [e["label"] for e in out["events"]] == ["b"]


# ---------------------------------------------------------------- the beat grid

def test_beat_events_snap_and_report_residuals():
    ev = [dict(t=0.5, frame=12, label="a", kind="impact", strength=0.9),
          dict(t=0.625, frame=15, label="b", kind="peak", strength=0.5)]
    be = vz.beat_events(ev, bpm=120.0, fps=24.0)
    assert be[0]["beat_pos"] == pytest.approx(1.0) and be[0]["snap"] == 1 and be[0]["offset_ms"] == pytest.approx(0.0, abs=1e-6)
    assert be[1]["beat_pos"] == pytest.approx(1.25) and be[1]["snap"] == 1
    assert be[1]["offset_beats"] == pytest.approx(0.25) and be[1]["offset_ms"] == pytest.approx(125.0)
    assert be[1]["frame"] == 15 and be[1]["label"] == "b"


def test_beat_events_respect_the_downbeat_frame():
    be = vz.beat_events([dict(t=0.5, frame=12, label="a", kind="peak", strength=0.5)], 120.0, 24.0, downbeat_frame=6)
    assert be[0]["beat_pos"] == pytest.approx(0.5)


def test_anchor_is_the_strongest_non_calm_event_with_its_phase():
    be = vz.beat_events([dict(t=0.5, frame=12, label="calm", kind="calm", strength=1.0),
                         dict(t=0.625, frame=15, label="hit", kind="impact", strength=0.8, refined=True),
                         dict(t=2.0, frame=48, label="weak", kind="peak", strength=0.2)], 120.0, 24.0)
    a = vz.anchor(be)
    assert a["label"] == "hit" and a["frame"] == 15 and a["phase_beats"] == pytest.approx(0.25)
    assert 0.0 < a["confidence"] <= 1.0


def test_the_loop_seam_is_never_the_anchor():
    be = vz.beat_events([dict(t=0.0, frame=0, label="seam", kind="loop-seam", strength=1.0),
                         dict(t=0.625, frame=15, label="hit", kind="peak", strength=0.5)], 120.0, 24.0)
    assert vz.anchor(be)["label"] == "hit"
    assert vz.anchor(be[:1]) is None


def test_no_anchor_when_nothing_is_strong_enough():
    be = vz.beat_events([dict(t=0.5, frame=12, label="x", kind="peak", strength=0.1)], 120.0, 24.0)
    assert vz.anchor(be) is None and vz.anchor([]) is None


def test_vision_block_has_every_additive_field_and_is_valid_in_a_sidecar():
    cands = [dict(frame=31, t=31 / 24, score=0.9, hint="peak")]
    out = vz.normalize(dict(title="t", tags=["a"], events=[dict(frame=30, label="hit", kind="impact", strength=0.9)]),
                       120, 24.0, cands, backend="local", model="m")
    blk = vz.vision_block(out, bpm=120.0, fps=24.0, downbeat_frame=0, latency_s=3.2, note="")
    assert blk["status"] == "ok" and blk["backend"] == "local" and blk["beat_events"] and blk["anchor"]
    base = sc.new_sidecar(video="a.mov", width=160, height=96, fps=24, frames=120, beats=4, codec="hap")
    d = sc.validate({**base, "vision": blk})
    assert d["vision"]["anchor"]["label"] == "hit" and d["vision"]["events"][0]["frame"] == 31


def test_failed_block_records_why_and_validates():
    blk = vz.failed_block("local", "m", "Ollama is not running")
    assert blk["status"] == "failed" and "Ollama" in blk["note"] and blk["events"] == []
    base = sc.new_sidecar(video="a.mov", width=160, height=96, fps=24, frames=120, beats=4, codec="hap")
    assert sc.validate({**base, "vision": blk})["vision"]["status"] == "failed"


@pytest.mark.parametrize("bad", [
    "x", {"backend": "gpt", "status": "ok"}, {"backend": "local", "status": "weird"},
    {"backend": "local", "status": "ok", "events": [dict(t=0.1, frame=500, label="x", kind="peak", strength=0.5)]},
    {"backend": "local", "status": "ok", "events": [dict(t=0.1, frame=1, label="x", kind="boom", strength=0.5)]},
    {"backend": "local", "status": "ok", "events": [dict(t=0.1, frame=1, label="x", kind="peak", strength=2)]},
])
def test_sidecar_refuses_a_bad_vision_field(bad):
    base = sc.new_sidecar(video="a.mov", width=160, height=96, fps=24, frames=120, beats=4, codec="hap")
    with pytest.raises(ValueError):
        sc.validate({**base, "vision": bad})


def test_sidecar_without_vision_is_unchanged():
    base = sc.new_sidecar(video="a.mov", width=160, height=96, fps=24, frames=120, beats=4, codec="hap")
    assert "vision" not in base and "vision" not in sc.validate(base)


# ---------------------------------------------------------------- backends (fake transport)

class FakePost:
    def __init__(self, answers, fail=None):
        self.answers, self.calls, self.fail = list(answers), [], fail

    def __call__(self, url, body, timeout):
        self.calls.append((url, body, timeout))
        if self.fail:
            raise self.fail
        a = self.answers.pop(0) if self.answers else {"events": []}
        return {"response": json.dumps(a)}


def two_sheets():
    return [dict(jpeg=b"\xff\xd8x", frames=[0, 8, 16], name="s0.jpg"), dict(jpeg=b"\xff\xd8y", frames=[24, 31, 40], name="s1.jpg")]


def test_local_backend_uses_a_constrained_schema_images_and_a_timeout():
    post = FakePost([dict(title="Cube", description="d", tags=["cube"]),
                     dict(events=[dict(frame=8, label="opens", kind="reveal", strength=0.7)]),
                     dict(events=[dict(frame=31, label="flash", kind="impact", strength=0.9)])])
    lb = vz.LocalBackend(model="m", post=post, timeout=7.0)
    raw = lb.run(two_sheets(), cands=[], fps=24.0, n=48)
    assert raw["title"] == "Cube" and [e["frame"] for e in raw["events"]] == [8, 31]
    assert len(post.calls) == 3
    for url, body, timeout in post.calls:
        assert url.startswith("http://127.0.0.1:11434") and timeout <= 7.0
        assert body["model"] == "m" and body["stream"] is False and body["images"] and isinstance(body["format"], dict)
    ev_schema = post.calls[1][1]["format"]["properties"]["events"]["items"]["properties"]
    assert ev_schema["frame"]["enum"] == [0, 8, 16] and ev_schema["kind"]["enum"] == list(vz.KINDS)
    assert post.calls[2][1]["format"]["properties"]["events"]["items"]["properties"]["frame"]["enum"] == [24, 31, 40]


def test_local_backend_refuses_a_remote_url():
    with pytest.raises(ValueError):
        vz.LocalBackend(model="m", url="http://example.com:11434")


def test_local_backend_stops_at_its_total_budget_keeping_what_it_has():
    clock = iter([0.0, 0.1, 0.2, 999.0, 999.0, 999.0])
    post = FakePost([dict(title="T", description="d", tags=[]), dict(events=[dict(frame=8, label="a", kind="peak", strength=0.5)])])
    lb = vz.LocalBackend(model="m", post=post, budget_s=30.0, clock=lambda: next(clock))
    raw = lb.run(two_sheets(), cands=[], fps=24.0, n=48)
    assert len(post.calls) == 2 and "budget" in raw["note"]


def test_agy_backend_parses_json_out_of_prose_and_sends_paths_not_pixels_to_the_prompt(tmp_path):
    seen = {}

    def runner(prompt, cwd, timeout, idle, model):
        seen.update(prompt=prompt, cwd=cwd, timeout=timeout, idle=idle)
        return 'Sure! Here is the analysis:\n```json\n{"title":"Cube","tags":["a"],"events":[{"t_seconds":1.25,"label":"opens","kind":"reveal","strength":0.8}]}\n```\nDone.'
    ab = vz.AgyBackend(runner=runner, timeout=900, idle=600)
    raw = ab.run(two_sheets(), cands=[dict(frame=31, t=31 / 24, score=0.9, hint="peak")], fps=24.0, n=48, workdir=tmp_path)
    assert raw["events"][0]["t_seconds"] == 1.25 and raw["title"] == "Cube"
    assert seen["idle"] >= 600 and (tmp_path / "s0.jpg").is_file() and "s0.jpg" in seen["prompt"]
    assert Path(seen["cwd"]) == tmp_path


def test_agy_backend_unparseable_answer_is_an_error_not_a_crash(tmp_path):
    ab = vz.AgyBackend(runner=lambda *a, **k: "I could not see the images.")
    with pytest.raises(vz.VisionError):
        ab.run(two_sheets(), [], 24.0, 48, workdir=tmp_path)


def test_extract_json_handles_fences_nesting_and_garbage():
    assert vz.extract_json('x {"a": {"b": [1, 2]}} y') == {"a": {"b": [1, 2]}}
    assert vz.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert vz.extract_json("no json here") is None
    assert vz.extract_json('{"a": 1') is None


# ---------------------------------------------------------------- never fails the ingest

def test_run_with_a_backend_that_raises_returns_a_failed_block_never_raises():
    class Boom:
        name, model = "local", "m"

        def run(self, *a, **k):
            raise OSError("connection refused")
    rgb = {i: np.zeros((18, 32, 3), np.uint8) for i in range(0, 48, 4)}
    blk = vz.analyze_frames(rgb, flash_gray(n=48, flashes=(20,)), 24.0, Boom(), bpm=120.0, circular=False)
    assert blk["status"] == "failed" and "connection refused" in blk["note"]


def test_run_with_a_working_backend_returns_an_ok_block_with_beats():
    class Fine:
        name, model = "local", "m"

        def run(self, sheets, cands, fps, n, **k):
            f = sheets[0]["frames"][1]
            return dict(title="T", description="d", tags=["x"], events=[dict(frame=f, label="hit", kind="impact", strength=0.9)])
    rgb = {i: np.zeros((18, 32, 3), np.uint8) for i in range(0, 120, 3)}
    blk = vz.analyze_frames(rgb, flash_gray(), 24.0, Fine(), bpm=120.0, circular=False)
    assert blk["status"] == "ok" and blk["events"] and blk["beat_events"] and blk["latency_s"] >= 0.0


def test_parse_backend():
    assert vz.parse_backend(None) == "off" and vz.parse_backend("") == "off" and vz.parse_backend("LOCAL") == "local"
    assert vz.parse_backend("agy") == "agy"
    with pytest.raises(ValueError):
        vz.parse_backend("cloud")
