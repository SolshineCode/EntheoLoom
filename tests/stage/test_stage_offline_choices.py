"""`demo-pilot --offline` honours the pilot's own choices: --no-constrained and --vision reach the pilot as they do in
the real-time path (they were silently dropped when the two features first met)."""
import random
from types import SimpleNamespace

import pytest

from stage import demo_pilot as dp
from stage import offline as off


class FakePilot:
    made = []

    def __init__(self, *a, **k):
        FakePilot.made.append(k)
        self.library, self.ids = [], {}

    def setup(self):
        return True

    def warm(self):
        pass

    def run(self, ticks, every):
        return SimpleNamespace(ok=True)


class FakeRender:
    recording = False

    def advance(self, s):
        pass

    def finish(self):
        pass


class FakeLibrary:
    def search(self, limit=0):
        return []


def test_drive_pilot_passes_constrained_and_descriptions(monkeypatch):
    FakePilot.made = []
    monkeypatch.setattr(dp, "Pilot", FakePilot)
    eng = SimpleNamespace(live=lambda: {}, submit=lambda c: None)
    off.drive_pilot(eng, FakeLibrary(), FakeRender(), lambda: 0.0, lambda p, strict=False: "1", ["a"], [], 3.0,
                    random.Random(1), print, constrained=False, descriptions={"a": "a red spiral"})
    assert FakePilot.made[0]["constrained"] is False and FakePilot.made[0]["descriptions"] == {"a": "a red spiral"}


def test_drive_pilot_defaults_match_the_real_time_pilot(monkeypatch):
    FakePilot.made = []
    monkeypatch.setattr(dp, "Pilot", FakePilot)
    eng = SimpleNamespace(live=lambda: {}, submit=lambda c: None)
    off.drive_pilot(eng, FakeLibrary(), FakeRender(), lambda: 0.0, lambda p, strict=False: "1", ["a"], [], 3.0,
                    random.Random(1), print)
    assert FakePilot.made[0]["constrained"] is True and FakePilot.made[0]["descriptions"] == {}


def test_offline_options_carry_the_pilot_choices():
    o = off.parse_args(["--clips", "a", "--out", "x.mp4", "--no-constrained", "--vision", "--vision-model", "m:1"])
    assert o.constrained is False and o.vision is True and o.vision_model == "m:1"


@pytest.mark.parametrize("music", [False, True], ids=["silent", "with a soundtrack"])
def test_the_whole_command_asks_the_model_the_way_it_was_told(tmp_path, monkeypatch, music):
    """From the command line to the question the model gets: the descriptions of --vision, and --no-constrained."""
    from tests.stage.test_stage_offline import ListSink, PlanRenderer, make_clip
    from tests.stage.test_stage_offline_audio import click_track
    for n in ("a-4b", "b-4b"):
        make_clip(tmp_path / "lib", n)
    monkeypatch.setattr(off, "live_stage", lambda state: None)
    asked = []

    def ask(prompt, strict=False, choices=None):
        asked.append((prompt, choices))
        return dict(answer=choices[0], raw=choices[0], constrained=True) if choices else "1"

    def sink(*a):
        s = ListSink()
        s.close = lambda: None
        return s
    deps = dict(asker=ask, ffmpeg="ffmpeg", renderer=lambda library, size, clock, **k: PlanRenderer(clock), sink=sink,
                descriptions=lambda: {"a-4b": "a red spiral", "b-4b": "a red spiral"}, finish=lambda path, ffmpeg: None,
                check=lambda path, ffmpeg: dict(frames=80, repeated=0, pct=0.0, longest=0, leading_black=0),
                decode=lambda path, ffmpeg: click_track(6.0, 120.0, 0.5), mux=lambda ffmpeg, video, wav, out: out.write_bytes(b"mp4"),
                measure=lambda *a: dict(reactivity=dict(r=0.5, shuffled_mean=0.0, shuffled_p99=0.1, passed=True),
                                        sync=dict(onsets=10, matched=10, median_frames=0, passed=True), verdict=""))
    line = ["--clips", "a-4b,b-4b", "--out", str(tmp_path / "o.mp4"), "--library", str(tmp_path / "lib"), "--seconds", "8",
            "--fps", "10", "--seed", "1"] + (["--audio", "song.wav", "--bpm", "120", "--downbeat", "0.5", "--cut-bars", "1"] if music else [])
    off.main(line + ["--vision"], deps=deps)
    assert any("a red spiral" in p for p, _ in asked) and any(c for _, c in asked)
    asked.clear()
    off.main(line + ["--no-constrained"], deps=deps)
    assert asked and not any(c or "a red spiral" in p for p, c in asked)
