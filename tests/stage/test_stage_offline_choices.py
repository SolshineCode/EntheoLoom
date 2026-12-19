"""`demo-pilot --offline` honours the pilot's own choices: --no-constrained and --vision reach the pilot as they do in
the real-time path (they were silently dropped when the two features first met)."""
import random
from types import SimpleNamespace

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
