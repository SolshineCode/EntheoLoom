"""The processor's speed as the operating system reports it (stage.cpu_speed), and what Health says when a laptop is
holding its processor back: the cause of a slow picture found on 2026-12-14 (60 fps fell to about 25 while the
processor ran at 35% of its nominal speed; nothing else on the machine was busy). No window, no real counter needed."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import cpu_speed as cs  # noqa: E402
from stage import safety as sf  # noqa: E402


def test_the_speed_is_read_at_most_every_few_seconds_as_a_share_of_nominal():
    now, calls = [0.0], []

    def read():
        calls.append(now[0])
        return 36.0
    c = cs.CpuSpeed(read=read, now=lambda: now[0], every=2.0)
    assert c.value() == pytest.approx(0.36)
    now[0] = 1.0
    assert c.value() == pytest.approx(0.36) and len(calls) == 1          # not asked again yet
    now[0] = 2.5
    c.value()
    assert len(calls) == 2


def test_no_counter_a_failing_counter_and_junk_all_mean_unknown_and_never_raise():
    assert cs.CpuSpeed(read=None, now=lambda: 0.0).value() is None

    def boom():
        raise OSError("no counter")
    now = [0.0]
    c = cs.CpuSpeed(read=boom, now=lambda: now[0], every=1.0)
    assert c.value() is None
    for i in range(1, 8):                                                   # it stops asking a counter that keeps failing
        now[0] = float(i * 2)
        assert c.value() is None
    assert c.dead
    for junk in (float("nan"), float("inf"), -5.0, "x", None, 0.0):
        assert cs.CpuSpeed(read=lambda j=junk: j, now=lambda: 0.0).value() is None
    assert cs.CpuSpeed(read=lambda: 1e9, now=lambda: 0.0).value() == cs.MAX_SPEED      # turbo is capped, not believed blindly


def test_the_real_counter_gives_a_plausible_speed_or_nothing():
    c = cs.CpuSpeed()                                                       # this machine's counter, where there is one
    v = c.value()
    assert v is None or 0.01 <= v <= cs.MAX_SPEED
    c.close()
    c.close()                                                               # twice is fine


def slow(h, now, dt, seconds):
    end = now[0] + seconds
    while now[0] < end:
        for _ in range(30):
            h.record(dt)
        now[0] += 0.5
        h.snapshot(lambda: {}, lambda: {})


def test_health_shows_the_speed_and_the_watchdog_names_a_held_back_processor():
    now, lines, speed = [0.0], [], [0.36]
    h = sf.Health(now=lambda: now[0], log=lines.append, window=60, watchdog=True, cpu=lambda: speed[0])
    slow(h, now, 0.040, 7.0)
    assert h.snapshot(lambda: {}, lambda: {})["cpu_speed"] == 0.36
    assert len(lines) == 1 and "processor" in lines[0] and "36%" in lines[0]
    assert "heat" in lines[0] and "power" in lines[0]                       # what to do about it
    assert "p95" in lines[0] and lines[0].startswith("[stage]")


def test_a_processor_at_full_speed_keeps_the_usual_advice_and_unknown_adds_nothing():
    for speed in (1.1, None):
        now, lines = [0.0], []
        h = sf.Health(now=lambda: now[0], log=lines.append, window=60, watchdog=True, cpu=lambda s=speed: s)
        slow(h, now, 0.040, 7.0)
        assert len(lines) == 1 and "processor is running" not in lines[0] and "close other programs" in lines[0]
        snap = h.snapshot(lambda: {}, lambda: {})
        assert ("cpu_speed" in snap) == (speed is not None)
    now, lines = [0.0], []

    def boom():
        raise RuntimeError("counter gone")
    h = sf.Health(now=lambda: now[0], log=lines.append, window=60, watchdog=True, cpu=boom)   # never a crash
    slow(h, now, 0.040, 7.0)
    assert len(lines) == 1 and "cpu_speed" not in h.snapshot(lambda: {}, lambda: {})
    h = sf.Health(now=lambda: now[0], log=lines.append)                                         # no reader: as before
    assert "cpu_speed" not in h.snapshot(lambda: {}, lambda: {})


def test_the_docs_say_what_a_held_back_processor_looks_like():
    root = Path(__file__).resolve().parents[2]
    text = (root / "docs" / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
    assert "cpu speed" in text.lower() and "holding" in text.lower() and "35%" in text
    js = (root / "stage" / "panel" / "status.js").read_text(encoding="utf-8")
    assert "cpu_speed" in js and "holding" in js                           # the frame rate's tooltip names it


def test_an_agent_is_told_when_the_processor_is_held_back(monkeypatch):
    from stage import mcp_server as ms
    hub = ms.Hub([ms.Stage("main", "http://127.0.0.1:9", "t")], {})
    monkeypatch.setattr(hub, "structure", lambda s, live=None: {})
    monkeypatch.setattr(hub, "live", lambda s: dict(health=dict(fps=24.0, cpu_speed=0.35, cpu_held=True)))
    assert hub.state_dict(hub.stage("main"), palette=False)["cpu_speed"] == 0.35
    said = hub.tool_state("main")
    assert "processor" in said and "35%" in said and "holding it back" in said
    monkeypatch.setattr(hub, "live", lambda s: dict(health=dict(fps=60.0, cpu_speed=1.1)))
    assert hub.state_dict(hub.stage("main"), palette=False)["cpu_speed"] == 1.1
    assert "holding it back" not in hub.tool_state("main")                 # nothing to say at full speed
    monkeypatch.setattr(hub, "live", lambda s: dict(health=dict(cpu_speed="junk")))
    assert "cpu_speed" not in hub.state_dict(hub.stage("main"), palette=False)
    hub.tool_state("main")


def test_one_place_says_how_slow_is_held_back():
    """The threshold is safety.HELD_BACK; the snapshot says `cpu_held`, and the panel and the agents' state read that."""
    from stage import cpu_speed as cs, mcp_server as ms
    root = Path(__file__).resolve().parents[2]
    assert not hasattr(cs, "SLOW")
    for speed, held in ((sf.HELD_BACK - 0.01, True), (sf.HELD_BACK, False), (1.1, False)):
        h = sf.Health(now=lambda: 0.0, log=lambda s: None, cpu=lambda s=speed: s)
        assert h.snapshot(lambda: {}, lambda: {}).get("cpu_held", False) is held
    assert "cpu_held" not in sf.Health(now=lambda: 0.0, log=lambda s: None).snapshot(lambda: {}, lambda: {})
    for name in ("mcp_server.py", "panel/status.js"):
        text = (root / "stage" / name).read_text(encoding="utf-8")
        assert "cpu_held" in text and "0.6" not in "".join(ln for ln in text.splitlines() if "cpu_speed" in ln), name
    hub = ms.Hub([ms.Stage("main", "http://127.0.0.1:9", "t")], {})
    hub.structure = lambda s, live=None: {}
    hub.live = lambda s: dict(health=dict(fps=24.0, cpu_speed=0.7, cpu_held=True))   # the Stage's word, not a number here
    assert "holding it back" in hub.tool_state("main")
    hub.live = lambda s: dict(health=dict(fps=24.0, cpu_speed=0.3))
    assert "holding it back" not in hub.tool_state("main")
