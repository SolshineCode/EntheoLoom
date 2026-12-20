"""The engine's reactivity: the setting (ctl, settings file, live packet), the rx.* signals, the preset on the
composition, and that nothing here touches the opt-in flash limiter."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from test_stage_engine import env, run, send  # noqa: E402,F401
from stage import reactivity as rx  # noqa: E402


def test_default_is_one_and_the_limiter_stays_off(env):
    run(env)
    assert env.reactivity == 1.0 and env.reactor.level == 1.0
    assert env.live()["settings"]["reactivity"] == 1.0
    assert env.flash_limit is False


def test_ctl_settings_sets_remembers_and_checks_it(env):
    send(env, dict(cmd="settings", reactivity=1.5))
    assert env.reactivity == 1.5 and env.reactor.level == 1.5 and env.settings.get("reactivity") == 1.5
    assert env.flash_limit is False
    n = len(env.live()["errors"])
    for bad in (3, -1, "loud", True):
        send(env, dict(cmd="settings", reactivity=bad))
    assert env.reactivity == 1.5 and len(env.live()["errors"]) == n + 4
    send(env, dict(cmd="settings", reactivity=0))
    assert env.reactivity == 0.0


def test_rx_signals_are_in_the_frame_and_the_preset_installs_and_never_turns_the_limiter_on(env):
    for c in rx.preset("rich"):
        send(env, c)
    run(env)
    sig = env._last_signals
    assert all(k in sig for k in rx.SIGNALS)
    assert env.flash_limit is False and env.flash_limit_state()["on"] is False
    assert not env.live()["errors"], env.live()["errors"]
