"""Only the blackout command ends a blackout. Found on a real wall: a script turned the master up right after BLACKOUT and the wall lit up."""
import pytest

from tests.stage.test_stage_engine import env, master, send  # noqa: F401  (env is a fixture)


def dark(e):
    return e.live()["safety"]["blackout"] is True and e._plan["master"] == 0.0


def up(v):
    return dict(cmd="set", path="comp/master", value=v)


ON, OFF, PRESS = (dict(cmd="blackout", op=o) for o in ("on", "off", "toggle"))


def test_a_raised_master_never_lights_a_blackout_and_is_the_level_that_comes_back(env):
    send(env, ON)
    for v in (0.2, 0.6, 1.0, 0.4):                     # a fade: not one frame of it may be lit
        send(env, up(v), frames=1)
        assert dark(env) and master(env) == 0.0
    send(env, OFF, frames=2)
    assert master(env) == pytest.approx(0.4) and env._plan["master"] == pytest.approx(0.4)


def test_both_in_one_frame_is_dark_in_that_very_frame(env):
    send(env, ON, up(1.0), frames=1)
    assert dark(env)


def test_a_press_after_the_fader_moved_restores(env):
    send(env, PRESS, up(0.3), PRESS, frames=2)
    assert master(env) == pytest.approx(0.3) and env.live()["safety"]["blackout"] is False


def test_a_fader_pulled_down_in_a_blackout_stays_down_afterwards(env):
    send(env, ON, up(0.8), up(0.0), OFF, frames=2)
    assert master(env) == 0.0 and env.live()["safety"]["blackout"] is False


def test_an_undo_cannot_light_a_blackout(env):
    send(env, up(0.7), up(0.0), ON)
    send(env, dict(cmd="undo"), frames=3)
    assert dark(env)


def test_without_a_blackout_the_master_is_free(env):
    send(env, up(0.0), frames=1)
    send(env, up(0.9), frames=1)
    assert master(env) == pytest.approx(0.9) and env.live()["safety"]["blackout"] is False
