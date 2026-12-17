"""Hands-on flying from the output window's keys (stage.keys.FlyKeys): held keys become `humanfly` commands."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import humanfly as hf  # noqa: E402
from stage import keys  # noqa: E402


class G:
    PRESS, RELEASE, REPEAT = 1, 0, 2
    MOD_SHIFT, MOD_CONTROL, MOD_ALT, MOD_SUPER = 1, 2, 4, 8
    KEY_SPACE, KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN = 32, 263, 262, 265, 264
    KEY_LEFT_SHIFT, KEY_RIGHT_SHIFT, KEY_LEFT_CONTROL, KEY_RIGHT_CONTROL = 340, 344, 341, 345


for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    setattr(G, "KEY_" + _c, ord(_c))


def fly(on=False):
    state = dict(on=on)
    return keys.FlyKeys(lambda: state["on"]), state


def test_off_only_v_is_taken_and_every_other_key_keeps_its_meaning():
    f, _ = fly(False)
    for k in (G.KEY_W, G.KEY_A, G.KEY_SPACE, G.KEY_R, G.KEY_C, G.KEY_LEFT, G.KEY_LEFT_SHIFT):
        assert f.event(k, G.PRESS, 0, G) is None                # None: not this mode's key, the window's own keys go on
    assert f.event(G.KEY_V, G.PRESS, 0, G) == [dict(cmd="humanfly", toggle="on")]
    assert f.event(G.KEY_V, G.RELEASE, 0, G) == []
    assert f.event(G.KEY_V, G.PRESS, G.MOD_ALT, G) is None


def test_on_held_keys_are_axes_and_letting_go_takes_them_away():
    f, _ = fly(True)
    assert f.event(G.KEY_W, G.PRESS, 0, G) == [dict(cmd="humanfly", axes=dict(x=0.0, y=0.0, z=1.0, lx=0.0, ly=0.0), fast=False, slow=False)]
    assert f.event(G.KEY_W, G.REPEAT, 0, G) == []                # the key repeat of the system is not a new press
    c = f.event(G.KEY_LEFT, G.PRESS, 0, G)[0]
    assert c["axes"]["z"] == 1.0 and c["axes"]["lx"] == -1.0
    c = f.event(G.KEY_W, G.RELEASE, 0, G)[0]
    assert c["axes"]["z"] == 0.0 and c["axes"]["lx"] == -1.0
    assert f.event(G.KEY_J, G.PRESS, 0, G)[0]["axes"]["lx"] == -1.0
    f.event(G.KEY_LEFT, G.RELEASE, 0, G)
    assert f.event(G.KEY_J, G.RELEASE, 0, G)[0]["axes"] == dict.fromkeys(hf.AXES, 0.0)


def test_shift_is_fast_and_ctrl_or_z_is_slow_also_when_pressed_while_flying():
    f, _ = fly(True)
    assert f.event(G.KEY_D, G.PRESS, G.MOD_SHIFT, G)[0]["fast"] is True
    c = f.event(G.KEY_LEFT_SHIFT, G.RELEASE, 0, G)[0]
    assert c["fast"] is False and c["axes"]["x"] == 1.0
    assert f.event(G.KEY_LEFT_CONTROL, G.PRESS, G.MOD_CONTROL, G)[0]["slow"] is True
    assert f.event(G.KEY_RIGHT_CONTROL, G.RELEASE, 0, G)[0]["slow"] is False
    assert f.event(G.KEY_Z, G.PRESS, 0, G)[0]["slow"] is True
    assert f.event(G.KEY_Z, G.RELEASE, 0, G)[0]["slow"] is False
    f.event(G.KEY_D, G.RELEASE, 0, G)
    assert f.event(G.KEY_LEFT_SHIFT, G.PRESS, G.MOD_SHIFT, G) == []          # no key held: nothing to say


def test_space_stops_r_resets_c_switches_what_is_flown_and_v_leaves():
    f, state = fly(True)
    f.event(G.KEY_W, G.PRESS, 0, G)
    assert f.event(G.KEY_SPACE, G.PRESS, 0, G) == [dict(cmd="humanfly", stop=True)]
    assert f.event(G.KEY_R, G.PRESS, 0, G) == [dict(cmd="humanfly", reset=True)]
    assert f.event(G.KEY_C, G.PRESS, 0, G) == [dict(cmd="humanfly", toggle="mode")]
    assert f.event(G.KEY_V, G.PRESS, 0, G) == [dict(cmd="humanfly", toggle="on")]
    assert f.held == set()                                        # leaving lets every key go
    assert f.event(G.KEY_B, G.PRESS, 0, G) is None and f.event(G.KEY_T, G.PRESS, 0, G) is None    # blackout and tap stay


def test_the_keys_fly_keeps_are_not_the_windows_other_keys():
    assert {"b", "f", "t", "h"}.isdisjoint(set(hf.KEYS) | {hf.KEY_TOGGLE, hf.KEY_MODE, "z"})     # blackout, freeze, tap, help stay


def test_losing_the_focus_lets_every_key_go_and_a_held_key_is_said_again():
    f, state = fly(True)
    f.event(G.KEY_W, G.PRESS, G.MOD_SHIFT, G)
    assert f.keepalive(now=10.0) and f.keepalive(now=10.1) == []          # said again, at most every KEEP_S
    again = f.keepalive(now=10.0 + keys.FlyKeys.KEEP_S + 0.01)
    assert again[0]["axes"]["z"] == 1.0 and again[0]["fast"] is True
    assert keys.FlyKeys.KEEP_S < hf.HOLD_S / 2
    assert f.blur() == [dict(cmd="humanfly", axes=dict.fromkeys(hf.AXES, 0.0), fast=False, slow=False)]
    assert f.held == set() and f.keepalive(now=20.0) == [] and f.blur() == []
    state["on"] = False                                           # switched off from the panel while a key was down
    f2, st2 = fly(True)
    f2.event(G.KEY_W, G.PRESS, 0, G)
    st2["on"] = False
    assert f2.event(G.KEY_W, G.RELEASE, 0, G) == [] and f2.held == set() and f2.keepalive(now=30.0) == []


def test_the_key_list_names_the_fly_keys():
    text = "\n".join(keys.HELP_LINES)
    assert "V " in text and "fly" in text.lower() and "W A S D" in text
