"""A running show keeps the display and the computer awake: without it Windows drops into Modern Standby at the
screen timeout, in the middle of a show, and every step of the frame loop slows about three times."""
import threading

import pytest

from stage import app
from stage import awake
from test_stage_app import FakeBackend, fakes  # noqa: F401

SYSTEM, DISPLAY, CONTINUOUS = 0x1, 0x2, 0x80000000


def test_keep_awake_asks_for_the_display_and_the_system_and_release_takes_it_back():
    calls = []
    release = awake.keep_awake(api=lambda flags: calls.append(flags) or 1)
    assert calls == [CONTINUOUS | SYSTEM | DISPLAY]
    release()
    assert calls[1:] == [CONTINUOUS]


def test_a_system_that_refuses_or_has_no_such_call_is_not_an_error():
    awake.keep_awake(api=lambda flags: 0)()

    def broken(flags):
        raise OSError("no")

    awake.keep_awake(api=broken)()


@pytest.fixture
def held(monkeypatch):
    log = []
    monkeypatch.setattr(app.awake, "keep_awake", lambda: log.append("on") or (lambda: log.append("off")))
    return log


def test_a_show_with_a_window_stays_awake_until_it_closes(fakes, held):
    args = app.parse_args(["--library", fakes.args.library, "--state", fakes.args.state, "--port", "0",
                           "--no-browser", "--no-audio", "--no-midi"])
    assert app.run(args, FakeBackend(fakes)) == 0
    assert held == ["on", "off"]


def test_the_request_is_withdrawn_on_the_thread_that_made_it(fakes, monkeypatch):
    """Windows ties the request to the calling thread: releasing it from a close-down worker releases nothing."""
    who = []
    monkeypatch.setattr(app.awake, "keep_awake",
                        lambda: who.append(threading.get_ident()) or (lambda: who.append(threading.get_ident())))
    args = app.parse_args(["--library", fakes.args.library, "--state", fakes.args.state, "--port", "0",
                           "--no-browser", "--no-audio", "--no-midi"])
    assert app.run(args, FakeBackend(fakes)) == 0
    assert len(who) == 2 and who[0] == who[1]


def test_a_hidden_run_leaves_the_power_settings_alone(fakes, held):
    assert app.run(fakes.args_audio, FakeBackend(fakes)) == 0
    assert held == []
