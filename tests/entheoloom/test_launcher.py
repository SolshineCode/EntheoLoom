"""entheoloom.launcher: what the Start menu entry runs. No console, a log, one plain sentence when something is wrong."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from entheoloom import launcher as L  # noqa: E402


class Env(L.Env):
    def __init__(self, folder, code=0, writes="", run=None):
        self.folder, self.code, self.writes, self.run = folder, code, writes, run
        self.said, self.opened, self.started = [], [], []

    def state(self):
        return self.folder / "state"

    def logs(self):
        return self.folder / "logs"

    def running(self):
        return self.run

    def say(self, text, problem=True):
        self.said.append(text)

    def open(self, url):
        self.opened.append(url)

    def play(self, argv, log):
        self.started.append(list(argv))
        log.write(self.writes.encode())
        return self.code


def test_a_normal_evening_says_nothing(tmp_path):
    e = Env(tmp_path)
    assert L.main([], e) == 0
    assert e.started == [[]] and e.said == []


def test_options_are_passed_on(tmp_path):
    e = Env(tmp_path)
    L.main(["--windowed"], e)
    assert e.started == [["--windowed"]]


def test_a_second_double_click_opens_the_panel_of_the_running_show(tmp_path):
    e = Env(tmp_path, run=dict(pid=1, url="http://127.0.0.1:8770/?k=a"))
    assert L.main([], e) == 0
    assert e.opened == ["http://127.0.0.1:8770/?k=a"] and e.started == [] and e.said == []


def test_only_an_address_on_this_computer_is_opened(tmp_path):
    e = Env(tmp_path, run=dict(pid=1, url="file:///c:/x.exe"))
    L.main([], e)
    assert e.opened == [] and "already" in e.said[0]


def test_still_starting_is_said_in_words(tmp_path):
    e = Env(tmp_path, run=dict(pid=1))
    L.main([], e)
    assert e.opened == [] and "already" in e.said[0]


def test_an_old_graphics_driver_is_explained_with_one_thing_to_do(tmp_path):
    e = Env(tmp_path, code=1, writes="[stage] could not start: could not open the output window\n")
    assert L.main([], e) == 1
    text = e.said[0]
    assert "graphics" in text and "driver" in text and "Traceback" not in text
    assert (tmp_path / "logs" / "stage.log").read_text().startswith("[stage] could not start")


def test_any_other_failure_names_the_log(tmp_path):
    e = Env(tmp_path, code=3221225477, writes="boom\n")
    L.main([], e)
    assert str(tmp_path / "logs" / "stage.log") in e.said[0]


def test_the_log_before_is_kept_once(tmp_path):
    L.main([], Env(tmp_path, writes="one"))
    L.main([], Env(tmp_path, writes="two"))
    assert (tmp_path / "logs" / "stage.log").read_text() == "two"
    assert (tmp_path / "logs" / "stage.previous.log").read_text() == "one"


def test_two_quick_double_clicks_are_not_an_error(tmp_path):
    e = Env(tmp_path, code=1, writes="EntheoLoom is already playing (process 5, panel port 8770).\n")
    assert L.main([], e) == 0
    assert "already" in e.said[0] and "problem" not in e.said[0]


@pytest.mark.parametrize("run,word", [(None, "not running"), (dict(pid=1), "closed")])
def test_the_close_entry(tmp_path, monkeypatch, run, word):
    e = Env(tmp_path, run=run)
    monkeypatch.setattr(e, "stop", lambda: 0, raising=False)
    assert L.main(["--stop"], e) == 0
    assert word in e.said[0]


def test_the_child_environment_ignores_another_python(monkeypatch):
    env = L.child_env({"PYTHONPATH": "C:\\evil", "PYTHONHOME": "D:\\py", "PATH": "x"})
    assert "PYTHONPATH" not in env and "PYTHONHOME" not in env and env["PYTHONNOUSERSITE"] == "1" and env["PATH"] == "x"
