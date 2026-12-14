import json

import pytest

from stage import localmodel as lm


def test_this_laptop_gets_the_processor_only_and_few_threads():
    p = lm.plan(logical=16, ram_free=16.6, on_battery=False)
    assert p.allowed and p.num_gpu == 0            # the graphics card is for the picture
    assert p.threads == 4 and p.interval_bars == 8
    assert p.max_model_gb >= 1.8                   # LFM2.5 2.6B fits


@pytest.mark.parametrize("logical,threads", [(2, 1), (4, 1), (8, 2), (12, 3), (64, 4), (None, 1)])
def test_threads_scale_with_the_machine_and_never_take_it_over(logical, threads):
    assert lm.plan(logical=logical, ram_free=16.0, on_battery=False).threads == threads


def test_a_full_machine_is_refused_with_a_reason():
    p = lm.plan(logical=8, ram_free=4.5, on_battery=False)
    assert not p.allowed and "memory" in p.reason


def test_unknown_memory_allows_only_a_small_model():
    p = lm.plan(logical=8, ram_free=None, on_battery=False)
    assert p.allowed and p.max_model_gb == 1.0


def test_on_battery_it_asks_half_as_often():
    assert lm.plan(logical=8, ram_free=16.0, on_battery=True).interval_bars == 16


def test_it_stands_aside_when_the_picture_or_the_sound_falls_behind():
    g = lm.Governor(target_fps=60)
    assert g.may_ask(now=0.0)
    for t in range(3):
        g.sample(now=float(t), fps=45.0, audio_behind=0.0)
    assert not g.may_ask(now=3.0) and "frame rate" in g.reason
    g2 = lm.Governor(target_fps=60)
    for t in range(3):
        g2.sample(now=float(t), fps=60.0, audio_behind=0.3)
    assert not g2.may_ask(now=3.0) and "sound" in g2.reason


def test_one_slow_moment_is_not_enough_to_stop_it():
    g = lm.Governor(target_fps=60)
    for t, fps in enumerate((60, 30, 60, 60, 30, 60)):
        g.sample(now=float(t), fps=fps, audio_behind=0.0)
    assert g.may_ask(now=6.0)


def test_each_new_stall_waits_longer_and_good_running_forgives():
    g = lm.Governor(target_fps=60)
    waits, t = [], 0.0
    for _ in range(3):
        for _ in range(3):
            g.sample(now=t, fps=20.0, audio_behind=0.0)
            t += 1.0
        waits.append(g.wait_left(now=t))
        t += waits[-1] + 1.0
    assert waits[0] < waits[1] < waits[2] <= lm.Governor.LONGEST
    for _ in range(int(lm.Governor.FORGIVE) + 2):
        g.sample(now=t, fps=60.0, audio_behind=0.0)
        t += 1.0
    for _ in range(3):
        g.sample(now=t, fps=20.0, audio_behind=0.0)
        t += 1.0
    assert g.wait_left(now=t) == pytest.approx(waits[0], abs=1.5)


def test_only_a_model_on_this_computer_is_ever_asked():
    for url in ("http://example.com:11434", "http://10.0.0.5:11434", "https://127.0.0.1.evil.test"):
        with pytest.raises(ValueError, match="this computer"):
            lm.Ollama("m", url=url)
    lm.Ollama("m", url="http://localhost:11434")


def test_the_model_is_asked_on_the_processor_to_pick_one_listed_move():
    seen = {}

    def post(url, body, timeout):
        seen.update(body)
        return {"response": json.dumps({"move": 2})}

    plan = lm.plan(logical=16, ram_free=16.0, on_battery=False)
    m = lm.Ollama("lfm", post=post, lower=lambda: None)
    got = m.choose("layer 0: playing", ["do nothing", "cue the third column"], "cue column three", plan)
    assert got == 1
    assert seen["options"]["num_gpu"] == 0 and seen["options"]["num_thread"] == 4
    assert seen["format"]["properties"]["move"]["maximum"] == 2 and seen["stream"] is False


@pytest.mark.parametrize("reply", [{"response": "nonsense"}, {"response": '{"move": 9}'}, {"response": '{"move": 0}'},
                                   {"response": '{"move": true}'}, {}])
def test_a_bad_answer_means_no_move(reply):
    m = lm.Ollama("lfm", post=lambda *a: reply, lower=lambda: None)
    assert m.choose("s", ["a", "b"], "r", lm.plan(16, 16.0, False)) is None


def test_an_absent_or_stuck_model_server_means_no_move_not_a_crash():
    def post(*a):
        raise TimeoutError("slow")
    m = lm.Ollama("lfm", post=post, lower=lambda: None)
    assert m.choose("s", ["a"], "r", lm.plan(16, 16.0, False)) is None and "slow" in m.last_error


def test_the_runner_is_lowered_in_priority_after_it_loads():
    calls = []
    m = lm.Ollama("lfm", post=lambda *a: {"response": '{"move": 1}'}, lower=lambda: calls.append(1))
    m.choose("s", ["a"], "r", lm.plan(16, 16.0, False))
    assert calls == [1]


def test_runner_processes_are_found_by_name_and_only_those():
    listing = '"llama-server.exe","17452","Console","1","1,800,000 K"\n"python.exe","12","Console","1","5 K"\n'
    assert lm.runner_pids(platform="win32", run=lambda argv: listing) == [17452]
    assert lm.runner_pids(platform="linux", run=lambda argv: "41\n42\n") == [41, 42]
    assert lm.runner_pids(platform="linux", run=lambda argv: (_ for _ in ()).throw(OSError("no pgrep"))) == []


def test_sensors_never_raise():
    ram = lm.ram_free_gb()
    assert ram is None or ram > 0
    assert lm.on_battery() in (True, False)


GOOD = {"busyness": "calm", "clear_subject": True}


def test_a_vision_model_is_shown_one_still_and_answers_from_fixed_choices():
    seen = {}

    def post(url, body, timeout):
        seen.update(body)
        return {"response": json.dumps(GOOD)}

    plan = lm.plan(16, 16.0, False)
    m = lm.Ollama("lfm-vl", post=post, lower=lambda: None)
    assert m.look(b"\xff\xd8jpeg", plan) == GOOD
    assert seen["images"] == ["/9hqcGVn"] and seen["options"]["num_gpu"] == 0
    assert set(seen["format"]["required"]) == set(GOOD)


@pytest.mark.parametrize("answer", ['{"busyness": "purple"}', '[1]', 'no', json.dumps(dict(GOOD, clear_subject="yes"))])
def test_an_answer_outside_the_choices_is_no_answer(answer):
    m = lm.Ollama("lfm-vl", post=lambda *a: {"response": answer}, lower=lambda: None)
    assert m.look(b"x", lm.plan(16, 16.0, False)) is None


def test_a_huge_picture_is_not_sent():
    m = lm.Ollama("lfm-vl", post=lambda *a: pytest.fail("sent"), lower=lambda: None)
    assert m.look(b"x" * (lm.STILL_MAX + 1), lm.plan(16, 16.0, False)) is None


def test_exposure_is_measured_not_guessed():
    import numpy as np
    dark_room = np.zeros((216, 384, 3), np.uint8)
    assert lm.exposure(dark_room) == "too_dark"
    assert lm.exposure(np.full((216, 384, 3), 255, np.uint8)) == "too_bright"
    figure_on_black = dark_room.copy()
    figure_on_black[60:160, 150:250] = (200, 150, 60)      # a lit subject on a black ground is how a projector show looks
    assert lm.exposure(figure_on_black) == "good"
    assert lm.exposure(np.full((216, 384, 3), 128, np.uint8)) == "good"
