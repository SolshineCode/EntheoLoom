"""The unattended demo pilot (stage.demo_pilot): menu, coverage, focus, parsing, logging, frame check, silent output, CLI."""
import json
import random

import numpy as np
import pytest

from stage import demo_pilot as dp

REQ = ["cube-a-4b", "cube-b-4b", "deer-4b", "city-4b"]
EXTRA = ["flower-8b", "lotus-8b"]
LIB = REQ + EXTRA + ["unused-1", "unused-2"]


# ---------------------------------------------------------------- menu
def test_menu_is_deterministic_for_a_seed():
    a = dp.build_menu(LIB, {}, REQ, random.Random(3))
    b = dp.build_menu(LIB, {}, REQ, random.Random(3))
    assert [o.label for o in a] == [o.label for o in b]


def test_menu_order_changes_between_ticks_and_seeds():
    firsts = {dp.build_menu(LIB, {}, REQ, random.Random(s))[0].label for s in range(30)}
    assert len(firsts) > 3                        # "always pick 1" would not be the same clip every time


def test_menu_is_short_and_has_one_do_nothing_at_a_random_place():
    places = set()
    for s in range(60):
        m = dp.build_menu(LIB, {}, REQ, random.Random(s))
        assert 2 <= len(m) <= dp.MENU_SIZE
        nothing = [i for i, o in enumerate(m) if o.kind == "nothing"]
        assert len(nothing) == 1
        places.add(nothing[0])
    assert len(places) >= 3


def test_menu_always_offers_an_unseen_required_clip_and_skips_what_is_on_screen():
    for s in range(40):
        m = dp.build_menu(LIB, {0: "cube-a-4b"}, ["cube-b-4b", "deer-4b"], random.Random(s))
        names = [o.clip for o in m if o.kind == "play"]
        assert "cube-a-4b" not in names
        assert {"cube-b-4b", "deer-4b"} & set(names)


def test_menu_without_a_to_do_still_works():
    m = dp.build_menu(LIB, {}, [], random.Random(1))
    assert any(o.kind == "play" for o in m)


# ---------------------------------------------------------------- parsing
OPTS = [dp.Option("play", "cube-a-4b"), dp.Option("nothing"), dp.Option("play", "deer-4b")]


@pytest.mark.parametrize("raw,want", [("2", 2), (" 3\n", 3), ("I pick 3.", 3), ("Option 1 is best", 1), ("2.", 2),
                                      ("deer-4b", 3), ("play cube-a-4b please", 1), ("do nothing", 2)])
def test_parse_accepts_number_text_or_option(raw, want):
    assert dp.parse_answer(raw, OPTS) == want


@pytest.mark.parametrize("raw", ["", None, "banana", "0", "9", "I cannot decide"])
def test_parse_rejects_the_rest(raw):
    assert dp.parse_answer(raw, OPTS) is None


# ---------------------------------------------------------------- focus
def test_focus_dims_the_other_layers_for_a_hero():
    cmds = dp.focus_cmds(layer=1, layers=3, hero=True, opacity=0.25)
    assert {c["path"]: c["value"] for c in cmds} == {"layer/0/opacity": 0.25, "layer/1/opacity": 1.0, "layer/2/opacity": 0.25}
    assert all(c["cmd"] == "set" for c in cmds)


def test_focus_can_clear_other_layers_and_restores_for_a_non_hero():
    assert {c["value"] for c in dp.focus_cmds(0, 2, True, 0.0) if c["path"] == "layer/1/opacity"} == {0.0}
    assert {c["value"] for c in dp.focus_cmds(0, 2, False, 0.25)} == {1.0}


# ---------------------------------------------------------------- fakes
class FakeStage:
    def __init__(self):
        self.posted, self.playing = [], {}
        self.fps = 60.0

    def post(self, cmds):
        self.posted.append(list(cmds))
        for c in cmds:
            if c.get("cmd") == "launch_cell":
                self.playing[str(c["layer"])] = {"cell": [0, c["column"]]}
        return True

    def live(self):
        return {"fps": self.fps, "transport": {"playing": self.playing}}


class FakeModel:
    """Answers from a script; `always` mimics a model that picks the first line every time."""

    def __init__(self, answers=None, always=None):
        self.answers, self.always, self.prompts = list(answers or []), always, []

    def __call__(self, prompt, strict=False):
        self.prompts.append((prompt, strict))
        if self.answers:
            return self.answers.pop(0)
        return self.always if self.always is not None else "1"


def make_pilot(model, tmp_path, required=REQ, extras=EXTRA, **kw):
    kw.setdefault("constrained", False)                  # these test the numbered, plain-text path
    stage = FakeStage()
    lines = []
    p = dp.Pilot(required=required, extras=extras, ask=model, post=stage.post, live=stage.live, layers=2,
                 rng=random.Random(5), log=lines.append, sleep=lambda s: None, settle=0.0, **kw)
    return p, stage, lines


def test_coverage_is_forced_when_the_model_always_says_one(tmp_path):
    p, stage, lines = make_pilot(FakeModel(always="1"), tmp_path)
    rep = p.run(ticks=len(REQ) + len(EXTRA) + 1, interval=0.0)
    assert rep.missing == []
    assert set(REQ) <= set(rep.played)
    assert rep.forced                                    # the pilot had to step in
    forced_lines = [json.loads(x) for x in lines if '"tick"' in x and json.loads(x).get("forced")]
    assert forced_lines and all(f["pick"] for f in forced_lines)


def test_the_model_is_not_overruled_when_it_covers_the_clips(tmp_path):
    class Smart(FakeModel):
        def __call__(self, prompt, strict=False):
            # choose the first required clip that is offered, by reading the menu in the prompt
            for line in prompt.splitlines():
                num, _, rest = line.partition(". ")
                if num.isdigit() and any(r in rest for r in REQ):
                    return num
            return "1"
    p, stage, lines = make_pilot(Smart(), tmp_path)
    rep = p.run(ticks=len(REQ) + 1, interval=0.0)
    assert rep.missing == [] and rep.forced == []


def test_report_names_clips_that_did_not_play(tmp_path):
    p, stage, lines = make_pilot(FakeModel(always="1"), tmp_path)
    rep = p.run(ticks=2, interval=0.0)                   # far too few ticks for four required clips
    assert rep.missing and not rep.ok
    assert json.loads(lines[-1])["missing"] == rep.missing


def test_unconfirmed_launch_does_not_count_as_played(tmp_path):
    p, stage, lines = make_pilot(FakeModel(always="1"), tmp_path)
    stage.post = lambda cmds: True                       # accepted, but nothing ever shows on screen
    p.post = stage.post
    rep = p.run(ticks=3, interval=0.0)
    assert rep.played == [] and set(rep.missing) == set(REQ)


def test_hero_pick_dims_other_layers_in_the_posted_commands(tmp_path):
    p, stage, lines = make_pilot(FakeModel(always="1"), tmp_path, focus_opacity=0.25)
    p.run(ticks=2, interval=0.0)
    first = stage.posted[0]
    assert any(c["cmd"] == "launch_cell" for c in first)
    assert any(c["cmd"] == "set" and c["value"] == 0.25 for c in first)


def test_bad_answer_retries_once_with_the_strict_prompt_then_skips(tmp_path):
    model = FakeModel(answers=["banana", "banana", "7", "7"])
    p, stage, lines = make_pilot(model, tmp_path, force_after=99)
    p.tick(1, ticks_left=99)
    assert [s for _, s in model.prompts] == [False, True]
    rec = json.loads(lines[-1])
    assert rec["pick"] is None and rec["skipped"] is True and rec["raw"] == ["banana", "banana"]
    assert stage.posted == []


def test_retry_that_works_is_used(tmp_path):
    model = FakeModel(answers=["???", "2"])
    p, stage, lines = make_pilot(model, tmp_path, force_after=99)
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert rec["pick"] == 2 and rec["skipped"] is False


def test_model_error_skips_the_tick_and_is_logged(tmp_path):
    def boom(prompt, strict=False):
        raise OSError("ollama is not running")
    p, stage, lines = make_pilot(boom, tmp_path, force_after=99)
    p.tick(1, ticks_left=99)
    rec = json.loads(lines[-1])
    assert rec["skipped"] and "ollama" in rec["error"]


def test_prompt_is_short_and_literal(tmp_path):
    model = FakeModel(always="1")
    p, stage, lines = make_pilot(model, tmp_path, force_after=99)
    p.tick(1, ticks_left=99)
    prompt = model.prompts[0][0]
    assert prompt.rstrip().endswith("Answer with only the number.")
    assert "Now showing" in prompt or "Nothing is showing" in prompt
    assert len(prompt.splitlines()) <= dp.MENU_SIZE + 4


def test_tick_log_has_menu_raw_pick_forced_and_final_coverage(tmp_path):
    p, stage, lines = make_pilot(FakeModel(always="1"), tmp_path)
    p.run(ticks=6, interval=0.0)
    recs = [json.loads(x) for x in lines]
    tick = next(r for r in recs if r.get("tick"))
    for key in ("menu", "raw", "pick", "forced", "scene", "fps"):
        assert key in tick
    assert recs[-1]["coverage"]["required"] == REQ


# ---------------------------------------------------------------- frame check
def frames_from(pattern, h=9, w=16):
    rng = np.random.default_rng(0)
    out, cur = [], None
    for flag in pattern:
        if flag == "b":
            cur = np.zeros((h, w), np.uint8)
        elif flag == "n" or cur is None:
            cur = rng.integers(0, 255, (h, w), dtype=np.uint8)
        out.append(cur.copy())
    return np.stack(out)


def test_repeat_stats_counts_repeats_and_longest_freeze():
    a = frames_from("n" + "r" * 3 + "n" + "r" * 5 + "n" * 4)
    s = dp.repeat_stats(a)
    assert s["repeated"] == 8 and s["longest"] == 5
    assert s["pct"] == pytest.approx(100 * 8 / (len(a) - 1))


def test_repeat_stats_ignores_leading_black():
    a = np.concatenate([frames_from("b" * 40), frames_from("n" * 20)])
    s = dp.repeat_stats(a)
    assert s["repeated"] == 0 and s["leading_black"] == 40


def test_frame_check_verdict_limits():
    ok = dict(pct=4.9, longest=30)
    assert dp.frame_verdict(ok) == ""
    assert "5%" in dp.frame_verdict(dict(pct=5.1, longest=3))
    assert "30" in dp.frame_verdict(dict(pct=0.0, longest=31))


def test_check_recording_decodes_with_the_given_runner():
    a = frames_from("n" * 10)
    s = dp.check_recording("x.mp4", ffmpeg="ffmpeg", decode=lambda cmd: a.tobytes(), size=(16, 9))
    assert s["frames"] == 10 and s["pct"] == 0.0


# ---------------------------------------------------------------- silent output
def test_silence_command_drops_audio_without_reencoding():
    cmd = dp.silence_cmd("ffmpeg", "in.mp4", "out.mp4")
    assert "-an" in cmd and cmd[cmd.index("-c:v") + 1] == "copy" and cmd[-1] == "out.mp4"


def test_make_silent_runs_it_and_swaps_the_file(tmp_path):
    src = tmp_path / "a.mp4"
    src.write_bytes(b"with audio")
    ran = []

    def runner(cmd):
        ran.append(cmd)
        (tmp_path / "a.silent.mp4").write_bytes(b"no audio")
        return 0
    dp.make_silent(src, ffmpeg="ffmpeg", run=runner, has_audio=lambda p: True)
    assert src.read_bytes() == b"no audio" and len(ran) == 1


def test_make_silent_leaves_a_silent_file_alone(tmp_path):
    src = tmp_path / "a.mp4"
    src.write_bytes(b"video only")
    dp.make_silent(src, ffmpeg="ffmpeg", run=lambda c: pytest.fail("must not run"), has_audio=lambda p: False)
    assert src.read_bytes() == b"video only"


def test_make_silent_raises_when_ffmpeg_fails(tmp_path):
    src = tmp_path / "a.mp4"
    src.write_bytes(b"x")
    with pytest.raises(RuntimeError):
        dp.make_silent(src, ffmpeg="ffmpeg", run=lambda c: 1, has_audio=lambda p: True)
    assert src.read_bytes() == b"x"


# ---------------------------------------------------------------- CLI
def test_parse_args_defaults_and_lists():
    o = dp.parse_args(["--clips", "a,b,c", "--seconds", "90", "--out", "x.mp4"])
    assert o.clips == ["a", "b", "c"] and o.seconds == 90 and o.out == "x.mp4"
    assert o.no_audio is True and o.lean == "off" and o.extra_clips == [] and o.focus_opacity == 0.25


def test_parse_args_requires_clips_and_out():
    with pytest.raises(SystemExit):
        dp.parse_args(["--seconds", "10"])


def test_lean_with_recording_is_refused_plainly(capsys):
    o = dp.parse_args(["--clips", "a", "--out", "x.mp4", "--lean", "on"])
    assert dp.run_demo(o) == 2
    err = capsys.readouterr().err
    assert "Lean" in err and "recording" in err and "--lean off" in err


def test_unknown_clip_is_reported_before_anything_starts(tmp_path, capsys):
    (tmp_path / "clips" / "real-4b").mkdir(parents=True)
    o = dp.parse_args(["--clips", "real-4b,nope-4b", "--out", str(tmp_path / "x.mp4"), "--library", str(tmp_path)])
    assert dp.run_demo(o) == 2
    assert "nope-4b" in capsys.readouterr().err


def test_record_seconds_flag_exists_on_stage():
    from stage import app
    assert app.parse_args(["--record-seconds", "12"]).record_seconds == 12.0
    assert app.parse_args([]).record_seconds is None


def test_demo_pilot_is_a_cli_command():
    from entheoloom import cli
    assert "demo-pilot" in cli.COMMANDS


def test_stage_is_started_without_vsync_silent_and_on_a_free_port():
    cmd = dp.stage_command("lib", "state", python="py")
    assert "--no-vsync" in cmd and "--no-audio" in cmd and cmd[cmd.index("--port") + 1] == "0"
    assert cmd[cmd.index("--lean") + 1] == "off"


def test_wait_for_fps_returns_when_fast_enough_and_the_best_seen_otherwise():
    seq = iter([5.0, 12.0, 61.0])
    assert dp.wait_for_fps(lambda: {"fps": next(seq)}, sleep=lambda s: None) == 61.0
    t = iter(range(0, 1000, 10))
    got = dp.wait_for_fps(lambda: {"fps": 9.0}, timeout=25, sleep=lambda s: None, clock=lambda: next(t))
    assert got == 9.0


def test_no_do_nothing_option_while_the_screen_is_empty(tmp_path):
    assert all(o.kind == "play" for o in dp.build_menu(LIB, {}, REQ, random.Random(1), allow_nothing=False))
    model = FakeModel(always="1")
    p, stage, lines = make_pilot(model, tmp_path, force_after=99)
    p.tick(1, ticks_left=99)
    assert "do nothing" not in json.loads(lines[-1])["menu"]
    p.tick(2, ticks_left=98)
    assert "do nothing" in json.loads(lines[-1])["menu"]              # offered once something is on screen


def test_the_first_menu_holds_only_required_clips_and_warm_up_asks_once(tmp_path):
    model = FakeModel(always="1")
    p, stage, lines = make_pilot(model, tmp_path, force_after=99)
    p.warm()
    assert len(model.prompts) == 1
    p.tick(1, ticks_left=99)
    assert set(json.loads(lines[-1])["menu"]) <= set(REQ)


def test_warm_up_survives_a_missing_model(tmp_path):
    def boom(prompt, strict=False):
        raise OSError("down")
    p, stage, lines = make_pilot(boom, tmp_path)
    p.warm()
