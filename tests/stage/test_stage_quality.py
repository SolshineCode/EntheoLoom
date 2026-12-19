"""The report card for recordings (stage.quality): repeated and black frames, lead-in, coverage, hero visibility, CLI."""
import json
import random
import shutil
import subprocess

import numpy as np
import pytest

from stage import demo_pilot as dp
from stage import quality as q

FPS = 30.0
H, W = 18, 32


def moving(n, colour=(120, 120, 120), seed=0, amp=30):
    """n frames around `colour`, each different from the one before (a smooth, moving picture)."""
    rng = np.random.default_rng(seed)
    base = np.array(colour, np.int16)
    out = [np.clip(base + rng.integers(-amp, amp + 1, (H, W, 3)), 0, 255).astype(np.uint8) for _ in range(n)]
    return out


def still(n, colour=(120, 120, 120)):
    f = np.zeros((H, W, 3), np.uint8) + np.array(colour, np.uint8)
    return [f.copy() for _ in range(n)]


def black(n):
    return still(n, (0, 0, 0))


# ---------------------------------------------------------------- frame statistics
def test_smooth_video_passes_every_frame_gate():
    card = q.report_card(frames=moving(300), fps=FPS)
    assert card.passed, card.text()
    s = card.stats
    assert s["repeat_pct"] == 0.0 and s["longest_freeze"] == 0 and s["black_pct"] == 0.0 and s["longest_black"] == 0


def test_a_long_freeze_fails():
    frames = moving(100) + still(q.MAX_FREEZE + 20) + moving(100, seed=1)
    card = q.report_card(frames=frames, fps=FPS)
    assert not card.passed
    assert card.stats["longest_freeze"] == q.MAX_FREEZE + 19
    assert any("freeze" in f for f in card.failures)


def test_a_black_stretch_in_the_middle_fails():
    frames = moving(200) + black(q.MAX_BLACK_RUN + 10) + moving(200, seed=2)
    card = q.report_card(frames=frames, fps=FPS)
    assert card.stats["longest_black"] == q.MAX_BLACK_RUN + 10
    assert any("black" in f for f in card.failures)


def test_short_leading_black_is_a_lead_in_and_not_counted():
    frames = black(int(FPS * 0.9)) + moving(300)
    card = q.report_card(frames=frames, fps=FPS)
    assert card.passed, card.text()
    assert card.stats["lead_in"] == int(FPS * 0.9) and card.stats["black"] == 0


def test_the_default_lead_in_is_the_one_second_leading_black_limit():
    assert q.LEAD_IN_S == q.MAX_LEAD_BLACK_S == 1.0
    card = q.report_card(frames=black(int(FPS * 1.5)) + moving(300), fps=FPS)
    assert not card.passed and any("leading black" in f for f in card.failures)


def test_black_over_ten_percent_of_all_frames_fails_and_too_few_measured_fails():
    card = q.report_card(frames=moving(100) + black(30) + moving(100, seed=4), fps=FPS)      # 13% black
    assert any("of all the frames are black" in f for f in card.failures)
    card = q.report_card(frames=moving(300), fps=FPS, seconds=20)
    assert any("measured" in f for f in card.failures)
    assert q.report_card(frames=moving(300), fps=FPS, seconds=10).passed


def test_leading_black_longer_than_the_lead_in_counts():
    frames = black(int(FPS * 6)) + moving(300)
    card = q.report_card(frames=frames, fps=FPS, lead_in_s=2.0)
    assert card.stats["lead_in"] == int(FPS * 2)
    assert card.stats["black"] == int(FPS * 4)
    assert not card.passed


def test_lead_in_is_configurable():
    frames = black(int(FPS * 6)) + moving(1800)            # a long take: the 6 s are under 10% of all its frames
    assert q.report_card(frames=frames, fps=FPS, lead_in_s=8.0).passed


def test_black_frames_do_not_also_count_as_a_freeze():
    frames = moving(200) + black(10) + moving(200, seed=3)
    card = q.report_card(frames=frames, fps=FPS)
    assert card.stats["longest_freeze"] == 0 and card.stats["black"] == 10


def test_existing_repeat_check_still_works_from_the_demo_pilot():
    assert dp.repeat_stats is q.repeat_stats and dp.frame_verdict is q.frame_verdict and dp.check_recording is q.check_recording


# ---------------------------------------------------------------- the pick log
def pick_log(tmp_path, ticks, required, missing=()):
    p = tmp_path / "demo.picks.jsonl"
    lines = [json.dumps(dict(tick=i + 1, t=t, choice=c, confirmed=ok, forced=False, skipped=False))
             for i, (t, c, ok) in enumerate(ticks)]
    lines.append(json.dumps(dict(final=True, coverage=dict(required=required, played=[c for c in required if c not in missing],
                                                          forced=[], skipped_ticks=0), missing=list(missing))))
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_read_picks_gives_hero_segments_until_the_next_tick(tmp_path):
    log = pick_log(tmp_path, [(0.0, "red", True), (5.0, "extra", True), (10.0, "blue", True), (15.0, "do nothing", None)],
                   ["red", "blue"])
    picks = q.read_picks(log)
    assert picks["required"] == ["red", "blue"] and picks["missing"] == []
    assert picks["heroes"] == [("red", 0.0, 5.0), ("blue", 10.0, 15.0)]


def test_unconfirmed_launches_are_not_hero_segments(tmp_path):
    log = pick_log(tmp_path, [(0.0, "red", False), (5.0, "red", True)], ["red"])
    assert q.read_picks(log)["heroes"] == [("red", 5.0, None)]


def test_missing_required_clip_fails_coverage(tmp_path):
    log = pick_log(tmp_path, [(0.0, "red", True)], ["red", "blue"], missing=["blue"])
    card = q.report_card(frames=moving(300, (200, 30, 30)), fps=FPS, picks=log, thumbs={"red": still(1, (200, 30, 30))[0]})
    assert not card.passed
    assert any("blue" in f for f in card.failures)


# ---------------------------------------------------------------- hero visibility
RED, BLUE = (200, 40, 40), (40, 40, 200)


def test_visibility_is_high_for_the_clip_and_low_for_something_else():
    thumb = moving(1, RED, seed=9)[0]
    assert q.visibility(moving(1, RED, seed=4)[0], thumb) > 0.6
    assert q.visibility(moving(1, BLUE, seed=4)[0], thumb) < 0.2


def test_hero_visible_passes_and_hidden_fails(tmp_path):
    log = pick_log(tmp_path, [(0.0, "red", True), (5.0, "blue", True)], ["red", "blue"])
    thumbs = {"red": moving(1, RED, seed=7)[0], "blue": moving(1, BLUE, seed=8)[0]}
    shown = moving(150, RED) + moving(150, BLUE, seed=1)
    card = q.report_card(frames=shown, fps=FPS, picks=log, thumbs=thumbs)
    assert card.passed, card.text()
    assert card.hero["red"] > q.HERO_MIN and card.hero["blue"] > q.HERO_MIN

    buried = moving(150, (40, 200, 40)) + moving(150, BLUE, seed=1)      # something green covers the red clip
    card = q.report_card(frames=buried, fps=FPS, picks=log, thumbs=thumbs)
    assert not card.passed
    assert card.hero["red"] < q.HERO_MIN
    assert any("red" in f and "visib" in f for f in card.failures)


def test_hero_without_a_thumbnail_is_reported_not_failed(tmp_path):
    log = pick_log(tmp_path, [(0.0, "red", True)], ["red"])
    card = q.report_card(frames=moving(300, RED), fps=FPS, picks=log, thumbs={})
    assert card.passed and card.hero["red"] is None
    assert "no thumbnail" in card.text()


def test_thumbnail_is_found_from_the_sidecar_or_the_slug(tmp_path):
    from PIL import Image
    d = tmp_path / "clips" / "red"
    d.mkdir(parents=True)
    Image.fromarray(still(1, RED)[0]).save(d / "pic.jpg")
    (d / "red.loop.json").write_text(json.dumps(dict(thumbnail="pic.jpg")), encoding="utf-8")
    t = q.load_thumb(tmp_path, "red")
    assert t is not None and t.shape[2] == 3 and abs(int(t[..., 0].mean()) - RED[0]) < 10
    assert q.load_thumb(tmp_path, "nope") is None


def test_card_text_is_short_and_says_pass_or_fail():
    card = q.report_card(frames=moving(300), fps=FPS)
    text = card.text()
    assert len(text.splitlines()) <= 12
    assert "PASS" in text.splitlines()[-1]
    card = q.report_card(frames=moving(10) + still(200), fps=FPS)
    assert "FAIL" in card.text().splitlines()[-1]


# ---------------------------------------------------------------- real files
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not on the PATH")


def write_mp4(path, frames, fps=FPS):
    h, w = frames[0].shape[:2]
    cmd = [shutil.which("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def big(frames, s=4):
    return [np.repeat(np.repeat(f, s, axis=0), s, axis=1) for f in frames]


@needs_ffmpeg
def test_report_card_reads_a_real_frozen_file(tmp_path):
    out = tmp_path / "frozen.mp4"
    write_mp4(out, big(moving(60) + still(90) + moving(60, seed=5)))
    card = q.report_card(out, shutil.which("ffmpeg"))
    assert card.fps == pytest.approx(FPS, rel=0.01)
    assert card.stats["longest_freeze"] >= 80
    assert not card.passed


@needs_ffmpeg
def test_cli_report_card_exit_codes(tmp_path, capsys):
    good, bad = tmp_path / "good.mp4", tmp_path / "bad.mp4"
    write_mp4(good, big(moving(120)))
    write_mp4(bad, big(moving(30) + black(90) + moving(30, seed=1)))
    assert q.main([str(good)]) == 0
    assert q.main([str(bad)]) == 1
    assert "black" in capsys.readouterr().out.lower()
    assert q.main([str(tmp_path / "missing.mp4")]) == 2


def test_report_card_is_a_cli_command():
    from entheoloom import cli
    assert "report-card" in cli.COMMANDS


def test_pilot_ticks_carry_their_time_in_the_recording():
    lines, clock = [], iter(float(i) for i in range(1000))
    p = dp.Pilot(required=["a"], extras=["b"], ask=lambda *a, **k: "1", post=lambda c: True, live=None, layers=2,
                 rng=random.Random(1), log=lines.append, sleep=lambda s: None, clock=lambda: next(clock))
    p.run(ticks=3, interval=5.0)
    ticks = [json.loads(x) for x in lines if '"tick"' in x]
    assert all(isinstance(t["t"], float) for t in ticks)
    assert ticks[0]["t"] >= 0.0 and ticks[1]["t"] > ticks[0]["t"]
