"""stage.footagesync: the clip's own key moments on the beats that matter, planned shot by shot (offline music videos)."""
import json

import numpy as np
import pytest

from stage import footagesync as fs
from stage import kickgrid as kg
from stage import offline as off
from stage import offline_audio as oa
from stage import reactivity as rx
from tests.stage.test_stage_offline_audio import FakeAsk, ListSink, PlanRenderer, click_track

SR = 48000


def mom(frame, strength=0.9, kind="peak"):
    return dict(frame=frame, strength=strength, kind=kind, label=f"m{frame}")


def weights(n, drop=None):
    w = np.array([1.0 if k % 16 == 0 else 0.85 if k % 4 == 0 else 0.45 if k % 2 == 0 else 0.25 for k in range(n)])
    if drop is not None:
        w[drop] = 2.2
    return w


# ---- moments
def test_a_flash_and_motion_coming_to_rest_are_moments_without_any_model():
    g = np.full((96, 20, 32), 60.0, np.float32)
    for i in range(96):                                              # a bar slides until frame 60 and then stands still
        g[i] += 140.0 * np.exp(-((np.arange(32) - 4 - min(i, 60) / 3.0) / 3.0) ** 2)[None, :]
    ms = fs.motion_moments(g, 24.0)
    assert any(m["label"] == "comes to rest" and 57 <= m["frame"] <= 66 for m in ms)
    f = np.full((96, 20, 32), 60.0, np.float32) + np.random.default_rng(0).normal(0, 1, (96, 20, 32))
    f += 120.0 * np.exp(-((np.arange(96) - 40) / 6.0) ** 2)[:, None, None]
    assert any(m["label"] == "flash" and abs(m["frame"] - 40) <= 2 for m in fs.motion_moments(f, 24.0))


def test_a_still_picture_has_no_moments():
    assert fs.motion_moments(np.full((48, 20, 32), 90.0), 24.0) == []


def test_stored_moments_prefer_a_corrected_beat_map_then_all_vision_events_and_skip_calm():
    ev = [dict(frame=f, kind=k, strength=s) for f, k, s in ((5, "calm", 0.9), (20, "peak", 0.9), (30, "reveal", 0.8), (40, "peak", 0.1))]
    side = dict(vision=dict(status="ok", events=ev), beatmap=dict(source="vision", points=[dict(frame=20, kind="peak", strength=0.9)]))
    ms, src = fs.stored_moments(side)
    assert src == "vision" and [m["frame"] for m in ms] == [20, 30]
    side["beatmap"].update(source="edited", points=[dict(frame=22, kind="peak", strength=0.9)])
    assert fs.stored_moments(side)[1] == "beatmap"
    assert fs.stored_moments({}) == ([], "none") and fs.stored_moments(dict(vision=dict(status="failed"))) == ([], "none")


# ---- the song
def test_the_drop_weighs_most_and_a_single_loud_bar_is_not_one():
    sr, bpm = 8000, 120.0
    t = np.arange(int(sr * 32)) / sr
    x = 0.05 * np.sin(2 * np.pi * 200 * t)
    x[int(16 * sr):] *= 6.0                                          # beat 32 (bar 8): loud from here on
    w, drops = fs.beat_weights(x, sr, bpm, 0.0)
    assert list(drops) == [32] and int(np.argmax(w)) == 32
    y = 0.05 * np.sin(2 * np.pi * 200 * t)
    y[int(16 * sr):int(18 * sr)] *= 6.0                              # one bar only
    assert fs.beat_weights(y, sr, bpm, 0.0)[1] == {}


def test_a_cut_on_a_drop_comes_half_a_cut_earlier():
    assert fs.move_cuts_off_drops([0, 4, 8, 12], {32: 1.0}) == [0, 4, 6, 12]
    assert fs.move_cuts_off_drops([0, 4, 8, 12], {24: 1.0}) == [0, 4, 8, 12]


# ---- one shot
def test_the_strongest_moment_lands_on_the_drop_and_the_clip_always_runs_forward():
    s = fs.plan_shot("c", [mom(40, 0.6), mom(90, 1.0), mom(130, 0.6)], 192, 24.0, 120.0, 16, 32, weights(64, drop=24))
    assert (24, 90) in [(b, m["frame"]) for b, m in s.hits]
    assert s.position(24.0) * 192 == pytest.approx(90, abs=0.01)
    f = [s.frame(b) for b in np.arange(16, 32, 0.05)]
    assert np.all(np.diff(f) > 0)
    for b, m in s.hits:
        assert b == int(b) and s.position(b) * 192 == pytest.approx(m["frame"], abs=0.01)


def test_the_speed_between_moments_stays_near_the_clips_own():
    s = fs.plan_shot("c", [mom(40), mom(90), mom(130)], 192, 24.0, 175.0, 0, 16, weights(64))
    fpb = 24.0 * 60 / 175
    ks = [(b, s.frame(b)) for b, _ in s.hits]
    for (b0, f0), (b1, f1) in zip(ks, ks[1:]):
        assert fs.SPEED_MIN - 1e-6 <= (f1 - f0) / ((b1 - b0) * fpb) <= fs.SPEED_MAX + 1e-6


def test_the_speed_kicks_up_on_the_beat_and_eases_off_after_it():
    s = fs.plan_shot("c", [mom(90, 1.0)], 192, 24.0, 120.0, 0, 16, weights(64))
    b = s.hits[0][0]
    v = lambda x: (s.frame(x + 0.05) - s.frame(x)) / 0.05           # noqa: E731
    assert v(b) > 1.5 * v(b + 1.5)


def test_a_clip_with_no_moments_still_plays_at_its_own_mean_speed():
    s = fs.plan_shot("c", [], 48, 24.0, 120.0, 0, 16, weights(64))
    assert s.hits == [] and s.frame(16) - s.frame(0) == pytest.approx(16 * 12.0, rel=0.01)


def test_a_short_clip_repeats_its_moment_on_beats():
    s = fs.plan_shot("c", [mom(30, 1.0)], 48, 24.0, 122.0, 0, 16, weights(64))
    assert {4, 8, 12} <= {b for b, _ in s.hits}


# ---- the video
def sync(clips, drop=None):
    return fs.FootageSync(clips.get, 120.0, weights(64, drop), {drop: 1.0} if drop else {})


def test_prefer_leaves_out_clips_without_moments_and_keeps_the_best_for_the_drop():
    c = {n: dict(id=n, frames=192, fps=24.0, moments=ms, source="vision")
         for n, ms in dict(big=[mom(60, 1.0), mom(110, 0.9)], small=[mom(60, 0.6), mom(110, 0.6)], none=[]).items()}
    s = sync(c, drop=40)
    assert s.prefer(["none", "small", "big"], 32, 48) == ["big"]
    assert s.prefer(["none", "small", "big"], 0, 16, keep_for="big") == ["small"]
    assert s.prefer(["none"], 0, 16) == ["none"]


def test_positions_are_answered_only_for_the_planned_clip():
    c = dict(a=dict(id="A", frames=192, fps=24.0, moments=[mom(60)], source="vision"),
             b=dict(id="B", frames=192, fps=24.0, moments=[mom(80)], source="vision"))
    s = sync(c)
    s.add("a", 0, 16)
    s.add("b", 16, 32)
    assert s.position("A", 3.0) is not None and s.position("A", 20.0) is None and s.position("B", 20.0) is not None
    assert s.position("A", -5.0) is not None                          # the lead-in before the downbeat belongs to the first shot


def _drive(tmp_path, **kw):
    from stage.library import Library
    from tests.stage.test_stage_offline import make_clip
    lib = tmp_path / "lib"
    for n in ("hero-19b", "a-4b", "b-4b"):
        make_clip(lib, n, beats=4)
    library = Library(lib)
    library.rescan()
    ids = off.library_ids(library)
    clock, grid = off.FixedStepClock(24), oa.BeatGrid(120.0, 0.5)
    x = click_track(18.0, bpm=120.0, first=0.5)
    clip_of = lambda s: dict(id=ids[s], frames=48, fps=24.0, moments=[mom(20, 1.0)], source="vision")    # noqa: E731
    mv = oa.MusicVideo(lib, tmp_path / "state", clock, x, SR, grid, library=library, clip_of=clip_of, **kw)
    seen = []

    class R(PlanRenderer):
        def __call__(self, plan, dt):
            for layer in plan.get("layers") or ():
                for d in layer.get("draws") or ():
                    if layer.get("opacity", 1.0) > 0:
                        seen.append((self.clock() - mv.start, d["clip_id"], d["position"], plan["beat"]))
            return super().__call__(plan, dt)
    try:
        rend = R(clock)
        rend.clock = clock
        rep = mv.run(rend, ListSink(), FakeAsk(), hero="hero-19b", clips=["a-4b", "b-4b"], extras=[], seconds=16.0, cut_bars=2,
                     hero_every=4, preset="rich", log=lambda line: None)
    finally:
        mv.close()
        library.close()
    return rep, seen, mv


def test_the_rendered_take_shows_each_moment_on_its_beat(tmp_path):
    rep, seen, mv = _drive(tmp_path, footage_sync="on")
    assert len(rep["shots"]) == len(rep["slots"]) and all(s["hits"] for s in rep["shots"])
    for s in rep["shots"]:
        for h in s["hits"]:
            t = 0.5 + h["beat"] * 0.5
            got = [p for (a, c, p, b) in seen if abs(a - t) < 1e-6]
            if got:
                assert got[0] * 48 == pytest.approx(h["frame"], abs=0.05)
    assert mv.engine.reactor._moments
    for t, c, p, b in seen:                                          # before the downbeat (0.5 s) the first shot runs in, on the same line
        if 0.0 <= t < 0.45:
            assert p == pytest.approx(mv.sync.position(c, (t - 0.5) * 2.0), abs=1e-6)


def test_off_is_the_default_and_leaves_the_transport_and_the_reactor_alone(tmp_path):
    rep, seen, mv = _drive(tmp_path)
    assert mv.sync is None and mv.engine.transport.footage_at is None and mv.engine.reactor._moments is None and rep["shots"] == []


# ---- effects follow the footage
def test_effects_away_from_a_footage_moment_shrink_and_a_quiet_bar_line_does_not_flash():
    def run(moments):
        r = rx.Reactor(2.0)
        r.set_schedule(dict(kick=dict(t=[2.0, 4.0], strength=[0.6, 0.6])))
        if moments is not None:
            r.add_moments(moments)
        return [r.step(dict(low=.3, mid=.3, high=.3, level=.5, beat=i / 30.0, bpm=120.0, beats_per_bar=4.0), 1 / 60) for i in range(330)]
    base, tied = run(None), run([(4.0, 1.0)])
    k = lambda o, t: max(f["rx.kick"] for f in o[int(t * 60) - 1:int(t * 60) + 8])      # noqa: E731
    assert k(tied, 2.0) < 0.6 * k(base, 2.0) and k(tied, 4.0) >= k(base, 4.0)
    assert max(f["rx.flash"] for f in tied[115:135]) < max(f["rx.flash"] for f in base[115:135])


def test_steady_four_on_the_floor_kicks_weigh_nearly_alike():
    assert kg.steady_beats([True] * 10 + [False] + [True] * 3, False).tolist() == [True] * 10 + [False] * 4
    assert not kg.steady_beats([True] * 10, True).any()

    def peaks(steady):
        r = rx.Reactor(2.0)
        t = np.arange(8) * 0.5
        r.set_schedule(dict(kick=dict(t=t, strength=np.ones(8), steady=np.full(8, steady))))
        o = [r.step(dict(beat=i / 30.0, bpm=120.0, beats_per_bar=4.0, level=.5), 1 / 60) for i in range(240)]
        return max(f["rx.kick"] for f in o[150:160]) / max(f["rx.kick"] for f in o[120:130])
    assert peaks(True) > 1.3 * peaks(False)


# ---- the command
def test_the_flag_needs_a_soundtrack_and_parses(capsys, tmp_path):
    base = ["--clips", "a", "--out", "x.mp4"]
    assert off.parse_args(base).footage_sync is None
    assert off.parse_args(base + ["--audio", "s.wav", "--footage-sync", "on"]).footage_sync == "on"
    assert off.main(base + ["--footage-sync", "on", "--state", str(tmp_path)]) == 2 and "--footage-sync" in capsys.readouterr().err


def test_more_clips_than_shots_is_said_before_the_render_and_is_not_a_failure():
    slots = oa.schedule(36.0, oa.BeatGrid(122.0, 0.0), 2, 4)
    assert oa.shots_short(slots, list("abcde"), "h") == 1 and oa.shots_short(slots, list("abcd"), "h") == 0
    assert oa.shots_short(slots[:1], ["a"], None) == 0


def test_the_loader_reads_a_library_clip_without_writing(tmp_path):
    d = tmp_path / "clips" / "x"
    d.mkdir(parents=True)
    (d / "x.loop.json").write_text(json.dumps(dict(frames=1, fps=dict(num=1, den=2))))
    assert fs.clip_loader(tmp_path, "ffmpeg", dict(x="1"))("x") is None        # a still
    assert fs.clip_loader(tmp_path, "ffmpeg", dict(x="1"))("gone") is None


def test_beat_warp_alone_knows_which_clips_have_a_map_and_prefers_them(tmp_path):
    for n, bm in (("a", dict(points=[dict(frame=3)])), ("b", dict(points=[])), ("c", None)):
        d = tmp_path / "clips" / n
        d.mkdir(parents=True)
        (d / f"{n}.loop.json").write_text(json.dumps(dict(beatmap=bm)))
    assert oa.clips_with_beat_maps(tmp_path, ["a", "b", "c", "gone"]) == {"a"}


def test_the_pilot_offers_only_the_preferred_clips():
    from stage import demo_pilot as dp
    asked = []

    def ask(prompt, strict=False, choices=None):
        asked.append(choices)
        return dict(answer=choices[0], constrained=True)
    p = dp.Pilot([], ["a", "b", "c"], ask, lambda cmds: True, layers=1, log=lambda s: None, ids=dict(a=1, b=2, c=3),
                 prefer=lambda cs: [c for c in cs if c == "b"] or cs)
    p.scene[0] = "a"
    p.tick(1, 5)
    assert any("b" in c for c in asked[0]) and not any(c.split()[-1] == "c" for c in asked[0])


def test_an_uncorrected_reading_of_the_local_model_yields_to_the_clips_motion():
    assert fs.weak_reading(dict(vision=dict(backend="local"), beatmap=dict(source="vision")))
    assert not fs.weak_reading(dict(vision=dict(backend="local"), beatmap=dict(source="edited")))
    assert not fs.weak_reading(dict(vision=dict(backend="agy"))) and not fs.weak_reading({})


def test_a_moment_that_fills_the_picture_outweighs_a_small_one_and_wins_the_drop():
    g = np.full((96, 20, 32), 60.0, np.float32)
    g[30:, 9:11, 15:17] = 200.0                                       # a dot appears
    g[70:] = 200.0                                                    # the whole picture changes
    small, big = fs.weigh_by_sight([mom(30, 0.9), mom(70, 0.9)], g, 24.0)
    assert big["strength"] == pytest.approx(0.9) and small["strength"] < 0.65
    c = dict(a=dict(id="a", frames=192, fps=24.0, moments=[mom(60, 0.6), mom(80, 0.6), mom(110, 0.6)], source="vision"),
             b=dict(id="b", frames=192, fps=24.0, moments=[mom(90, 1.0)], source="vision"))
    assert sync(c, drop=40).for_drop(["a", "b"], 32, 48) == "b"


def test_the_drum_coming_in_is_a_drop_even_when_the_level_does_not_jump():
    x = 0.1 * np.sin(2 * np.pi * 200 * np.arange(8000 * 32) / 8000)
    kicks = dict(t=np.arange(32, 64) * 0.5, strength=np.ones(32))
    assert list(fs.beat_weights(x, 8000, 120.0, 0.0, kicks)[1]) == [32]
    assert fs.beat_weights(x, 8000, 120.0, 0.0, dict(t=np.arange(0, 64) * 0.5, strength=np.ones(64)))[1] == {}


def test_a_still_stretch_is_hurried_through_instead_of_shown():
    e = np.r_[np.full(60, 1.0), np.full(100, 0.01), np.full(32, 1.0)]                 # frames 60..160 stand still
    s = fs.plan_shot("c", [mom(50, 1.0), mom(170, 1.0)], 192, 24.0, 120.0, 0, 16, weights(64), energy=e)
    still = [b for b in np.arange(0, 16, 0.1) if 62 <= s.frame(b) % 192 < 160]
    assert len(still) * 0.1 < 6.5                                                     # 8.2 beats at its own speed


def test_a_lively_clip_suits_the_loud_passage_and_a_calm_one_the_quiet():
    c = {n: dict(id=n, frames=192, fps=24.0, moments=[mom(60, 0.9), mom(110, 0.9)], source="vision", energy=np.full(192, v))
         for n, v in (("lively", 12.0), ("calm", 0.5))}
    s = fs.FootageSync(c.get, 120.0, weights(64), levels=np.r_[np.zeros(32), np.ones(32)])
    assert s.prefer(["lively", "calm"], 0, 16)[0] == "calm" and s.prefer(["lively", "calm"], 40, 56)[0] == "lively"
    assert fs.beat_levels(np.ones(8000 * 8) * 0.1, 8000, 120.0, 0.0).tolist() == [0.5] * 16


def test_beat_lock_tells_motion_on_the_beat_from_motion_between_and_from_noise():
    fps, bpm, down = 60, 120.0, 0.25
    t = (np.arange(1800) + 0.5) / fps
    pulse = lambda late: 5.0 + 5.0 * np.exp(-((t - down - late) % 0.5) / 0.1)      # noqa: E731
    noise = np.random.default_rng(3).normal(0, 0.5, len(t))
    assert fs.beat_lock(pulse(0.0) + noise, fps, bpm, down, cuts=[10.0])["passed"]
    assert not fs.beat_lock(pulse(0.25) + noise, fps, bpm, down)["passed"]
    assert not fs.beat_lock(np.abs(5.0 + noise), fps, bpm, down)["passed"]
    assert not fs.beat_lock(pulse(0.0)[:60], fps, bpm, down)["passed"]


def test_a_required_clip_kept_for_later_is_not_offered_or_forced_early():
    from stage import demo_pilot as dp
    menus = []

    def ask(prompt, strict=False, choices=None):
        menus.append(choices)
        return dict(answer=choices[0], constrained=True)
    p = dp.Pilot(["big"], ["a", "b", "c"], ask, lambda cmds: True, layers=1, log=lambda s: None, ids=dict(a=1, b=2, c=3, big=4),
                 prefer=lambda cs: [c for c in cs if c != "big"] or cs, force_after=1)
    p.tick(0, 7)                                                     # nothing showing yet: the kept clip is not offered either
    assert menus and not any("big" in c for c in menus[0]) and p.played == []
    menus.clear()
    p.scene[0] = "a"
    p.misses = 5
    p.tick(1, 6)
    assert menus and not any("big" in c for c in menus[0]) and p.played == []
    p.tick(2, 1)                                                     # the last chance: it is shown
    assert p.played == ["big"]


def test_a_burst_named_beside_its_climax_is_moved_to_it_and_a_change_without_one_is_not():
    g = np.full((96, 20, 32), 60.0, np.float32) + 150.0 * np.exp(-((np.arange(96) - 45) / 5.0) ** 2)[:, None, None]
    assert [m["frame"] for m in fs.at_climax([mom(50, kind="peak")], g, 24.0)] == [45]
    assert [m["frame"] for m in fs.at_climax([mom(50, kind="transition")], g, 24.0)] == [50]
    assert [m["frame"] for m in fs.at_climax([mom(50, kind="reveal")], np.full((96, 20, 32), 60.0), 24.0)] == [50]


def test_a_cut_to_the_same_looking_picture_is_avoided_and_a_bad_loop_point_is_not_crossed():
    r = np.random.default_rng(0)
    a, b = r.uniform(0, 255, (20, 32)), r.uniform(0, 255, (20, 32))
    c = {n: dict(id=n, frames=192, fps=24.0, moments=[mom(60, s), mom(110, s)], source="vision", gray=np.repeat(p[None], 192, 0))
         for n, p, s in (("x", a, 0.9), ("same", a, 0.9), ("other", b, 0.8))}
    s = sync(c)
    s.add("x", 0, 16)
    assert s.prefer(["same", "other"], 16, 32)[0] == "other"
    e = np.full(192, 5.0)
    e[0] = 40.0
    p = fs.plan_shot("c", [mom(30, 0.6), mom(90, 0.6), mom(150, 0.6)], 192, 24.0, 175.0, 0, 16, weights(64), energy=e)
    assert int(p.frame(0.0) // 192) == int(p.frame(15.99) // 192)
