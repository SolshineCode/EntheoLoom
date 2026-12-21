"""--hero-continue: the hero is a long clip held on the stable layer. It is launched once, runs at its own frame rate
(free), is protected, and its returns show it again from where it left off: it is paused while hidden, so across all
its returns it plays straight through to its last frame before it wraps, and is never restarted from frame 0 by a
return or by the beat clock's resync on the downbeat. The demo pilot's cuts happen on the layer under it."""
import numpy as np
import pytest

from stage import offline as off
from stage import offline_audio as oa
from tests.stage.test_stage_offline_audio import SR, FakeAsk, ListSink, click_track

FPS = 24
SECONDS = 24.0
HERO_FRAMES = 48                         # make_clip: 48 frames whatever the beats


class LayerRenderer:
    """Fake GL that keeps, per frame, every layer's opacity and draws (clip id and frame index)."""

    def __init__(self, clock):
        self.clock, self.calls = clock, []

    def __call__(self, plan, dt):
        layers = []
        for layer in plan.get("layers") or ():
            layers.append(dict(layer=layer["layer"], opacity=float(layer.get("opacity", 1.0)), blend=layer.get("blend"),
                               draws=[(d.get("clip_id"), d.get("frame")) for d in layer.get("draws") or ()]))
        self.calls.append(dict(t=self.clock(), layers=layers))
        return np.zeros((2, 4, 3), np.uint8)

    def close(self):
        pass


def _drive(tmp_path, continue_=True, seconds=SECONDS, posted=None, downbeat=0.5):
    lib = tmp_path / "lib"
    from tests.stage.test_stage_offline import make_clip
    for n in ("hero-19b", "a-4b", "b-4b", "c-4b"):
        make_clip(lib, n, beats=19 if n.startswith("hero") else 4)
    from stage.library import Library
    library = Library(lib)
    library.rescan()
    clock = off.FixedStepClock(FPS)
    grid = oa.BeatGrid(120.0, downbeat)
    mv = oa.MusicVideo(lib, tmp_path / "state", clock, click_track(seconds, first=downbeat), SR, grid, library=library)
    if posted is not None:
        real = mv.engine.submit

        def spy(c, source=None, who=None):
            posted.append((dict(c), source))
            return real(c, source=source, who=who)
        mv.engine.submit = spy
    rend = LayerRenderer(clock)
    states = []
    real_frame = mv.engine.frame

    def frame(dt):
        p = real_frame(dt)
        states.append(mv.engine.transport.state()["playing"].get("1"))
        return p
    mv.engine.frame = frame
    try:
        res = mv.run(rend, ListSink(), FakeAsk(), hero="hero-19b", clips=["a-4b", "b-4b", "c-4b"], extras=[],
                     seconds=seconds, cut_bars=1, hero_every=2, preset="mv", log=lambda line: None,
                     hero_continue=continue_)
    finally:
        mv.close()
        library.close()
    ids = off.library_ids(Library(lib))
    rec = [c for c in rend.calls if c["t"] >= mv.start - 1e-9]
    return res, rec, ids, grid, mv, states[-len(rec):]


def visible(call):
    """(clip id, frame) of the topmost layer that is seen (opacity above zero and something drawn), or None."""
    for layer in sorted(call["layers"], key=lambda l: -l["layer"]):
        if layer["opacity"] > 1e-6 and layer["draws"]:
            return layer["draws"][0]
    return None


def test_the_hero_is_held_on_a_stable_protected_layer_above_the_cuts(tmp_path):
    res, rec, ids, grid, mv, states = _drive(tmp_path)
    hero = ids["hero-19b"]
    lay = mv.engine.comp.layers[1]
    assert lay.stable
    on1 = [s for s in states if s]
    assert on1 and all(s["protected"] for s in on1)
    for c in rec:                                    # the hero lives on layer 1 only; the cuts on layer 0 only
        for layer in c["layers"]:
            ids_here = {d[0] for d in layer["draws"]}
            if layer["layer"] == 1:
                assert ids_here <= {hero}
            else:
                assert hero not in ids_here


def test_returns_show_the_hero_on_schedule_and_the_cuts_in_between(tmp_path):
    res, rec, ids, grid, mv, _ = _drive(tmp_path)
    hero = ids["hero-19b"]
    shown = [visible(c) for c in rec]
    assert shown[0] and shown[0][0] == hero          # it opens the take
    for s in res["slots"]:
        f = grid.frame_of(s.bar * 4, FPS)
        if f < len(shown) and shown[f]:
            assert (shown[f][0] == hero) == s.hero, (s, f)
    assert shown[-1][0] == hero                      # and closes it


def test_the_hero_never_restarts_its_frames_advance_across_every_return(tmp_path):
    res, rec, ids, grid, mv, _ = _drive(tmp_path)
    hero = ids["hero-19b"]
    frames = [v[1] for v in (visible(c) for c in rec) if v and v[0] == hero]
    assert len(frames) > HERO_FRAMES                 # long enough to see a whole pass and a wrap
    wraps = 0
    for a, b in zip(frames, frames[1:]):
        step = (b - a) % HERO_FRAMES
        assert step <= 2, (a, b)                     # 24 fps clip at 24 fps: a frame at a time (a rounding wobble at
        if b < a:                                    # most), and a return resumes on the next frame
            wraps += 1
            assert a >= HERO_FRAMES - 2 and b <= 1   # a wrap only after its last frame: it played to its end
    assert wraps >= 1
    assert frames[0] == 0


def test_the_downbeat_resync_does_not_restart_the_hero(tmp_path):
    res, rec, ids, grid, mv, _ = _drive(tmp_path)
    hero = ids["hero-19b"]
    f = grid.frame_of(0, FPS)                         # the downbeat's frame
    before, at = visible(rec[f - 1]), visible(rec[f + 1])
    assert before[0] == at[0] == hero and at[1] > before[1] > 0


def test_the_hero_is_launched_once_and_the_pilot_only_cuts_layer_0(tmp_path):
    posted = []
    _drive(tmp_path, posted=posted)
    launches = [c for c, _ in posted if c.get("cmd") == "launch_cell"]
    assert [c for c in launches if c["layer"] == 1] and len([c for c in launches if c["layer"] == 1]) == 1
    assert all(c["layer"] in (0, 1) for c in launches)


def test_without_the_flag_the_hero_still_relaunches_on_layer_0(tmp_path):
    posted = []
    res, rec, ids, grid, mv, _ = _drive(tmp_path, continue_=False, posted=posted)
    hero_launches = [c for c, _ in posted if c.get("cmd") == "launch_cell" and c["layer"] == 0
                     and c["column"] == 3]
    assert len(hero_launches) > 2                    # the old behaviour: a relaunch per return


def test_the_flag_is_on_the_command_line():
    o = off.parse_args(["--clips", "a", "--out", "x.mp4", "--offline", "--audio", "s.wav", "--hero", "h",
                        "--hero-continue"])
    assert o.hero_continue is True
    o = off.parse_args(["--clips", "a", "--out", "x.mp4", "--offline", "--audio", "s.wav", "--hero", "h"])
    assert o.hero_continue is False


@pytest.mark.parametrize("downbeat", [0.5, 0.8, 1.3])
def test_the_take_opens_on_the_heros_first_frame_the_pre_roll_does_not_use_it_up(tmp_path, downbeat):
    res, rec, ids, grid, mv, _ = _drive(tmp_path, seconds=6.0, downbeat=downbeat)
    v = visible(rec[0])
    assert v[0] == ids["hero-19b"] and v[1] == 0          # written frame 0 shows the hero's frame 0
    assert mv.start_frame > 0                             # there was a pre-roll, and the hero waited through it


def test_while_the_hero_shows_the_cut_layer_under_it_is_hidden_so_nothing_mixes_in(tmp_path):
    # a clip without alpha on an "alpha" layer is luma-keyed and the layer under it shows through its dark parts;
    # the cut layer is hidden while the hero shows (and the pilot's own opacity commands cannot bring it back early)
    res, rec, ids, grid, mv, _ = _drive(tmp_path)
    seen = 0
    for c in rec:
        by = {l["layer"]: l for l in c["layers"]}
        if 1 in by and by[1]["opacity"] > 1e-6 and by[1]["draws"]:
            seen += 1
            assert 0 not in by or by[0]["opacity"] <= 1e-6 or not by[0]["draws"]
        elif 0 in by and by[0]["draws"]:
            assert by[0]["opacity"] == pytest.approx(1.0)
    assert seen > 0
