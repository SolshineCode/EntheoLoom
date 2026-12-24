"""Neon that knows depth as a Room look: where its lines come from (stage.mapping.depthsource), its controls, and the output (a small made-up room)."""
import json
import time

import numpy as np
import pytest

pytest.importorskip("cv2")
from stage.mapping import depthsource as DS, room as R, strokes as S
from test_stage_room_look import ON, SIZE, Show, box, ctx, store  # noqa: F401

WALL, LEAF = dict(corners=box(0, 0, 320, 200), role="wall"), dict(corners=box(120, 15, 160, 115), role="object")
V = dict(ON, room_kind=7.0)


def room(folder, name="space.npz", near=0.0):
    """A wall 1.1 away with a slender leaf before it, as the scan saves it."""
    step, (w, h) = 2, SIZE
    y, x = (np.mgrid[0:h // step, 0:w // step] + 0.5) * step
    z = np.full(x.shape, 1.1, np.float32)
    leaf = ((x - 140) / 20) ** 2 + ((y - 65) / 46) ** 2 < 1
    z[leaf] = 0.8 - near
    walls = {} if name != "space.npz" else dict(walls=np.array([[0, 0, -1.0, 0, 0, 1.1]]))
    np.savez(folder / name, version=1, z=z, broad=z, here=np.full(z.shape, 255, np.uint8), focal=300.0, centre=np.array((160.0, 100.0)), size=np.array(SIZE), step=step,
             pieces=np.ones(z.shape, np.int16), report='{"words": ["good"]}', **walls)
    return folder / name


def sset(*surfaces):
    return store(*surfaces).output().set


RINGS = [[[(120, 15), (160, 15), (160, 115), (120, 115)]]]


def table(lines):
    return np.frombuffer(lines.table, np.float32).reshape(-1, len(S.COLUMNS))


def test_the_lines_are_worked_out_once_and_kept(tmp_path, monkeypatch):
    room(tmp_path)
    s, calls, work = DS.Source(threaded=False), [], DS.work
    monkeypatch.setattr(DS, "work", lambda *a: (calls.append(a), work(*a)))
    m = sset(WALL, LEAF)
    got = s.get(tmp_path, m, lambda q: RINGS)
    assert s.error == "" and got.count == len(table(got)) > 50 and (table(got)[:, 12] == S.THREAD).any()
    assert s.get(tmp_path, m, lambda q: 1 / 0) is got, "asked again nothing is done, not even the outlines are read"
    m.rev += 1
    assert s.get(tmp_path, m, lambda q: RINGS) is got, "a surface was only chosen: the same lines, nothing new for the card"
    again = DS.Source(threaded=False).get(tmp_path, m, lambda q: RINGS)
    assert len(calls) == 1 and np.array_equal(table(again), table(got)), "after a restart they are read from the file"


@pytest.mark.parametrize("harm", ["empty", "nonsense", "cut short", "a flipped byte", "a bare beginning"])
def test_a_damaged_file_of_lines_is_written_anew(tmp_path, harm):
    room(tmp_path)
    m, f = sset(WALL, LEAF), tmp_path / "depth_lines.npz"
    good = DS.Source(threaded=False).get(tmp_path, m, lambda q: RINGS)
    b = bytearray(f.read_bytes())
    b = dict(empty=b"", nonsense=b"nonsense" * 50)[harm] if harm in ("empty", "nonsense") else b[: len(b) // 2] if harm == "cut short" else b"PK\x03\x04" + bytes(40) if harm == "a bare beginning" else b[:400] + bytes([b[400] ^ 255]) + b[401:]
    f.write_bytes(bytes(b))
    s = DS.Source(threaded=False)
    got = s.get(tmp_path, m, lambda q: RINGS)
    assert s.error == "" and np.array_equal(table(got), table(good))


def test_another_scan_or_another_mapping_gives_other_lines(tmp_path):
    room(tmp_path)
    s, m = DS.Source(threaded=False), sset(WALL, LEAF)
    a = s.get(tmp_path, m, lambda q: RINGS)
    m.rev += 1
    b = s.get(tmp_path, m, lambda q: [])
    kinds = lambda t: set(np.unique(table(t)[:, 12]))
    assert S.DUST in kinds(a) and S.DUST not in kinds(b), "without its outline the leaf has no veins"
    room(tmp_path, near=0.1)
    s._look = 0.0
    c = s.get(tmp_path, m, lambda q: [])
    assert c is not b and c.form.data[..., 0].min() < 0.75


def test_the_lines_of_another_room_go_at_once_those_of_a_changed_mapping_stay_until_the_new_ones_are_there(tmp_path, monkeypatch):
    room(tmp_path)
    s, m = DS.Source(threaded=False), sset(WALL, LEAF)
    a = s.get(tmp_path, m, lambda q: RINGS)
    monkeypatch.setattr(DS.Source, "_run", lambda self: None)                # nobody has worked anything out yet
    m.rev += 1
    assert s.get(tmp_path, m, lambda q: []) is a
    room(tmp_path, near=0.1)
    s._look = 0.0
    assert s.get(tmp_path, m, lambda q: []) is None


@pytest.mark.parametrize("size", [(1360, 768), (848, 480), (1080, 1920), (641, 359)])
def test_any_size_of_picture(tmp_path, size):
    from stage.mapping.surfaces import SurfaceSet
    w, h = size
    s = DS.Source(threaded=False)
    got = s.get(tmp_path, SurfaceSet(size), lambda q: [[[(0.3 * w, 0.4 * h), (0.6 * w, 0.4 * h), (0.6 * w, h), (0.3 * w, h)]]])
    assert s.error == "" and np.isfinite(table(got)).all() and got.count > 10


def test_with_neither_a_scan_nor_a_thing_it_says_what_to_do(tmp_path):
    s = DS.Source(threaded=False)
    assert s.get(tmp_path, sset(WALL)) is None and "Scan the room" in s.error and "outline" in s.error


def test_the_walls_of_the_scan_are_used_and_a_trunk_needs_none(tmp_path):
    assert len(DS.walls_of(room(tmp_path))) == 1 and DS.walls_of(room(tmp_path, "form.npz")) == []


def test_without_a_scan_the_outlines_are_taken_to_be_round(tmp_path):
    s = DS.Source(threaded=False)
    got = s.get(tmp_path, sset(WALL, LEAF), lambda q: RINGS)
    assert s.error == "" and not got.form.measured and got.count > 10


def test_a_broken_scan_says_so_and_the_show_goes_on(tmp_path):
    (tmp_path / "space.npz").write_bytes(b"nonsense" * 20)
    s = DS.Source(threaded=False)
    assert s.get(tmp_path, sset(WALL), lambda q: []) is None and s.error


def done(s, limit=150):
    t = time.monotonic()
    while s.busy and time.monotonic() - t < limit:
        time.sleep(0.05)
    assert not s.busy


def test_it_is_a_program_of_its_own_and_never_waited_for(tmp_path, monkeypatch):
    room(tmp_path)
    begun, real = [], DS.subprocess.Popen
    monkeypatch.setattr(DS.subprocess, "Popen", lambda *a, **k: (begun.append((a, k)), real(*a, **k))[1])
    monkeypatch.setattr(DS, "work", lambda *a: pytest.fail("in the show's own program"))
    s, m, t = DS.Source(), sset(WALL, LEAF), time.monotonic()
    assert s.get(tmp_path, m) is None and time.monotonic() - t < 0.5
    done(s)
    assert s.error == "" and s.get(tmp_path, m).count > 50 and len(begun) == 1
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.job.json"))


def test_closing_ends_the_program_and_leaves_nothing_behind(tmp_path, monkeypatch):
    room(tmp_path)
    begun, real = [], DS.subprocess.Popen
    monkeypatch.setattr(DS.subprocess, "Popen", lambda *a, **k: (begun.append(real(*a, **k)), begun[-1])[1])
    s = DS.Source()
    s.get(tmp_path, sset(WALL, LEAF))
    t = time.monotonic()
    while not begun and time.monotonic() - t < 20:
        time.sleep(0.01)
    s.close()
    done(s, 20)
    assert begun[0].poll() is not None and not list(tmp_path.glob("*.job.json")) and s.get(tmp_path, sset(WALL, LEAF)) is None


def test_what_goes_wrong_in_the_program_reaches_the_person_in_plain_words(tmp_path):
    from stage.mapping.surfaces import SurfaceSet
    room(tmp_path)
    s = DS.Source()
    s.get(tmp_path, SurfaceSet((1920, 1055)))
    done(s)
    assert "the room was measured for 320 x 200" in s.error and "interpreter" not in s.error, s.error


def test_the_program_ends_when_its_stage_is_gone(tmp_path):
    import subprocess
    import sys
    room(tmp_path)
    (tmp_path / "job.json").write_text(json.dumps(dict(path=str(tmp_path / "space.npz"), size=[4000, 2500], things=RINGS, out=str(tmp_path / "x.npz"), key="k")))
    p = subprocess.Popen([sys.executable, "-c", "import sys, time; from stage.mapping import depthsource as D; D._ends_with_its_stage(); time.sleep(60)"], cwd=str(DS.ROOT), stdin=subprocess.PIPE)
    time.sleep(1.0)
    p.stdin.close()
    assert p.wait(20) == 3


def test_the_control_chooses_it_for_walls_and_things_and_a_surface_can_have_it_alone():
    assert R.KINDS[7] == "depth" and "depth" in R.LOOKS
    for kind in ("wall", "thing"):
        assert R.shown(dict(content="main"), kind, 7.0) == R.DEPTH
    assert R.shown(dict(content="main", look="depth"), "wall", 0.0) == R.DEPTH and R.shown(dict(content="main", look="film"), "wall", 7.0) == 0


def test_the_wave_follows_the_music_and_never_jumps():
    s = R.State()
    v = dict(V, room_pass_bars=2.0)
    seen = []
    for k in range(120):
        s.bar = k / 120
        s.frame(v, 1 / 60)
        seen.append(s.passed)
    assert abs(seen[-1] - 0.5) < 0.02, "half a wave a bar"
    s.bar = 900.0
    s.frame(v, 1 / 60)
    assert s.passed - seen[-1] < 0.01, "the clock jumped, the wave does not"
    was = s.passed
    s.frame(v, 1 / 60, frozen=True)
    assert s.passed == was
    s.bar = 900.45                                                           # a small step of the clock, as after a short freeze or a correction
    s.frame(dict(v, room_pass_bars=1.0), 1 / 60)
    assert 0 <= s.passed - was < 0.03
    was = s.passed
    s.frame(dict(v, room_pass_bars=1.0), 0.1, limiter=True)
    assert s.passed - was < 0.026


def shown(show, **kw):
    t = time.monotonic()
    while time.monotonic() - t < 120:
        a = show.frame(**kw)
        if show.out._depth_of is not None:
            return show.frame(**kw)
        time.sleep(0.05)
    raise AssertionError(show.out._depth and show.out._depth[0].error)


def test_in_the_output(ctx, tmp_path):  # noqa: F811
    st = store(WALL, LEAF)
    room(tmp_path)
    st.room.form_file = tmp_path / "form.npz"
    show = Show(ctx, st, grey=90)
    first = show.frame(values=V, dt=0.02)
    assert show.out.gate.error == "" and first[100, 60].max() == 90, "until the lines are there the show is seen"
    a = shown(show, values=V, dt=0.02)
    assert show.out.gate.error == "" and ctx.error == "GL_NO_ERROR"
    leaf, below = a[18:112, 118:162].max(2), a[88:182, 118:162].max(2)      # (as large, upside down)
    assert leaf.max() > 120 and leaf.mean() > 1.7 * below.mean() and np.median(a.max(2)) < 30, "light on a dark ground"
    assert np.abs(show.frame(dt=0.2) - a).mean() > 0.05
    b = show.frame()
    assert (show.frame(dt=0.2, frozen=True) == b).all()
    assert show.frame(values=dict(room_strength=0.0)).max() == 0
    show.frame(values=dict(room_strength=1.0))
    st.dark = True
    assert show.frame(dark=True).max() == 0, "blackout is black"
    st.dark = False
    assert show.frame().max() > 60
    st.room.lean = "simple"
    assert (show.frame()[60:140, 20:100] == 90).all(), "not in Lean Mode: the film"
    st.room.lean = ""
    show.out.release()
    assert show.out._depth is None


def test_the_lines_are_begun_at_once_and_not_after_the_distances(ctx, tmp_path, monkeypatch):  # noqa: F811
    from stage.mapping import nearfield
    monkeypatch.setattr(nearfield.NearField, "ready", lambda self: None)     # they take long
    asked = []
    monkeypatch.setattr(DS.Source, "get", lambda self, folder, sset: asked.append((folder, DS.rings_of(sset))))
    st = store(WALL, LEAF)
    st.room.form_file = tmp_path / "form.npz"
    show = Show(ctx, st, grey=90)
    show.frame(values=ON, settle=False)
    assert not asked, "not for the other looks"
    show.frame(values=V, settle=False)
    assert show.out.gate.error == "" and asked and asked[0][0] == tmp_path and len(asked[0][1]) == 1


def test_in_a_blackout_everything_is_made_ready_and_the_first_picture_after_it_has_the_look(ctx, tmp_path):  # noqa: F811
    room(tmp_path)
    st = store(WALL, LEAF)
    st.room.form_file = tmp_path / "form.npz"
    show = Show(ctx, st, grey=90)
    st.dark = True
    t = time.monotonic()
    while time.monotonic() - t < 120 and show.out._depth_of is None:
        assert show.frame(values=V, dark=True, settle=False, dt=0.02).max() == 0, "and it stays black"
        time.sleep(0.02)
    for _ in range(100):
        assert show.frame(dark=True, settle=False, dt=0.02).max() == 0
        time.sleep(0.01)
    loaded = show.out._depth_of
    st.dark = False
    a = show.frame(settle=False, dt=0.02)
    assert show.out.gate.error == "" and show.out._depth_of is loaded is not None and a[18:112, 118:162].max() > 60 and a[100, 60].max() < 90, "the look at once, not the film"


def test_a_look_that_was_never_used_is_not_worked_out_ahead(ctx, tmp_path):  # noqa: F811
    room(tmp_path)
    st = store(WALL, LEAF)
    st.room.form_file = tmp_path / "form.npz"
    show = Show(ctx, st, grey=90)
    st.dark = True
    show.frame(values=ON, dark=True, settle=False)
    assert show.out._depth is None
    (tmp_path / "depth_lines.npz").write_bytes(b"of an earlier evening")
    show.frame(dark=True, settle=False)
    assert show.out._depth is not None and st.room.depth_says == "", "it was shown before: made ready, without a word about it"
    show.out.release()


def test_the_drop_dims_it_like_the_other_looks(monkeypatch):
    s = R.State()
    s.frame(V, 1 / 60)
    monkeypatch.setattr(type(s.drop), "light", 0.25)
    s.frame({}, 1 / 60)
    assert s.values["room_strength"] == pytest.approx(0.25)


def test_the_job_file_is_plain(tmp_path):
    room(tmp_path)
    job = dict(path=str(tmp_path / "space.npz"), size=list(SIZE), things=RINGS, out=str(tmp_path / "x.npz"), key="k")
    (tmp_path / "job.json").write_text(json.dumps(job))
    assert DS.main([str(tmp_path / "job.json")], alone=False) == 0 and DS.read(tmp_path / "x.npz", "k") is not None and DS.read(tmp_path / "x.npz", "other") is None


def test_a_card_that_refuses_it_costs_the_look_and_not_the_mapping(ctx, tmp_path, monkeypatch):  # noqa: F811
    from stage.mapping import depthneon as D
    room(tmp_path)
    st = store(dict(WALL, look="lines"), dict(LEAF, look="depth"))
    st.room.form_file = tmp_path / "form.npz"
    show, said = Show(ctx, st, grey=90), []
    show.out.log = said.append
    monkeypatch.setattr(D.DepthNeon, "draw", lambda *a: 1 / 0)
    t = time.monotonic()
    while time.monotonic() - t < 120 and not said:
        a = show.frame(values=ON)
        time.sleep(0.05)
    while time.monotonic() - t < 120 and not any("cannot be drawn" in x for x in said):
        a = show.frame(values=ON)
        time.sleep(0.05)
    for _ in range(3):
        a = show.frame(values=ON)
    assert show.out.gate.error == "" and show.mode == "mapped" and sum("cannot be drawn" in x for x in said) == 1
    assert a[60, 140].max() == 90 and a[20:180, 200:300].std() > 5, "the film on the leaf, the lines on the wall"


def test_the_panel_is_told_what_the_look_is_doing(ctx, tmp_path, monkeypatch):  # noqa: F811
    st = store(WALL, LEAF)
    st.room.form_file = tmp_path / "form.npz"
    show, says = Show(ctx, st, grey=90), lambda: st.packet()["depth_look"]
    show.frame(values=ON)
    assert says() == ""
    monkeypatch.setattr(DS.Source, "_run", lambda self: None)
    show.frame(values=V, settle=False)
    assert says() == "working"
    source = show.out._depth[0]
    source.busy, source.error = False, "ValueError: the room was measured for 1920 x 1080, and this output is 320 x 200"
    show.frame(settle=False)
    assert says().startswith("the room was measured for")
    show.frame(values=dict(room_kind=0.0), settle=False)
    assert says() == "", "another look: nothing to say"


def test_another_form_of_picture_is_refused_with_words(tmp_path):
    from stage.mapping.surfaces import SurfaceSet
    room(tmp_path)
    s = DS.Source(threaded=False)
    assert s.get(tmp_path, SurfaceSet((1920, 1055)), lambda q: []) is None and "full screen on the projector" in s.error
    assert s.get(tmp_path, SurfaceSet((1280, 800)), lambda q: []) is not None and s.error == "", "the same form, larger"
