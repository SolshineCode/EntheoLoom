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


def test_the_lines_are_worked_out_once_and_kept(tmp_path, monkeypatch):
    room(tmp_path)
    s, calls, work = DS.Source(threaded=False), [], DS.work
    monkeypatch.setattr(DS, "work", lambda *a: (calls.append(a), work(*a)))
    m = sset(WALL, LEAF)
    got = s.get(tmp_path, m, lambda: RINGS)
    assert s.error == "" and len(got.table) > 50 and got.table.shape[1] == len(S.COLUMNS) and got.relief.height.max() > 0.25
    assert s.get(tmp_path, m, lambda: 1 / 0) is got, "asked again nothing is done, not even the outlines are read"
    again = DS.Source(threaded=False).get(tmp_path, m, lambda: RINGS)
    assert len(calls) == 1 and np.array_equal(again.table, got.table), "after a restart they are read from the file"


def test_another_scan_or_another_mapping_gives_other_lines(tmp_path):
    room(tmp_path)
    s, m = DS.Source(threaded=False), sset(WALL, LEAF)
    a = s.get(tmp_path, m, lambda: RINGS)
    m.rev += 1
    b = s.get(tmp_path, m, lambda: [])
    assert b is not a and not (b.table[:, 12] == S.GREAT).all()
    room(tmp_path, near=0.1)
    s._look = 0.0
    c = s.get(tmp_path, m, lambda: [])
    assert c is not b and c.form.data[..., 0].min() < 0.75


def test_the_lines_of_another_room_go_at_once_those_of_a_changed_mapping_stay_until_the_new_ones_are_there(tmp_path, monkeypatch):
    room(tmp_path)
    s, m = DS.Source(threaded=False), sset(WALL, LEAF)
    a = s.get(tmp_path, m, lambda: RINGS)
    monkeypatch.setattr(DS.Source, "_run", lambda self: None)                # nobody has worked anything out yet
    m.rev += 1
    assert s.get(tmp_path, m, lambda: []) is a
    room(tmp_path, near=0.1)
    s._look = 0.0
    assert s.get(tmp_path, m, lambda: []) is None


def test_the_walls_of_the_scan_are_used_and_a_trunk_needs_none(tmp_path):
    assert len(DS.walls_of(room(tmp_path))) == 1 and DS.walls_of(room(tmp_path, "form.npz")) == []


def test_without_a_scan_the_outlines_are_taken_to_be_round(tmp_path):
    s = DS.Source(threaded=False)
    got = s.get(tmp_path, sset(WALL, LEAF), lambda: RINGS)
    assert s.error == "" and not got.form.measured and len(got.table) > 10


def test_a_broken_scan_says_so_and_the_show_goes_on(tmp_path):
    (tmp_path / "space.npz").write_bytes(b"nonsense" * 20)
    s = DS.Source(threaded=False)
    assert s.get(tmp_path, sset(WALL), lambda: []) is None and s.error


def test_it_is_a_program_of_its_own_and_never_waited_for(tmp_path):
    room(tmp_path)
    s, m, t = DS.Source(), sset(WALL, LEAF), time.monotonic()
    assert s.get(tmp_path, m, lambda: RINGS) is None and time.monotonic() - t < 0.5
    while s.busy and time.monotonic() - t < 120:
        time.sleep(0.05)
    assert s.error == "" and len(s.get(tmp_path, m, lambda: RINGS).table) > 50
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob("*.job.json"))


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
    assert show.frame(dark=True).max() == 0, "blackout is black"
    st.room.lean = "simple"
    assert (show.frame()[60:140, 20:100] == 90).all(), "not in Lean Mode: the film"
    st.room.lean = ""
    show.out.release()
    assert show.out._depth is None


def test_the_lines_are_begun_at_once_and_not_after_the_distances(ctx, tmp_path, monkeypatch):  # noqa: F811
    from stage.mapping import nearfield
    monkeypatch.setattr(nearfield.NearField, "ready", lambda self: None)     # they take long
    asked = []
    monkeypatch.setattr(DS.Source, "get", lambda self, folder, sset, things: asked.append((folder, things())))
    st = store(WALL, LEAF)
    st.room.form_file = tmp_path / "form.npz"
    show = Show(ctx, st, grey=90)
    show.frame(values=ON, settle=False)
    assert not asked, "not for the other looks"
    show.frame(values=V, settle=False)
    assert show.out.gate.error == "" and asked and asked[0][0] == tmp_path and len(asked[0][1]) == 1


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
    assert DS.main([str(tmp_path / "job.json")]) == 0 and DS.read(tmp_path / "x.npz", "k") is not None and DS.read(tmp_path / "x.npz", "other") is None
