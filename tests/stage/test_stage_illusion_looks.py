"""The illusions in the show: as a Room look and as layers of the grid (stage.mapping.illusion_room, output_pass), on a made-up measured room."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage.mapping import illusion_room as Q, outputs as O, room as R, room_layers as RL, surfaces as S  # noqa: E402
import illusion_room as IR  # noqa: E402
from test_stage_illusions import ctx  # noqa: E402,F401

SIZE = (640, 360)
LAMPS, SHADOWS, HALL = dict(room_on=1.0, room_kind=10.0), dict(room_on=1.0, room_kind=8.0), dict(room_on=1.0, room_kind=9.0)


def rings(m):
    cv2 = pytest.importorskip("cv2")
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    k = SIZE[0] / m.shape[1]
    return [(q[:, 0] * k).tolist() for q in c if len(q) > 20]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    f, what = IR.room(("side", "cloth", "pot", "leaf"))
    light = np.full(f.data.shape[:2] + (3,), 200, np.uint8)
    leaf = what["leaf"] | what["stem"]
    leaf[:12] = False                                                  # its whole outline is known
    light[leaf] = (20, 90, 15)
    p = tmp_path_factory.mktemp("room") / "space.npz"
    z = f.data[..., 0]
    np.savez_compressed(p, version=1, z=z, broad=z, here=np.full(z.shape, 255, np.uint8), focal=f.focal, centre=np.array(f.centre), size=np.array(f.size), step=int(f.step),
                        pieces=np.zeros(z.shape, np.int16), report=json.dumps(dict(words=[])), light=light, unit=1.0, seat=np.array([0.35, -0.10, 0.05]), walls=np.array([[0, 0, -1, 0, 0, 1.0], [1, 0, 0, -0.62, 0, 0.8]], float))
    return p, what, leaf


def store(made, cloth=True):
    path, what, leaf = made
    st = O.MappingStore(None, program_size=SIZE)
    st.attach_output(None, SIZE)
    full = [[0, 0], [SIZE[0], 0], [SIZE[0], SIZE[1]], [0, SIZE[1]]]
    new = lambda k, **s: dict(S.new_surface(k, SIZE), corners=full, **s)
    st.command(dict(cmd="surf", op="replace", surfaces=[new(1, role="wall")] + ([new(2, role="cloth", cut=dict(rings=rings(what["cloth"])))] if cloth else []) + [new(3, role="object", cut=dict(rings=rings(leaf)))]))
    st.room.space_file = path
    return st


class Show:
    def __init__(self, ctx, st, grey=60):  # noqa: F811
        from stage.mapping.output_pass import MappingOutput
        self.st, self.grey, self.out, self.fbo, self.said = st, grey, None, ctx.simple_framebuffer(SIZE), []
        self.out = MappingOutput(ctx, st, program_size=SIZE, log=self.said.append)
        self.out._ill = Q.Pictures(ctx, threaded=False)

    def render(self, plan, target, dt=None):
        target.use()
        target.clear(*[self.grey * plan["master"] / 255] * 3, 1.0)

    def frame(self, values=None, dt=0.05, n=1, master=1.0, **kw):
        import time
        for _ in range(n):
            self.st.room.frame(values or {}, dt, level=master, **kw)
        for _ in range(300):
            self.out.render(self, dict(master=0.0 if kw.get("dark") else master), self.fbo, *SIZE, 0.0)
            if not self.st.room.on or self.out._near_tex is not None:
                break
            time.sleep(0.01)
        self.out.render(self, dict(master=0.0 if kw.get("dark") else master), self.fbo, *SIZE, 0.0)
        return np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(SIZE[1], SIZE[0], 3)[::-1].astype(int)


def test_the_room_is_prepared_from_the_file_and_the_map(made):
    st = store(made)
    p = Q.prepare(made[0], Q.outlines(st.output().set, IR.SIZE))
    assert p.window is not None and p.far == pytest.approx(0.9, abs=0.3) and p.seat == pytest.approx((0.35, -0.10, 0.05))
    leaf = p.space.way[..., 3] > 0.5
    assert (leaf & made[2]).sum() > 0.9 * made[2].sum() and (leaf & ~made[2]).sum() < 0.35 * made[2].sum(), "the plant, whole, and nothing else"
    assert np.allclose(Q.eye(R.DEFAULTS, p), p.seat) and np.allclose(Q.eye(dict(R.DEFAULTS, room_seen=1.0, room_vx=0.2, room_vy=0.1), p), np.array([0.2, -0.1, 0]) * p.far)


def test_a_plant_the_picture_cuts_off_stays_dark_and_so_does_what_is_not_green(made):
    from stage.mapping import illusions as I
    light = np.full(made[2].shape + (3,), 0.7, np.float32)
    light[made[2]] = (0.08, 0.35, 0.06)
    k = IR.SIZE[0] / made[2].shape[1]
    box = lambda x0, y0, x1, y1: [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) * k]
    light[100:200, 300:400] = light[0:100, 500:600] = (0.08, 0.35, 0.06)
    got = I.plants([box(300, 100, 400, 200), box(500, 0, 600, 100), box(600, 200, 700, 300)], light, IR.SIZE)
    assert len(got) == 1 and got[0][1][150, 350], "whole and green; the second is cut off, the third is not green"
    two = I.plants([box(300, 100, 350, 200), box(352, 100, 400, 200)], light, IR.SIZE)
    assert len(two) == 1 and two[0][1].sum() > 9500, "a leaf that the map cut in two is one"


def test_in_a_program_of_its_own_the_room_comes_out_the_same(made, monkeypatch):
    import time
    st = store(made)
    want = Q.prepare(made[0], Q.outlines(st.output().set, IR.SIZE))
    s = Q.Source()
    monkeypatch.setattr(Q, "prepare", lambda *a: pytest.fail("not in the show's own process"))
    end = time.monotonic() + 90
    while s.get(made[0], st.output().set) is None and time.monotonic() < end:
        time.sleep(0.05)
    got = s.place
    assert got is not None and s.error == "" and s.says({"sanctuary"}) == ""
    assert np.array_equal(got.space.way, want.space.way) and np.array_equal(got.space.leaves, want.space.leaves) and np.array_equal(got.window.rim, want.window.rim)
    assert got.seat == want.seat and got.window.half == want.window.half
    s.close()


def test_what_the_program_says_is_wrong_reaches_the_panel_and_without_it_the_thread_does_it(made, monkeypatch, tmp_path):
    import time
    bad = tmp_path / "space.npz"
    with np.load(made[0]) as d:
        np.savez(bad, **{k: d[k] for k in d.files if k != "seat"})

    def until(s, path):
        end = time.monotonic() + 90
        while (s.get(path, st.output().set) is None and not s.error) and time.monotonic() < end:
            time.sleep(0.05)
        return s
    st = store(made)
    s = until(Q.Source(), bad)
    assert s.place is None and "this is a form, not a room" in s.says({"shadows"})
    s.close()

    def refuse(*a, **k):
        raise OSError("no programs here")
    monkeypatch.setattr(Q.subprocess, "Popen", refuse)
    s = until(Q.Source(), made[0])
    assert s.place is not None and s.error == ""
    s.close()


def test_the_disk_is_asked_once_a_second_and_not_in_every_frame(made, monkeypatch):
    class Asked:
        def __init__(self, path):
            self.path, self.times = path, 0

        def stat(self):
            self.times += 1
            return self.path.stat()

        def __str__(self):
            return str(self.path)
    s, st, now = Q.Source(threaded=False), store(made).output().set, [100.0]
    monkeypatch.setattr(Q.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(Q, "prepare", lambda *a: "ready")
    monkeypatch.setattr(Q, "_size", lambda p: IR.SIZE)
    file = Asked(made[0])
    for k in range(120):
        assert s.get(file, st) == "ready"
        now[0] += 1 / 60
    assert file.times <= 3
    assert s.get(None, st) is None and "rig space" in s.error, "another file, or none, counts at once"


def test_as_the_rooms_look_with_blackout_master_and_freeze(ctx, made):  # noqa: F811
    show = Show(ctx, store(made))
    film = show.frame()
    assert (film == 60).all()
    for look in (LAMPS, SHADOWS, HALL):
        a = show.frame(look, n=400)
        assert np.abs(a - film).mean() > 20 and a.max() > 60 and show.out.gate.error == ""
        assert (show.frame(look, dt=0.2, frozen=True) == a).all(), "a freeze holds it"
        assert show.frame(look, master=0.0).max() == 0
        half = show.frame(look, dt=0.0, master=0.5)
        assert half.mean() < 0.75 * a.mean()
        show.st.dark = True
        assert show.frame(look, dark=True).max() == 0
        show.st.dark = False
        show.st.room.lean = "simple"
        assert (show.frame(look) == 60).mean() > 0.95, "Lean Mode: the film"
        show.st.room.lean = ""
    assert show.said == []


def test_the_room_is_prepared_ahead_so_that_the_first_choice_is_not_black(ctx, made):  # noqa: F811
    show = Show(ctx, store(made))
    show.frame()
    assert show.out._ill.source.place is None, "no Room look is on: nothing is worked out"
    show.st.dark = True
    assert show.frame(dict(room_on=1.0, room_kind=0.0), dark=True).max() == 0
    assert show.out._ill.source.place is not None, "another look is on, in a BLACKOUT: the room is ready when one of these is chosen"
    show.st.room.space_file, show.out._ill.source.place = None, None
    show.frame(dict(room_on=1.0, room_kind=0.0), dark=True)
    assert show.said == [], "whoever has no room file hears nothing of it"


def test_the_panel_is_told_while_the_room_is_worked_out_and_why_it_cannot_be(ctx, made, monkeypatch, tmp_path):  # noqa: F811
    show = Show(ctx, store(made))
    says = lambda: show.st.packet()["space_look"]
    show.frame()
    assert says() == ""
    monkeypatch.setattr(Q.Source, "_work", lambda self: None)
    show.frame(dict(room_on=1.0, room_kind=0.0))
    assert says() == "", "worked out ahead: nobody waits for it"
    show.frame(HALL)
    assert says() == "working"
    show.st.dark = True
    show.frame(HALL, dark=True)
    assert says() == "working", "in a BLACKOUT too"
    show.st.dark = False
    source = show.out._ill.source
    source._busy, source.error = False, "ValueError: this is a form, not a room"
    show.frame(HALL)
    assert says() == "this is a form, not a room"
    show.st.room.space_file = tmp_path / "none.npz"
    show.frame(HALL)
    assert "rig space" in says()
    show.frame(dict(room_on=1.0, room_kind=0.0))
    assert says() == "", "another look: nothing to say"


def test_without_a_cloth_the_panel_says_so(ctx, made):  # noqa: F811
    show = Show(ctx, store(made, cloth=False))
    show.frame(HALL)
    assert "cloth" in show.st.packet()["space_look"]
    show.frame(SHADOWS)
    assert show.st.packet()["space_look"] == ""


def test_in_a_layer_of_the_grid_over_the_film(ctx, made):  # noqa: F811
    from stage.mapping.room_cells import Cells
    show = Show(ctx, store(made))
    r = show.st.room
    r.cells = Cells(r)
    draw = lambda kind, blend, much=1.0, **gen: [dict(layer=0, opacity=much, blend=blend, draws=[dict(clip_id="gen:room_" + kind, uid=7, opacity=1.0, gen=dict(gen))])]

    def frame(layers, n=60, **how):
        for _ in range(n):
            r.frame({}, 0.05, **how)
            r.over = r.cells.frame(RL.items(layers).items, 0.05, **{k: v for k, v in how.items() if k in ("limiter", "frozen", "level")})
        show.out.render(show, dict(master=how.get("level", 1.0)), show.fbo, *SIZE, 0.0)
        return np.frombuffer(show.fbo.read(components=3), np.uint8).reshape(SIZE[1], SIZE[0], 3)[::-1].astype(int)
    for kind in ("lamps", "shadows", "sanctuary"):
        a = frame(draw(kind, "alpha"), n=300)
        assert np.abs(a - 60).mean() > 15, kind
        b = frame(draw(kind, "add"), n=1)
        assert (b >= 59).all() and b.mean() > 63, "light upon the film"
        c = frame(draw(kind, "alpha", much=0.0), n=1)
        assert (c == 60).all()
        assert frame(draw(kind, "alpha"), n=1, level=0.0).max() == 0
        assert not show.said, show.said


def test_with_the_flash_limiter_the_music_moves_it_less(ctx, made):  # noqa: F811
    p = Q.prepare(made[0], Q.outlines(store(made).output().set, IR.SIZE))
    d = Q.Pictures(ctx, threaded=False)
    v, loud, still = dict(R.DEFAULTS), dict(level=1.0, bass=1.0), dict(level=0.0, bass=0.0)
    for kind in Q.LOOKS:
        got = lambda beat, calm: np.frombuffer(d.draw(kind, p, SIZE, v, 21.0, beat, calm).read(), np.uint8).astype(int).mean()
        free, calm = got(loud, False) - got(still, False), got(loud, True) - got(still, True)
        assert abs(calm) < 0.6 * abs(free) + 0.05 and abs(free) > 0.1, (kind, free, calm)
    d.release()


def test_without_the_second_lamp_one_is_left(ctx, made):  # noqa: F811
    p = Q.prepare(made[0], Q.outlines(store(made).output().set, IR.SIZE))
    d = Q.Pictures(ctx, threaded=False)
    beat, blue = dict(level=0.0, bass=0.0), []
    for much in (0.4, 0.0):
        a = np.frombuffer(d.draw("lamps", p, SIZE, dict(R.DEFAULTS, room_light2=much), 21.0, beat).read(), np.uint8).reshape(-1, 4).astype(int)
        blue.append(((a[:, 2] > 90) & (a[:, 2] > 1.5 * a[:, 0])).mean())
    d.release()
    assert blue[0] > 0.02 and blue[1] == 0, "neither its light nor its bulb"


def test_what_is_missing_is_said_and_the_film_goes_on(ctx, made, tmp_path):  # noqa: F811
    show = Show(ctx, store(made, cloth=False))
    a = show.frame(HALL)
    assert (a == 60).all() and "cloth" in show.said[0]
    show = Show(ctx, store(made))
    show.st.room.space_file = tmp_path / "none.npz"
    assert (show.frame(SHADOWS) == 60).all() and "rig space" in show.said[0]


def test_both_can_be_put_into_the_grid_and_are_known_by_name():
    from stage import effects as E
    for k in ("room_shadows", "room_sanctuary", "room_lamps"):
        assert E.GENERATORS[k]["label"].startswith("Room:") and "strength" in {p.name for p in E.GENERATORS[k]["params"]}
    assert R.shown(dict(look="auto", content="main"), "wall", 8.0) == 19 and R.shown(dict(look="auto", content="main"), "wall", 7.0) == 18 and R.shown(dict(look="sanctuary", content="main"), "wall") == 20
