"""stage.mapping.blocks: the living wall. The arithmetic needs no graphics card; the drawing tests are small and off screen."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import blocks as B, room as R  # noqa: E402
from test_stage_room_look import ON, SIZE, Show, box, ctx, store  # noqa: E402,F401

FOCAL, CENTRE = 450.0, (320.0, 460.0)                 # a projector that throws upwards, 640 x 360


def room_file(tmp_path, far=3.0):
    """A back wall `far` away, a wall on the left and a ceiling, as roomfit saves them."""
    part = lambda n, at: dict(normal=n, square=n, at=at, rough=0.0, share=0.3)
    d = dict(version=1, projector=dict(focal=FOCAL, centre=CENTRE, size=[640, 360]), axes=[[1, 0, 0], [0, -1, 0], [0, 0, -1]],
             parts=[part([0, 0, -1], [0.2, -1.0, far]), part([1, 0, 0], [-1.2, -1.0, 2.0]), part([0, 1, 0], [0.0, -1.9, 2.2])])
    f = tmp_path / "room3d.json"
    f.write_text(json.dumps(d))
    return f


def test_a_pixel_is_carried_to_the_wall_it_lights(tmp_path):
    g = B.load(room_file(tmp_path))
    X, who = B.on_walls(g, [[400, 300], [30, 300], [330, 5]])
    assert list(who) == [0, 1, 2] and abs(X[0][2] - 1.0) < 1e-9 and abs(X[1][0] + 0.4) < 1e-9 and abs(X[2][1] + 1.9 / 3) < 1e-9, "in distances to the back wall"
    back = X[..., :2] / X[..., 2:] * g.focal + np.array(g.centre)
    assert np.allclose(back, [[400, 300], [30, 300], [330, 5]])
    for n, _, u, v in g.walls:
        assert np.allclose(np.cross(u, v), n) and abs(u @ v) < 1e-9
    f = B.flat((640, 360))
    assert not f.measured and (B.on_walls(f, [[1, 1], [639, 359]])[1] == 0).all()


def test_a_room_file_without_walls_or_broken_is_as_no_room(tmp_path):
    st = R.State()
    assert not st.geometry((640, 360)).measured
    st.room_file = room_file(tmp_path)
    assert st.geometry((640, 360)).measured
    st.room_file.write_text("{}")
    import os
    os.utime(st.room_file, (1, 1))
    st._look_at_file = 0.0                                                  # it looks once a second
    assert not st.geometry((640, 360)).measured


def test_the_viewer_goes_from_the_projector_to_the_chosen_place(tmp_path):
    g = B.load(room_file(tmp_path))
    assert np.allclose(B.viewer(g, 0.0, 0.3, 0.4, 0.2), 0) and np.allclose(B.viewer(g, 1.0, 0.3, 0.4, 0.2), [0.3, -0.4, 0.2]) and np.allclose(B.viewer(g, 0.5, 0.3, 0.4, 0.2), [0.15, -0.2, 0.1])


def test_the_music_swells_and_never_jumps():
    b, dt, was, big = B.Beat(), 1 / 60, None, 0.0
    for i in range(600):
        t = i * dt
        s = dict(low=1.0 if t % 0.343 < 0.05 else 0.0, kick=1.0 if t % 0.343 < 0.03 else 0.0, snare=1.0 if (t + 0.17) % 0.686 < 0.03 else 0.0, level=0.8)
        now = b.step(s, dt, 1.0)
        big = max(big, now["bass"])
        if was is not None:
            assert abs(now["bass"] - was["bass"]) < 0.2 and abs(now["level"] - was["level"]) < 0.06
        was = now
    assert big > 0.3 and len(was["rings"]) == B.PUSHES and any(t < 1.5 and a > 0.5 for t, a in was["rings"])
    calm = B.Beat()
    assert max(calm.step(dict(low=1.0 if i % 20 < 3 else 0.0), dt, 1.0, calm=True)["bass"] for i in range(200)) < 0.25


@pytest.fixture
def blocks(ctx):  # noqa: F811
    b = B.Blocks(ctx)
    yield b
    b.release()


def picture(b, g, size=(320, 180), secs=1.5, rays=1, **v):
    x, beat = dict(R.DEFAULTS, **v), B.Beat().step({}, 0.03, 1.0)
    for i in range(int(secs * 30)):
        b.draw(g, size, B.settings(x, g, i / 30, 1 / 30, beat, rays=rays))
    return np.frombuffer(b.target[1].read(components=3), np.uint8).reshape(size[1], size[0], 3)[::-1].astype(int)


def heights(b, wall=0):
    a = np.frombuffer(b.fields[b.now].read(), "f4").reshape(B.GRID, B.GRID * B.WALLS)
    return a[:, wall * B.GRID:(wall + 1) * B.GRID]


def test_an_eye_pushes_the_blocks_and_the_lamp_throws_shadows(blocks, tmp_path):
    g = B.load(room_file(tmp_path))
    still = dict(room_ripple=0.0, room_blink=0.0, room_block=0.03, room_light2=0.0, room_px=0.1)
    flat, eye = picture(blocks, g, **still), None
    assert heights(blocks).max() < 0.08
    eye = picture(blocks, g, room_shape=1.0, room_depth=0.1, **still)
    assert heights(blocks).max() > 0.4 and np.abs(eye - flat).max() > 60 and eye.max() > 120
    other = picture(blocks, g, room_shape=1.0, room_depth=0.1, **dict(still, room_light_x=-0.8))
    assert np.abs(eye - other).mean() > 4, "the light comes from the other side now"


def test_relief_is_drawn_for_the_viewers_place(blocks, tmp_path):
    g = B.load(room_file(tmp_path))
    still = dict(room_shape=1.0, room_depth=0.1, room_blink=0.0, secs=5.0)
    a = picture(blocks, g, **still)
    b = picture(blocks, g, room_seen=1.0, room_vy=0.4, **still)
    c = picture(blocks, g, room_seen=0.0, room_vy=0.4, **still)
    assert np.abs(a - b).mean() > 5 and np.abs(a - c).mean() < 0.2, "a place that is not used changes nothing"
    for depth in (0.0,):                                              # what lies in the wall looks the same from everywhere
        flat = [picture(blocks, g, room_depth=depth, room_ripple=0.0, room_seen=s, room_vy=0.3, room_gap=0.0) for s in (0.0, 1.0)]
        assert np.abs(flat[0] - flat[1]).mean() < 6


def test_a_wall_seen_from_close_by_has_no_holes(blocks, tmp_path):
    g = B.load(room_file(tmp_path))                                   # a viewer whose eye is just under the ceiling, deep blocks
    a = picture(blocks, g, room_seen=1.0, room_vy=0.5, room_depth=0.25, room_shape=1.0, room_blink=0.0, room_light2=2.0)
    ceiling = B.on_walls(g, [[2 * x + 1, 2 * y + 1] for y in range(180) for x in range(320)])[1].reshape(180, 320) == 2
    assert ceiling.sum() > 300 and (a.max(-1)[ceiling] == 0).mean() < 0.02


def test_blocks_rise_and_sink_over_time(blocks, tmp_path):
    g = B.load(room_file(tmp_path))
    x, beat, most = dict(R.DEFAULTS, room_shape=1.0, room_ripple=0.0, room_blink=0.0), B.Beat().step({}, 0.03, 1.0), []
    was = heights(blocks).copy()
    for i in range(40):
        blocks.draw(g, (64, 36), B.settings(x, g, 1.0, 1 / 60, beat, rays=1))
        now = heights(blocks).copy()
        most.append(float(np.abs(now - was).max()))
        was = now
    assert max(most) < 0.2 and most[-1] < 0.01, "a sixtieth of a second never moves a block far"


WALL = dict(corners=box(0, 0, *SIZE))
THING = dict(corners=box(120, 60, 200, 140), role="object")


def test_on_the_walls_only_with_a_margin_and_dark_in_a_blackout(ctx):  # noqa: F811
    show = Show(ctx, store(WALL, THING), grey=90)
    a = show.frame(values=dict(ON, room_kind=2.0, room_strength=2.0), dt=0.05)
    for _ in range(10):
        a = show.frame(values=dict(ON, room_kind=2.0, room_strength=2.0), dt=0.05)
    assert show.out.gate.error == "" and (a[70:130, 130:190] == 90).all(), "the thing keeps the film"
    assert a[59, 125:195].max() < 25 and a[58, 125:195].max() < 45, "dark next to the thing, with a soft edge"
    assert a[50:56, 125:195].mean() > 90 and a[20:50, 20:100].std() > 3
    show.st.dark = True
    assert show.frame(dark=True).max() == 0
    show.st.dark = False
    show.st.room.lean = "simple"
    assert (show.frame()[20:50, 20:100] == 90).all(), "not in Lean Mode: the film"


def test_off_nothing_of_it_is_made(ctx):  # noqa: F811
    show = Show(ctx, store(WALL))
    show.frame()
    show.frame(values=ON)
    assert show.out._blocks is None


def test_the_model_is_named_by_a_command_and_saved(tmp_path):
    from stage.mapping.outputs import MappingStore
    st = MappingStore(tmp_path / "mapping.json", program_size=SIZE)
    st.command(dict(cmd="surf", op="wall", model="jaguar_face"))
    st.flush() if hasattr(st, "flush") else st._write(st.file_text())
    assert MappingStore(tmp_path / "mapping.json", program_size=SIZE).room.model == "jaguar_face"
    for bad in ("../x", "A b", 3, None):
        with pytest.raises(ValueError):
            st.command(dict(cmd="surf", op="wall", model=bad))
    assert math.isfinite(R.DEFAULTS["room_depth"])


# ------------------------------------------------------------------ films for the viewers' place

def test_a_film_for_the_viewers_place_lands_on_every_wall_as_they_see_it(tmp_path):
    from stage.mapping import surfaces as S
    g = B.load(room_file(tmp_path))
    eye = B.viewer(g, 1.0, 0.05, 0.39, -0.1)
    cam = B.film_camera(g, eye)
    sset = S.SurfaceSet((640, 360))
    sset.film = (g, tuple(eye))
    walls = {0: box(260, 60, 620, 340), 1: box(2, 80, 60, 340), 2: box(300, 1, 360, 16)}
    for wall, c in walls.items():
        s = dict(S.new_surface(1, (640, 360)), corners=c, source=dict(mode="seen", rect=[0, 0, 1, 1]))
        M = np.array(sset.source_matrix(s))
        for px in (c[0], c[2], [(c[0][0] + c[1][0]) / 2, (c[0][1] + c[2][1]) / 2]):
            X, who = B.on_walls(g, [px])
            if who[0] != wall:
                continue
            q = X[0] - eye                                                     # what the viewer sees there, straight from the geometry
            want = (0.5 + cam.wide * (q @ cam.right) / (q @ cam.ahead), 0.5 - cam.wide * 640 / 360 * (q @ cam.up) / (q @ cam.ahead))
            got = M @ [px[0], px[1], 1.0]
            assert np.allclose(got[:2] / got[2], want, atol=1e-9) and 0 <= want[0] <= 1 and 0 <= want[1] <= 1
    sset.film = None
    assert np.allclose(sset.source_matrix(s), np.diag([1 / 640, 1 / 360, 1])), "without a measured room: as from the projector"


def test_a_place_too_near_is_refused(tmp_path):
    g = B.load(room_file(tmp_path))
    with pytest.raises(ValueError, match="further back"):
        B.film_camera(g, B.viewer(g, 1.0, -0.2, 0.3, 0.9))


def test_the_shape_stands_out_from_the_blocks_round_it(blocks, tmp_path):
    g = B.load(room_file(tmp_path))
    still = dict(room_shape=1.0, room_ripple=0.0, room_blink=0.0, room_px=0.1)
    plain, told = picture(blocks, g, room_stand=0.0, **still), picture(blocks, g, room_stand=1.0, **still)
    paint = np.frombuffer(blocks.paints[blocks.now].read(), "f2").reshape(B.GRID, B.GRID * B.WALLS, 4)[..., 3]
    assert paint.max() > 0.9 and (paint < 0.1).mean() > 0.5
    lit = told.max(-1) > 90
    assert lit.any() and told[~lit].mean() < 0.7 * plain[~lit].mean(), "the rest makes room"
    picture(blocks, g, room_shape=0.0, secs=5.0)                      # the eye sinks back first
    ripples = [picture(blocks, g, room_shape=0.0, room_stand=s) for s in (0.0, 1.0)]
    assert np.abs(ripples[0] - ripples[1]).mean() < 0.5, "without a shape nothing is dimmed"


def test_what_stands_out_from_one_wall_hides_a_part_of_the_next(blocks, tmp_path):
    g = B.load(room_file(tmp_path))                                   # an eye high on the back wall, far out: over the ceiling's edge
    still = dict(room_shape=1.0, room_ripple=0.0, room_blink=0.0, room_px=0.0, room_py=0.35, room_big=0.3, room_seen=1.0, room_vy=-0.4, room_stand=1.0)
    flat, out = picture(blocks, g, room_depth=0.0, **still), picture(blocks, g, room_depth=0.3, **still)
    ceiling = B.on_walls(g, [[2 * x + 1, 2 * y + 1] for y in range(180) for x in range(320)])[1].reshape(180, 320) == 2
    assert (np.abs(out - flat).max(-1)[ceiling] > 30).mean() > 0.1


def test_the_lamps_stay_before_the_furthest_block(tmp_path):
    g, loud = B.load(room_file(tmp_path)), dict(bass=1.0, level=1.0, rings=[(9.0, 0.0)] * B.PUSHES)
    for depth in (0.0, 0.1, 0.3):
        s = B.settings(dict(R.DEFAULTS, room_depth=depth, room_shape=2.0), g, 0.0, 1 / 60, loud)
        back = g.walls[0]
        assert min((np.array(p) - back[1]) @ back[0] for p in s["lamps"]) > 1.05 * s["depth"]


def test_a_model_is_plain_stone_or_wears_its_own_colours(ctx, tmp_path):  # noqa: F811
    b, g = B.Blocks(ctx, tmp_path), B.load(room_file(tmp_path))
    v = np.zeros((6, 7), np.float32)                                  # two triangles that fill the picture, deep red; the second one glows green
    v[:, :3] = [[-1, -1, .5], [1, -1, .5], [-1, 1, .5], [1, 1, .5], [-1, 1, .5], [1, -1, .5]]
    v[:3, 3:] = [.8, .05, .05, 0]
    v[3:, 3:] = [.1, 1, .1, 1]
    b.models.name, b.models._got = "x", ("x", v)
    got = {}
    for on in (0.0, 1.0):
        x = dict(R.DEFAULTS, room_shape=2.0, room_turn=0.0, room_ripple=0.0, room_colours=on)
        for i in range(60):
            b.draw(g, (320, 180), B.settings(x, g, i / 30, 1 / 30, B.Beat().step({}, 0.03, 1.0), model="x", rays=1))
        a = np.frombuffer(b.paints[b.now].read(), "f2").reshape(-1, 4)
        got[on] = a[a[:, 3] > 0.9]
    b.release()
    assert len(got[0.0]) and np.abs(got[0.0][:, :3] - np.float32(B.STONE)).max() < 0.02
    red, green = got[1.0][got[1.0][:, 1] < 0.2], got[1.0][got[1.0][:, 1] > 1.5]
    assert len(red) and len(green) and red[:, 0].mean() > 0.6
