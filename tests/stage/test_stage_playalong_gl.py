"""The ready scenes of Play along as pictures: they draw in Lean Mode, a hit is seen, and however fast somebody drums, no quarter of the picture
flashes more than three times in a second (measured without the flash limiter, which is the performer's own switch).
PLAY_SHOTS names a folder for pictures."""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
from stage import playscenes as ps  # noqa: E402
from stage.bake.flashes import Meter  # noqa: E402
from stage.lean import profile as lp  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render.flashlimit import FlashCounter  # noqa: E402
from test_stage_playalong import rig  # noqa: E402,F401
from test_stage_render import FakeCache, ctx  # noqa: E402,F401

W, H = 320, 180
SCENES = [s["id"] for s in ps.load()[0] if s["clip"] and not ps.wall_name(s["clip"])]
WALLS = [(s["id"], lean) for s in ps.load()[0] if ps.wall_name(s["clip"]) for lean in (False, True) if not lean or ps.wall_name(s["clip"]) in ps.LEAN_WALL]


class Show:
    def __init__(self, r, ctx, sid, lean):  # noqa: F811
        self.r = r
        r.be.add_port("Orba 2 0")
        r.send(op="source", source="orba")
        r.run(0.2)
        assert r.send(op="scene", id=sid) == []
        self.comp = Compositor(ctx, FakeCache(ctx), size=(W, H), flash_limit=False, models_dir=r.e.models_dir, lean=lp.get_preset("venue11") if lean else None)
        self.fbo = ctx.framebuffer([ctx.texture((W, H), 4)])
        for _ in range(200):                                     # the fade is over and a model has been loaded
            self.frame()
            time.sleep(0.002)

    def frame(self):
        self.r.run()
        self.comp.render(self.r.plan, self.fbo, 1 / 30)
        return np.frombuffer(self.fbo.read(components=3, alignment=1), np.uint8).reshape(H, W, 3)[::-1]

    def hit(self, note=60, vel=110):
        self.r.be.emit("Orba 2 0", "note_on", 0, note, vel)
        self.r.be.emit("Orba 2 0", "note_off", 0, note, 0)


@pytest.fixture
def show(rig, ctx):  # noqa: F811
    made = []

    def make(sid, lean):
        made.append(Show(rig(lean=lean), ctx, sid, lean))
        return made[-1]
    yield make
    for s in made:
        s.comp.release()


def light(img):
    """Relative luminance of 16 x 9 fields, as the safety rules define it."""
    x = img.astype(np.float32) / 255
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return x[:H // 9 * 9].reshape(9, H // 9, 16, W // 16).mean((1, 3)).ravel()


def flashes(rows, fps=30):
    """(the most flashes in any second that a quarter of the picture shares, the most of the whole picture's mean)."""
    out = []
    for v in (np.array(rows), np.array(rows).mean(1, keepdims=True)):
        c, worst = FlashCounter(v.shape[1], 0.10, 0.80), 0.0
        c.DEPTH = 64
        c.times = np.full((v.shape[1], 64), -1e30)
        for k, row in enumerate(v):
            c.push(k / fps, row)
            n = np.sort(c.counts(k / fps))[::-1]
            worst = max(worst, n[max(0, int(np.ceil(0.25 * len(n))) - 1)] / 2)
        out.append(worst)
    return out


class Wall:
    """A ready-made wall look on two mapped shapes, drawn by the output pass."""

    def __init__(self, r, ctx, sid, lean):  # noqa: F811
        from stage.mapping import surfaces as S
        from stage.mapping.output_pass import MappingOutput
        self.r, st = r, r.e.mapping
        st.attach_output(None, (W, H))
        box = lambda a, b, c, d: [[a, b], [c, b], [c, d], [a, d]]      # noqa: E731
        st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(1, (W, H)), corners=box(6, 6, W - 6, H - 6), name="Wall"),
                                                            dict(S.new_surface(2, (W, H)), corners=box(90, 40, 230, 150), name="Cloth")]))
        if lean:
            st.room.lean = "simple"
        r.be.add_port("Orba 2 0")
        r.send(op="source", source="orba")
        assert r.send(op="scene", id=sid) == []
        self.out = MappingOutput(ctx, st, program_size=(W, H))
        self.fbo = ctx.simple_framebuffer((W, H))
        for _ in range(240):                                     # it has come up, and its shapes are worked out
            self.frame()
            time.sleep(0.004)
        assert st.room.ready == ps.wall_name(next(s for s in ps.load()[0] if s["id"] == sid)["clip"])

    def render(self, plan, target, dt=None):
        target.use()
        target.clear(0.1 * plan["master"], 0.1 * plan["master"], 0.1 * plan["master"], 1.0)

    def frame(self):
        self.r.run()
        self.out.render(self, dict(master=1.0), self.fbo, W, H, 1 / 30)
        return np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(H, W, 3)[::-1]

    hit = Show.hit


def drum(s, rate, seconds=4, seed=5):
    """The pictures while somebody drums that fast, anywhere from low to high, hard."""
    rng, due, out = np.random.default_rng(seed), 0.0, []
    for k in range(int(30 * seconds)):
        if k / 30 >= due:
            s.hit(int(rng.integers(36, 90)), int(rng.integers(90, 128)))
            due += 1 / rate
        out.append(s.frame().copy())
    return out


def strict(pictures):
    m = Meter()
    for x in pictures:
        m.add(x)
    return m.result(30, loops=False)


def shot(name, img):
    folder = os.environ.get("PLAY_SHOTS")
    if folder:
        from PIL import Image
        Path(folder).mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).resize((W * 2, H * 2)).save(Path(folder) / f"{name}.png")


@pytest.mark.parametrize("lean", [True, False])
@pytest.mark.parametrize("sid", SCENES)
def test_a_hit_is_seen_in_every_scene(show, sid, lean):
    s = show(sid, lean)
    before = s.frame().astype(int)
    drift = np.abs(s.frame().astype(int) - before).mean()
    shot(f"{sid}_{'lean' if lean else 'full'}_calm", before.astype(np.uint8))
    s.hit(64, 120)
    seen = [s.frame() for _ in range(12)]
    shot(f"{sid}_{'lean' if lean else 'full'}_hit", seen[7])
    assert before.max() > 25, "the scene draws nothing"
    most = max(np.abs(x.astype(int) - before).mean() for x in seen[:6])
    assert most > 1.0 and most > 2 * drift, (most, drift)


@pytest.mark.parametrize("lean", [True, False])
@pytest.mark.parametrize("sid", SCENES)
def test_fast_drumming_never_flashes_the_picture(show, sid, lean):
    judge(show(sid, lean), sid, lean)


def judge(s, sid, lean):
    worst, hard = [], []
    for rate in (2.5, 4, 8, 15):
        pictures = drum(s, rate)
        worst.append([float(x) for x in flashes([light(x) for x in pictures])])
        r = strict(pictures)
        hard.append((r["swings"], r["flashes"], r["area"], r["safe"]))
    print(sid, "lean" if lean else "full", "flashes, a quarter / the mean:", worst, "| strict (swings, flashes, area, safe):", hard)
    assert max(q for q, _ in worst) <= 3.0 and max(m for _, m in worst) <= 2.5, worst
    assert all(x[3] for x in hard), hard


@pytest.mark.parametrize("sid, lean", WALLS)
def test_a_wall_look_answers_the_player_and_never_flashes(rig, ctx, sid, lean):  # noqa: F811
    s = Wall(rig(lean=lean), ctx, sid, lean)
    before = s.frame().copy()
    shot(f"{sid}_{'lean' if lean else 'full'}", before)
    assert before.max() > 60
    judge(s, sid, lean)


def test_a_scene_over_four_empty_layers_is_drawn_in_lean_mode(show):
    """A new show has four layers and Lean Mode draws three: an empty layer must not take a place away."""
    s = show("ripples", True)
    assert len(s.r.plan["layers"]) >= 5 and s.frame().max() > 25 and not s.comp.stats()["skipped"].get("lean_layer_cap")


def test_the_measuring_finds_a_flash():
    on, off = np.full(144, 0.6), np.full(144, 0.05)
    assert flashes([on if k // 3 % 2 else off for k in range(60)])[0] >= 4
    assert flashes([on] * 60) == [0, 0]
