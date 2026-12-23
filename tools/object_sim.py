"""Pictures on 3D objects without a projector: a simulated room with a box, stairs, a column and a dome in it.

    python tools/object_sim.py OUTDIR --clip LOOP.mov [--only box stairs ...] [--no-video]

Everything Stage does is Stage's own: the shape's file (stage.shapes), the scan, the match (stage.mapping.objmatch, objects), what each
face shows, and the model renderer standing at the projector. The simulation is the room round it: a projector and a webcam with a
bent lens and noise, a wall, and the object, shading itself and throwing a shadow. For each object the tool says how far our light
lies from where it belongs: known exactly, and as measured in the photos (stage.rig.edges) as one would in a real room.

The objects are matt, exactly as measured and stand still. Nothing here has been seen on a real one."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from stage import faces as F, meshes, shapes  # noqa: E402
from stage.mapping import objects as OB, outputs as O, pose as P  # noqa: E402
from stage.rig import capture, edges as E, fit, lens as LN, light as L, object_room as OR, scan as SC  # noqa: E402

PROJECTOR, CAMERA = (1280, 800), (1280, 720)
ROUND = tuple(np.arange(-4, 4.01, 0.1).tolist())           # degrees: how a round thing is turned does not show
# the shape, how it stands (degrees), its size in the room comes from its millimetres; turns that look the same
THINGS = {
    "box": (dict(width=420, height=280, depth=300), 32, (180,)),
    "stairs": (dict(width=480, height=330, depth=420, steps=3), 24, ()),
    "corner": (dict(left=420, right=420, height=430, angle=90), 12, ()),
    "cylinder": (dict(width=280, height=420), 0, ROUND),
    "dome": (dict(width=520, height=260), 0, ROUND),
}


class Room:
    """One object in the simulated room, with Stage's own calibration for it."""

    def __init__(self, kind, folder, at=(0.0, 0.42, 1.55), **kw):
        self.kind = kind
        dims, yaw, self.same = THINGS[kind]
        data = shapes.glb(kind, dims)
        folder.mkdir(parents=True, exist_ok=True)
        self.name = shapes.name_of(kind, shapes.clean(kind, dims))
        (folder / (self.name + ".glb")).write_bytes(data)
        self.model, self.folder = "model:" + self.name, folder
        self.mesh, self.extras = meshes.load_glb(data), meshes.glb_extras(data)
        self.faces = F.read(self.mesh, self.extras)
        self.points = dict(meshes.model_points(self.mesh, meshes.glb_landmarks(data)), **meshes._about(self.mesh, self.extras))
        self.room = OR.ObjectRoom(self.mesh, at=at, yaw=yaw, radius=self.extras["stage_radius_mm"] / 1000, ids=self.faces["ids"],
                                  **dict(dict(projector=PROJECTOR, camera=CAMERA, k1=-0.06), **kw))
        self.cam = capture.Shooter(L.Light(self.room.display, self.room.clock), self.room.camera, self.room.clock)
        self.store = O.MappingStore(None)
        self.store.attach_output(None, PROJECTOR)
        cal = self.store.objcal
        cal.points_of, cal.mesh_of = lambda m: self.points, lambda m: self.mesh.positions
        self.scan = self.lens = None

    def do(self, op, **kw):
        return self.store.object_command(dict(kw, cmd="objcal", op=op))

    def scan_it(self):
        self.cam.measure_delay()
        self.scan = SC.scan(self.cam)
        self.lens = LN.estimate(self.scan)["lens"]
        self.store.objcal.scan_of = lambda: (self.scan, self.lens)

    def match(self):
        """The automatic match, accepted. Its words."""
        self.do("begin", model=self.model)
        self.do("auto")
        s = self.store.objcal.session
        if s.start is None:
            raise SystemExit(f"{self.kind}: {s.look}")
        self.do("accept")
        return s.look

    def by_hand(self, seed=0, noise=1.0, shove=4.0):
        """As a person does it: the calibration has slipped (the object was put back a little off), and its visible edges are
        dragged back, each end `noise` px off."""
        rng = np.random.default_rng(seed)
        k, r, t = P.decompose(self.room.truth_p)
        way = rng.normal(size=3)
        p = P.compose(k, P._exp(np.radians(shove) * way / np.linalg.norm(way)) @ r, t * (1 + rng.normal(0, 0.02, 3)))
        o = self.store.output()
        old = dict(points=[], p=p.ravel().tolist(), lens=None, fit="lens", loo=dict(median=None, max=None), rms=0.0, size=list(PROJECTOR), when="", stamp=None)
        o.set.edit_extra(dict(objects={self.model: OB.clean_object(old)}, lens=dict(f=float(k[0, 0]), cx=float(k[0, 2]), cy=float(k[1, 2]), size=list(PROJECTOR), when="")))
        before = np.median(self.off())
        self.do("begin", model=self.model)
        lines = self.points["edges"]
        seen = [row for row in self.store.objcal._lines(self.store.objcal.session) if row[5]]
        for row in sorted(seen, key=lambda q: -np.hypot(q[1] - q[3], q[2] - q[4]))[:10]:
            a, b = lines[row[0]]
            q = P.project(self.room.truth_p, [a, b]) + rng.normal(0, noise, (2, 2))
            if np.linalg.norm(q[1] - q[0]) > 40:
                self.do("edge_add", a=a, b=b, x1=q[0, 0], y1=q[0, 1], x2=q[1, 0], y2=q[1, 1])
        self.do("accept")
        return before

    def pose(self):
        return self.store.objcal.pose_for(self.model)

    def off(self):
        """How far our light lies beside its place, over all the projector lights: exact, in projector pixels."""
        return self.room.off_by(self.pose()["p"], self.same)

    def project(self, rgb):
        """The room's photo while the projector shows `rgb`, straightened, grey levels as floats (h, w, 3)."""
        a = self.cam.photo(np.ascontiguousarray(rgb), 6, True).astype(np.float32)
        return np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a


class Stage:
    """Stage's compositor and output, drawing one model from its calibrated place."""

    def __init__(self, folder):
        import moderngl
        from stage.render import Compositor
        self.ctx = moderngl.create_standalone_context(require=330)
        self.clips = {}
        self.comp = Compositor(self.ctx, self, size=PROJECTOR, flash_limit=False, models_dir=folder)
        self.fbo = self.ctx.framebuffer([self.ctx.texture(PROJECTOR, 4)])

    # what the compositor asks its clip store for
    SAMPLE_GLSL = ("vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format) {"
                   " return texture(tex, vec3(uv, floor(frame))); }")

    def want(self, name, path):
        pass

    def service(self):
        pass

    def add(self, name, frames):
        frames = np.asarray(frames)
        import moderngl
        n, h, w = frames.shape[:3]
        solid = np.full((n, h, w, 1), 255, np.uint8)
        tex = self.ctx.texture_array((w, h, n), 4, np.concatenate([frames, solid], 3).tobytes())
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = tex.repeat_y = False
        self.clips[name] = _Clip(tex, frames.shape)

    def get(self, name):
        return self.clips.get(name)

    def draw(self, room, wrap=None, skin="clip", frame=0.0, beat=0.0, wait=False, **gen):
        g = dict(dict(speed=0.0, wobble=0.0, tilt=0.0, fill=1.0, edges=0.0, rim=0.0, skin=1.0, mapping=4, unlit=1.0, projector=1), **gen)
        d = dict(clip_id=room.model, name=room.kind, position=0.0, frame=0, frames=1, opacity=1.0, reveal=None, effects=[],
                 values=dict(scale=1.0, x=0.0, y=0.0, rotate=0.0), gen=g, wrap=room.store.objcal.wrap_for(room.model) if wrap is None else wrap,
                 skin=dict(clip_id=skin, frame=frame), pose=room.pose())
        lay = dict(layer=0, uid="L", blend="add", opacity=1.0, selection=dict(kind="all", values={}), effects=[], draws=[d])
        import time
        for k in range(600):
            self.comp.render(dict(beat=beat, bpm=120.0, dt=1 / 60, master=1.0, layers=[lay], preview=[]), self.fbo)
            e = self.comp._models._gpu.get(room.model) or {}
            if e.get("state") == "ready" and (g["mapping"] != 4 or isinstance(e.get("faces"), dict)):
                if not wait or k > 1:
                    break
            time.sleep(0.005)
        a = np.frombuffer(self.fbo.read(components=3, alignment=1), np.uint8)
        return a.reshape(PROJECTOR[1], PROJECTOR[0], 3)[::-1]


class _Clip:
    format, format_id, has_alpha, premultiplied, streaming = "rgba8", 0, False, False, False

    def __init__(self, tex, shape):
        self.tex, self.frames, self.frames_ready, self.height, self.width = tex, shape[0], shape[0], shape[1], shape[2]

    def bind(self, unit):
        self.tex.use(unit)


# ---------------------------------------------------------------------------------------------- measuring

def quads(room):
    """{face number: its four corners on the model, as its picture has them} for the flat four-sided faces."""
    pos, out = np.asarray(room.mesh.positions, float).reshape(-1, 3), {}
    ids, uv = np.repeat(room.faces["ids"], 3), room.faces["uv"]
    for k in range(len(room.faces["faces"])):
        p, q = pos[ids == k], uv[ids == k]
        got = [p[np.abs(q - c).sum(1) < 1e-4] for c in ((0, 0), (1, 0), (1, 1), (0, 1))]
        n = np.linalg.matrix_rank(p - p.mean(0), tol=1e-3)
        if n == 2 and all(len(g) for g in got):
            out[k] = np.array([g[0] for g in got])
    return out


def measured(room, stage, even):
    """The photos' own answer: {face name: worst corner of its light, in projector pixels}, and the names that could not be measured."""
    stage.add("card", E.card()[None])
    r, got, not_seen = room.room, {}, []
    p = np.array(room.pose()["p"]).reshape(3, 4)
    eye = -np.linalg.solve(p[:, :3], p[:, 3])
    cam = (r.cam_at - r.at) / r.radius @ r.R
    for k, c in quads(room).items():
        f = room.faces["faces"][k]
        n = np.array(f["normal"])
        if n @ (eye - c.mean(0)) < 0.15 or n @ (cam - c.mean(0)) < 0.15:
            continue
        guess = room.lens.undo(r.cam_pixel(r.world(c)))
        pic = stage.draw(room, wrap={str(j): (dict(fit="stretch") if j == k else dict(show="off")) for j in range(len(room.faces["faces"]))}, skin="card")
        lit = fit.straightened(room.project(pic).mean(-1), room.lens)
        off = E.face_off(even, lit, guess)
        if off is None:
            not_seen.append(f["name"])
            continue
        q = P.project(p, c)                                       # shares of the face to projector pixels
        across, down = np.linalg.norm(q[1] - q[0]) / 2 + np.linalg.norm(q[2] - q[3]) / 2, np.linalg.norm(q[3] - q[0]) / 2 + np.linalg.norm(q[2] - q[1]) / 2
        got[f["name"]] = float(np.hypot(off[:, 0] * across, off[:, 1] * down).max())
    return got, not_seen


def tell(label, room, stage, even, log):
    e = room.off()
    seen, lost = measured(room, stage, even)
    words = f"{label}: our light lies {np.median(e):.2f} px off (95 % {np.percentile(e, 95):.2f}, worst {e.max():.2f}), exact"
    if seen:
        words += "; from the photos: " + ", ".join(f"{k} {v:.2f}" for k, v in seen.items()) + " px at the worst corner"
    if lost:
        words += f"; could not be made out: {', '.join(lost)}"
    print(words, flush=True)
    log.append(words)
    return e, seen


GLOW = dict(beat=0.0, edge_glow=1.0, hue=0.58, saturation=0.5)
INSETS = (0.0, 1.0, 2.0, 3.0, 4.0)


def spill(label, room, stage, log):
    """How much light passes the object and lands on the wall, with a full edge glow, for each inset: in linear light, because that is
    what the eye gets. And what the inset costs: the light of an evenly lit object that is no longer there."""
    if getattr(room, "whole", None) is None:
        room.whole = np.zeros(PROJECTOR[::-1], bool)
        px = room.room.lit_spots(1)[1]
        room.whole[px[:, 1].astype(int), px[:, 0].astype(int)] = True
    on, base, rows = room.whole, None, []
    for inset in INSETS:
        g = (stage.draw(room, frame=20.0, inset=inset, **GLOW).astype(float) / 255) ** 2.2
        g = g.max(-1)
        white = (stage.draw(room, wrap={str(k): dict(show="colour") for k in range(64)}, inset=inset).astype(float)[..., 0] / 255) ** 2.2
        base = base or white[on].sum()
        rows.append(dict(inset=inset, share=g[~on].sum() / g.sum(), places=int((g[~on] > 0.02).sum()), bright=float(np.percentile(g[~on][g[~on] > 0.002], 95)) if (g[~on] > 0.002).any() else 0.0,
                         lost=1 - white[on].sum() / base))
    words = f"{label}, light on the wall: " + "; ".join(f"inset {r['inset']:g}: {r['share']:.2%} of all light, {r['places']} px brighter than 2 %, "
                                                        f"up to {r['bright']:.0%} (the object gets {r['lost']:.1%} less)" for r in rows)
    print(words, flush=True)
    log.append(words)
    return rows


# ---------------------------------------------------------------------------------------------- pictures

def grid_card(size=(1024, 576)):
    from PIL import Image, ImageDraw, ImageFont
    w, h = size
    img = Image.new("RGB", size, (14, 30, 60))
    d = ImageDraw.Draw(img)
    for k in range(17):
        d.line((k * w / 16, 0, k * w / 16, h), fill=(200, 200, 200), width=4)
    for k in range(10):
        d.line((0, k * h / 9, w, k * h / 9), fill=(200, 200, 200), width=4)
    d.ellipse((w / 2 - 200, h / 2 - 200, w / 2 + 200, h / 2 + 200), outline=(40, 220, 255), width=9)
    d.rectangle((4, 4, w - 5, h - 5), outline=(255, 190, 30), width=11)
    d.text((w / 2, h / 2), "UP", fill=(255, 255, 255), font=ImageFont.load_default(150), anchor="mm")
    return np.array(img)


def close_up(room, photo, pad=0.35):
    """The part of a photo round the object."""
    q = room.room.cam_pixel(room.room.world(np.asarray(room.mesh.positions)))
    lo, hi = q.min(0), q.max(0)
    size = (hi - lo).max() * (1 + pad)
    m = (lo + hi) / 2
    x0, y0 = (int(max(0, v)) for v in m - (size * 0.75, size / 2))
    return photo[y0:int(y0 + size), x0:int(x0 + 1.5 * size)]


def sheet(rows, path, width=620):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(19)
    cols = max(len(r) for r in rows)
    tall = int(width / 1.5)
    img = Image.new("RGB", (cols * (width + 8) + 8, len(rows) * (tall + 38) + 8), (20, 20, 24))
    d = ImageDraw.Draw(img)
    for j, row in enumerate(rows):
        for i, (label, a) in enumerate(row):
            x, y = 8 + i * (width + 8), 8 + j * (tall + 38)
            d.text((x + 2, y + 3), label, fill=(235, 235, 235), font=font)
            img.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((width, tall), Image.LANCZOS), (x, y + 28))
    img.save(path, quality=92)


def writer(path, size, rate="2100k"):
    from stage.recorder import find_ffmpeg
    ff = find_ffmpeg()
    ff = ff if isinstance(ff, (str, Path)) else ff[0] if isinstance(ff, tuple) else ff.path
    return subprocess.Popen([str(ff), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", "60", "-i", "-",
                             "-c:v", "libx264", "-preset", "slow", "-b:v", rate, "-maxrate", "3200k", "-bufsize", "6000k", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def film(out, rooms, stage, frames, seconds=5.0, size=(960, 640)):
    """What the webcam would see: each object with a loop on it, then the lights that know its shape. Light only, no noise."""
    import cv2
    p = writer(out / "objects.mp4", size)
    looks = [("a loop on every face", {}), ("light along the edges, a sweep, one face at a time", dict(edge_glow=0.8, sweep=0.8, face_beat=0.7))]
    n = int(seconds * 60)
    for room in rooms:
        r = room.room
        uv, lit, _, _, paint = r._map(False)
        q = r.cam_pixel(r.world(np.asarray(room.mesh.positions)))
        m, span = (q.min(0) + q.max(0)) / 2, float(np.ptp(q, axis=0).max()) * 1.45
        x, y = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
        sx, sy = (m[0] + (x - size[0] / 2) * span / size[1]).astype(np.float32), (m[1] + (y - size[1] / 2) * span / size[1]).astype(np.float32)
        smooth = lambda a: cv2.remap(np.ascontiguousarray(a, np.float32), sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)        # noqa: E731
        U, G, A = smooth(uv), smooth(lit), smooth(paint)
        for label, gen in looks:
            for f in range(n):
                t = f / 60
                pic = stage.draw(room, frame=float(f % len(frames)), beat=2 * t, hue=0.58, saturation=0.5, **gen)
                lin = (pic.astype(np.float32) / 255) ** 2.2
                seen = cv2.remap(lin, U[..., 0] - 0.5, U[..., 1] - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                img = (np.clip((seen * G[..., None] * 1.1 + 0.02) * A[..., None], 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
                img = np.ascontiguousarray(img)
                cv2.putText(img, f"{room.kind}: {label}  (simulated)", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (225, 225, 225), 1, cv2.LINE_AA)
                p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=list(THINGS), default=list(THINGS))
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import av
    with av.open(str(a.clip)) as box:
        frames = [f.reformat(width=640, height=360, format="rgb24").to_ndarray() for f, _ in zip(box.decode(video=0), range(120))]
    pairs = zip(frames, frames[1:] + frames[:1])                  # a picture between every two: the film runs at 60 a second
    frames = [g for x, y in pairs for g in (x, ((x.astype(np.uint16) + y) // 2).astype(np.uint8))]
    folder = a.out / "models"
    rooms = [Room(k, folder) for k in a.only]
    stage = Stage(folder)
    stage.add("clip", np.stack(frames))
    stage.add("grid", grid_card()[None])
    log, rows = [], []
    white = np.full((PROJECTOR[1], PROJECTOR[0]), 255, np.uint8)
    for r in rooms:
        r.scan_it()
        plain = r.project(white)
        even = fit.straightened(plain.mean(-1), r.lens)
        row = [(f"{r.kind}: the object under plain white light", close_up(r, plain))]
        if r.kind in ("box", "stairs", "corner"):
            before = r.by_hand()
            spill(f"{r.kind}, by hand", r, stage, log)
            e, _ = tell(f"{r.kind}, slipped {before:.0f} px and put right by hand from its edges, each end 1 px off", r, stage, even, log)
            r.store.command(dict(cmd="surf", op="undo"))
            r.store.command(dict(cmd="surf", op="undo"))
        said = r.match()
        log.append(f"  {said}")
        e, _ = tell(f"{r.kind}, found by itself in the scan", r, stage, even, log)
        spill(f"{r.kind}, automatic", r, stage, log)
        row.append((f"test card, automatic match ({np.median(e):.1f} px off)", close_up(r, r.project(stage.draw(r, wrap={}, skin="grid")))))
        row.append(("full edge glow, no inset", close_up(r, r.project(stage.draw(r, frame=20.0, inset=0.0, **GLOW)))))
        row.append(("the same, inset 2 px (as it comes)", close_up(r, r.project(stage.draw(r, frame=20.0, **GLOW)))))
        row.append(("sweep and one face lit", close_up(r, r.project(stage.draw(r, frame=20.0, beat=4.6, edge_glow=0.8, sweep=0.8, face_beat=0.8, hue=0.58, saturation=0.5)))))
        rows.append(row)
        sheet(rows, a.out / "objects.jpg")
    (a.out / "objects.txt").write_text("\n".join(log) + "\n", "utf-8")
    if not a.no_video:
        film(a.out, rooms, stage, frames, seconds=5.0 if len(rooms) < 4 else 3.0)


if __name__ == "__main__":
    main()
