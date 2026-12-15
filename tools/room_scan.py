"""Map things that stand off the wall (plant leaves) with a webcam and Gray-code stripes.

A single photo places a flat wall or a flat curtain, because one perspective transform fits every point of a plane. It
does not place a leaf 30 cm in front of the wall: light aimed with that transform lands beside it. So the projector
shows stripe patterns, the camera photographs each, and every camera pixel learns which projector pixel lights it. Pixels
that disagree with the wall's transform stand off the wall; the green ones are leaves. Each becomes a polygon surface in
Stage, placed in projector pixels.

    python tools/room_scan.py capture OUTDIR [--monitor 1] [--camera "Integrated Camera"]
    python tools/room_scan.py analyse OUTDIR [--all-objects] [--base mapping.json] [--show picture]
    python tools/room_scan.py apply OUTDIR --panel "http://127.0.0.1:PORT/?k=KEY"
    python tools/room_scan.py points OUTDIR      for calibrating a real object: see docs/MAPPING_AN_OBJECT.md

`capture` takes over the projector for under a minute and opens the camera (video only, never a microphone): run it only
when the person at the projector asks, with the room dark and nothing moving. See the "Mapping a real room" page.

`capture` fills the whole projector picture with black and white stripes that change about twice a second, and they
flash. Make sure nobody who is photosensitive (sensitive to flashing light or to stripes) is watching.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from stage.mapping import surfaces as sf  # noqa: E402
from stage.mapping.objscan import lookup  # noqa: E402,F401     the projector pixel under a camera pixel of a scan

STRIPE = 4                      # projector px of the finest stripe: finer ones blur away in a webcam
MIN_CONTRAST = 18               # grey levels between white and black for a camera pixel to count as lit
MIN_BIT = 4                     # grey levels between a stripe and its inverse for the bit to be trusted
LEAF_GREEN = (0.3, 1.0, 0.45)


# ---------------------------------------------------------------------------------------------- patterns

def _bits(n):
    return max(1, int(np.ceil(np.log2(int(np.ceil(n / STRIPE))))))


def patterns(width, height):
    """[(name, grey picture)]: white, black, then each Gray-code bit of x and of y followed by its inverse."""
    out = [("white", np.full((height, width), 255, np.uint8)), ("black", np.zeros((height, width), np.uint8))]
    for axis, size in (("x", width), ("y", height)):
        cell = np.arange(size) // STRIPE
        gray = cell ^ (cell >> 1)
        for bit in range(_bits(size) - 1, -1, -1):
            line = (((gray >> bit) & 1) * 255).astype(np.uint8)
            img = np.tile(line, (height, 1)) if axis == "x" else np.tile(line[:, None], (1, width))
            out += [(f"{axis}{bit}+", img), (f"{axis}{bit}-", 255 - img)]
    return out


def decode(shots, size):
    """(px, py, ok): for each camera pixel the projector pixel that lights it (stripe centre) and whether to trust it."""
    ok = shots["white"].astype(np.int16) - shots["black"].astype(np.int16) >= MIN_CONTRAST
    found = []
    for axis, n in (("x", size[0]), ("y", size[1])):
        value = np.zeros(ok.shape, np.int32)
        prev = np.zeros(ok.shape, np.int32)
        for bit in range(_bits(n) - 1, -1, -1):
            d = shots[f"{axis}{bit}+"].astype(np.int16) - shots[f"{axis}{bit}-"].astype(np.int16)
            ok &= np.abs(d) >= MIN_BIT
            prev ^= (d > 0).astype(np.int32)                 # Gray to binary, most significant bit first
            value |= prev << bit
        px = value * STRIPE + STRIPE / 2.0
        ok &= px < n + STRIPE
        found.append(px.astype(np.float32))
    return found[0], found[1], ok


# ---------------------------------------------------------------------------------------------- geometry

def fit_wall(px, py, ok, tol=6.0):
    """The camera -> projector perspective transform of the biggest flat thing in view (the wall)."""
    ys, xs = np.nonzero(ok)
    if len(xs) < 200:
        raise ValueError("too little of the projected picture was decoded: darker room, or check the camera can see it")
    pick = np.random.default_rng(1).choice(len(xs), min(len(xs), 6000), replace=False)
    src = np.float32(np.stack([xs[pick], ys[pick]], 1))
    dst = np.float32(np.stack([px[ys[pick], xs[pick]], py[ys[pick], xs[pick]]], 1))
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, tol)
    if H is None:
        raise ValueError("no flat wall could be fitted to the scan")
    return H


def off_wall(px, py, ok, H, tol=12.0):
    """Camera pixels whose projector position differs from the wall's by more than `tol` px."""
    ys, xs = np.nonzero(ok)
    out = np.zeros(ok.shape, bool)
    if not len(xs):
        return out
    want = cv2.perspectiveTransform(np.float32(np.stack([xs, ys], 1)).reshape(-1, 1, 2), H).reshape(-1, 2)
    out[ys, xs] = np.hypot(px[ys, xs] - want[:, 0], py[ys, xs] - want[:, 1]) > tol
    return out


def greenish(colour):
    """Where a BGR photo is clearly green."""
    b, g, r = (colour[..., i].astype(np.int16) for i in range(3))
    return (g - r >= 12) & (g - b >= 6)


def to_projector(mask, px, py, size):
    """A camera mask as a projector-pixel mask: each pixel paints the stripe cell it decoded to; small gaps closed."""
    out = np.zeros((size[1], size[0]), np.uint8)
    ys, xs = np.nonzero(mask)
    for x, y in zip(px[ys, xs], py[ys, xs]):
        x0, y0 = int(x - STRIPE / 2), int(y - STRIPE / 2)
        out[max(0, y0):max(0, y0 + STRIPE), max(0, x0):max(0, x0 + STRIPE)] = 1
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STRIPE + 1, 2 * STRIPE + 1))
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, k)


def polygons(mask, max_points=8, min_area=400, limit=24):
    """Outlines of the mask's pieces, biggest first, each a convex polygon of 3..max_points points."""
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(found, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area or len(out) >= limit:
            break
        hull = cv2.convexHull(c)                             # convex: Stage refuses a mask that crosses itself
        eps = 1.0
        poly = hull
        while len(poly) > max_points:
            poly = cv2.approxPolyDP(hull, eps, True)
            eps *= 1.3
        if len(poly) >= 3:
            out.append([[float(x), float(y)] for x, y in poly.reshape(-1, 2)])
    return out


def find_leaves(shots, colour, size, all_objects=False, tol=12.0, min_area=400):
    """The whole analysis: {polygons (projector px), wall (3x3), camera_mask}."""
    px, py, ok = decode(shots, size)
    H = fit_wall(px, py, ok)
    mask = off_wall(px, py, ok, H, tol)
    if not all_objects:
        mask &= greenish(colour)
    # single-pixel speckle from half-lit edges is not a leaf
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    return dict(polygons=polygons(to_projector(mask, px, py, size), min_area=min_area), wall=H, camera_mask=mask)


def leaf_surfaces(polys, base, size, color=LEAF_GREEN, brightness=0.9, show="solid"):
    """`base` surfaces followed by one polygon surface per leaf, drawn on top of them. `show`: "solid" (a steady colour),
    "glow" (a steady edge glow) or "picture" (the leaf is a window onto the show, so it moves with the music)."""
    out = list(base)
    nid = max([s["id"] for s in out], default=0)
    for i, poly in enumerate(polys):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        x0, x1, y0, y1 = min(xs), max(max(xs), min(xs) + 4), min(ys), max(max(ys), min(ys) + 4)
        nid += 1
        s = sf.new_surface(nid, size, corners=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        s.update(name=f"leaf {i + 1}", order=len(out), shape="poly", mask=[list(p) for p in poly],
                 content="main" if show == "picture" else show, color=list(color), brightness=brightness)
        if show == "picture":
            s["source"] = dict(mode="span", rect=[0.0, 0.0, 1.0, 1.0])
        elif show == "glow":
            s["glow"] = 0.8
        out.append(s)
    return out[:64]


# ---------------------------------------------------------------------------------------------- the room itself

class Camera:
    """One ffmpeg process reading the webcam; `frame()` is the newest picture. Video only."""

    def __init__(self, name, size=(1280, 720)):
        self.w, self.h = size
        self.proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "dshow", "-rtbufsize", "200M", "-video_size", f"{self.w}x{self.h}",
             "-i", f"video={name}", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        self.latest, self.count = None, 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        n = self.w * self.h * 3
        while True:
            buf = self.proc.stdout.read(n)
            if len(buf) < n:
                return
            self.latest, self.count = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3), self.count + 1

    def frame(self, after=4, timeout=10.0):
        """A picture taken after now: `after` new frames are let through first (camera buffering)."""
        want, end = self.count + after, time.time() + timeout
        while self.count < want:
            if time.time() > end or self.proc.poll() is not None:
                raise RuntimeError("the camera stopped delivering pictures (is another program using it?)")
            time.sleep(0.02)
        return self.latest.copy()

    def close(self):
        self.proc.kill()


def capture(out, monitor, camera, settle=0.45):
    """Show each pattern full screen on the projector and photograph it into `out`."""
    import glfw
    import moderngl
    out.mkdir(parents=True, exist_ok=True)
    if not glfw.init():
        raise RuntimeError("no window system")
    cam = None
    try:
        screens = glfw.get_monitors()
        if not 0 <= monitor < len(screens):
            raise RuntimeError(f"no display {monitor}: is the projector connected? ({len(screens)} found)")
        mode = glfw.get_video_mode(screens[monitor])
        size = (mode.size.width, mode.size.height)
        glfw.window_hint(glfw.AUTO_ICONIFY, False)
        win = glfw.create_window(size[0], size[1], "room scan", screens[monitor], None)
        glfw.make_context_current(win)
        ctx = moderngl.create_context()
        prog = ctx.program(
            vertex_shader="#version 330\nout vec2 uv;void main(){vec2 p=vec2(gl_VertexID&1,gl_VertexID>>1)*2.0-1.0;"
                          "uv=vec2(p.x*0.5+0.5,0.5-p.y*0.5);gl_Position=vec4(p,0,1);}",
            fragment_shader="#version 330\nuniform sampler2D t;in vec2 uv;out vec4 c;void main(){c=vec4(texture(t,uv).rrr,1);}")
        vao = ctx.vertex_array(prog, [])

        def show(img):
            tex = ctx.texture((img.shape[1], img.shape[0]), 1, img.tobytes(), alignment=1)
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.use()
            for _ in range(2):
                ctx.screen.use()
                vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
                glfw.swap_buffers(win)
                glfw.poll_events()
            tex.release()
            time.sleep(settle)

        cam = Camera(camera)
        show(np.full((size[1], size[0]), 255, np.uint8))
        time.sleep(3.0)                                      # the camera's exposure settles on the lit room
        for name, img in patterns(*size):
            show(img)
            photo = cam.frame()
            if name == "white":
                cv2.imwrite(str(out / "colour.png"), photo)
            cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY))
        (out / "scan.json").write_text(json.dumps(dict(size=size)), encoding="utf-8")
    finally:
        if cam:
            cam.close()
        glfw.terminate()


def analyse(out, all_objects=False, base=None, min_area=400, show="solid"):
    """Read a capture, write leaves.json (a full Stage surface list) and preview.png (projector space)."""
    size = tuple(json.loads((out / "scan.json").read_text(encoding="utf-8"))["size"])
    shots = {n: cv2.imread(str(out / f"{n}.png"), cv2.IMREAD_GRAYSCALE) for n, _ in patterns(*size)}
    missing = [n for n, v in shots.items() if v is None]
    if missing:
        raise ValueError(f"the capture is incomplete: {', '.join(missing[:4])}")
    found = find_leaves(shots, cv2.imread(str(out / "colour.png")), size, all_objects=all_objects, min_area=min_area)
    surfaces = []
    if base:
        data = json.loads(Path(base).read_text(encoding="utf-8"))
        surfaces = [s for s in data["outputs"][0]["surfaces"] if not s["name"].startswith("leaf ")]
    surfaces = leaf_surfaces(found["polygons"], surfaces, size, show=show)
    (out / "leaves.json").write_text(json.dumps(dict(size=size, surfaces=surfaces), indent=1), encoding="utf-8")
    preview = np.zeros((size[1], size[0], 3), np.uint8)
    for s in surfaces:
        pts = np.int32(s["mask"] or s["corners"])
        colour = tuple(int(255 * c) for c in s["color"][::-1])
        cv2.polylines(preview, [pts], True, colour, 3)
        cv2.putText(preview, s["name"], tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1)
    cv2.imwrite(str(out / "preview.png"), preview)
    return len(found["polygons"])


def points(out):
    """Read a capture and write what Stage's Object card needs to take calibration points from a click in the photo
    (stage.mapping.objscan): photo.jpg (the white frame) and decode.npz (px, py, ok, size). Returns {size, photo,
    trusted}. Copy or point OUTDIR at the folder `objscan` in Stage's state folder."""
    out = Path(out)
    size = tuple(json.loads((out / "scan.json").read_text(encoding="utf-8"))["size"])
    shots = {n: cv2.imread(str(out / f"{n}.png"), cv2.IMREAD_GRAYSCALE) for n, _ in patterns(*size)}
    missing = [n for n, v in shots.items() if v is None]
    if missing:
        raise ValueError(f"the capture is incomplete: {', '.join(missing[:4])}")
    px, py, ok = decode(shots, size)
    photo = cv2.imread(str(out / "colour.png"))
    if photo is None:
        photo = cv2.cvtColor(shots["white"], cv2.COLOR_GRAY2BGR)
    if not cv2.imwrite(str(out / "photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise ValueError("could not write photo.jpg")
    np.savez_compressed(out / "decode.npz", px=px.astype(np.float32), py=py.astype(np.float32), ok=ok, size=np.array(size, np.int32))
    return dict(size=list(size), photo=[int(px.shape[1]), int(px.shape[0])], trusted=float(ok.mean()))


def apply(out, panel):
    """Send leaves.json to a running Stage."""
    u = urllib.parse.urlparse(panel)
    if u.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("apply talks to a Stage on this computer only")
    token = urllib.parse.parse_qs(u.query)["k"][0]
    data = json.loads((out / "leaves.json").read_text(encoding="utf-8"))
    body = json.dumps([dict(cmd="surf", op="replace", surfaces=data["surfaces"])]).encode()
    req = urllib.request.Request(f"{u.scheme}://{u.netloc}/api/cmd", data=body,
                                 headers={"X-Token": token, "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("capture", "analyse", "apply", "points"),
                    help="capture fills the whole projector picture with stripes that flash for under a minute: make sure "
                         "nobody who is photosensitive (sensitive to flashing light or to stripes) is watching")
    ap.add_argument("out", type=Path)
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--camera", default="Integrated Camera")
    ap.add_argument("--all-objects", action="store_true", help="everything off the wall, not only green things")
    ap.add_argument("--base", help="a mapping.json whose surfaces stay under the leaves")
    ap.add_argument("--min-area", type=int, default=400)
    ap.add_argument("--panel")
    ap.add_argument("--show", choices=("solid", "glow", "picture"), default="solid", help="what the leaves show")
    a = ap.parse_args(argv)
    if a.step == "capture":
        capture(a.out, a.monitor, a.camera)
        print(f"captured into {a.out}")
    elif a.step == "points":
        info = points(a.out)
        print(f"photo.jpg and decode.npz written into {a.out}: the projector reaches {info['trusted']:.0%} of what the "
              "camera sees. Put them in the folder objscan of Stage's state folder, then Mapping, Object, Use a scan")
    elif a.step == "analyse":
        n = analyse(a.out, all_objects=a.all_objects, base=a.base, min_area=a.min_area, show=a.show)
        print(f"{n} leaf surface(s); see {a.out / 'preview.png'}")
    else:
        if not a.panel:
            ap.error("apply needs --panel")
        print("applied", apply(a.out, a.panel))


if __name__ == "__main__":
    main()
