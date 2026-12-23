"""Contact sheets of the compositor's look, rendered from real library clips (a script, not part of the show).

Run from the repo root: `.venv/Scripts/python.exe -m stage.render.sheet [--library DIR]` (DIR holds clips/; the
default is the repo's own library/). It writes PNGs to test_frames/stage/:
transitions (each transition in six steps), effects (each effect at three strengths), selections (each selection
kind limiting an invert and a glow), blends (each blend mode on two clips), a four-layer stack, effect layers,
motions (each motion kind at six phases, the test-orb image travelling over a loop), quality (before / after pairs
of the output-quality options: soft highlights, dither, minification filtering, frame blending, linear light) and
linear_light (the encoded and the linear working space side by side, for the designer to choose). Plans are built
by hand as plain dicts in the transport's plan shape. It uses the real clip cache (stage.decode.cache) when it
exists, else a raw RGBA stand-in fed with frames decoded by ffmpeg. It uses a standalone GL context, no window.
"""
import argparse
import sys
import time
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from entheoloom import paths as _paths  # noqa: E402
from stage.render import Compositor  # noqa: E402

CW, CH = 384, 216                    # one cell
OUT = _paths.work() / "test_frames" / "stage"
FRAME = 20
ORB = "test-orb"                     # a one-frame Hap Alpha image clip: the object of the motions sheet


class _RawHandle:
    def __init__(self, tex, n, w, h):
        self.tex, self.frames, self.frames_ready, self.width, self.height = tex, n, n, w, h
        self.format, self.format_id = "raw", 0

    def bind(self, unit=0):
        self.tex.use(unit)


class RawCache:
    """Stand-in for the real cache when stage.decode is missing: a few frames per clip, uncompressed."""
    SAMPLE_GLSL = ("vec4 stage_sample(sampler2DArray tex, vec2 uv, float frame, int format) {"
                   " return texture(tex, vec3(uv, floor(frame))); }")

    def __init__(self, ctx):
        self.ctx, self.h = ctx, {}

    def want(self, cid, path):
        if cid in self.h:
            return
        from loopkit.encode import find_ffmpeg
        from loopkit.ingest_media import read_frames
        fr = read_frames(path, find_ffmpeg().path, size=(640, 360), count=FRAME + 8)
        rgba = np.concatenate([fr, np.full(fr.shape[:3] + (1,), 255, np.uint8)], -1)
        n, h, w, _ = rgba.shape
        tex = self.ctx.texture_array((w, h, n), 4, np.ascontiguousarray(rgba).tobytes())
        self.h[cid] = _RawHandle(tex, n, w, h)

    def put(self, cid, rgba):
        """A synthetic picture (h, w, 4) uint8, row 0 = top."""
        rgba = np.ascontiguousarray(rgba, np.uint8)
        h, w, _ = rgba.shape
        tex = self.ctx.texture_array((w, h, 1), 4, rgba.tobytes())
        self.h[cid] = _RawHandle(tex, 1, w, h)

    def get(self, cid):
        return self.h.get(cid)

    def service(self):
        pass

    def release(self):
        pass


class OverlayCache:
    """The real cache plus a few synthetic pictures (put), so one compositor can draw both (the chroma key's green
    screen is made from the main clip)."""

    def __init__(self, base, ctx):
        from stage.render.compositor import _sample_glsl
        self.base, self.syn = base, RawCache(ctx)
        self.SAMPLE_GLSL = _sample_glsl(base)

    def __getattr__(self, name):                      # anything else the compositor asks of a cache
        return getattr(self.base, name)

    def want(self, cid, path):
        if self.syn.get(cid) is None:
            self.base.want(cid, path)

    def put(self, cid, rgba):
        self.syn.put(cid, rgba)

    def get(self, cid):
        return self.syn.get(cid) or self.base.get(cid)

    def service(self):
        self.base.service()

    def release(self):
        self.base.release()


def open_cache(ctx):
    try:
        from stage.decode.cache import ClipCache
        from stage.decode.loader import LoopLoader
    except ImportError:
        return RawCache(ctx), None, "raw stand-in (ffmpeg frames)"
    loader = LoopLoader(max_workers=2)
    return ClipCache(ctx, loader), loader, "stage.decode.cache (real Hap clips)"


def clip_paths(library):
    found = {p.stem: p for p in sorted((Path(library) / "clips").glob("*/*.mov"))}
    pick = []
    for want in ("veo-0f23-4b", "geometric-tunnel-4b", "cockpit-flight-4b", "show-20261206-142208-4b"):
        if want in found:
            pick.append(want)
    pick += [k for k in found if k not in pick]
    if len(pick) < 2:
        raise SystemExit("need at least two clips under library/clips")
    return found, pick


def draw(cid, opacity=1.0, frame=FRAME, reveal=None, effects=None, **v):
    vals = dict(scale=1.0, x=0.0, y=0.0, rotate=0.0)
    vals.update(v)
    return dict(clip_id=cid, name=cid, position=0.0, frame=frame, frames=48, opacity=opacity, reveal=reveal,
                values=vals, effects=effects or [])


def layer(draws, uid, blend="add", opacity=1.0, effects=None, selection=None):
    return dict(layer=0, uid=uid, blend=blend, opacity=opacity, effects=effects or [], draws=draws,
                selection=selection or dict(kind="all", values={}))


def fxe(typ, sel=None, **values):
    return dict(type=typ, values=values, selection=sel or dict(kind="all", values={}))


def plan(layers, beat=0.0):
    return dict(beat=beat, bpm=120.0, dt=1 / 60, master=1.0, layers=layers, preview=[])


class Sheet:
    def __init__(self, title, cols):
        self.title, self.cols, self.rows = title, cols, []

    def add(self, label, cells):
        self.rows.append((label, cells))

    def save(self, path, col_labels=None):
        lw, top = max(130, 8 + 7 * max([len(r[0]) for r in self.rows] + [0])), 26 + (18 if col_labels else 0)
        img = Image.new("RGB", (lw + self.cols * (CW + 4), top + len(self.rows) * (CH + 4)), (24, 24, 28))
        d = ImageDraw.Draw(img)
        d.text((8, 6), self.title, fill=(230, 230, 230))
        for c, t in enumerate(col_labels or ()):
            d.text((lw + c * (CW + 4) + 4, 26), t, fill=(200, 200, 200))
        for r, (label, cells) in enumerate(self.rows):
            y = top + r * (CH + 4)
            d.text((6, y + CH // 2 - 6), label, fill=(230, 230, 230))
            for c, cell in enumerate(cells):
                img.paste(cell, (lw + c * (CW + 4), y))
        img.save(path)
        return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default=str(_paths.library()))
    ap.add_argument("--clips", default="", help="comma-separated clip names to use first (the main clip, then three more)")
    ap.add_argument("--out", default="", help="folder for the PNGs (default test_frames/stage)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = Path(args.out)
    ctx = moderngl.create_standalone_context(require=330)
    cache, loader, kind = open_cache(ctx)
    cache = OverlayCache(cache, ctx)
    paths, names = clip_paths(args.library)
    first = [c.strip() for c in args.clips.split(",") if c.strip()]
    missing = [c for c in first if c not in paths]
    if missing:
        raise SystemExit("not in the library: " + ", ".join(missing))
    names = first + [n for n in names if n not in first]
    A, B, C, D = (names * 2)[:4]
    # a contact sheet renders unrelated pictures one after another: the output flash limiter would rightly call
    # that flashing, so it is off here (it is on for every live output)
    comp = Compositor(ctx, cache, size=(CW, CH), resolve_path=lambda cid: paths.get(cid), flash_limit=False)
    fbo = ctx.framebuffer([ctx.texture((CW, CH), 4)])
    t0 = time.time()
    for n in (A, B, C, D):
        cache.want(n, paths[n])
    if ORB in paths:
        cache.want(ORB, paths[ORB])
    while time.time() - t0 < 60:
        cache.service()
        hs = [cache.get(n) for n in (A, B, C, D)]
        orb = cache.get(ORB) if ORB in paths else True
        if all(h is not None and h.frames_ready >= min(max(int(h.frames), 1), FRAME + 9) for h in hs) and orb is not None:
            break
        time.sleep(0.01)
    state = {"uid": 0}

    def shot(layers_fn, frames=1, c=None, master=1.0):
        """Render layers_fn(i) for `frames` frames with a fresh uid (so stateful effects start clean)."""
        state["uid"] += 1
        uid = state["uid"]
        for i in range(frames):
            r = layers_fn(i, uid)                      # a list of layers, or a dict with layers and other plan keys
            p = plan(r["layers"], beat=0.15 * i) if isinstance(r, dict) else plan(r, beat=0.15 * i)
            if isinstance(r, dict):
                p.update({k: v for k, v in r.items() if k != "layers"})
            p["master"] = master
            (c or comp).render(p, fbo)
        a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(CH, CW, 4)[::-1, :, :3]
        return Image.fromarray(np.ascontiguousarray(a))

    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    steps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # 1. transitions
    sh = Sheet(f"Transitions from {A} to {B} (progress 0, 0.2 ... 1). Cache: {kind}", 6)

    def rv(k, p, soft=0.05, x=0.0, y=0.0):
        return dict(kind=k, progress=p, soft=soft, x=x, y=y)
    trans = dict(
        fade=lambda p: [draw(A, 1 - p), draw(B, p)],
        iris=lambda p: [draw(A), draw(B, reveal=rv("iris", p))],
        iris_offcentre=lambda p: [draw(A), draw(B, reveal=rv("iris", p, 0.05, 0.6, 0.5))],
        aperture=lambda p: [draw(A), draw(B, p, reveal=rv("iris", p, 0.35))],          # the plan as sent today
        aperture_with_fade=lambda p: [draw(A), draw(B, reveal=dict(rv("iris", p, 0.35), fade=p))],   # once fixed
        dive=lambda p: [draw(A, reveal=rv("dive_out", p)), draw(B, reveal=rv("dive", p))],
        morph=lambda p: [draw(A), draw(B, reveal=rv("morph", p))],
        soup=lambda p: [draw(A), draw(B, reveal=rv("soup", p, 0.3))])
    for name, fn in trans.items():
        sh.add(name, [shot(lambda i, u, fn=fn, p=p: [layer(fn(p), u)]) for p in steps])
    written.append(sh.save(OUT / "transitions.png", [f"progress {p}" for p in steps]))

    # 2. effects at three strengths
    strengths = dict(
        glow=lambda s: dict(amount=s, radius=0.2 + 0.4 * s, threshold=0.6 - 0.3 * s),
        hue=lambda s: dict(amount=0.33 * s, saturation=1 + 0.5 * s),
        levels=lambda s: dict(brightness=1 + 0.3 * s, contrast=1 + 0.6 * s, gamma=1 - 0.4 * s),
        kaleidoscope=lambda s: dict(folds=int(3 + 5 * s), angle=0.05 * s, zoom=1 + s, mix=1.0),
        mirror=lambda s: dict(mode=int(round(3 * s)), offset=0.0),
        displace=lambda s: dict(amount=0.5 * s, scale=4.0, speed=0.5),
        zoom=lambda s: dict(amount=0.7 * s, x=0.2, y=0.0),
        trails=lambda s: dict(amount=0.6 + 0.35 * s, zoom=0.02 * s, rotate=0.01 * s, hue_drift=0.3 * s),
        rgb_split=lambda s: dict(amount=0.4 * s, angle=0.0),
        edges=lambda s: dict(amount=s, width=1 + 2 * s),
        pixelate=lambda s: dict(size=int(2 + 22 * s)),
        strobe=lambda s: dict(amount=s, rate_beats=4.0, duty=0.05),
        invert=lambda s: dict(amount=s),
        tint=lambda s: dict(amount=s, contrast=1 + 0.5 * s),
        fly_tunnel=lambda s: dict(travel=1.0, twist=0.4 * s, radius=0.5 + s, repeat=4, fog=0.4, mix=1.0),
        fly_plane=lambda s: dict(travel=1.0, heading=0.05 * s, tilt=0.3 + 0.4 * s, height=1.0, fog=0.4, mix=1.0,
                                 ceiling=1 if s >= 1.0 else 0),
        fly_sphere=lambda s: dict(yaw=0.2 * s, pitch=0.2 * s, roll=0.0, fov=0.8 + s, mix=1.0),
        fly_into=lambda s: dict(travel=1.0, x=0.0, y=0.0, spin=0.3 * s, ratio=2 + 4 * s, mix=1.0),
        # added 2026-12-06
        blur=lambda s: dict(radius=0.3 * s),
        blur_dir=lambda s: dict(amount=0.4 * s, angle=0.0),
        blur_radial=lambda s: dict(amount=0.5 * s),
        posterize=lambda s: dict(levels=int(round(8 - 6 * s))),
        threshold=lambda s: dict(level=0.6 - 0.3 * s, soft=0.1 * (1 - s)),
        solarize=lambda s: dict(level=1.0 - 0.6 * s),
        color=lambda s: dict(hue=0.15 * s, saturation=1 + 0.6 * s, brightness=0.1 * s, contrast=1 + 0.4 * s),
        wave=lambda s: dict(amp_x=0.4 * s, amp_y=0.2 * s, freq_x=3.0, freq_y=2.0, phase=0.2),
        tile=lambda s: dict(count_x=int(1 + 3 * s), count_y=int(1 + 2 * s), mirror=1),
        infinite_zoom=lambda s: dict(amount=0.5 + 0.4 * s, zoom=0.04 + 0.06 * s, rotate=0.3 * s),
        kaleido_polar=lambda s: dict(rings=int(1 + 2 * s), parts=int(2 + 4 * s), angle=0.05 * s),
        vignette=lambda s: dict(amount=s, size=0.5, soft=0.5),
        duotone=lambda s: dict(mix=s),
        chroma_key=lambda s: dict(hue=1 / 3, width=0.03 + 0.06 * s, soft=0.03 + 0.05 * s, min_saturation=0.25,
                                  spill=0.8 * s, mix=1.0),
        palette=lambda s: dict(shift=0.0, mix=s))
    lv = [0.33, 0.66, 1.0]
    # a fair chroma key: the main clip on a green screen (keyed over B on the sheet). An opaque clip goes onto the
    # green with its black keyed out (an alpha layer), a clip with alpha with its own alpha.
    green = dict(clip_id="gen:solid", name="green", position=0.0, frame=0, frames=1, opacity=1.0, reveal=None,
                 values=dict(scale=1.0, x=0.0, y=0.0, rotate=0.0), effects=[], gen=dict(r=0.15, g=0.85, b=0.15))
    ha = cache.get(A)
    if getattr(ha, "format", "") == "hap_alpha" or getattr(ha, "has_alpha", False):    # its own alpha, over green
        comp.render(plan([layer([green], "gs0"), layer([draw(A, scale=0.65)], "gs1", "alpha")]), fbo)
        gs = np.frombuffer(fbo.read(components=4), np.uint8).reshape(CH, CW, 4)[::-1].copy()
    else:                                             # an opaque clip: a solid picture in the middle, green all round
        comp.render(plan([layer([draw(A, scale=0.65)], "gs1")]), fbo)
        pic = np.frombuffer(fbo.read(components=4), np.uint8).reshape(CH, CW, 4)[::-1].copy()
        gs = np.empty_like(pic)
        gs[...] = (38, 217, 38, 255)
        y0, x0 = int(round(CH * 0.175)), int(round(CW * 0.175))
        gs[y0:CH - y0, x0:CW - x0] = pic[y0:CH - y0, x0:CW - x0]
    gs[..., 3] = 255
    cache.put("greenscreen", gs)
    backdrop = dict(green, name="backdrop", gen=dict(checker=1, count=16, soft=0.0, speed=0.0, r1=0.78, g1=0.78, b1=0.78,
                                                     r2=0.5, g2=0.5, b2=0.5), clip_id="gen:stripes")
    MOVING = ("trails", "fly_tunnel", "fly_plane", "fly_into", "displace", "strobe", "infinite_zoom")

    def fx_rows(sh, over):
        """One row per effect: the original, then three strengths. over: draw A on an alpha layer over a checker."""
        def lays(d, u, name=None):
            if name == "chroma_key":                  # the green screen, keyed over B
                return [layer([draw(B, frame=d["frame"])], (u, 0)), layer([dict(d, clip_id="greenscreen")], (u, 1), "alpha")]
            if not over:
                return [layer([d], u)]
            return [layer([dict(backdrop)], (u, 0)), layer([d], (u, 1), "alpha")]
        for name, fn in strengths.items():
            frames = 8 if name in MOVING else 1
            if name == "chroma_key":
                row = [shot(lambda i, u: [layer([draw("greenscreen")], u)])]
            else:
                row = [shot(lambda i, u: lays(draw(A, frame=FRAME + i), u), frames)]
            for s in lv:
                row.append(shot(lambda i, u, s=s, name=name, fn=fn: lays(
                    draw(A, frame=FRAME + i, x=0.04 * i if name == "trails" else 0.0, effects=[fxe(name, **fn(s))]),
                    u, name), frames))
            sh.add(name, row)
        sh.add("mix (invert)", [shot(lambda i, u: lays(draw(A), u))] +
               [shot(lambda i, u, m=m: lays(draw(A, effects=[fxe("invert", amount=1.0, mix=m)]), u)) for m in lv])
    sh = Sheet(f"Effects on {A}: original, then three strengths (trails, flights and strobe after 8 frames: strobe lands "
               f"in its dark phase; chroma key: {A} on a green screen, keyed over {B})", 4)
    fx_rows(sh, False)
    written.append(sh.save(OUT / "effects.png", ["original"] + [f"strength {s}" for s in lv]))
    sh = Sheet(f"Effects on {A} drawn on an ALPHA layer over a grey checker (premultiplied edges, keyed black): original, "
               "then three strengths", 4)
    fx_rows(sh, True)
    written.append(sh.save(OUT / "effects_alpha.png", ["original"] + [f"strength {s}" for s in lv]))

    # 3. selections
    sels = dict(all=dict(), luma=dict(lo=0.5, hi=1.0, soft=0.1), hue=dict(center=0.6, width=0.12, soft=0.05),
                radial=dict(x=0.0, y=0.0, radius=0.6, width=2.0, soft=0.15),
                radial_ring=dict(x=0.0, y=0.0, radius=0.8, width=0.25, soft=0.1),
                band=dict(position=0.0, width=0.5, angle=0.1, soft=0.1))
    sh = Sheet(f"Selections on {A}: invert, invert with the selection flipped, glow", 3)
    for label, vals in sels.items():
        k = "radial" if label.startswith("radial") else label
        s1, s2 = dict(kind=k, values=vals), dict(kind=k, values=dict(vals, invert=1))
        sh.add(label, [shot(lambda i, u: [layer([draw(A, effects=[fxe("invert", sel=s1, amount=1.0)])], u)]),
                       shot(lambda i, u: [layer([draw(A, effects=[fxe("invert", sel=s2, amount=1.0)])], u)]),
                       shot(lambda i, u: [layer([draw(A, effects=[fxe("glow", sel=s1, amount=1.0, radius=0.6,
                                                                      threshold=0.2)])], u)])])
    written.append(sh.save(OUT / "selections.png", ["invert", "invert, selection flipped", "glow"]))

    # 4. blends
    sh = Sheet(f"Blend modes: {B} on top of {A}, top layer opacity 1.0 and 0.5", 2)
    from stage import effects as _fxr

    def keyed(mode, op, u):
        top = layer([draw(B)], -u, mode, op)
        top["values"] = dict(key_threshold=0.35, key_soft=0.15)
        return [layer([draw(A)], u), top]
    for mode in _fxr.BLENDS:
        if mode in _fxr.KEY_BLENDS:
            sh.add(mode + " (key 0.35, soft 0.15)", [shot(lambda i, u, mode=mode, op=op: keyed(mode, op, u)) for op in (1.0, 0.5)])
        else:
            sh.add(mode, [shot(lambda i, u, mode=mode, op=op: [layer([draw(A)], u), layer([draw(B)], -u, mode, op)])
                          for op in (1.0, 0.5)])
    written.append(sh.save(OUT / "blends.png", ["opacity 1.0", "opacity 0.5"]))

    # 5. four-layer stack
    def stack(i, u):
        return [layer([draw(A, frame=FRAME + i)], (u, 0), effects=[fxe("levels", contrast=1.2)]),
                layer([draw(B, frame=FRAME + i, scale=0.8, rotate=0.03)], (u, 1), "screen", 0.7,
                      effects=[fxe("hue", amount=0.15)]),
                layer([draw(C, frame=FRAME + i, effects=[fxe("kaleidoscope", folds=6, mix=1.0)])], (u, 2), "add", 0.5,
                      selection=dict(kind="luma", values=dict(lo=0.35, hi=1.0, soft=0.2))),
                layer([draw(D, frame=FRAME + i, scale=0.5, x=0.5, y=0.45)], (u, 3), "alpha", 1.0,
                      effects=[fxe("glow", amount=0.6, radius=0.4, threshold=0.4)])]
    sh = Sheet("Four-layer stack: base + screen (hue) + keyed kaleidoscope (add 0.5) + small glowing picture (alpha)", 5)
    sh.add("layers", [shot(lambda i, u, k=k: [stack(i, u)[k]], 4) for k in range(4)] + [shot(stack, 4)])
    written.append(sh.save(OUT / "stack.png", ["layer 0", "layer 1", "layer 2", "layer 3", "all four"]))

    # 6. effect layers: an empty top layer whose effects act on everything below it
    def two_below(i, u):
        return [layer([draw(A, frame=FRAME + i)], (u, 0)),
                layer([draw(B, frame=FRAME + i, scale=0.7, x=0.25)], (u, 1), "screen", 0.8)]

    def fx_top(effects, selection=None, opacity=1.0):
        def fn(i, u):
            return two_below(i, u) + [dict(layer=2, uid=(u, 2), blend="add", opacity=opacity, effects=effects,
                                           draws=[], fx_layer=True,
                                           selection=selection or dict(kind="all", values={}))]
        return fn
    disc = dict(kind="radial", values=dict(x=0.0, y=0.0, radius=0.7, width=2.0, soft=0.2))
    cells = [("2-layer stack", shot(two_below, 8)),
             ("+ kaleidoscope", shot(fx_top([fxe("kaleidoscope", folds=6, mix=1.0)]), 8)),
             ("+ glow", shot(fx_top([fxe("glow", amount=1.0, radius=0.5, threshold=0.3)]), 8)),
             ("+ fly tunnel", shot(fx_top([fxe("fly_tunnel", travel=1.0, twist=0.3, mix=1.0)]), 8)),
             ("+ trails", shot(lambda i, u: [layer([draw(A, frame=FRAME + i, x=0.05 * i - 0.2)], (u, 0)),
                                             dict(layer=1, uid=(u, 1), blend="add", opacity=1.0, draws=[],
                                                  fx_layer=True, effects=[fxe("trails", amount=0.9)],
                                                  selection=dict(kind="all", values={}))], 8)),
             ("+ invert, radial key", shot(fx_top([fxe("invert", amount=1.0)], selection=disc), 8)),
             ("comp chain: kaleido_polar + vignette", shot(lambda i, u: dict(layers=two_below(i, u), comp_fx=[
                 fxe("kaleido_polar", rings=2, parts=3), fxe("vignette", amount=0.9)]), 8)),
             ("comp chain: colour, radial selection", shot(lambda i, u: dict(layers=two_below(i, u), comp_fx=[
                 fxe("color", sel=disc, hue=0.5, saturation=1.6)]), 8))]
    sh = Sheet(f"Effect layers (marked fx_layer): the top layer's effects act on everything below it ({A} + {B})", 2)
    for k in range(0, len(cells), 2):
        sh.add(" | ".join(n for n, _ in cells[k:k + 2]), [c for _, c in cells[k:k + 2]])
    written.append(sh.save(OUT / "effect_layers.png"))

    # 7. motions: an object (a one-frame Hap Alpha image) travelling over a video loop, six phases per row
    if ORB in paths:
        from stage import effects as _fx

        def mdraw(cid, kind, phase, frame=FRAME, **mv):
            d = draw(cid, frame=frame)
            vals = {p.name: p.default for p in _fx.MOTIONS[kind]["params"]}
            vals.update(mv)
            d["motion"] = dict(kind=kind, values=vals, phase=phase)
            return d
        rows = [("pass, angle 0", ORB, "pass", dict(angle=0.0, count=4, spread=0.5, size=0.3, bob=0.3, spin=0.1)),
                ("pass, angle 0.375", ORB, "pass", dict(angle=0.375, count=4, spread=0.5, size=0.3, spin=-0.2)),
                ("approach, spread 0", ORB, "approach", dict(count=6, spread=0.0, size=0.4)),
                ("approach, spread 0.6", ORB, "approach", dict(count=6, spread=0.6, size=0.4, spin=0.3)),
                ("recede, spread 0.6", ORB, "recede", dict(count=6, spread=0.6, size=0.4)),
                ("orbit, tilt 0.6", ORB, "orbit", dict(count=5, radius=0.6, tilt=0.6, size=0.3, spin=0.25)),
                ("drift, range 0.6", ORB, "drift", dict(count=5, range=0.6, size=0.3, spin=0.1)),
                (f"approach, object {B}", B, "approach", dict(count=4, spread=0.6, size=0.5))]
        phases = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        sh = Sheet(f"Motions: {ORB} (and, last row, the loop {B}) travelling over {A} (alpha blend), phase 0 .. 0.5", 6)
        for label, obj, mk, mv in rows:
            sh.add(label, [shot(lambda i, u, obj=obj, mk=mk, mv=mv, ph=ph: [
                layer([draw(A, frame=FRAME + int(ph * 20))], (u, 0)),
                layer([mdraw(obj, mk, ph, frame=FRAME + int(ph * 20), **mv)], (u, 1), "alpha")]) for ph in phases])
        written.append(sh.save(OUT / "motions.png", [f"phase {p}" for p in phases]))

    # 7b. generators (no file): each at its defaults and two other settings, three beats apart
    from stage import effects as _fxg

    def gdraw(name, vals, **dv):
        d = draw(_fxg.GEN_PREFIX + name, **dv)
        d["gen"] = vals
        return d
    audio = dict(level=0.7, bands=[0.9, 0.8, 0.55, 0.65, 0.45, 0.35, 0.25, 0.15])
    gsets = dict(
        solid=[{}, dict(r=0.1, g=0.6, b=1.0), dict(r=1.0, g=0.85, b=0.2)],
        gradient=[{}, dict(angle=0.25), dict(angle=0.125, offset=0.3, r2=0.0, g2=1.0, b2=0.7)],
        radial=[{}, dict(radius=0.5, x=0.3), dict(radius=2.0, r1=0.2, g1=1.0, b1=0.9)],
        noise=[{}, dict(kind=0, octaves=2, scale=2.0), dict(octaves=6, scale=10.0, contrast=2.0, hue=0.95, saturation=0.8)],
        tunnel_lines=[{}, dict(count=24, twist=0.5), dict(count=6, width=0.4, x=0.3, r=1.0, g=0.4, b=0.1)],
        rings=[{}, dict(count=24, width=0.15), dict(count=4, width=0.6, x=-0.4, y=0.3)],
        grid=[{}, dict(cells_x=32, cells_y=18, width=0.15), dict(cells_x=6, cells_y=4, width=0.04)],
        stripes=[{}, dict(angle=0.125, count=16, duty=0.3), dict(checker=1, count=12, soft=0.0)],
        starfield=[{}, dict(density=0.9, size=0.6), dict(density=0.3, x=0.4, twinkle=1.0)],
        spectrum=[{}, dict(mirror=0), dict(mode=1, mirror=0, gain=1.2)])
    sh = Sheet("Generators (no file, clip ids gen:<name>): defaults and two other settings; beat 0, 1.5, 3 (speed is cycles per 4 beats)", 3)
    for name, sets in gsets.items():
        cells = []
        for k, vals in enumerate(sets):
            state["uid"] += 1
            for i in range(10 * k + 1):                # the speed runs on the beat: later columns are further on
                p = plan([layer([gdraw(name, vals)], ("g", state["uid"]))], beat=0.15 * i)
                p["audio"] = audio
                comp.render(p, fbo)
            a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(CH, CW, 4)[::-1, :, :3]
            cells.append(Image.fromarray(np.ascontiguousarray(a)))
        # the defaults on an alpha layer over A (a generator's black is clear there) and A on an alpha layer over it
        cells.append(shot(lambda i, u, name=name: dict(layers=[layer([draw(A)], (u, 0)),
                                                               layer([gdraw(name, {})], (u, 1), "alpha")], audio=audio), 4))
        cells.append(shot(lambda i, u, name=name: dict(layers=[layer([gdraw(name, {})], (u, 0)),
                                                               layer([draw(A)], (u, 1), "alpha")], audio=audio), 4))
        sh.add(name, cells)
    sh.cols = 5
    written.append(sh.save(OUT / "generators.png", ["defaults", "setting 2", "setting 3", f"defaults, alpha over {A}",
                                                    f"{A}, alpha over defaults"]))

    # 7c. the depth selection on a clip with a depth map (control_maps.depth): near, far and a sweep of the far bound
    DEPTH = "bead-city-flight-4b"
    if DEPTH in paths:
        cache.want(DEPTH, paths[DEPTH])
        dsel = lambda near, far, inv=0: dict(kind="depth", values=dict(near=near, far=far, soft=0.08, invert=inv))   # noqa: E731
        t1 = time.time()
        while time.time() - t1 < 60:                   # the clip, then (once a depth selection asks) its map
            cache.service()
            comp.render(plan([layer([draw(DEPTH, effects=[fxe("invert", sel=dsel(1.0, 0.5))])], "dw")]), fbo)
            hd, hc = cache.get(DEPTH + "#depth"), cache.get(DEPTH)
            if hc is not None and hd is not None and hc.frames_ready > FRAME and hd.frames_ready > FRAME:
                break
            time.sleep(0.01)
        sh = Sheet(f"Depth selection on {DEPTH} (its depth map, frame-locked): the clip, then effects limited to a depth slice", 4)
        sh.add("invert: near half | far half | 0.7..1 | flipped",
               [shot(lambda i, u, s=s: [layer([draw(DEPTH, effects=[fxe("invert", sel=s)])], u)])
                for s in (dsel(1.0, 0.5), dsel(0.5, 0.0), dsel(1.0, 0.7), dsel(1.0, 0.5, 1))])
        sh.add("clip | glow near | blur far | colour near",
               [shot(lambda i, u: [layer([draw(DEPTH)], u)]),
                shot(lambda i, u: [layer([draw(DEPTH, effects=[fxe("glow", sel=dsel(1.0, 0.55), amount=1.0, radius=0.6, threshold=0.12)])], u)]),
                shot(lambda i, u: [layer([draw(DEPTH, effects=[fxe("blur", sel=dsel(0.45, 0.0), radius=0.4)])], u)]),
                shot(lambda i, u: [layer([draw(DEPTH, effects=[fxe("color", sel=dsel(1.0, 0.6), hue=0.5, saturation=1.8)])], u)])])
        written.append(sh.save(OUT / "depth.png"))

    # 8. quality: before / after pairs of the output-quality options (before = the output stage as it was)
    def mk(**opts):
        return Compositor(ctx, cache, size=(CW, CH), resolve_path=lambda cid: paths.get(cid), flash_limit=False,
                          **opts)
    old = dict(soft_highlights=False, dither=False, frame_blend=False, filter_minified=False)
    c_old, c_lin = mk(**old), mk(linear_light=True)
    syn = RawCache(ctx)                              # a synthetic dark vignette, 8-bit like any clip
    yy, xx = np.mgrid[0:CH, 0:CW]
    r = np.hypot((xx - CW / 2) / (CW / 2), (yy - CH / 2) / (CH / 2))
    v = np.clip(1.0 - r / 1.2, 0.0, 1.0) * 60.0 / 255.0
    syn.put("vignette", np.round(np.dstack([v, v * 0.8, v * 1.1, np.ones_like(v)]) * 255).clip(0, 255))
    s_old = Compositor(ctx, syn, size=(CW, CH), flash_limit=False, **old)
    s_new = Compositor(ctx, syn, size=(CW, CH), flash_limit=False)

    def zoom8(img):                                  # an eighth of the picture, enlarged 8 x with no smoothing and
        x0, y0 = CW // 2 - CW // 16 - 40, CH // 2 - CH // 16        # brightened 6 x so the steps can be seen here
        a = np.asarray(img.crop((x0, y0, x0 + CW // 8, y0 + CH // 8)), np.float64) * 6.0
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((CW, CH), Image.NEAREST)

    def judder(c):
        """A 24 fps loop at half speed on a 60 Hz output: a bar per output frame, the mean change since the frame
        before. Without blending the picture moves in steps (a bar, then flat); with it, every frame moves."""
        h = cache.get(A)
        n = int(h.frames) if h is not None else 48
        prev, bars = None, []
        state["uid"] += 1
        for i in range(31):
            pos = (i / 60.0 * 24.0 * 0.5 / n) % 1.0
            d = dict(draw(A, frame=min(int(pos * n), n - 1)), position=pos, frames=n)
            c.render(plan([layer([d], state["uid"])]), fbo)
            a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(CH, CW, 4)[..., :3].astype(float)
            if prev is not None:
                bars.append(np.abs(a - prev).mean())
            prev = a
        img = Image.new("RGB", (CW, CH), (16, 16, 20))
        dr = ImageDraw.Draw(img)
        top = max(max(bars), 1.0)                     # (a still changes by nothing: no bars, not noise scaled up)
        bw = CW / len(bars)
        for k, b in enumerate(bars):
            hgt = (CH - 30) * b / top
            dr.rectangle((k * bw + 2, CH - 10 - hgt, (k + 1) * bw - 2, CH - 10), fill=(120, 200, 255))
        dr.text((6, 4), f"mean change per 60 Hz frame (max {top:.1f} / 255)", fill=(220, 220, 220))
        return img

    def stack4(i, u):
        return [layer([draw(n, frame=FRAME)], (u, k)) for k, n in enumerate((A, B, C, D))]
    fly = [fxe("fly_plane", travel=0.0, tilt=0.55, height=1.0, fog=0.0, mix=1.0)]
    sh = Sheet("Output quality: before (the output stage as it was) and after (the new defaults; linear light is an "
               "option, off by default)", 2)
    sh.add("highlights: A+B+C+D added", [shot(stack4, c=c_old), shot(stack4)])
    sh.add("dither: dark vignette, master 0.4 (8x, 6x brighter)", [zoom8(shot(lambda i, u: [layer([draw("vignette", frame=0)], u)],
                                                                c=s_old, master=0.4)),
                                                          zoom8(shot(lambda i, u: [layer([draw("vignette", frame=0)], u)],
                                                                c=s_new, master=0.4))])
    sh.add("fly_plane, far field", [shot(lambda i, u: [layer([draw(A, effects=fly)], u)], c=c_old),
                                    shot(lambda i, u: [layer([draw(A, effects=fly)], u)])])
    sh.add("frame blend, 24 fps at half speed", [judder(c_old), judder(comp)])
    sh.add("fade midpoint A to B (enc | lin)", [shot(lambda i, u: [layer([draw(A, 0.5), draw(B, 0.5)], u)]),
                                                shot(lambda i, u: [layer([draw(A, 0.5), draw(B, 0.5)], u)], c=c_lin)])
    glow = [fxe("glow", amount=0.8, radius=0.5, threshold=0.4)]
    sh.add("glow (enc | lin)", [shot(lambda i, u: [layer([draw(A, effects=glow)], u)]),
                                shot(lambda i, u: [layer([draw(A, effects=glow)], u)], c=c_lin)])
    written.append(sh.save(OUT / "quality.png", ["before", "after"]))

    # 9. linear light versus the encoded space, on real clips, for the designer to choose
    sh = Sheet("Working space: encoded (left, the approved look, like Resolume) and linear light (right, option "
               "linear_light). Same plans.", 2)
    for p in (0.25, 0.5, 0.75):
        sh.add(f"fade A to B, {p}", [shot(lambda i, u, p=p: [layer([draw(A, 1 - p), draw(B, p)], u)], c=c)
                                     for c in (comp, c_lin)])
    sh.add("A + B (add layers)", [shot(lambda i, u: [layer([draw(A)], (u, 0)), layer([draw(B)], (u, 1))], c=c)
                                  for c in (comp, c_lin)])
    sh.add("A + B + C + D (add)", [shot(stack4, c=c) for c in (comp, c_lin)])
    sh.add("B screen 0.7 over A", [shot(lambda i, u: [layer([draw(A)], (u, 0)), layer([draw(B)], (u, 1), "screen", 0.7)],
                                        c=c) for c in (comp, c_lin)])
    for amt in (0.5, 1.0):
        g = [fxe("glow", amount=amt, radius=0.5, threshold=0.35)]
        sh.add(f"glow {amt}", [shot(lambda i, u, g=g: [layer([draw(A, effects=g)], u)], c=c) for c in (comp, c_lin)])
    sh.add("iris B over A, 0.5, soft", [shot(lambda i, u: [layer([draw(A), draw(B, reveal=rv("iris", 0.5, 0.4))], u)],
                                             c=c) for c in (comp, c_lin)])
    sh.add("4-layer stack sheet", [shot(stack, 4, c=c) for c in (comp, c_lin)])
    written.append(sh.save(OUT / "linear_light.png", ["encoded (default)", "linear light"]))
    for c in (c_old, c_lin, s_old, s_new):
        c.release()

    st = comp.stats()
    print(f"cache: {kind}")
    print(f"renderer: {ctx.info['GL_RENDERER']}")
    print(f"skipped pieces: {st['skipped_total']}  notes: {st['notes']}")
    for p in written:
        print(p)
    comp.release()
    cache.release()
    if loader is not None:
        loader.close()


if __name__ == "__main__":
    main()
