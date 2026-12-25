"""GPU time of the live fluids (stage.render.flow) at each size, and the same two passes as compute shaders for comparison (a script,
not part of the show; no window). Times are the graphics card's own (timer queries), median of the frames after a warm-up, and hold a
whole frame of the compositor less an empty one.

Run from the repo root: `python -m stage.render.bench_flow [--frames N] [--lean] [--compute]`."""
import argparse
import statistics
import sys
from pathlib import Path

import moderngl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import flow as fl  # noqa: E402
from stage.lean import profile as lp  # noqa: E402
from stage.render import Compositor  # noqa: E402
from stage.render import flow_glsl as g  # noqa: E402
from stage.render import shaders as sh  # noqa: E402

CASES = (("liquid", {}), ("smoke", {}), ("liquid", dict(symmetry=6)), ("ripples", {}), ("apart", {}), ("apart", dict(pieces=80)),
         ("apart", dict(pieces=0)))
RUNS = ((False, (1920, 1080), 60), (False, (1280, 720), 60), (True, (854, 480), 30))


class NoClips:
    SAMPLE_GLSL = "vec4 stage_sample(sampler2DArray t, vec2 uv, float f, int m) { return texture(t, vec3(uv, floor(f))); }"

    def want(self, *a):
        pass

    def get(self, cid):
        return None


class Load:
    """A few milliseconds of other work before every measured frame. A nearly idle card drops its clock, and then the same work took
    anything from one to three times as long."""

    def __init__(self, ctx):
        self.p = ctx.program(vertex_shader=sh.VERTEX, fragment_shader=sh.fragment(
            "uniform float k; void main() { float a = uv.x + k; for (int i = 0; i < 220; i++) a = sin(a * 1.7 + uv.y); frag = vec4(a); }"))
        self.v, self.f = ctx.vertex_array(self.p, []), ctx.framebuffer([ctx.texture((1280, 720), 4)])

    def run(self, i):
        self.f.use()
        self.p["k"].value = i * 0.01
        for _ in range(4):
            self.v.render(moderngl.TRIANGLES, vertices=3)


def timed(ctx, fn, frames, warm=30, load=None):
    """Median and 95th percentile in ms of what fn(i) makes the graphics card do. Every frame is waited for: no queue builds up."""
    out = []
    for i in range(frames + warm):
        if load is not None:
            load.run(i)
        q = ctx.query(time=True)
        with q:
            fn(i)
        ctx.finish()
        if i >= warm:
            out.append(q.elapsed / 1e6)
    out.sort()
    return statistics.median(out), out[int(0.95 * (len(out) - 1))]


def layers(name, vals, i, fps):
    v = dict(hit=1.0 if i % (fps // 2) == 0 else 0.0, where=(i * 0.137) % 1.0, stream=0.6, stir=0.5, **vals)
    eff = name in ("ripples", "apart")
    d = dict(clip_id="gen:" + ("rings" if eff or not name else name), position=0.0, frame=0, frames=1, opacity=1.0, reveal=None, launch=1,
             gen={} if eff or not name else v, values={}, effects=[dict(type=name, values=v)] if eff else [])
    return [dict(layer=0, uid="b", blend="add", opacity=1.0, selection=None, effects=[], draws=[d])]


def scenes(ctx, frames, runs):
    load = Load(ctx)
    print("live fluids: median / 95th percentile, ms of GPU time a frame (a frame with only `rings` taken off); million texture reads a frame")
    for lean, size, fps in runs:
        fbo = ctx.framebuffer([ctx.texture(size, 4)])
        first = fl.first_tier(lean, size[1])
        for tier in range(first, len(fl.TIERS) if lean else first + 1):
            for name, vals in ((None, {}),) + CASES:
                comp = Compositor(ctx, NoClips(), size=size, flash_limit=False, lean=lp.get_preset("venue11") if lean else None)
                comp._flow.wall = lambda: 0.0                     # no stepping down while measuring
                keep, fl.first_tier = fl.first_tier, lambda *_a, t=tier: t
                try:
                    m, p = timed(ctx, lambda i: comp.render(dict(beat=i / fps * 2, bpm=120.0, dt=1 / fps, master=1.0, preview=[],
                                                                 layers=layers(name, vals, i, fps)), fbo, dt=1 / fps), frames, load=load)
                finally:
                    fl.first_tier = keep
                    st = comp.stats()
                    comp.release()
                if st["skipped"]:
                    raise SystemExit(f"{name}: {st['skipped']} {st['last_error']}")
                if name is None:
                    base = m
                    print(f"{size[0]}x{size[1]} {'lean' if lean else 'normal'}, sizes '{fl.TIERS[tier].name}' (empty frame {m:.2f})")
                else:
                    label = name + "".join(f" {k}={v}" for k, v in vals.items())
                    print(f"  {label:20s} {m - base:6.2f} / {p - base:5.2f} ms   {fl.reads(name, tier, size):5.1f} M reads, {st['flow']['live'][0]['bytes'] / 1e6:5.1f} MB")


PRESSURE_CS = """
#version 430
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) uniform writeonly image2D dst;
uniform sampler2D src;
uniform vec2 grid;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), n = ivec2(grid) - 1;
    vec4 c = texelFetch(src, p, 0);
    float l = p.x > 0 ? texelFetch(src, p - ivec2(1, 0), 0).r : 0.0, r = p.x < n.x ? texelFetch(src, p + ivec2(1, 0), 0).r : 0.0;
    float b = p.y > 0 ? texelFetch(src, p - ivec2(0, 1), 0).r : 0.0, t = p.y < n.y ? texelFetch(src, p + ivec2(0, 1), 0).r : 0.0;
    float cell = 2.0 / grid.y;
    imageStore(dst, p, vec4(0.25 * (l + r + b + t - cell * cell * c.g), c.gb, 1.0));
}
"""
CARRY = """
uniform sampler2D src;
uniform sampler2D aux;
uniform vec2 size;
vec4 carry(vec2 uv) { return cubic(src, uv - texture(aux, uv - texture(aux, uv).xy * 0.008).xy * 0.016, size); }
"""


def compute(ctx, frames):
    """The pressure rounds and the sharp carrying of the ink, as full-frame passes and as compute shaders."""
    if ctx.version_code < 430:
        print("no compute shaders in this context")
        return
    load = Load(ctx)
    print("the same work as passes and as compute shaders (median ms)")
    for grid, ink, rounds in (((256, 144), (1920, 1080), 14), ((128, 72), (640, 360), 8)):
        P = [ctx.texture(grid, 4, dtype="f2") for _ in range(2)]
        D = [ctx.texture(ink, 4, dtype="f2") for _ in range(2)]
        fp, fd = [ctx.framebuffer([t]) for t in P], [ctx.framebuffer([t]) for t in D]
        pf = ctx.program(vertex_shader=sh.VERTEX, fragment_shader=sh.fragment(g.PRESSURE))
        cf = ctx.program(vertex_shader=sh.VERTEX, fragment_shader=sh.fragment(g.CUBIC + CARRY + "void main() { frag = carry(uv); }"))
        pc = ctx.compute_shader(PRESSURE_CS)
        cc = ctx.compute_shader("#version 430\nlayout(local_size_x = 8, local_size_y = 8) in;\nlayout(rgba16f, binding = 0) uniform writeonly image2D dst;\n"
                                + g.CUBIC + CARRY + "void main() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); imageStore(dst, p, carry((vec2(p) + 0.5) / size)); }")
        vp, vc = ctx.vertex_array(pf, []), ctx.vertex_array(cf, [])
        for p in (pf, pc):
            p["grid"].value = tuple(map(float, grid))
        for p in (cf, cc):
            p["size"].value = tuple(map(float, ink))
            p["src"].value, p["aux"].value = 0, 1

        def press_pass(_i):
            for k in range(rounds):
                fp[1 - k % 2].use()
                P[k % 2].use(0)
                vp.render(moderngl.TRIANGLES, vertices=3)

        def press_comp(_i):
            for k in range(rounds):
                P[k % 2].use(0)
                P[1 - k % 2].bind_to_image(0, read=False, write=True)
                pc.run(-(-grid[0] // 8), -(-grid[1] // 8))
                ctx.memory_barrier()

        def carry_pass(i):
            fd[1 - i % 2].use()
            D[i % 2].use(0)
            P[0].use(1)
            vc.render(moderngl.TRIANGLES, vertices=3)

        def carry_comp(i):
            D[i % 2].use(0)
            P[0].use(1)
            D[1 - i % 2].bind_to_image(0, read=False, write=True)
            cc.run(-(-ink[0] // 8), -(-ink[1] // 8))
            ctx.memory_barrier()
        a, b, c, d = (timed(ctx, f, frames, load=load)[0] for f in (press_pass, press_comp, carry_pass, carry_comp))
        print(f"  pressure {grid[0]}x{grid[1]}, {rounds} rounds: passes {a:.3f}, compute {b:.3f};  ink {ink[0]}x{ink[1]}: pass {c:.3f}, compute {d:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--compute", action="store_true", help="only the comparison with compute shaders")
    ap.add_argument("--lean", action="store_true", help="only the Lean Mode sizes (on a tablet)")
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context(require=330)
    print(ctx.info["GL_RENDERER"], ctx.info["GL_VERSION"])
    if not args.compute:
        scenes(ctx, args.frames, [r for r in RUNS if r[0] or not args.lean])
        return
    ctx.release()
    try:
        ctx = moderngl.create_standalone_context(require=430)       # Stage's own window asks for 3.3, where there are none
    except Exception as ex:                                         # noqa: BLE001
        print("no compute shaders here:", ex)
        return
    compute(ctx, args.frames)


if __name__ == "__main__":
    main()
