"""Draws the small pictures of the mudras for the panel, stage/panel/mudras.png: one strip, 64 px each, in the order of stage.mapping.mudras.MUDRAS. Own work: our own hand, in our own light.

    python tools/mudra_icons.py [--big sheet.png]        --big: also a large sheet, to look at"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage.mapping import hands as H, mudras as MU  # noqa: E402

VS = """#version 330
in vec3 pos; in vec3 nrm; in vec4 bone; in vec4 much; uniform mat4 bones[17], view, lens; out vec3 n; out float z;
void main(){ mat4 m = mat4(0.0); for (int i = 0; i < 4; i++) m += bones[int(bone[i] + 0.5)] * much[i];
  vec4 p = view * m * vec4(pos, 1.0); n = mat3(view) * mat3(m) * nrm; z = p.z; gl_Position = lens * p; }"""
FS = """#version 330
in vec3 n; in float z; out vec4 o;
void main(){ vec3 m = normalize(n); if (m.z < 0.0) m = -m; float d = 0.22 + 0.78 * max(dot(m, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
  o = vec4(mix(vec3(0.10, 0.55, 0.62), vec3(0.88, 0.98, 1.0), d) * smoothstep(0.0, 0.45, m.z), 1.0); }"""


def draw(size=256):
    import moderngl
    from PIL import Image
    ctx = moderngl.create_standalone_context(require=330)
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    points, tri = H.skin()
    vao = ctx.vertex_array(prog, [(ctx.buffer(points.tobytes()), "3f 3f 8x 4f 4f", "pos", "nrm", "bone", "much")], index_buffer=ctx.buffer(tri.tobytes()))
    many = ctx.framebuffer([ctx.renderbuffer((size, size), 4, samples=4)], ctx.depth_renderbuffer((size, size), samples=4))
    one = ctx.simple_framebuffer((size, size), 4)
    out = []
    for _, m in MU.MUDRAS.items():
        there = [(np.asarray(r), MU.shapes()[s], k) for k, (r, s) in enumerate(zip(m.rel, m.shape)) if s is not None]
        keys = np.concatenate([(np.einsum("kij,kj->ki", H.bones(q[None])[0][H._KB], H._KP) @ r.T)[:, :3] for r, q, _ in there])
        lo, hi = keys.min(0) - 1.5, keys.max(0) + 1.5
        wide = float(max(hi[0] - lo[0], hi[1] - lo[1])) * 0.56
        far, mid = 90.0, 0.5 * (lo + hi)
        lens = np.array([[far / wide, 0, 0, 0], [0, far / wide, 0, 0], [0, 0, -1.02, -20.0], [0, 0, -1, 0]])
        many.use()
        ctx.enable(moderngl.DEPTH_TEST)
        many.clear(0.0, 0.0, 0.0, 0.0)
        for r, q, k in there:
            arm = H.bones(np.append(np.zeros(16), m.bend(k)))[0, 0]
            b = np.array([np.eye(4) if k == 1 else arm @ x for k, x in enumerate(H.bones(q[None])[0])])
            look = np.eye(4)
            look[:3, 3] = -mid[0], -mid[1], -far
            prog["bones"].write(b.transpose(0, 2, 1).astype("f4").tobytes())
            prog["view"].write((look @ r @ np.linalg.inv(arm)).T.astype("f4").tobytes())
            prog["lens"].write(lens.T.astype("f4").tobytes())
            vao.render()
        ctx.copy_framebuffer(one, many)
        out.append(Image.fromarray(np.frombuffer(one.read(components=4), np.uint8).reshape(size, size, 4)[::-1].copy()))
    return out


def main():
    from PIL import Image
    q = argparse.ArgumentParser()
    q.add_argument("--big")
    a = q.parse_args()
    pics = draw()
    strip = Image.new("RGBA", (64 * len(pics), 64))
    for i, p in enumerate(pics):
        strip.paste(p.resize((64, 64), Image.LANCZOS), (64 * i, 0))
    strip.save(ROOT / "stage" / "panel" / "mudras.png", optimize=True)
    if a.big:
        sheet = Image.new("RGB", (4 * 256, 256 * ((len(pics) + 3) // 4)), (16, 16, 20))
        for i, p in enumerate(pics):
            sheet.paste(p, (256 * (i % 4), 256 * (i // 4)), p)
        sheet.save(a.big)


if __name__ == "__main__":
    main()
