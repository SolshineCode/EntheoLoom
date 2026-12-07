"""Contact sheet of projection mapping, rendered from real library clips (a script, not part of the show).

Run from the repo root: `.venv/Scripts/python.exe -m stage.mapping.sheet [--library DIR]`. It writes
test_frames/stage/mapping.png: the program picture; the same through one corner-pinned quad; two surfaces with a
polygon mask and a feather; the test grid with the surface outlines and numbers; an edge-blend ramp on the right edge
(with a black-level lift on the rest). Each mapped cell is a 16:10 projector window. Standalone GL context, no window.
"""
import argparse
import time

import moderngl
import numpy as np
from PIL import Image, ImageDraw

from stage.mapping import outputs as O
from stage.mapping.output_pass import MappingOutput
from stage.render import Compositor
from stage.render import sheet as rs

PROGRAM = (640, 360)
WIN = (384, 240)
OUT = rs.OUT / "mapping.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default=str(rs.ROOT / "library"))
    args = ap.parse_args()
    ctx = moderngl.create_standalone_context(require=330)
    cache, loader, kind = rs.open_cache(ctx)
    paths, names = rs.clip_paths(args.library)
    A, B = names[0], names[1]
    # unrelated pictures one after another: the output flash limiter would rightly call that flashing (it is on live)
    comp = Compositor(ctx, cache, size=PROGRAM, resolve_path=lambda cid: paths.get(cid), flash_limit=False)
    for n in (A, B):
        cache.want(n, paths[n])
    t0 = time.time()
    while time.time() - t0 < 60:
        cache.service()
        hs = [cache.get(n) for n in (A, B)]
        if all(h is not None and h.frames_ready > rs.FRAME + 8 for h in hs):
            break
        time.sleep(0.01)
    plan = rs.plan([rs.layer([rs.draw(A)], "a"), rs.layer([rs.draw(B)], "b", blend="screen", opacity=0.55)])
    win = ctx.framebuffer([ctx.texture(WIN, 4)])
    prog = ctx.framebuffer([ctx.texture(PROGRAM, 4)])

    def grab(fbo):
        w, h = fbo.size
        a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1, :, :3]
        return Image.fromarray(np.ascontiguousarray(a))

    def mapped(cmds, frames=1):
        st = O.MappingStore(None, program_size=PROGRAM)
        st.attach_output(None, WIN)
        for c in cmds:
            st.command(dict(c, cmd="surf"))
        mo = MappingOutput(ctx, st, program_size=PROGRAM)
        try:
            for _ in range(frames):
                mo.render(comp, plan, win, WIN[0], WIN[1], 1 / 60)
            return grab(win)
        finally:
            mo.release()

    W, H = WIN
    comp.render(plan, prog)
    cells = [("program picture (640 x 360)", grab(prog).resize((W, int(W * PROGRAM[1] / PROGRAM[0])), Image.LANCZOS))]
    quad = [[0.18 * W, 0.12 * H], [0.86 * W, 0.04 * H], [0.78 * W, 0.92 * H], [0.10 * W, 0.80 * H]]
    cells.append(("one corner-pinned quad", mapped([dict(op="add"), dict(op="corners", id=1, pts=quad)])))
    two = [dict(op="add"), dict(op="corners", id=1, pts=[[10, 30], [190, 10], [200, 220], [20, 200]]),
           dict(op="mask", id=1, pts=[[100, 12], [196, 120], [150, 214], [40, 200], [14, 90]]),
           dict(op="set", id=1, feather=14),
           dict(op="add"), dict(op="corners", id=2, pts=[[210, 60], [370, 40], [360, 200], [220, 230]]),
           dict(op="set", id=2, src="rect", rect=[0.5, 0.2, 0.5, 0.6], feather=24)]
    cells.append(("polygon mask + feather, 2 surfaces", mapped(two)))
    cells.append(("test grid + outlines + numbers", mapped(two + [dict(op="grid", on=True), dict(op="outline", on=True),
                                                                dict(op="select", id=2)], frames=40)))
    cells.append(("edge blend: right 120 px, gamma 2.2; lift 0.04",
                  mapped([dict(op="blend", edge="right", width=120, gamma=2.2, lift=0.04)])))
    pad, top = 6, 40
    img = Image.new("RGB", (pad + len(cells) * (W + pad), top + H + pad), (24, 24, 28))
    d = ImageDraw.Draw(img)
    d.text((8, 6), f"Stage projection mapping (program {PROGRAM[0]}x{PROGRAM[1]}, projector window {W}x{H}). "
                   f"Clips: {A}, {B}. Cache: {kind}", fill=(230, 230, 230))
    for i, (label, cell) in enumerate(cells):
        x = pad + i * (W + pad)
        d.text((x + 2, 24), label, fill=(200, 200, 200))
        img.paste(cell, (x, top + (H - cell.size[1]) // 2))
    rs.OUT.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    print(f"wrote {OUT}")
    comp.release()
    if loader is not None:
        loader.close()


if __name__ == "__main__":
    main()
