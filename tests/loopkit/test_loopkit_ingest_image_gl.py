"""An image clip written by loopkit plays through the real player back end (stage.decode.cache.ClipCache).

Needs an OpenGL context (standalone moderngl) and an importable stage.decode; skipped cleanly otherwise. loopkit
itself never imports stage: only this test does.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
moderngl = pytest.importorskip("moderngl")
cache_mod = pytest.importorskip("stage.decode.cache")
loader_mod = pytest.importorskip("stage.decode.loader")
import test_loopkit_ingest_image as t  # noqa: E402
from loopkit import ingest as ing  # noqa: E402

pytestmark = pytest.mark.skipif(not t.INFO.hap, reason="no ffmpeg with a HAP encoder")

VS = """#version 330
in vec2 pos; out vec2 uv;
void main(){ uv = vec2(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5); gl_Position = vec4(pos, 0.0, 1.0); }"""
FS = """#version 330
uniform sampler2DArray tex; uniform float frame; uniform int fmt;
in vec2 uv; out vec4 o;
""" + cache_mod.SAMPLE_GLSL + """
void main(){ o = stage_sample(tex, uv, frame, fmt); }"""


@pytest.fixture(scope="module")
def ctx():
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {e}")
    yield c
    c.release()


def test_image_clip_plays_with_its_alpha(ctx, tmp_path):
    W, H = 160, 120
    src = t.soft_picture(W, H)
    root = tmp_path / "lib"
    clip = ing.ingest_image(t.write_image(tmp_path / "pic.png", rgba=src), root, name="pic")
    video = clip.dir / clip.sidecar["video"]
    ld = loader_mod.LoopLoader(max_workers=1)
    cache = cache_mod.ClipCache(ctx, ld)
    try:
        cache.want("img", video)
        t0 = time.time()
        while cache.get("img") is None:
            cache.service()
            assert time.time() - t0 < 20, cache.stats()
            time.sleep(0.002)
        h = cache.get("img")
        assert (h.frames, h.format, h.width, h.height) == (1, "hap_alpha", W, H)
        prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        vao = ctx.vertex_array(prog, [(ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes()), "2f", "pos")])
        fbo = ctx.framebuffer([ctx.renderbuffer((W, H), 4)])
        out = {}
        for frame in (0, 0.0, 7):          # the playhead is meaningless for one frame
            fbo.use()
            fbo.clear(0, 0, 0, 0)
            h.bind(0)
            prog["tex"].value = 0
            prog["frame"].value = float(frame)
            prog["fmt"].value = h.format_id
            vao.render(moderngl.TRIANGLE_STRIP)
            out[frame] = np.frombuffer(fbo.read(components=4), np.uint8).reshape(H, W, 4)[::-1]
        img = out[0]
        assert np.array_equal(out[7], img)
        opaque = src[..., 3] == 255
        assert opaque.sum() > 500
        assert np.abs(img[..., :3].astype(int) - src[..., :3].astype(int))[opaque].mean() < 7
        assert np.abs(img[..., 3].astype(int) - src[..., 3].astype(int)).mean() < 5
        assert img[0, 0, 3] == 0
    finally:
        cache.release()
        ld.close()
