import json, os, subprocess, sys, time
sys.path[:0] = ["tests/stage", "."]
import glfw, moderngl, numpy as np
from OpenGL import GL as gl
def err():
    out = []
    while (e := gl.glGetError()): out.append(hex(e))
    return out
# ---- 1: the first copy into a window that changed size
def win():
    glfw.init(); glfw.default_window_hints()
    for h, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True), (glfw.VISIBLE, False)): glfw.window_hint(h, v)
    w = glfw.create_window(320, 200, "m", None, None); glfw.make_context_current(w); return w
VS = "#version 330\nvoid main(){ vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0; gl_Position = vec4(p, 0, 1); }"
FS = "#version 330\nuniform sampler2D s; out vec4 f; void main(){ f = texelFetch(s, ivec2(5), 0); }"
gl.ERROR_CHECKING = False
for how in ("blit", "blit no resize", "clear only", "quad", "bind screen, blit", "viewport+bind, blit", "clear, blit", "blit, finish, blit"):
    w = win(); c = moderngl.create_context(); e0 = err()
    tex = c.texture((320, 200), 4, b"\xff\x00\x00\xff" * 64000); f = c.framebuffer([tex]); c.screen.use(); c.clear(0, 0, 1)
    if "no resize" not in how: glfw.set_window_size(w, 400, 250)
    fw, fh = glfw.get_framebuffer_size(w); e1 = err()
    def blit():
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, f.glo); gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, 0)
        gl.glBlitFramebuffer(0, 0, 320, 200, 0, 0, fw, fh, gl.GL_COLOR_BUFFER_BIT, gl.GL_LINEAR)
    if "bind" in how: c.screen.use()
    if "viewport" in how: c.viewport = (0, 0, fw, fh)
    if "clear" in how: c.screen.use(); c.clear(0, 1, 0)
    if how == "quad":
        c.screen.use(); c.viewport = (0, 0, fw, fh); tex.use(0); c.vertex_array(c.program(vertex_shader=VS, fragment_shader=FS), []).render(moderngl.TRIANGLES, vertices=3)
    elif "blit" in how: blit()
    if "finish" in how: c.finish(); blit()
    e2 = err(); c.screen.use(); buf = (gl.GLubyte * 4)(); gl.glReadPixels(fw // 2, fh // 2, 1, 1, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, buf)
    print("resize", how, (fw, fh), tuple(buf), e0, e1, e2, err(), flush=True)
    glfw.make_context_current(None); glfw.destroy_window(w)
# ---- 2: small letters: which mip level is taken, and what each level would give
import test_stage_text_gl as T
from stage.render import textlayer as TL
from stage.render.compositor import Compositor
ctx = moderngl.create_standalone_context(require=330)
base = TL.MASKS
for name, src in [("as is", base), ("level", base.replace("#version 330", "#version 400").replace("frag = vec4(fill,", "frag = vec4(textureQueryLod(atlas, t).y / 8.0,"))] + [
        (f"lod {l}", base.replace("texture(atlas, t, -0.5)", f"textureLod(atlas, t, {l})")) for l in (0.0, 1.0, 1.5, 2.0, 2.5, 3.0)]:
    TL.MASKS = src
    g = T.env.__wrapped__(ctx) if hasattr(T.env, "__wrapped__") else T.env.__pytest_wrapped__.obj(ctx)
    env = next(g); env["comp"].render(T.plan(T.layer([T.tdraw("I", size=0.05)], blend="alpha")), env["fbo"])
    r = T.read(env["fbo"])[T.H // 2, :, 0]; k = np.nonzero(r > 0.01)[0]
    print("text", name, "px/em", 0.05 * T.H, k.tolist(), np.round(r[k], 3).tolist(), flush=True)
    next(g, None)
TL.MASKS = base
# ---- 3: the tunnel with each anisotropy
import test_stage_render as R
import moderngl as M
for a in (1.0, 2.0, 8.0, 16.0):
    real = M.Texture.anisotropy
    M.Texture.anisotropy = property(real.fget, lambda s, v, a=a: real.fset(s, a if v > 1 else 1.0))
    print("tunnel, anisotropy", a, [round(R.aliasing(ctx, *R.MINIFY[n]), 4) for n in ("fly_tunnel", "fly_plane")], "without mipmaps", round(R.aliasing(ctx, *R.MINIFY["fly_tunnel"], filter_minified=False), 4), flush=True)
    M.Texture.anisotropy = real
# ---- 4: Spout to this process and to another
import SpoutGL
s = SpoutGL.SpoutSender(); s.setSenderName("probe-s"); t = ctx.texture((64, 36), 4, bytes((200, 60, 30, 255)) * 64 * 36)
s.sendTexture(t.glo, 0x0DE1, 64, 36, True, 0)
p = subprocess.Popen([sys.executable, "tests/stage/spout_receive.py", "probe-s", "8"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
while p.poll() is None: s.sendTexture(t.glo, 0x0DE1, 64, 36, True, 0); ctx.finish(); time.sleep(0.03)
print("spout, sender: GLDX", s.isGLDXReady(), "CPU share", s.getCPUshare(), "other process got", p.stdout.read()[-600:], flush=True)
