import glfw, moderngl, tempfile, pathlib, time
from stage import app, isf
from stage.render import isf_gl
def win():
    glfw.init(); glfw.default_window_hints()
    for h, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True), (glfw.VISIBLE, False)):
        glfw.window_hint(h, v)
    w = glfw.create_window(320, 200, "m11", None, None); glfw.make_context_current(w); return w
for how in ("as is", "poll", "finish before", "swap before", "twice", "swap+twice", "read first"):
    w = win(); c = moderngl.create_context()
    p = app.GlfwPipeline.__new__(app.GlfwPipeline); p.ctx, p._hold, p._painter = c, None, None
    c.screen.use(); c.viewport = (0, 0, 320, 200); c.clear(1.0, 0.0, 0.0); p.hold(320, 200)
    held = tuple(p._hold[1].read(viewport=(100, 100, 1, 1), components=3))
    glfw.set_window_size(w, 400, 250)
    if how == "poll": glfw.poll_events()
    if how == "finish before": c.finish()
    if how.startswith("swap"): glfw.swap_buffers(w)
    fw, fh = glfw.get_framebuffer_size(w)
    rd = lambda: tuple(c.screen.read(viewport=(fw // 2, fh // 2, 1, 1), components=3))
    if how == "read first": rd()
    c.screen.clear(0.0, 1.0, 0.0); green = rd() if how == "read first" else None
    p.present_held(fw, fh); a = rd()
    if "twice" in how: c.screen.clear(0.0, 1.0, 0.0); p.present_held(fw, fh); a = (a, rd())
    print("m11", how, (fw, fh), "held", held, "green", green, "->", a, c.error, flush=True)
    glfw.make_context_current(None); glfw.destroy_window(w)
ctx = moderngl.create_standalone_context(require=330)
print(ctx.info["GL_RENDERER"], "aniso", ctx.info.get("GL_MAX_TEXTURE_MAX_ANISOTROPY"), "GL_ARB_texture_filter_anisotropic" in ctx.extensions, ctx.version_code)
d = pathlib.Path(tempfile.mkdtemp()); (d / "ok.fs").write_text('/*{"ISFVSN":"2"}*/\nvoid main() { gl_FragColor = vec4(isf_FragNormCoord, 0.0, 1.0); }')
s = isf.parse(d / "ok.fs", d)
for k in range(3): print("isf", isf_gl.probe(ctx, s), flush=True)
from stage import gpu_wait
pr = isf_gl.Program(ctx, s)
for size in isf_gl.PROBE_SIZES:
    src, inst, t = isf_gl.test_picture(ctx, size), isf_gl.Instance(None), []
    for k in range(6):
        q = ctx.query(time=True); t0 = time.perf_counter()
        with q: isf_gl.draw(ctx, pr, inst, {}, {}, size, 1 / 60)
        gpu_wait.finish(); t.append((round(q.elapsed / 1e6, 2), round(1e3 * (time.perf_counter() - t0), 2)))
    print(size, t, flush=True)
