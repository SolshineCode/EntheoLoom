"""Drawing ISF shaders (stage.isf) with OpenGL: programs, pass buffers, and when a shader may be used at all.

`Isf` belongs to a Compositor. `run(name, state, values, ...)` draws one shader's passes and returns the texture that
holds its picture (straight alpha), or None when it cannot be drawn now; the compositor then mixes it in with its own
wet/dry and selection. Nothing here is made before the first ISF shader is used.

A live show gives it a `checker` (stage.isf_check): every file is first tried out in a process of its own, and only one
that passed is compiled here, at most one a frame. Without a checker (offline renders, bakes, tests) a shader is compiled
when it is first drawn. A shader that fails, asks for too much memory or stays slower than SLOW_MS is reported in
`issues` by name and left out; the show goes on without it.
"""
import math
import statistics
import time
from collections import OrderedDict

import moderngl
import numpy as np

from .. import isf as _isf

SLOW_MS = 30.0                    # a shader this slow, frame after frame, is switched off (live only)
SLOW_FRAMES = 60
MAX_BYTES = 512 * 1024 * 1024     # all pass buffers together
MAX_TEXTURES = 16                 # pictures one shader may read (OpenGL's guaranteed number)
AUDIO_N = 512
PROBE_SIZES = ((16, 16), (128, 72), (480, 270), (1280, 720))
PROBE_STOP_MS = 80.0              # a size expected to take longer than this is not tried: the show uses the same graphics card


def error_text(ex):
    """The first line of the driver's message that says something, short."""
    lines = [" ".join(x.split()) for x in str(ex).splitlines()]
    lines = [x for x in lines if x and not set(x) <= set("=-~") and x.lower() not in ("glsl compiler failed", "glsl linker failed",
                                                                                        "fragment_shader", "vertex_shader", "fragment info", "vertex info")]
    return (lines[0] if lines else type(ex).__name__)[:200]


class Program:
    """One compiled shader. IsfError when it does not compile or cannot fit."""

    def __init__(self, ctx, shader):
        self.ctx, self.shader, self.images = ctx, shader, {}
        try:
            self.prog = ctx.program(vertex_shader=shader.vertex, fragment_shader=shader.fragment)
        except Exception as ex:
            raise _isf.IsfError("does not compile: " + error_text(ex)) from None
        self.vao = ctx.vertex_array(self.prog, [])
        self.units = {}
        names = [i.name for i in shader.inputs if i.type in ("image", "audio", "audioFFT")] + list(shader.targets) + list(shader.images)
        for n in names:
            u = self.prog.get(n, None)
            if u is not None:
                self.units[n] = len(self.units)
                u.value = self.units[n]
        try:
            if len(self.units) > MAX_TEXTURES:
                raise _isf.IsfError(f"reads more than {MAX_TEXTURES} pictures")
            for n, path in shader.images.items():
                if n in self.units:
                    w, h, data = _isf.open_image(path)
                    t = self.images[n] = ctx.texture((w, h), 4, data)
                    t.repeat_x = t.repeat_y = True
        except Exception:
            self.release()
            raise

    def set(self, name, value):
        u = self.prog.get(name, None)
        if u is not None:
            u.value = value

    def release(self):
        for t in self.images.values():
            t.release()
        self.images = {}
        self.vao.release()
        self.prog.release()


class Buffer:
    """A pass's picture. `read` is the finished one, `draw` the one being drawn; swapped after each pass."""

    def __init__(self, ctx, size, dtype):
        self.size, self.dtype = size, dtype
        self.nbytes = size[0] * size[1] * 4 * (4 if dtype == "f4" else 1) * 2
        self.tex = [ctx.texture(size, 4, dtype=dtype) for _ in range(2)]
        self.fbo = [ctx.framebuffer([t]) for t in self.tex]
        for t, f in zip(self.tex, self.fbo):
            t.repeat_x = t.repeat_y = False
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            f.clear(0.0, 0.0, 0.0, 0.0)
        self.i = 0

    @property
    def read(self):
        return self.tex[self.i]

    @property
    def draw(self):
        return self.fbo[1 - self.i]

    def swap(self):
        self.i = 1 - self.i

    def release(self):
        for o in self.fbo + self.tex:
            o.release()


class Instance:
    """One use of a shader (this effect on that layer): its clock, its buffers and the events it has seen."""

    def __init__(self, sig):
        self.sig, self.buffers, self.events = sig, {}, {}
        self.time, self.frame, self.used, self.tex = 0.0, 0, None, None

    def nbytes(self):
        return sum(b.nbytes for b in self.buffers.values())

    def release(self):
        for b in self.buffers.values():
            b.release()
        self.buffers, self.tex = {}, None


_OUT = ""                         # the buffer of a pass with no TARGET


def draw(ctx, prog, inst, values, images, size, dt, audio=None, room=MAX_BYTES):
    """Draw one frame of `prog` for `inst` and return the picture's texture. `images`: {input name: texture}."""
    sh, p = prog.shader, prog.prog
    env = dict(WIDTH=float(size[0]), HEIGHT=float(size[1]))
    points = []
    for i in sh.inputs:
        v = [values.get(c, 0.0) for c in i.controls]
        if i.type == "float":
            env[i.name] = float(v[0])
            prog.set(i.name, float(v[0]))
        elif i.type == "bool":
            env[i.name] = float(v[0] > 0.5)
            prog.set(i.name, v[0] > 0.5)
        elif i.type == "event":                                   # true for the one frame in which its control goes up
            on = v[0] > 0.5
            prog.set(i.name, on and not inst.events.get(i.name, False))
            inst.events[i.name] = on
        elif i.type == "long":
            n = int(round(v[0]))
            n = i.values[min(max(n, 0), len(i.values) - 1)] if i.values else n
            env[i.name] = float(n)
            prog.set(i.name, n)
        elif i.type == "color":
            prog.set(i.name, tuple(float(x) for x in v))
        elif i.type == "point2D":
            points.append((i, v))
    prog.set("TIME", inst.time)
    prog.set("TIMEDELTA", float(dt))
    prog.set("FRAMEINDEX", inst.frame)
    now = time.localtime()
    prog.set("DATE", (float(now.tm_year), float(now.tm_mon), float(now.tm_mday), now.tm_hour * 3600.0 + now.tm_min * 60.0 + now.tm_sec))
    kinds = sh.targets
    wanted = {}
    for ps in sh.passes:
        dims = []
        for e, full in ((ps.width, size[0]), (ps.height, size[1])):
            n = e(env) if e is not None else None
            dims.append(int(min(max(n if n is not None else full, 1), max(_isf.MAX_BUFFER_SIDE, full))))
        wanted.setdefault(ps.target or _OUT, (tuple(dims) if ps.target else tuple(size), "f4" if kinds.get(ps.target, (0, 0))[1] else "f1"))
    need = sum(w * h * (32 if d == "f4" else 8) for (w, h), d in wanted.values())
    if need > room:
        raise _isf.IsfError(f"needs {need // (1024 * 1024)} MB for its buffers, more than there is room for")
    for n, (dims, dtype) in wanted.items():
        b = inst.buffers.get(n)
        if b is None or b.size != dims or b.dtype != dtype:
            if b is not None:
                inst.buffers.pop(n).release()
            inst.buffers[n] = Buffer(ctx, dims, dtype)
    out = None
    for k, ps in enumerate(sh.passes):
        b = inst.buffers[ps.target or _OUT]
        for i, v in points:
            prog.set(i.name, (v[0] * b.size[0], v[1] * b.size[1]) if i.pixels else (float(v[0]), float(v[1])))
        prog.set("PASSINDEX", k)
        prog.set("RENDERSIZE", (float(b.size[0]), float(b.size[1])))
        b.draw.use()
        b.draw.clear(0.0, 0.0, 0.0, 0.0)
        for n, unit in prog.units.items():
            t = inst.buffers[n].read if n in inst.buffers else prog.images.get(n) or images.get(n)
            if t is not None:
                t.use(unit)
        prog.vao.render(moderngl.TRIANGLE_STRIP, vertices=4)
        b.swap()
        out = b
    inst.frame += 1
    inst.tex = (inst.buffers.get(_OUT) or out).read
    return inst.tex


class _Stamps:
    """How long one shader takes on the graphics card (GL timestamps, read when they are ready, never waited for)."""

    def __init__(self):
        from OpenGL import GL
        self.GL, self.ids = GL, [int(i) for i in GL.glGenQueries(8)]
        self.busy, self.i, self.ms = [False] * 4, 0, []

    def begin(self):
        GL = self.GL
        for k in range(4):
            if self.busy[k] and GL.glGetQueryObjectiv(self.ids[2 * k + 1], GL.GL_QUERY_RESULT_AVAILABLE):
                a, b = (int(GL.glGetQueryObjectui64v(self.ids[2 * k + j], GL.GL_QUERY_RESULT)) for j in (0, 1))
                self.ms = (self.ms + [(b - a) / 1e6])[-SLOW_FRAMES:]
                self.busy[k] = False
        self.open = not self.busy[self.i]
        if self.open:
            GL.glQueryCounter(self.ids[2 * self.i], GL.GL_TIMESTAMP)

    def end(self):
        if self.open:
            self.GL.glQueryCounter(self.ids[2 * self.i + 1], self.GL.GL_TIMESTAMP)
            self.busy[self.i] = True
            self.i = (self.i + 1) % 4

    def release(self):
        self.GL.glDeleteQueries(len(self.ids), self.ids)


class Isf:
    def __init__(self, ctx):
        self.ctx = ctx
        self.checker = None               # stage.isf_check.Checker: a live show's (None: compile when first drawn)
        self.audio = None                 # fn() -> (waveform -1..1, magnitudes 0..1), or None: made from the plan's eight bands
        self.log = None                   # fn(text): said once for each shader that is left out
        self.issues = OrderedDict()       # name -> why it is not drawn
        self.progs, self.stamps, self.tex = {}, {}, {}
        self._lib, self._compiled, self._audio_at = None, False, None

    # ---- which shaders may be drawn
    def begin_frame(self):
        """Once a frame, whether or not a shader is in use: a changed folder, and the checker's news."""
        lib = _isf.current
        if lib is not self._lib:
            self._lib = lib
            for n in [n for n, p in self.progs.items() if n not in lib.shaders or lib.shaders[n].sig != p.shader.sig]:
                self._drop(n)
            self.issues.clear()
            if self.checker is not None and lib.shaders:
                self.checker.start(lib)
        self._compiled, self._audio_at = False, None

    def _drop(self, name):
        for table in (self.progs, self.stamps):
            x = table.pop(name, None)
            if x is not None:
                x.release()

    def _fail(self, name, why):
        if name not in self.issues:
            self.issues[name] = why
            if self.log is not None:
                self.log(f"ISF {self.label(name)}: {why}. It is left out; the show goes on.")
        self._drop(name)

    @staticmethod
    def label(name):
        s = _isf.current.shaders.get(name)
        return s.label if s is not None else name[len("isf_"):]

    def program(self, name):
        """The compiled shader, or None: not there, being tried out, or left out (see `issues`)."""
        if name in self.issues:
            return None
        p = self.progs.get(name)
        if p is not None:
            return p
        sh = _isf.current.shaders.get(name)
        if sh is None:
            bad = next((b["reason"] for b in _isf.current.issues if b["name"] == name), None)
            self._fail(name, bad or "its file is not in the library's isf folder")
            return None
        if self.checker is not None:
            v = self.checker.verdict(name)
            if v is None:
                self.checker.want(name)
                return None
            if not v.get("ok"):
                self._fail(name, v.get("reason") or "failed its check")
                return None
            if self._compiled:                                    # one new shader a frame
                return None
        self._compiled = True
        try:
            p = self.progs[name] = Program(self.ctx, sh)
        except Exception as ex:                                                      # noqa: BLE001
            self._fail(name, str(ex) if isinstance(ex, _isf.IsfError) else error_text(ex))
            return None
        return p

    # ---- drawing
    def run(self, name, st, values, size, dt, frame, source=None, bands=(0.0, ())):
        """Draw shader `name` for the state dict `st` (its Instance is kept there). `frame` counts the frames of this
        output: the clock moves once a frame, and a shader that was not drawn in the last frame starts afresh."""
        prog = self.program(name)
        if prog is None:
            return None
        inst = st.get("isf")
        if inst is None or inst.sig != (name, prog.shader.sig) or (inst.used is not None and frame - inst.used > 1):
            if inst is not None:
                inst.release()
            inst = st["isf"] = Instance((name, prog.shader.sig))
        step = min(max(float(dt), 0.0), 1.0) * min(max(values.get(_isf.CLOCK, 1.0), 0.0), 4.0)
        if inst.used is not None and inst.used != frame:
            inst.time += step
        inst.used = frame
        images = {}
        for i in prog.shader.inputs:
            if i.type == "image":
                images[i.name] = source if source is not None else self._blank()
            elif i.type in ("audio", "audioFFT") and i.name in prog.units:
                images[i.name] = self._sound(i, bands)
        stamp = None
        if self.checker is not None:
            try:
                stamp = self.stamps.get(name) or self.stamps.setdefault(name, _Stamps())
                stamp.begin()
            except Exception:                                                        # noqa: BLE001  no timing here
                stamp = None
        room = MAX_BYTES - sum(i.nbytes() for i in self._others(inst))
        try:
            tex = draw(self.ctx, prog, inst, values, images, size, step, room=room)
        except _isf.IsfError as ex:
            inst.release()
            self._fail(name, str(ex))
            return None
        self._live = [i for i in self._others(inst)] + [inst]
        if stamp is not None:
            stamp.end()
            if len(stamp.ms) >= SLOW_FRAMES and statistics.median(stamp.ms) > SLOW_MS:
                self._fail(name, f"too slow: {statistics.median(stamp.ms):.0f} ms a frame")
                return None
        return tex

    _live = ()

    def _others(self, inst):
        return [i for i in self._live if i is not inst and i.buffers]

    def _blank(self):
        t = self.tex.get("blank")
        if t is None:
            t = self.tex["blank"] = self.ctx.texture((1, 1), 4, b"\0\0\0\0")
        return t

    def _sound(self, i, bands):
        n = i.bins or AUDIO_N
        key = (i.type, n)
        t = self.tex.get(key)
        if t is None:
            t = self.tex[key] = self.ctx.texture((n, 1), 1, dtype="f4")
            t.repeat_x = t.repeat_y = False
            t.swizzle = "RRR1"
        if self._audio_at is None:
            got = None
            if self.audio is not None:
                try:
                    got = self.audio()
                except Exception:                                                    # noqa: BLE001
                    got = None
            if got is None:
                got = (np.zeros(2), np.asarray(bands[1] or (0.0, 0.0), np.float64))
            self._audio_at = got
        x = np.nan_to_num(np.asarray(self._audio_at[0 if i.type == "audio" else 1], np.float64))
        x = np.interp(np.linspace(0, max(len(x) - 1, 0), n), np.arange(len(x)), x) if len(x) else np.zeros(n)
        x = 0.5 + 0.5 * np.clip(x, -1.0, 1.0) if i.type == "audio" else np.clip(x, 0.0, 1.0)
        t.write(x.astype(np.float32).tobytes())
        return t

    # ---- telling people
    def status(self):
        """{name: {state, reason?, ms?}}: ready (it has passed), checking, unchecked or failed."""
        out = {}
        for n in _isf.current.shaders:
            v = self.checker.verdict(n) if self.checker is not None else None
            if n in self.issues:
                out[n] = dict(state="failed", reason=self.issues[n])
            elif v is not None:
                out[n] = dict(state="ready", ms=v.get("ms")) if v.get("ok") else dict(state="failed", reason=v.get("reason"))
            else:
                out[n] = dict(state="ready" if n in self.progs else "checking" if self.checker is not None else "unchecked")
        return out

    def stats(self):
        return dict(programs=len(self.progs), bytes=self.nbytes(), issues=[dict(name=n, label=self.label(n), reason=r) for n, r in list(self.issues.items())[-8:]])

    def nbytes(self):
        return sum(i.nbytes() for i in self._live)

    def release(self):
        if self.checker is not None:
            self.checker.close()
        for n in list(self.progs):
            self._drop(n)
        for t in self.tex.values():
            t.release()
        self.tex = {}


# ------------------------------------------------------------------------------------------------ trying one out
def test_picture(ctx, size):
    """A colourful, moving-free picture with edges and gradients: what a filter is tried on."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = x / w, y / h
    r = np.hypot(u - 0.5, (v - 0.5) * h / w)
    a = np.stack([0.5 + 0.5 * np.sin(40 * r), u, 0.5 + 0.5 * np.cos(9 * u + 14 * v), np.ones_like(u)], -1)
    a[(np.floor(u * 8) + np.floor(v * 5)) % 4 == 0, :3] *= 0.15
    t = ctx.texture((w, h), 4, (np.clip(a, 0, 1) * 255).astype(np.uint8).tobytes())
    t.repeat_x = t.repeat_y = False
    return t


def frame_ms(gpu_ns, wall_ms):
    """A frame's time on the graphics card. It is never longer than the clock says, waiting included: some drivers answer the first
    question of a new process with 2^32 ns, which made a good shader "too slow"."""
    return min(gpu_ns / 1e6, wall_ms)


def probe(ctx, shader, sizes=PROBE_SIZES, frames=8, max_ms=SLOW_MS):
    """Compile a shader and draw it at growing sizes: dict(ok, reason?, compile_ms, ms, blank, spread, pixels). `ms` is the graphics
    card's time for a frame at the last size; a shader that is slow when small is not tried larger."""
    from .. import gpu_wait
    t0 = time.perf_counter()
    try:
        prog = Program(ctx, shader)
    except _isf.IsfError as ex:
        return dict(ok=False, reason=str(ex))
    out = dict(ok=True, compile_ms=round((time.perf_counter() - t0) * 1000, 1))
    vals = {p.name: p.default for p in shader.params}
    ms, tex, pix = 0.0, None, None
    snd = ctx.texture((AUDIO_N, 1), 1, np.linspace(0.8, 0.1, AUDIO_N, dtype=np.float32).tobytes(), dtype="f4")
    snd.swizzle = "RRR1"
    try:
        for n, size in enumerate(sizes):
            src, inst = test_picture(ctx, size), Instance(None)
            try:
                imgs = {i.name: snd if i.type in ("audio", "audioFFT") else src for i in shader.inputs if i.type in ("image", "audio", "audioFFT")}
                took = []
                for k in range(frames):
                    inst.time = k * 0.25                      # two seconds of it: some start from black
                    q, t1 = ctx.query(time=True), time.perf_counter()
                    with q:
                        tex = draw(ctx, prog, inst, vals, imgs, size, 1 / 60)
                    gpu_wait.finish()
                    took.append(frame_ms(q.elapsed, (time.perf_counter() - t1) * 1e3))
                    if took[-1] > PROBE_STOP_MS:
                        break
                ms = statistics.median(took[1:] or took)
                pix = np.frombuffer(tex.read(), np.float32 if tex.dtype == "f4" else np.uint8).reshape(size[1], size[0], 4) if tex.size == size else None
            finally:
                inst.release()
                src.release()
            ms = max(ms, took[-1]) if took[-1] > PROBE_STOP_MS else ms
            if n + 1 < len(sizes) and ms > 1.0:                   # (under a millisecond the passes themselves are what is timed)
                area = lambda s: float(s[0] * s[1])                                              # noqa: E731
                if ms * area(sizes[n + 1]) / area(size) > PROBE_STOP_MS:
                    return dict(out, ok=False, ms=round(ms, 2),
                                reason=f"too slow: about {ms * area(sizes[-1]) / area(size):.0f} ms a frame at {sizes[-1][0]}x{sizes[-1][1]}")
        out["ms"], out["size"] = round(ms, 2), list(sizes[-1])
        if ms > max_ms:
            return dict(out, ok=False, reason=f"too slow: {ms:.0f} ms a frame at {sizes[-1][0]}x{sizes[-1][1]}")
        if pix is not None:
            f = pix.astype(np.float32) / (1.0 if pix.dtype == np.float32 else 255.0)
            f = np.nan_to_num(f)
            seen = f[..., :3] * np.clip(f[..., 3:], 0, 1)
            out["mean"], out["spread"] = round(float(seen.mean()), 4), round(float(seen.std()), 4)
            out["blank"] = bool(seen.max() < 0.02 or seen.mean() < 0.0005)
        return out
    except Exception as ex:                                                          # noqa: BLE001
        return dict(out, ok=False, reason=str(ex) if isinstance(ex, _isf.IsfError) else "cannot be drawn: " + error_text(ex))
    finally:
        snd.release()
        prog.release()
