"""The drawing half of the speed test: the real Stage in Lean Mode, given one task after the other and timed.

`Director` holds the plan, the clock and the rules for stopping; it knows Stage only through a small host object, so it is
tested without a graphics card. `main` is the worker process: Stage's own start-up and frame loop (stage.app.run) with a
backend that puts a stop-watch round each frame. Nothing about drawing is different from a show, except that the
picture does not wait for the screen's own beat (vsync) while the short stages are timed: waiting would hide how long
the work took. The long last stage waits, as a show does.

Results are JSON lines in a file, one as soon as each stage ends, so a crash loses nothing that was measured."""
import json
import math
import sys
import time

LOOPS = dict(loops=3, size=(1280, 720), count=144, fps=30)      # 200 MB of clip memory: what the tablet held before
SMALL, SIZES, BOUND = (854, 480), ((1280, 720), (1920, 1080)), "960x540"
TARGET = 30
LATE_S = 1.5 / TARGET
HELD_FPS, HELD_LATE = 0.97 * TARGET, 0.02
CRAWL_FPS, CRAWL_S = 10.0, 3.0                                  # slower than this for this long: the stage is cut short
HOT_SHARE, HOT_S = 0.55, 20.0                                   # the processor held below this share of its speed while pictures come late
LOAD_S = 120.0
WEIGHT = dict(none=0, flat1=1, flat4=2, cutout=2, flat12=3, curved1=3, curved4=4, room=5)
WORDS = dict(none="no mapping", flat1="1 flat surface", flat4="4 flat surfaces", flat12="12 flat surfaces", curved1="1 curved surface",
             curved4="4 curved surfaces", cutout="a cut-out outline and soft edges", room="4 flat surfaces with the simple room look")


def plan(room, quick=False):
    """[{size, loops, mapping, draw, settle, measure, vsync}], light before heavy. About ten minutes. `draw` is how the mapped picture is
    drawn: "full" (every surface at the window's size) or a size of stage.lean.mapping_out (smaller, then stretched once)."""
    out = []

    def add(size, loops, mapping, settle, measure, vsync=False, draw="full"):
        out.append(dict(size=size, loops=loops, mapping=mapping, draw=draw, settle=0.4 if quick else settle, measure=0.8 if quick else measure, vsync=vsync))
    kinds = ("none", "flat1", "flat4", "cutout", "flat12", "curved1", "curved4")
    for loops in (1, 2, 3):
        for m in kinds:
            add(SMALL, loops, m, 3.0, 9.0)
    if room:
        add(SMALL, 3, "room", 3.0, 9.0)
    for size in SIZES:
        add(size, 3, "none", 3.0, 8.0)
        for draw in (BOUND, "full"):
            for m in ("flat4", "cutout", "flat12", "curved4") + (("room",) if room else ()):
                add(size, 3, m, 3.0, 8.0, draw=draw)
    add(SIZES[1], 3, "flat4", 3.0, 80.0, vsync=True, draw=BOUND)
    return out


def words(s):
    small = f", surfaces drawn at {s['draw'].replace('x', ' x ')}" if s.get("draw", "full") != "full" else ""
    return f"{s['loops']} loop{'s' if s['loops'] != 1 else ''}, {WORDS[s['mapping']]}, picture {s['size'][0]} x {s['size'][1]}{small}"


def mapping_commands(kind, size):
    """The `surf` commands that make a stage's mapping on an output of that size, from any other."""
    W, H = size

    def cmd(op, **kw):
        return dict(cmd="surf", op=op, **kw)

    def grid(cols, rows):
        out = []
        for r in range(rows):
            for c in range(cols):
                x, y, w, h = (c + 0.06) * W / cols, (r + 0.08) * H / rows, 0.88 * W / cols, 0.84 * H / rows
                k = 0.10 * (1 if (r + c) % 2 else -1)            # leaning like real boxes, never plain rectangles
                out.append(dict(id=len(out) + 1, corners=[[x, y + max(k, 0) * h], [x + w, y + max(-k, 0) * h], [x + w, y + h - max(-k, 0) * h], [x, y + h - max(k, 0) * h]],
                                source=dict(mode="full", rect=[0, 0, 1, 1])))
        return out
    edge = 0.08 * W if kind == "cutout" else 0.0
    blends = [cmd("blend", edge=e, width=edge, lift=0.02 if edge else 0.0) for e in ("left", "right")]
    if kind == "none":
        return blends + [cmd("clear")]
    if kind == "cutout":
        s = grid(1, 1)[0]
        ring = [[W * (0.5 + 0.42 * math.cos(a) * (1 if k % 2 else 0.8)), H * (0.5 + 0.42 * math.sin(a) * (1 if k % 2 else 0.8))]
                for k, a in enumerate(math.tau * k / 8 for k in range(8))]
        return blends + [cmd("replace", surfaces=[dict(s, shape="poly", mask=ring, feather=6.0)])]
    n = dict(flat1=(1, 1), flat4=(2, 2), flat12=(4, 3), curved1=(1, 1), curved4=(2, 2), room=(2, 2))[kind]
    out = blends + [cmd("replace", surfaces=grid(*n))]
    if kind.startswith("curved"):
        for k in range(n[0] * n[1]):
            out.append(cmd("warp_shape", id=k + 1, shape="column", amount=0.4))
    return out


def p95(v):
    v = sorted(v)
    return v[min(len(v) - 1, int(math.ceil(0.95 * len(v))) - 1)] if v else None


class Taps:
    """Two taps on the picture within a second mean stop: a tablet may have no Esc key."""

    def __init__(self, now):
        self.now, self.last = now, -1e9

    def tap(self):
        t, before = self.now(), self.last
        self.last = t
        return t - before < 1.0


class Director:
    """`host`: now(), ready(), screen (w, h), resize(size), setup(stage), drawn() -> {mode, loops}, machine() -> {rss_mb, clips_mb, cpu,
    cpu_all, clock}. `frame()` is asked at the top of every frame (True: end), `worked(gpu_ms)` when a picture is finished."""

    def __init__(self, host, stages, say):
        self.host, self.stages, self.say = host, list(stages), say
        self.why, self.k, self.stage, self.loading = None, -1, None, True
        self.cuts = []                                           # stages that crawled: nothing as heavy or heavier is tried
        self.head = self.hot = None
        self.t0 = host.now()
        self.left = sum(s["settle"] + s["measure"] for s in self.stages)

    def stop(self, why):
        self.why = self.why or why

    def frame(self):
        t = self.host.now()
        gap, self.head = (t - self.head if self.head is not None else None), t
        if self.why:
            return True
        if self.loading:
            if self.host.ready():
                self.loading = False
                self.say(dict(kind="loaded", seconds=round(t - self.t0, 1)))
                self._next(t)
            elif t - self.t0 > LOAD_S:
                self.say(dict(kind="error", words=f"after {LOAD_S:.0f} s the loops were not in the graphics memory: {getattr(self.host, 'loading', lambda: '')()}"))
                self.stop("load")
            return bool(self.why)
        s, at = self.stage, t - self.began
        if gap is not None:
            self.recent.append(gap)
            while len(self.recent) > 1 and sum(self.recent) > CRAWL_S + self.recent[0]:
                self.recent.pop(0)
            if at > s["settle"] and self.counting:
                self.gaps.append(gap)
        if t - self.asked >= 1.0:
            self.asked = t
            self.seen.append(self.host.machine())
            self._heat(t)
        self.counting = at >= s["settle"]
        span = sum(self.recent)
        crawl = at > CRAWL_S and span >= CRAWL_S * 0.9 and len(self.recent) / span < CRAWL_FPS
        if self.why:
            self._over(cut=True)
        elif crawl:
            self._over(cut=True)
            self.cuts.append(s)
            self._next(t)
        elif at >= s["settle"] + s["measure"]:
            self._over()
            self._next(t)
        return bool(self.why)

    def worked(self, gpu_ms=None):
        if self.stage is not None and self.counting and self.head is not None:
            self.work.append((self.host.now() - self.head) * 1000.0)
            if gpu_ms is not None:
                self.gpu.append(gpu_ms)

    def caption(self):
        """What the picture says while a stage settles, never while it is timed."""
        if self.why:
            return None
        if self.loading:
            return ["ENTHEOLOOM SPEED TEST", "Loading the test loops..."]
        if self.stage is None or self.counting:
            return None
        return [f"SPEED TEST {self.k + 1} OF {len(self.stages)}", words(self.stage), f"About {max(1, round(self.left / 60))} minutes left", "Esc, or two quick taps, ends it"]

    # ---- parts
    def _heat(self, t):
        share = self.seen[-1].get("clock")
        late = len(self.recent) / max(sum(self.recent), 1e-6) < HELD_FPS
        if share is not None and share < HOT_SHARE and late:
            self.hot = t if self.hot is None else self.hot
            if t - self.hot >= HOT_S:
                self.stop("hot")
        else:
            self.hot = None

    def _skip(self, s):
        if s["size"][0] > self.host.screen[0] or s["size"][1] > self.host.screen[1]:
            return "the screen is smaller than this"
        for c in self.cuts:
            if (c["mapping"] == "none" or s["draw"] in (c["draw"], "full")) and s["size"][0] >= c["size"][0] and s["loops"] >= c["loops"] and WEIGHT[s["mapping"]] >= WEIGHT[c["mapping"]]:
                return "left out: a lighter one was already far too slow"
        return None

    def _next(self, t):
        self.stage = None
        while self.k + 1 < len(self.stages):
            self.k += 1
            s = self.stages[self.k]
            why = self._skip(s)
            if why is None:
                break
            self.left -= s["settle"] + s["measure"]
            self.say(self._row(s, skipped=why, held=None))
        else:
            self.stop("slow" if self.cuts and self.cuts[0] is self.stages[0] else "done")
            return
        self.stage, self.began, self.asked, self.counting = s, t, t, False
        self.recent, self.gaps, self.work, self.gpu, self.seen = [], [], [], [], []
        self.host.resize(s["size"])
        self.host.setup(s)

    @staticmethod
    def _row(s, **kw):
        return dict(kind="stage", size=list(s["size"]), loops=s["loops"], mapping=s["mapping"], draw=s["draw"], long=s["measure"] >= 60, **kw)

    def _over(self, cut=False):
        s, g = self.stage, self.gaps or self.recent
        self.left -= s["settle"] + s["measure"]
        fps = len(g) / sum(g) if g and sum(g) > 0 else 0.0
        late = sum(x > LATE_S for x in g) / len(g) if g else 1.0
        d, note = self.host.drawn(), ""
        if (d["mode"] == "mapped") != (s["mapping"] != "none"):
            note = "the mapping was not drawn as planned: this row does not count"
        elif d.get("size") and tuple(d["size"]) != tuple(s["size"]):
            note = f"the picture was {d['size'][0]} x {d['size'][1]} instead"
        elif d["loops"] != s["loops"]:
            note = f"{d['loops']} loops were playing: this row does not count"

        def of(key, pick):
            v = [m[key] for m in self.seen if m.get(key) is not None]
            return round(pick(v), 3) if v else None

        def mean(v):
            return sum(v) / len(v)
        self.say(self._row(s, fps=round(fps, 2), late=round(late, 4), frames=len(g), frame_mean=round(1000 * mean(g), 2) if g else None, frame_p95=round(1000 * p95(g), 2) if g else None,
                           work_mean=round(mean(self.work), 2) if self.work else None, work_p95=round(p95(self.work), 2) if self.work else None,
                           gpu_mean=round(mean(self.gpu), 2) if self.gpu else None, gpu_p95=round(p95(self.gpu), 2) if self.gpu else None,
                           rss_mb=of("rss_mb", max), clips_mb=of("clips_mb", max), cpu=of("cpu", mean), cpu_all=of("cpu_all", mean), clock_mean=of("clock", mean), clock_min=of("clock", min),
                           cut=cut, note=note, surfaces_at=d.get("surfaces_at"), held=bool(not cut and not note and fps >= HELD_FPS and late <= HELD_LATE)))
        self.stage = None


# ---------------------------------------------------------------------------------------------- the worker: the real Stage

class Host:
    """Stage as the director sees it. Everything here runs on Stage's render thread, inside its own frame loop."""

    def __init__(self, ids, hidden=False):
        self.ids, self.hidden, self.window, self.pipe, self.engine, self.todo, self.wait, self.asked = ids, hidden, None, None, None, [], 0, False
        self.speed = self.load = None
        self.screen, self.at = (1920, 1080), (0, 0)

    now = staticmethod(time.perf_counter)

    def ready(self):
        """The loops are in cells, launched, and wholly in the graphics memory."""
        if self.engine is None or self.pipe is None:
            return False
        if not self.asked:
            if any(self.engine._get_library().get(i) is None for i in self.ids):
                return False
            for k, i in enumerate(self.ids):
                self.engine.submit(dict(cmd="slot_from_library", deck=0, layer=k, column=0, clip_id=i), source="startup")
            for k in range(len(self.ids)):
                self.engine.submit(dict(cmd="launch_cell", deck=0, layer=k, column=0, unit="now"), source="startup")
            self.asked = True
            return False
        st = self.pipe.cache.stats()
        return st["clips"] >= len(self.ids) and st["loading"] == 0 and self._playing() == len(self.ids)

    def loading(self):
        if self.pipe is None:
            return "nothing to draw with"
        st = self.pipe.cache.stats()
        return f"{st['clips']} there, {st['loading']} on their way, {st['failed']} failed, {self._playing()} playing"

    def _playing(self):
        return sum(1 for v in self.engine.transport.state()["playing"].values() if v)

    def resize(self, size):
        g, w = self.window.glfw, self.window.win
        if not self.hidden:
            g.set_window_pos(w, *self.at)
        g.set_window_size(w, *size)

    def setup(self, stage):
        if self.engine.lean_map is not None:                    # what is measured must not change by itself meanwhile
            self.engine.lean_map.configure(dict(size=stage["draw"], ladder=False))
        self.window.glfw.swap_interval(1 if stage["vsync"] and not self.hidden else 0)
        on = self._playing_layers()
        self.todo = [dict(cmd="launch_cell", deck=0, layer=k, column=0, unit="now") if k < stage["loops"] else dict(cmd="stop_layer", layer=k, unit="now", transition=dict(kind="cut"))
                     for k in range(len(self.ids)) if (k < stage["loops"]) != (k in on)]
        self.todo += mapping_commands(stage["mapping"], stage["size"])
        if room_look():
            self.todo.append(dict(cmd="set", path="comp/room_on", value=1.0 if stage["mapping"] == "room" else 0.0))
        self.wait = 2                                            # the new size reaches the mapping with the next picture

    def _playing_layers(self):
        return {int(k) for k, v in self.engine.transport.state()["playing"].items() if v}

    def tick(self):
        if self.todo:
            self.wait -= 1
            if self.wait <= 0:
                for c in self.todo:
                    self.engine.submit(c, source="startup")
                self.todo = []

    def drawn(self):
        m = getattr(self.pipe, "mapping", None)
        done = m.mapped[0] if m is not None and m.mapped is not None and m.limit else None
        return dict(mode=(m.last.get("mode") if m is not None else None) or "direct", loops=self._playing(), size=list(self.window.framebuffer_size()), surfaces_at=list(done) if done else None)

    def machine(self):
        from . import machine
        mine, whole = self.load.ask()
        return dict(rss_mb=machine.rss_mb(), clips_mb=self.pipe.cache.stats()["bytes"] / 2 ** 20, cpu=mine, cpu_all=whole, clock=self.speed.value())


def room_look():
    """Does this build have the look that draws lines round the mapped shapes?"""
    from .. import model
    return any(p.name == "room_on" for p in model.COMP_PARAMS)


def main(argv=None):
    """`python -m stage.lean.speedstages CONFIG.json`: started by stage.lean.speedtest, not by hand."""
    with open((sys.argv[1:] if argv is None else argv)[0], encoding="utf-8") as f:
        c = json.load(f)
    out = open(c["out"], "a", encoding="utf-8", buffering=1)

    def say(row):
        out.write(json.dumps(row) + "\n")
    from .. import app, cpu_speed
    from . import machine, orphan
    host = Host(c["ids"], c["hidden"])
    director = Director(host, plan(room_look(), c["quick"]), say)
    taps = Taps(time.perf_counter)
    orphan.watch(lambda: director.stop("asked"), c["tmp"])

    class Window(app.GlfwWindow):
        def should_close(self):
            if super().should_close() or (not c["hidden"] and _esc_down()):
                director.stop("asked")
            host.tick()
            return director.frame()

        def swap(self):
            lines = director.caption()
            if lines:
                fw, fh = self.framebuffer_size()
                host.pipe.draw_help(fw, fh, lines)
            super().swap()

        def service(self):                                       # right after the picture is finished
            director.worked(host.timer.ms)
            super().service()

        def handle_key(self, k, action, mods):
            if k == self.glfw.KEY_ESCAPE and action == self.glfw.PRESS:
                director.stop("asked")

        def geometry(self):
            return None                                          # nothing about this window is worth remembering

    class Backend(app.GlfwBackend):
        def open_window(self, args):
            w = super().open_window(args)
            w.__class__ = Window
            host.window = w
            infos = w.displays()
            i = args.monitor if args.monitor is not None else 0
            if infos:
                host.screen, host.at = (infos[i][1], infos[i][2]), (infos[i][3], infos[i][4])
            w._tapped = lambda _w, _b, action, _m: director.stop("asked") if action == w.glfw.PRESS and taps.tap() else None
            w.glfw.set_mouse_button_callback(w.win, w._tapped)
            info = w.ctx.info
            say(dict(kind="machine", gpu=info.get("GL_RENDERER"), gl=info.get("GL_VERSION"), screen=list(host.screen), screens=len(infos), hidden=c["hidden"]))
            return w

        def make_pipeline(self, window, args, resolve_path):
            from ..render.compositor import _GpuTimer            # after the window, as Stage does: PyOpenGL would load another OpenGL first
            p = super().make_pipeline(window, args, resolve_path)
            host.pipe, host.timer = p, _GpuTimer()
            draw = p.render

            def render(*a, **k):
                host.timer.begin()
                try:
                    draw(*a, **k)
                finally:
                    host.timer.end()
            p.render = render
            say(dict(kind="machine", gpu_timer=host.timer.ok, lean=args._lean_profile.name))
            return p

    real = app.Engine

    def engine(*a, **k):
        host.engine = real(*a, **k)
        return host.engine
    app.Engine = engine
    host.speed, host.load = cpu_speed.CpuSpeed(every=0.9), machine.Load()
    args = ["--library", c["library"], "--state", c["state"], "--lean", "on", "--lean-preset", "venue11", "--port", "0", "--no-browser", "--no-midi", "--no-qr", "--no-vsync",
            "--test-tone", "110", "--session-log", "off", "--output-check", "off"]
    if c["hidden"]:
        args.append("--hidden")
    else:
        import glfw
        glfw.init()                                              # the projector when there is one, as --headless chooses
        n = app.pick_headless_monitor(app._glfw_infos(glfw))
        args += ["--monitor", str(n or 0)]
    code = app.run(app.parse_args(args), Backend())
    host.speed.close()
    say(dict(kind="end", why=director.why or ("error" if code else "asked")))
    out.close()
    return code


def _esc_down():
    if sys.platform != "win32":
        return False
    import ctypes
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)


if __name__ == "__main__":
    sys.exit(main())
