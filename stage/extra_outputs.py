"""Extra output windows (a second and third projector) on the render thread. GL and glfw; the decisions are in
stage.mapping.multiout (pure, tested without a window).

Each extra window is a glfw window created with `share=` the main window, so textures, buffers and programs are shared;
it has its own moderngl context (framebuffers and vertex arrays are per context) and its own OutputView
(stage.mapping.output_pass) that draws ITS output's surfaces from the main window's program texture. Per frame:

    main window: the compositor renders the program ONCE into the program texture (+ a fence), the main window draws
                 its output, the recorder and the monitors take the program picture, the preview, the help overlay
    each extra:  make its context current, wait on the fence (on the GPU), draw its output, its help overlay, swap
                 (swap interval 0: only the main window waits for vsync)
    main window: current again, swap (waits for vsync)

Freeze holds the program texture (the compositor is skipped), so every window keeps showing the same frozen picture;
blackout darkens the program, so it covers every window. Keys work in every window (same handlers as the main one);
H shows the key list in the window where it was pressed. An extra window ignores its close button (only the main
window's ends the program): remove it with `output_remove`.

A full screen extra window parks (iconified, not floating) when its display goes away and comes back, moved and
resized, when it returns; displays are assigned to windows jointly (multiout.parking_actions), so each window parks
on its own and two projectors of the same model each keep their own window.
"""

from .mapping import multiout as MO
from .mapping.output_pass import OutputView, delete_fence, wait_fence


def _infos(glfw):
    out = []
    for m in glfw.get_monitors():
        try:
            vm, (x, y), name = glfw.get_video_mode(m), glfw.get_monitor_pos(m), glfw.get_monitor_name(m)
            out.append((name.decode(errors="replace") if isinstance(name, bytes) else str(name), vm.size.width, vm.size.height, x, y))
        except Exception:
            pass
    return out


class Extra:
    """One open extra window: its glfw window object (stage.app.GlfwWindow), view, help painter and parking state."""

    def __init__(self, k, spec, gw, view, plan):
        self.k, self.spec, self.gw, self.view, self.plan = k, dict(spec), gw, view, plan
        self.painter = self.focus = None                      # the key list's and the focus chart's painters, made at first use
        self.parking = MO.Parking(plan.get("remembered"), spec.get("display") if spec.get("display") is not None else k,
                                  plan.get("parked")) if plan.get("fullscreen") else None
        self.path = "skip"
        self.size = (0, 0)


class GlfwOpener:
    """Opens and closes the real extra windows (the tests use a fake with the same two methods)."""

    def __init__(self, glfw, main, hidden=False, log=print):
        self.glfw, self.main, self.hidden, self.log = glfw, main, hidden, log

    def open(self, k, spec, plan, store, owner):
        import moderngl
        from .app import GlfwWindow
        g = self.glfw
        g.default_window_hints()
        g.window_hint(g.CONTEXT_VERSION_MAJOR, 3)
        g.window_hint(g.CONTEXT_VERSION_MINOR, 3)
        g.window_hint(g.OPENGL_PROFILE, g.OPENGL_CORE_PROFILE)
        g.window_hint(g.OPENGL_FORWARD_COMPAT, True)
        g.window_hint(g.AUTO_ICONIFY, False)
        g.window_hint(g.FOCUS_ON_SHOW, False)                 # opening a projector window never takes the panel's focus
        if self.hidden:
            g.window_hint(g.VISIBLE, False)
            g.window_hint(g.FOCUSED, False)
        if plan["fullscreen"]:
            g.window_hint(g.DECORATED, False)
            g.window_hint(g.FLOATING, True)
        w, h = plan["size"]
        win = g.create_window(int(w), int(h), f"Stage output {k + 1}", None, self.main.win)
        if not win:
            raise RuntimeError(f"could not open output window {k + 1}")
        ctx = view = None
        try:
            if plan.get("pos") is not None:
                g.set_window_pos(win, *plan["pos"])
            if plan.get("parked") and not self.hidden:
                g.set_window_attrib(win, g.FLOATING, False)
                g.iconify_window(win)
            g.make_context_current(win)
            g.swap_interval(0)                                 # only the main window waits for vsync
            ctx = moderngl.create_context()
            view = OutputView.for_window(ctx, store, owner, index=k, log=self.log)
            view.surf.later = True
            mode = dict(fullscreen=plan["fullscreen"], decorated=not plan["fullscreen"], floating=plan["fullscreen"])
            gw = GlfwWindow(g, win, ctx, ctx.info.get("GL_RENDERER", "?"), mode, None)
            gw.owns_glfw = False
            return gw, view
        except BaseException:
            if view is not None:
                view.release()
            g.destroy_window(win)
            raise
        finally:
            g.make_context_current(self.main.win)

    def close(self, x):
        g = self.glfw
        try:
            g.make_context_current(x.gw.win)
            for part in (x.view, x.painter, getattr(x, "focus", None)):
                if part is not None:
                    try:
                        part.release()
                    except Exception:
                        pass
        finally:
            try:
                x.gw.close()
            finally:
                g.make_context_current(self.main.win)


class ExtraOutputs:
    """The extra output windows: opened from the `outputs` setting, kept in step with it live (`tick`), drawn after
    the main window each frame (`frame`), parked and restored with their displays (`service`)."""

    def __init__(self, glfw, main, pipeline, control, opener=None, hidden=False, log=print, submit=None, deck_info=None,
                 rec=None, painter=None, on_monitors=None):
        self.glfw, self.main, self.pipeline, self.control = glfw, main, pipeline, control
        self.mo = pipeline.mapping
        self.store = self.mo.store
        self.hidden, self.log = hidden, log
        self.opener = opener or GlfwOpener(glfw, main, hidden, log)
        self.submit, self.deck_info, self.rec = submit, deck_info, rec
        self._painter = painter
        self.windows = {}
        self._rev = None
        self._check = False
        self._infos = _infos(glfw)
        if on_monitors is not None:
            on_monitors(lambda: setattr(self, "_check", True))
        control.live = True
        try:                                               # the main window never jumps onto an extra window's display
            main.taken = self.held_displays
        except Exception:
            pass

    def held_displays(self):
        """(name, w, h, x, y) of the displays the full screen extra windows sit on now (not parked)."""
        return {x.parking.remembered for x in self.windows.values()
                if x.parking is not None and x.parking.remembered and not x.parking.parked}

    @property
    def active(self):
        return bool(self.windows)

    def any_visible(self):
        for x in self.windows.values():
            try:
                fw, fh = x.gw.framebuffer_size()
            except Exception:
                continue
            if fw > 0 and fh > 0:
                return True
        return False

    # ---- the setting -> windows
    def tick(self):
        """Render thread, once a frame before drawing: open, close or reopen windows when the setting changed."""
        if self.control.rev != self._rev:
            self._rev = self.control.rev
            self.sync(self.control.config())
        self._report()

    def _reserved(self, infos):
        rem = getattr(self.main, "remembered", None)
        if rem and getattr(self.main, "mode", {}).get("fullscreen") and not getattr(self.main, "_parked", False):
            i = MO.find_remembered(infos, rem)
            return (i,) if i is not None else ()
        return ()

    def sync(self, cfg):
        specs = cfg[1:MO.MAX_WINDOWS]
        for k in sorted(self.windows):
            if k > len(specs) or self.windows[k].spec != specs[k - 1]:
                self._close(k)
        want = [k for k in range(1, len(specs) + 1) if k not in self.windows]
        if want:
            infos = _infos(self.glfw)                      # (self._infos stays the hot-plug baseline: service() diffs it)
            taken = {x.parking.remembered for x in self.windows.values() if x.parking and x.parking.remembered}
            reserved = set(self._reserved(infos)) | {i for i, info in enumerate(infos) if tuple(info) in taken}
            # plan only the windows to open: the open ones already hold their displays (in `reserved`)
            plans = MO.plan_extras([specs[k - 1] for k in want], infos, self.hidden, tuple(reserved), numbers=want)
            for k, plan in zip(want, plans):
                self._open(k, specs[k - 1], plan)
        self.mo.extra_outputs = sorted(self.windows)
        if not self.windows:
            self.store.detach_window(0)

    def _open(self, k, spec, plan):
        try:
            gw, view = self.opener.open(k, spec, plan, self.store, self.mo)
        except Exception as ex:
            self.log(f"[stage] output {k + 1} ({spec.get('name')}): could not open its window: {type(ex).__name__}: {ex}")
            return
        x = Extra(k, spec, gw, view, plan)
        if self.submit is not None and hasattr(gw, "on_key_commands"):
            gw.on_key_commands(self.submit, self.deck_info)
        if self.rec is not None and hasattr(gw, "on_record_key"):
            gw.on_record_key(self.rec)
        self.windows[k] = x
        self.store.attach_window(k, None, spec.get("name"))
        where = "parked until its display is connected" if plan.get("parked") else (
            f"full screen at {plan['pos'][0]},{plan['pos'][1]}" if plan.get("fullscreen") and plan.get("pos") else "windowed")
        self.log(f"[stage] output {k + 1} ({spec.get('name')}) opened: {where}")

    def _close(self, k):
        x = self.windows.pop(k, None)
        if x is None:
            return
        try:
            self.opener.close(x)
        except Exception as ex:
            self.log(f"[stage] closing output {k + 1}: {type(ex).__name__}: {ex}")
        self.store.detach_window(k)
        self.log(f"[stage] output {k + 1} closed")

    def _report(self):
        cfg = self.control.config()
        rows = []
        try:
            fw, fh = self.main.framebuffer_size()
        except Exception:
            fw, fh = 0, 0
        c0 = cfg[0]
        rows.append(dict(index=0, name=c0["name"], open=True, parked=bool(getattr(self.main, "_parked", False)),
                         size=[int(fw), int(fh)], display=c0.get("display"),
                         mode="fullscreen" if getattr(self.main, "mode", {}).get("fullscreen") else "windowed",
                         path=getattr(self.store, "render_mode", "direct")))
        for k in range(1, len(cfg)):
            x = self.windows.get(k)
            rows.append(dict(index=k, name=cfg[k]["name"], open=x is not None,
                             parked=bool(x and x.parking and x.parking.parked), size=list(x.size) if x else [0, 0],
                             display=cfg[k].get("display"), mode=cfg[k]["mode"], path=x.path if x else None))
        self.control.windows = rows

    # ---- drawing
    def frame(self, dt):
        """After the main window drew (and before it swaps): every extra window draws its output and swaps."""
        g = self.glfw
        fence = self.mo.take_fence()
        try:
            for k, x in list(self.windows.items()):
                try:
                    fw, fh = x.gw.framebuffer_size()
                    x.size = (int(fw), int(fh))
                    if fw <= 0 or fh <= 0:
                        x.path = "skip"
                        continue
                    g.make_context_current(x.gw.win)
                    wait_fence(fence)
                    x.path = x.view.draw(x.gw.ctx.screen, fw, fh, dt)
                    if x.gw.help.visible and not getattr(self.store, "dark", False):       # nothing is lit in a BLACKOUT
                        self._help(x, fw, fh)
                    chart = getattr(self.store, "focus", None)
                    if chart is not None and chart.kind(k) is not None and not getattr(self.store, "dark", False):
                        self._focus(x, fw, fh, chart)
                    if getattr(self.store, "dark", False):       # the last word, as in the main window
                        x.gw.ctx.screen.use()
                        x.gw.ctx.screen.clear(0.0, 0.0, 0.0, 1.0)
                    x.gw.swap()
                    self.store.attach_window(k, (fw, fh))
                except Exception as ex:
                    x.path = "error"
                    self.log(f"[stage] output {k + 1}: {type(ex).__name__}: {ex}")
        finally:
            g.make_context_current(self.main.win)
            delete_fence(fence)

    def _help(self, x, fw, fh):
        from . import overlay as overlay_mod
        from .keys import HELP_LINES
        if x.painter is None:
            x.painter = (self._painter or overlay_mod.OverlayPainter)(x.gw.ctx)
        x.painter.draw(fw, fh, tuple(HELP_LINES), lambda: overlay_mod.help_image(HELP_LINES))

    def _focus(self, x, fw, fh, chart):
        if x.focus is None:
            from .focuschart import FocusPainter
            x.focus = FocusPainter(x.gw.ctx, chart.charts)
        x.focus.draw(x.gw.ctx.screen, fw, fh, chart.kind(x.k))

    # ---- displays
    def service(self):
        """Hot-plug: each full screen extra window parks when its display goes, and returns when it comes back."""
        if not self._check:
            return
        self._check = False
        after = _infos(self.glfw)
        before, self._infos = self._infos, after
        fulls = [x for x in self.windows.values() if x.parking is not None]
        if not fulls:
            return
        acts = MO.parking_actions(before, after, [x.parking for x in fulls], self._reserved(before), self._reserved(after))
        g = self.glfw
        for x, (action, info) in zip(fulls, acts):
            if action == "none" or self.hidden:
                continue
            win = x.gw.win
            if action == "park":
                self.log(f"[stage] output {x.k + 1}: its display was unplugged: window parked")
                g.set_window_attrib(win, g.FLOATING, False)
                g.iconify_window(win)
            else:
                _name, w, h, px, py = info
                if action == "restore":
                    self.log(f"[stage] output {x.k + 1}: its display is back: window restored at {px},{py} {w}x{h}")
                    g.restore_window(win)
                    g.set_window_attrib(win, g.FLOATING, True)
                g.set_window_pos(win, px, py)
                g.set_window_size(win, w, h)

    def close(self):
        for k in sorted(self.windows, reverse=True):
            self._close(k)
        self.mo.extra_outputs = []
