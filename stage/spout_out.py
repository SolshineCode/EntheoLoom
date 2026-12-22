"""Spout OUTPUT: Stage's own picture as a Spout sender, so other programs on this Windows PC can show it.

    control = SpoutControl(settings)            pure: the `spout_out` setting, the command, the live packet (the engine's)
    out = SpoutOutput(ctx, control)             render thread: the sender itself (the app's)
    if out.tick():                              once a frame: starts, stops and renames; True when a picture is wanted
        out.from_final(draw, drawn_size, size)  or from_texture / from_framebuffer / repeat

Off by default. What is sent is the PROGRAM picture (what the recorder gets: before projection mapping, without the key
list and the calibration aids) at the program size, or, with `picture: "mapped"`, what the main output window shows.
Both are taken after the compositor's output stage, so the master fader, BLACKOUT and the flash limiter are already in
them; while FREEZE holds the output nothing new is drawn and the last picture is sent again.

The picture stays on the graphics card: `sendTexture` copies our texture into a shared DirectX 11 texture through
NV_DX_interop2. Spout can fall back to a copy through system memory on cards that cannot share; that would cost a
readback every frame, so it is switched off here and such a card gets a clear message instead. `invert=True` stores the
top row first, as Spout programs expect (and as stage.sources.spout reads it).

Nothing here may stop or stall the show. The library is imported on a thread of its own, every failure becomes a status
and a later retry, and a receiver that keeps the shared texture locked (Spout then waits up to 67 ms for each frame) makes
the output pause for a few seconds, longer each time, instead of slowing the render loop.

Feedback: the name in use is kept here (`is_own_sender`); stage.sources neither lists nor receives it.
"""
import sys
import threading
import time

KEY = "spout_out"
DEFAULT_NAME = "EntheoLoom Stage"
NAME_MAX = 48                       # with a " 2" added it still fits another Stage's live source id
PICTURES = ("program", "mapped")
FIELDS = ("enabled", "name", "picture")
RETRY_S = 2.0                       # after a failure
SLOW_S = 0.030                      # a send that takes this long is waiting for a receiver
SLOW_N = 3                          # this many in a row: pause
PAUSE_S, PAUSE_MAX_S = 2.0, 30.0
FAIL_N = 3                          # refused sends in a row before the sender is made again
SAME_ASPECT = 0.01                  # shapes closer than this fill the frame, others keep their shape on black

_own_names = set()                  # the senders this program runs now


def is_own_sender(name):
    """True for a sender that is this Stage's own output: used as an input it would feed back into itself."""
    return name in _own_names


# ------------------------------------------------------------------ the setting (pure)
def clean_name(v):
    if not isinstance(v, str) or not v.strip():
        raise ValueError("the Spout name must not be empty")
    v = v.strip()
    if len(v) > NAME_MAX:
        raise ValueError(f"the Spout name is at most {NAME_MAX} characters")
    if not all(" " <= ch <= "~" for ch in v):
        raise ValueError("the Spout name can hold plain letters, digits, spaces and punctuation only")
    return v


def _bool(v):
    if not isinstance(v, bool):
        raise ValueError("enabled must be true or false")
    return v


def _picture(v):
    if v not in PICTURES:
        raise ValueError("picture must be program or mapped")
    return v


_CHECK = dict(enabled=_bool, name=clean_name, picture=_picture)


def defaults():
    return dict(enabled=False, name=DEFAULT_NAME, picture="program")


def clean_settings(v):
    """The saved setting, complete: a bad value falls back to its default (a hand edited file never stops the start)."""
    out = defaults()
    for k in FIELDS:
        if isinstance(v, dict) and k in v:
            try:
                out[k] = _CHECK[k](v[k])
            except (ValueError, TypeError):
                pass
    return out


def merge_settings(current, c):
    """current + the fields of a `spout_out` command. ValueError, and nothing changes, for any bad or unknown field."""
    out = clean_settings(current)
    keys = [k for k in c if k not in ("cmd", "g", "target", "adjust")]
    if not keys:
        raise ValueError("spout_out: nothing to set")
    for k in keys:
        if k not in _CHECK:
            raise ValueError(f"spout_out: unknown field {str(k)[:32]!r}")
        out[k] = _CHECK[k](c[k])
    return out


class SpoutControl:
    """The engine's door to the Spout output: the saved setting, overrides for this run (`--spout-out`,
    `--spout-name`), and what the sender reports. Works without a sender (then the state is just "off" or "waiting")."""

    def __init__(self, settings):
        self.settings = settings
        self.overrides = {}
        self.blocked = None                      # why this machine or mode may not send (Lean Mode), else None
        self.gen = 0                             # counts commands: a command is also "try again"
        self.status = dict(state="off", sent_as=None, size=None, message=None)
        self._cfg = clean_settings(settings.get(KEY))

    def config(self):
        return dict(self._cfg, **self.overrides)

    def override(self, **kw):
        """For this run only: the setting file is not changed. ValueError for a bad value."""
        self.overrides.update({k: _CHECK[k](v) for k, v in kw.items()})

    def command(self, c):
        """The `spout_out` command: {enabled?, name?, picture?}. Checked as a whole, saved, applied at the next frame."""
        new = merge_settings(self._cfg, c)
        if c.get("enabled") is True and self.blocked:
            raise ValueError(self.blocked)
        self.settings.update(**{KEY: new})
        self._cfg = new
        for k in FIELDS:
            if k in c:
                self.overrides.pop(k, None)      # said again by hand: the command line's value has had its turn
        self.gen += 1

    @property
    def wanted(self):
        return bool(self.config()["enabled"]) and not self.blocked

    def packet(self):
        cfg, st = self.config(), dict(self.status)
        if self.blocked:
            st = dict(state="unavailable", sent_as=None, size=None, message=self.blocked)
        elif not cfg["enabled"]:
            st = dict(state="off", sent_as=None, size=None, message=None)
        elif st["state"] == "off":
            st["state"] = "starting"
        return dict(cfg, **st)


# ------------------------------------------------------------------ helpers (pure)
def same_shape(a, b):
    """True when two sizes have (nearly) the same aspect ratio."""
    return abs(a[0] * b[1] - b[0] * a[1]) <= SAME_ASPECT * b[0] * a[1]


def fit(src, dst):
    """(x, y, w, h) of a picture of size src inside dst, whole and undistorted, centred."""
    if same_shape(src, dst):
        return 0, 0, dst[0], dst[1]
    k = min(dst[0] / src[0], dst[1] / src[1])
    w, h = max(1, min(dst[0], round(src[0] * k))), max(1, min(dst[1], round(src[1] * k)))
    return (dst[0] - w) // 2, (dst[1] - h) // 2, w, h


def free_name(name, taken):
    """`name`, or `name 2`, `name 3`... when another program already sends under it."""
    taken, n, out = set(taken), 1, name
    while out in taken:
        n += 1
        out = f"{name} {n}"
    return out


class Unavailable(Exception):
    """This computer cannot send at all; its text is the message to show."""


def load_library(platform=None):
    """(make sender, list the names in use). Raises Unavailable with a message a performer can act on."""
    if (platform or sys.platform) != "win32":
        raise Unavailable("Spout works on Windows only")
    try:
        import SpoutGL
        lister = SpoutGL.SpoutReceiver()
    except Exception as ex:                                  # not installed, or a DLL it needs is missing
        raise Unavailable("the Spout library could not be loaded: install it with pip install SpoutGL "
                          f"({type(ex).__name__})") from None
    return SpoutGL.SpoutSender, lister.getSenderList


# ------------------------------------------------------------------ the sender (render thread, GL)
class SpoutOutput:
    def __init__(self, ctx, control, load=load_library, clock=time.monotonic, timer=time.perf_counter, log=print,
                 background=True):
        self.ctx, self.control, self.log = ctx, control, log
        self._load, self._clock, self._timer, self._background = load, clock, timer, background
        self._lib = None                                     # (make sender, list names) once loaded
        self._box = None                                     # the loading thread's result
        self._snd = self._name = self._asked = None          # the sender, the name in use, the name it was made for
        self._own = None                                     # (size, texture, framebuffer) our pictures are drawn into
        self._last = None                                    # (picture kind, texture id, size) sent last: what a freeze repeats
        self._gen = control.gen
        self._dead = False                                   # unavailable: nothing more is tried until a command
        self._next = 0.0
        self._slow = self._failed = 0
        self._pause = PAUSE_S
        self._said = None
        self.sent = 0

    # ---- state
    def _status(self, state, message=None, size=None):
        self.control.status = dict(state=state, sent_as=self._name if state == "sending" else None,
                                   size=list(size) if size else None, message=message)
        said = (state, message, self._name if state == "sending" else None)
        if said != self._said and state not in ("starting",):
            if state == "sending":
                self.log(f"[stage] Spout output: sending as {self._name!r}")
            elif message:
                self.log(f"[stage] Spout output: {message}")
            elif state == "off" and self._said is not None:
                self.log("[stage] Spout output: off")
        if state != "starting":
            self._said = said

    @property
    def active(self):
        """Switched on and able to send (now or after a retry): the program is drawn for it even with no window up."""
        return self.control.wanted and not self._dead

    @property
    def picture(self):
        return self.control.config()["picture"]

    def tick(self):
        """Once a frame, before a picture is made for it. True: hand one over."""
        try:
            return self._tick()
        except Exception as ex:                              # nothing in here may cost the show a frame
            self._fail(ex)
            return False

    def _tick(self):
        c = self.control
        if c.gen != self._gen:                               # a command: also "try again now"
            self._gen, self._dead, self._next, self._pause = c.gen, False, 0.0, PAUSE_S
        if not c.wanted:
            if self._snd is not None or self._own is not None or c.status["state"] != "off":
                self._drop_sender()
                self._drop_picture()
                self._status("off")
            return False
        if self._dead or self._clock() < self._next:
            return False
        if self._snd is not None and self._asked != c.config()["name"]:
            self._drop_sender()
        if self._lib is None and not self._loaded():
            return False
        return True

    def _loaded(self):
        """Import the library off the render thread (it reads files). True once it is there."""
        if self._box is None:
            box = self._box = {}

            def work():
                try:
                    box["lib"] = self._load()
                except Unavailable as ex:
                    box["why"] = str(ex)
                except Exception as ex:
                    box["why"] = f"{type(ex).__name__}: {ex}"
            self._status("starting")
            if self._background:
                threading.Thread(target=work, daemon=True, name="stage-spout-load").start()
            else:
                work()
        if "lib" in self._box:
            self._lib, self._box = self._box["lib"], None
            return True
        if "why" in self._box:
            why, self._box = self._box["why"], None
            self._give_up(why)
        return False

    def _give_up(self, why):
        self._drop_sender()
        self._drop_picture()
        self._dead = True
        self._status("unavailable", why)

    def _fail(self, ex):
        self._drop_sender()
        self._next = self._clock() + RETRY_S
        text = " ".join(f"{type(ex).__name__}: {ex}".split())[:160]
        self._status("error", f"{text}; trying again")

    # ---- pictures: each draws nothing into the caller's targets and leaves the raw GL bindings as they were
    def from_final(self, draw, drawn, size=None):
        """The compositor's output stage again (`Compositor.final_output`), into our texture of `size`."""
        def make(size):
            tex, fbo = self._target(size)
            x, y, w, h = fit(drawn, size)
            if (w, h) != tuple(size):
                fbo.viewport = (0, 0) + tuple(size)
                fbo.clear(0.0, 0.0, 0.0, 1.0)
            fbo.viewport = (x, y, w, h)
            draw(fbo, (w, h))
            return tex.glo, size
        self._guarded("program", make, tuple(size or drawn))

    def from_texture(self, kind, glo, size):
        """A finished picture that already is a texture of its own (the program target of projection mapping)."""
        self._guarded(kind, lambda s: (glo, s), tuple(size))

    def from_framebuffer(self, kind, glo, drawn, size=None):
        """A copy of what a framebuffer (0: the window) shows now."""
        def make(size):
            from .sources.glutil import gl
            tex, fbo = self._target(size)
            x, y, w, h = fit(drawn, size)
            fbo.viewport = (0, 0) + tuple(size)
            fbo.clear(0.0, 0.0, 0.0, 1.0)
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, glo)
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, fbo.glo)
            gl.glBlitFramebuffer(0, 0, int(drawn[0]), int(drawn[1]), x, y, x + w, y + h, gl.GL_COLOR_BUFFER_BIT,
                                 gl.GL_NEAREST if (w, h) == tuple(drawn) else gl.GL_LINEAR)
            fbo.color_mask = (False, False, False, True)     # a window's alpha means nothing: always opaque
            try:
                fbo.clear(0.0, 0.0, 0.0, 1.0)
            finally:
                fbo.color_mask = (True, True, True, True)
            return tex.glo, size
        self._guarded(kind, make, tuple(size or drawn))

    def has(self, kind):
        """True when the last picture sent is of this kind and can be sent again."""
        return self._last is not None and self._last[0] == kind

    def repeat(self):
        """The last picture again (FREEZE, or a frame that could not be drawn)."""
        if self._last is not None:
            kind, glo, size = self._last
            self._guarded(kind, lambda s: (glo, s), size)

    def _target(self, size):
        size = (int(size[0]), int(size[1]))
        if self._own is None or self._own[0] != size:
            self._drop_picture()
            tex = self.ctx.texture(size, 4)
            try:
                self._own = (size, tex, self.ctx.framebuffer([tex]))
            except BaseException:
                tex.release()
                raise
        return self._own[1], self._own[2]

    def _guarded(self, kind, make, size):
        try:
            from .sources.glutil import restore_state, save_state
            saved = save_state()
            try:
                glo, size = make(size)
                self._last = (kind, glo, size)
                self._send(glo, size, saved[3])
            finally:
                restore_state(saved)
        except Unavailable as ex:
            self._give_up(str(ex))
        except Exception as ex:
            self._fail(ex)

    def _send(self, glo, size, host_fbo):
        first = self._snd is None
        if first:
            self._open()
        t0 = self._timer()
        ok = self._snd.sendTexture(glo, 0x0DE1, int(size[0]), int(size[1]), True, host_fbo)      # GL_TEXTURE_2D
        took = self._timer() - t0
        if first and not self._snd.isGLDXReady():
            raise Unavailable("this graphics card cannot share its pictures with other programs (OpenGL and DirectX "
                              "sharing is missing, or Stage runs on another card than Windows uses)")
        if not first and took >= SLOW_S:                     # (the first send opens DirectX: that is slow once)
            self._slow += 1
            if self._slow >= SLOW_N or self._pause > PAUSE_S:
                self._next, self._slow = self._clock() + self._pause, 0
                self._pause = min(self._pause * 2.0, PAUSE_MAX_S)
                self._status("error", "a program that receives the picture is holding it up; paused, trying again")
            return
        self._slow = 0
        if not ok:
            self._failed += 1
            if self._failed >= FAIL_N:
                self._failed = 0
                raise RuntimeError("Spout refused the picture")
            return
        self._failed, self._pause = 0, PAUSE_S
        self.sent += 1
        st = self.control.status
        if st["state"] != "sending" or st["size"] != list(size) or st["sent_as"] != self._name:
            self._status("sending", size=size)

    def _open(self):
        make, names = self._lib
        self._asked = self.control.config()["name"]
        name = free_name(self._asked, names())
        snd = make()
        snd.setAutoShare(False)                              # never through system memory
        snd.setSenderName(name)
        _own_names.add(name)                          # before it can be listed: never an input of this Stage
        self._snd, self._name = snd, name

    # ---- letting go
    def _drop_sender(self):
        snd, name = self._snd, self._name
        self._snd = self._name = self._asked = None
        self._slow = self._failed = 0
        if snd is not None:
            try:
                snd.releaseSender()
            except Exception:
                pass
        if name is not None:
            _own_names.discard(name)

    def _drop_picture(self):
        own, self._own, self._last = self._own, None, None
        for part in (own[2], own[1]) if own else ():
            try:
                part.release()
            except Exception:
                pass

    def close(self):
        self._drop_sender()
        self._drop_picture()
        self._dead = True
