"""Stage lights: DMX fixtures over Art-Net or sACN that follow the picture and the music. Off by default.

`LightsControl` is the whole feature for the engine: the `lights` command, the live packet's `lights` key, the patch (kept
in settings.json under `lights`: it belongs to the venue, like the projection mapping, never to a show), and one thread
that works out the fixtures and sends them. The render thread only hands over references (`frame`) and a small colour
grid of the picture (`push_grid`, from stage.render.lightsample). With the output off and nobody looking at the preview
there is no thread, no socket and no GPU work.

    lights {op: "set", enabled?, protocol?, mode?, host?, broadcast?, port?, bind?, rate?, response?, priority?, master?}
           {op: "blackout", on?}                     the lights' own blackout (no `on`: toggle); never saved
           {op: "add", type, count?, <fixture fields>}   without an address the next free channels are taken
           {op: "edit", id, <fixture fields>} {op: "remove", id} {op: "undo"} {op: "redo"}      (undo: the patch only)
           {op: "input", enabled?, host?, port?, universe?, maps?}    a desk's Art-Net channels move Stage controls
"""
import copy
import socket
import threading
import time
import uuid

from . import patch as _p
from .inlet import ArtNetIn, merge_input

WATCH_S = 3.0                    # the preview is worked out while somebody asked for it this recently
UNDO = 30
SAVE_EVERY = 1.0                 # a dragged fader does not write the file on every step
OPS = ("set", "add", "edit", "remove", "undo", "redo", "input")
_EXTRA = ("cmd", "op", "g", "target", "adjust")


def interfaces():
    """This computer's own IPv4 addresses (asks this computer only; nothing is sent on a network)."""
    try:
        found = {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        found = set()
    return ["127.0.0.1"] + sorted(found - {"127.0.0.1"})


class LightsControl:
    def __init__(self, settings, submit=None, override=None, log=None, network=True, now=time.monotonic):
        """override: True / False switches the output for this run only (--lights). network=False: never opens a socket."""
        self.settings, self.submit, self.log, self._now = settings, submit, log or (lambda m: None), now
        self.network = network
        s = _p.clean_setting(settings.get("lights"))
        self._fixtures, self._input = s.pop("fixtures"), s.pop("input")
        self._cfg, self._override = s, override
        self._undo, self._redo = [], []
        self.blackout, self.rev = False, 1
        self._dirty_at = None
        self._lock = threading.Lock()                # the patch and settings, between the render, lights and HTTP threads
        self._watched = -1e9
        self._frame, self._grid = None, None
        self._thread, self._stop = None, threading.Event()
        self._tx, self._rx = None, None
        self._preview, self._error = [], None
        self._closed = False
        self._apply_input()
        self._wake()

    # ---- state
    def on(self):
        return self._cfg["enabled"] if self._override is None else self._override

    @property
    def active(self):
        """Something needs the lights worked out: the output is on, or the preview is being looked at."""
        return not self._closed and (self.on() or self._now() - self._watched < WATCH_S)

    def wants_picture(self):
        return self.active and any(f["follow"] == "picture" for f in self._fixtures)

    @property
    def rate(self):
        return self._cfg["rate"]

    # ---- render thread
    def frame(self, signals, master, dark, frozen, limit):
        """Once per frame: references only."""
        self._frame = (signals, master, dark, frozen, limit)
        if self._dirty_at is not None and self._now() - self._dirty_at >= SAVE_EVERY:
            self._save()

    def push_grid(self, grid):
        """The picture's colours, linear light, (GRID[1], GRID[0], 3), top row first."""
        self._grid = grid

    def command(self, c):
        op, a = c.get("op"), {k: v for k, v in c.items() if k not in _EXTRA}
        if op == "blackout":
            on = a.get("on", not self.blackout)
            if not isinstance(on, bool):
                raise ValueError("lights: on is true or false")
            self.blackout = on
            return
        if op not in OPS:
            raise ValueError("lights: op is blackout, " + ", ".join(OPS))
        try:
            with self._lock:
                getattr(self, "_op_" + op)(a)
                self.rev += 1
        except ValueError as ex:
            raise ValueError(f"lights: {ex}") from None
        if self._dirty_at is None:
            self._dirty_at = self._now()
        if op == "input":
            self._apply_input()
        self._wake()

    def _op_set(self, a):
        if not a:
            raise ValueError("nothing to set")
        new = _p.merge_config(self._cfg, a)
        if new["protocol"] != self._cfg["protocol"]:
            _p.check(self._fixtures, new["protocol"])
        if new["protocol"] == "sacn" and not new["cid"]:
            new["cid"] = uuid.uuid4().hex                      # this Stage's sender id, kept from now on
        if "enabled" in a:
            self._override = None
        self._cfg = new

    def _patched(self, new):
        _p.check(new, self._cfg["protocol"])
        self._undo = (self._undo + [self._fixtures])[-UNDO:]
        self._redo = []
        self._fixtures = new

    def _op_add(self, a):
        n = a.pop("count", 1)
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 32:
            raise ValueError("count is 1 to 32")
        a.pop("id", None)
        new, placed = list(self._fixtures), "address" in a
        first = max([f["id"] for f in new], default=0) + 1
        for i in range(n):
            f = _p.clean_fixture(dict(a, id=first + i))
            unknown = set(a) - set(f)
            if unknown:
                raise ValueError(f"unknown field {sorted(unknown)[0][:32]!r} for this fixture")
            if n > 1:
                f["name"] = f"{f['name'][:36]} {i + 1}"
                if "area" not in a and not _p.pixel_count(f):          # side by side across the picture
                    f["area"] = [round(i / n, 4), 0.0, round((i + 1) / n, 4), 1.0]
            if not placed:
                f["universe"], f["address"] = _p.next_free(new, _p.channel_count(f), f["universe"])
            elif i:
                u, at, length = _p.spans(new[-1])[-1]
                f["universe"], f["address"] = u, min(at + length, 512)
            new.append(f)
        self._patched(new)

    def _index(self, a):
        for i, f in enumerate(self._fixtures):
            if f["id"] == a.get("id") and not isinstance(a.get("id"), bool):
                return i
        raise ValueError("no such fixture")

    def _op_edit(self, a):
        i = self._index(a)
        f = _p.clean_fixture(dict(self._fixtures[i], **a))
        unknown = set(a) - set(f)
        if unknown:
            raise ValueError(f"unknown field {sorted(unknown)[0][:32]!r} for this fixture")
        self._patched(self._fixtures[:i] + [f] + self._fixtures[i + 1:])

    def _op_remove(self, a):
        i = self._index(a)
        self._patched(self._fixtures[:i] + self._fixtures[i + 1:])

    def _step_history(self, back, forth, what):
        if not getattr(self, back):
            raise ValueError(f"nothing to {what}")
        new = getattr(self, back)[-1]
        _p.check(new, self._cfg["protocol"])
        setattr(self, forth, getattr(self, forth) + [self._fixtures])
        setattr(self, back, getattr(self, back)[:-1])
        self._fixtures = new

    def _op_undo(self, a):
        self._step_history("_undo", "_redo", "undo")

    def _op_redo(self, a):
        self._step_history("_redo", "_undo", "redo")

    def _op_input(self, a):
        if not a:
            raise ValueError("nothing to set")
        self._input = merge_input(self._input, a)

    def _apply_input(self):
        if self._rx is not None:
            self._rx.stop()
            self._rx = None
        if self._input["enabled"] and self.network and self.submit is not None and not self._closed:
            self._rx = ArtNetIn(self.submit, copy.deepcopy(self._input))
            if self._rx.start():
                self.log(f"[stage] Art-Net input on {self._input['host']}, universe {self._input['universe']}")
            else:
                self.log(f"[stage] Art-Net input: {self._rx.error}")

    def _save(self):
        self._dirty_at = None
        with self._lock:
            d = dict(self._cfg, fixtures=self._fixtures, input=self._input)
        self.settings.update(lights=d)

    # ---- any thread
    def watch(self):
        """Somebody looks at the preview: work it out for the next few seconds."""
        self._watched = self._now()
        self._wake()

    def preview(self):
        return dict(fixtures=self._preview, blackout=self.blackout, stage_dark=bool(self._frame and self._frame[2]))

    def api(self):
        with self._lock:
            return copy.deepcopy(dict(
                rev=self.rev, config={k: v for k, v in self._cfg.items() if k != "cid"},
                fixtures=[dict(f, spans=_p.spans(f)) for f in self._fixtures], input=self._input,
                types=[[k, v[0]] for k, v in _p.TYPES.items()], undo=len(self._undo), redo=len(self._redo)))

    def packet(self):
        """The live packet's `lights` key."""
        c, tx, rx = self._cfg, self._tx, self._rx
        idle = dict(listening=False, received=0, dropped=0, source=None, error=None)
        return dict(on=self.on(), protocol=c["protocol"], mode=c["mode"], host=c["host"], master=c["master"],
                    blackout=self.blackout, fixtures=len(self._fixtures), rev=self.rev, sent=tx.sent if tx else 0,
                    error=self._error or (tx.error if tx else None),
                    input=dict(enabled=self._input["enabled"], **(rx.state() if rx else idle)))

    # ---- the lights thread
    def _wake(self):
        with self._lock:
            if self._thread is not None or not self.active:
                return
            self._thread = threading.Thread(target=self._run, name="stage-lights", daemon=True)
            self._thread.start()

    def _run(self):
        from .look import Look                                     # numpy only when the lights are used
        from .sender import Sender
        tx = Sender()
        if self._tx is not None:
            tx.sent = self._tx.sent
        self._tx = tx
        look, patched = Look([]), None
        last = nxt = time.perf_counter()
        while True:
            with self._lock:
                cfg, fixtures, active = self._cfg, self._fixtures, self.active
            if self._stop.is_set() or not active:
                tx.close()                                         # blackout frames
                with self._lock:
                    if self._stop.is_set() or not self.active:     # decided under the lock, so _wake never misses it
                        self._thread = None
                        return
                continue
            t = time.perf_counter()
            try:
                if fixtures is not patched:                        # an edit of the patch, not a moved fader
                    old, look, patched = look, Look(fixtures), fixtures
                    look.carry_over(old)
                sig, master, dark, frozen, limit = self._frame or ({}, 0.0, False, False, False)
                ch = look.step(min(t - last, 0.25), self._grid, sig, master, dark or self.blackout, frozen, limit,
                               cfg["master"], cfg["response"])
                self._preview = look.preview(ch)
                if self.on() and self.network:
                    tx.send(cfg, ch, t)
                else:
                    tx.close()
                self._error = None
            except Exception as ex:                                # one bad tick never ends the lights
                self._error = f"{type(ex).__name__}: {ex}"[:120]
            last, period = t, 1.0 / cfg["rate"]
            nxt = max(nxt + period, t)
            time.sleep(max(0.0, min(nxt - time.perf_counter(), period)))

    def close(self):
        """Blackout frames, the sockets and the thread gone, the patch saved."""
        self._closed = True
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(1.5)
        if self._rx is not None:
            self._rx.stop()
            self._rx = None
        if self._dirty_at is not None:
            self._save()
