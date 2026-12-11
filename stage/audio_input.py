"""The sound input a show listens to: the laptop's own playback (loopback), a capture input (a mixer's line-out, an
interface, a microphone), or nothing, chosen while the program runs.

`AudioInput` has the same `start` / `stop` / `taps` interface as `stage.audio.LoopbackSource` and feeds the same
`Analyzer`. It owns one `LoopbackSource` at a time (that class already restarts a failed capture with a backoff and
takes any capture function), and a switch replaces it on a worker thread, so the render thread never waits for a
device to close. `taps` is ONE list that outlives every switch and is shared with each source, so the recorder's tap
(which subscribes to `source.taps` once) keeps hearing whatever is selected.

What is not here: the Analyzer (stage.audio) and the settings file (stage.settings); the choice is handed back
through `on_change` and given at construction.
"""
import threading
import time

from . import audio as _audio

GRACE_S = 3.0                      # a capture that has not delivered a block yet still counts as ok for this long
NO_BLOCK_S = 3.0                   # ... and one that stopped delivering does not
DEVICE_TTL = 2.0                   # seconds the device list is reused
FRESH_WAIT = 0.25                  # seconds the render thread waits for a new device list after a miss
LOOPBACK = dict(name="loopback", kind="loopback")
NONE = dict(name="none", kind="none")


def _sc():
    return _audio._import_soundcard()                  # the one place that also routes its warnings to a counter


def _default_name(fn):
    try:
        return str(fn().name)
    except Exception:
        return None


def list_audio_devices(sc=None):
    """[{name, kind: "loopback" | "input", default}]: the outputs that can be captured in loopback, then the capture
    inputs. Empty when the sound library is unusable; one half failing leaves the other."""
    try:
        sc = sc or _sc()
    except Exception:
        return []
    rows = []
    try:
        default = _default_name(sc.default_speaker)
        rows += [dict(name=str(s.name), kind="loopback", default=str(s.name) == default) for s in sc.all_speakers()]
    except Exception:
        pass
    try:
        default = _default_name(sc.default_microphone)
        rows += [dict(name=str(m.name), kind="input", default=str(m.name) == default)
                 for m in sc.all_microphones(include_loopback=False)]
    except Exception:
        pass
    return rows


def make_input_capture(name, sc=None, frames=512):
    """A LoopbackSource capture function that records from the capture input called `name` (a case-insensitive part
    of its name is enough) until stopped. It raises RuntimeError when no input matches, which the source reports and
    retries."""
    def capture(device, stop, feed, sample_rate):
        s = sc or _sc()
        want = str(name).lower()
        mics = list(s.all_microphones(include_loopback=False))
        mic = next((m for m in mics if str(m.name).lower() == want), None) or next((m for m in mics if want in str(m.name).lower()), None)
        if mic is None:
            raise RuntimeError(f"no input matching {name!r}")
        ch = max(1, min(2, int(getattr(mic, "channels", 2) or 2)))
        with mic.recorder(samplerate=sample_rate, channels=ch, blocksize=frames) as rec:
            while not stop.is_set():
                feed(rec.record(numframes=frames))
    return capture


def _capture_for(kind, name):
    return make_input_capture(name) if kind == "input" else None


class AudioInput:
    def __init__(self, analyzer, choice=None, devices=None, capture_for=None, make_source=None, on_change=None, log=print,
                 backoff=(1.0, 10.0), now=time.monotonic, device_ttl=DEVICE_TTL, discontinuities=None):
        self.analyzer = analyzer
        self.taps = []                                     # shared with every source this object ever makes
        self._devices_fn = devices or list_audio_devices
        self._capture_for = capture_for or _capture_for
        self._make = make_source or self._make_source
        self._on_change, self._log, self._backoff, self._now = on_change, log, backoff, now
        self._ttl = float(device_ttl)
        self._lock = threading.Lock()
        self._switch_lock = threading.Lock()
        self._choice = dict(choice) if isinstance(choice, dict) and choice.get("kind") in ("loopback", "input", "none") else dict(LOOPBACK)
        self._gen, self._closed = 0, False
        self._src = None
        self._error, self._started, self._last_block = None, now(), None
        self._dev_cache, self._dev_at = [], -1e9
        self._disc = discontinuities or _audio.discontinuities     # fn() -> the capture glitches counted so far
        self._disc0 = self._count()
        self.taps.append(self._arrived)

    # ---- the interface the app and the recorder use
    def start(self):
        with self._lock:
            self._closed = False
            self._gen += 1
            gen, choice = self._gen, dict(self._choice)
            self._disc0 = self._count()
        self._switch(choice, gen)
        threading.Thread(target=self.devices, name="stage-audio-list", daemon=True).start()     # warm the list for the first switch

    def stop(self):
        with self._lock:
            self._closed = True
            self._gen += 1
        if self._switch_lock.acquire(timeout=3.0):
            try:
                old, self._src = self._src, None
            finally:
                self._switch_lock.release()
            if old is not None:
                old.stop()

    # ---- what is on offer and what is chosen
    def devices(self, stale_ok=False):
        """The sound inputs on offer. The list is reused for `device_ttl` seconds; with `stale_ok` a list of any age is
        used (the switch command runs on the render thread and must not wait for the sound system)."""
        t = self._now()
        with self._lock:
            if self._dev_at > -1e8 and (stale_ok or t - self._dev_at < self._ttl):
                return [dict(d) for d in self._dev_cache]
        try:
            rows = [dict(d) for d in self._devices_fn()]
        except Exception:
            rows = []
        with self._lock:
            self._dev_cache, self._dev_at = rows, t
        return [dict(d) for d in rows]

    def _fresh_devices(self, wait=FRESH_WAIT):
        """A new device list, asked for on a worker thread and waited for at most `wait` seconds (this runs on the render
        thread: the sound system can take seconds). Late answers still refresh the cache for the next try."""
        box = {}
        t = threading.Thread(target=lambda: box.setdefault("rows", self.devices()), name="stage-audio-list", daemon=True)
        t.start()
        t.join(wait)
        return box.get("rows") or self.devices(stale_ok=True)

    def _count(self):
        try:
            return int(self._disc())
        except Exception:
            return 0

    def state(self):
        """{name, kind, ok, error, discontinuities}. discontinuities: how often the device has dropped sound (the
        reader came too late, a few milliseconds each time) since this input was chosen; it only ever counts up, and
        a number that grows about once a second under load is normal for the small device buffer in use."""
        with self._lock:
            c, err, started, last = dict(self._choice), self._error, self._started, self._last_block
            disc0 = self._disc0
        t = self._now()
        if c["kind"] == "none":
            return dict(name=c["name"], kind="none", ok=True, error=None, discontinuities=0)
        disc = max(0, self._count() - disc0)
        fresh = last is not None and t - last < NO_BLOCK_S
        ok = err is None and (fresh or (last is None and t - started < GRACE_S))
        if not ok and err is None:          # the capture logs its failure once only: a second loss still says why
            err = f"no sound has arrived for {NO_BLOCK_S:g} s" if last is not None else "no sound has arrived yet"
        return dict(name=c["name"], kind=c["kind"], ok=bool(ok), error=err, discontinuities=disc)

    def resolve(self, device, kind=None):
        """The choice a name stands for, or ValueError. `loopback` is the default output, `none` is silence, any other
        name must be on the device list (a name on both lists is the input unless `kind` says loopback)."""
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a name, 'loopback' or 'none'")
        if kind is not None and kind not in ("loopback", "input", "none"):
            raise ValueError("kind must be loopback, input or none")
        name, low = device.strip(), device.strip().lower()
        if low == "loopback" and kind in (None, "loopback"):
            return dict(LOOPBACK)
        if low == "none" and kind in (None, "none"):
            return dict(NONE)
        def match(devs):
            return [d for d in devs if str(d["name"]).lower() == low and kind in (None, d["kind"])]
        rows = match(self.devices(stale_ok=True)) or match(self._fresh_devices())   # a miss looks again: it may just have been plugged in
        if not rows:
            raise ValueError(f"no sound input named {name[:60]!r}" + (f" of kind {kind}" if kind else ""))
        row = next((d for d in rows if d["kind"] == "input"), rows[0])
        return dict(name=row["name"], kind=row["kind"])

    def select(self, device, kind=None):
        """Switch the input. Returns the choice at once; the capture changes on a worker thread (a later call wins)."""
        choice = self.resolve(device, kind)
        with self._lock:
            if self._closed:
                raise ValueError("the sound input is not running")
            self._gen += 1
            gen = self._gen
            self._choice = dict(choice)
            self._error, self._started, self._last_block = None, self._now(), None
            self._disc0 = self._count()
        threading.Thread(target=self._switch, args=(dict(choice), gen), name="stage-audio-switch", daemon=True).start()
        if self._on_change is not None:
            try:
                self._on_change(dict(choice))
            except Exception:
                pass
        return dict(choice)

    # ---- internals
    def _arrived(self, block, t):
        self._last_block = self._now()
        if self._error is not None:
            self._error = None

    def _make_source(self, analyzer, device, capture, log, backoff):
        return _audio.LoopbackSource(analyzer, device=device, log=log, capture=capture, backoff=backoff)

    def _fail(self, gen, msg):
        with self._lock:
            if gen == self._gen:
                self._error = " ".join(str(msg).replace("[audio]", "").split())[:200] or "capture failed"

    def _switch(self, choice, gen):
        with self._switch_lock:
            if gen != self._gen:
                return
            old, self._src = self._src, None
            if old is not None:
                old.stop()                                 # may take up to 2 s: this is the worker, not the frame loop
            if gen != self._gen or choice["kind"] == "none":
                return
            device = None if choice["name"] == "loopback" else choice["name"] if choice["kind"] == "loopback" else None
            try:
                capture = self._capture_for(choice["kind"], choice["name"])
                src = self._make(self.analyzer, device, capture, lambda m, g=gen: self._fail(g, m), self._backoff)
                src.taps = self.taps
                src.start()
            except Exception as ex:
                self._fail(gen, f"{type(ex).__name__}: {ex}")
                return
            if gen != self._gen:
                src.stop()
                return
            self._src = src
