"""Monitor thumbnails: small JPEGs of the output and preview for the browser panel.

What it is: `Monitor` draws a small copy of a finished frame (fitted inside a WIDTH x WIDTH box), copies it into a
fenced pixel buffer ring (stage.render.readback), collects the copy on a later frame once the GPU has finished it
(so the render thread never waits), and hands the pixels to a worker thread that encodes the JPEG. At most `rate`
refreshes per second per monitor. When the encoder is behind, a finished copy is dropped without being read.

What it is not: it does not decide what is drawn (the compositor gives it the final pass to run) and it never
blocks the render thread on encoding or on the GPU. All GL calls happen on the render thread inside `step` and
`release`.
"""
import io
import queue
import threading
import time

import numpy as np

from .readback import Readback

WIDTH, QUALITY, RATE = 480, 70, 8.0
MORE = dict(figures=(800, 78, 20.0))      # name -> its own width, quality and rate: a picture somebody works in
WATCH_S = 3.0                   # thumbnails are made only while someone asked for one in the last WATCH_S seconds


def fit(w, h, box=WIDTH):
    """Thumbnail size: the frame's aspect, fitted inside box x box, even numbers, at least 2 x 2."""
    w, h = max(int(w), 1), max(int(h), 1)
    s = box / float(max(w, h))
    return max(2, int(round(w * s / 2.0)) * 2), max(2, int(round(h * s / 2.0)) * 2)


class Monitor:
    def __init__(self, ctx, created, width=WIDTH, quality=QUALITY, rate=RATE, now=time.monotonic):
        self.ctx, self.created = ctx, created      # created: the compositor's GL object counter
        self.width, self.quality, self.period, self.now = width, quality, 1.0 / rate, now
        self._small = {}                           # name -> dict(size, tex, fbo, rb)
        self._last = {}
        self._latest = {}
        self._made = {}                            # name -> when the latest thumbnail left the GPU (self.now)
        self._asked = {}                           # name -> when a panel last fetched that thumbnail
        self._lock = threading.Lock()
        self._q = queue.Queue(maxsize=4)
        self.dropped = 0
        self.encoded = 0
        self._worker = threading.Thread(target=self._run, name="stage-monitor-jpeg", daemon=True)
        self._worker.start()

    def bytes_held(self):
        return sum(s["size"][0] * s["size"][1] * 4 + s["rb"].nbytes for s in self._small.values())

    def sizes(self):
        return {k: s["size"] for k, s in self._small.items()}

    def _target(self, name, w, h):
        size = fit(w, h, MORE[name][0] if name in MORE else self.width)
        s = self._small.get(name)
        if s is not None and s["size"] == size:
            return s
        tex = self.ctx.texture(size, 4)            # make the new objects first: a failure leaves the old ones intact
        try:
            fbo = self.ctx.framebuffer([tex])
            rb = Readback(self.ctx, self.created, size)
        except Exception:
            tex.release()
            raise
        self.created["monitor"] += 2
        if s is not None:
            self._small.pop(name, None)
            self._free(s)
        s = self._small[name] = dict(size=size, tex=tex, fbo=fbo, rb=rb)
        return s

    @staticmethod
    def _free(s):
        s["rb"].release()
        s["fbo"].release()
        s["tex"].release()

    def collect(self, name):
        """Render thread: hand finished copies of `name` to the encoder (never waits). step() does this too; call it
        on frames where nothing new is drawn for that monitor."""
        s = self._small.get(name)
        if s is not None:
            for size, data in s["rb"].poll(want=lambda tag: not self._q.full() or self._drop()):
                try:
                    self._q.put_nowait((name, data, size[0], size[1], self.now()))
                except queue.Full:
                    self.dropped += 1

    def step(self, name, w, h, draw, force=False):
        """Render thread, once per frame per monitor. draw(fbo) runs the final pass into the small target. force:
        capture now even inside the rate period (the caller already limits how often it draws this picture)."""
        self.collect(name)
        t = self.now()
        if t - self._asked.get(name, -1e9) > WATCH_S:  # nobody is looking: reading the GPU back would only cost frames
            return
        if not force and t - self._last.get(name, -1e9) < (1.0 / MORE[name][2] if name in MORE else self.period):
            return
        self._last[name] = t
        s = self._target(name, w, h)
        draw(s["fbo"])
        s["rb"].start(s["fbo"], s["size"])

    def _drop(self):
        self.dropped += 1
        return False

    def jpeg(self, name):
        """The latest thumbnail, or None. Each call also says "someone is watching": thumbnails are made for the next
        WATCH_S seconds (the first call after a quiet spell primes them and may return None or an old picture)."""
        with self._lock:
            self._asked[name] = self.now()
            return self._latest.get(name)

    def jpeg_at(self, name):
        """(the latest thumbnail, how many seconds ago its pixels left the GPU) or None; also says "someone is
        watching", as jpeg() does. For a caller that must not keep an old picture (the session log)."""
        with self._lock:
            t = self._asked[name] = self.now()
            data = self._latest.get(name)
            return (data, max(0.0, t - self._made.get(name, t))) if data is not None and name in self._made else None

    def _run(self):
        from PIL import Image
        while True:
            item = self._q.get()
            if item is None:
                return
            name, data, w, h, made = item
            try:
                a = np.frombuffer(data, np.uint8).reshape(h, w, 4)[::-1, :, :3]
                out = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(a)).save(out, "JPEG", quality=self.quality)
                with self._lock:
                    self._latest[name] = out.getvalue()
                    self._made[name] = made
                self.encoded += 1
            except Exception:                      # a bad frame must not kill the worker
                pass

    def release(self):
        try:
            self._q.put_nowait(None)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(None)
            except (queue.Empty, queue.Full):
                pass
        self._worker.join(timeout=1.0)
        for s in self._small.values():
            self._free(s)
        self._small.clear()
