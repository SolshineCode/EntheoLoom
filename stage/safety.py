"""Show-day safety net, the logic that needs no window: the blackout rule, the fallback loop and the health readout.

* `blackout_step`: the BLACKOUT rule (the panel's, now the engine's), as one pure function.
* `ClipProbe` and `substitute`: when a playing clip cannot be shown (its file is gone, or the clip cache reports it
  failed) the draw is rewritten to show the fallback clip instead, on the same layer with the same opacity, reveal
  and effects, and the clip is listed in `clip_issues` for the panel to badge.
* `Health`: frame-time statistics, built at most twice a second from the compositor's and the cache's `stats()`, plus
  the watchdog line when frames stay slow.

Nothing here touches GL or a device; the app and the engine call it.
"""
import math
import os
import threading
import time

DARK = 0.001                       # a master at or below this counts as dark (as in the panel)
OPS = ("toggle", "on", "off")
MAX_ISSUES = 8
EXISTS_TTL = 2.0                   # seconds a file check is reused
REASON_MAX = 80
LIVE_PREFIX = "live:"              # a live video input (stage.sources): not a library clip, no file, no path
GEN_PREFIX = "gen:"                # a generator (stage.effects.GENERATORS): no file, never broken
MODEL_PREFIX = "model:"            # a 3D model (stage.meshes): broken only when its .glb is gone
MAX_LIVE = 8                       # live sources listed in the health packet (a cache holds at most this many)


def safety_op(op):
    """The `op` of a blackout or freeze command, checked."""
    if not isinstance(op, str) or op not in OPS:
        raise ValueError("op must be toggle, on or off")
    return op


def blackout_step(stored, master, op, level=None):
    """The BLACKOUT rule. `stored` is the master level kept by the last blackout (None when there is none), `master`
    the level now (the fader's base value). Returns (new master or None for "leave it", new stored). `level` is what
    the master actually shows (drivers applied, before any blackout): a dark fader that a driver lights counts as lit,
    so the press blacks out and stores the fader's own value (0.0), which the next press restores.

    * a press on a lit master stores it and sets master to 0;
    * the next press, while master is still dark, restores the stored value;
    * a master moved by any other means in between never lights the wall: the engine keeps it dark and stores the new level,
      which the next press restores (engine._settle_blackout);
    * a press on a master that is dark already is a blackout too (what does not follow the master goes out: calibration aids, the
      pairing code). It stores 0.0, so the next press ends it and leaves the master at 0: a press never raises
      a dark master that has nothing stored, and never above the stored value.
    """
    lit = master > DARK or (level is not None and level > DARK and stored is None)
    if op == "toggle":
        if stored is not None and not lit:
            return stored, None
        if lit:
            return 0.0, master
        return None, 0.0
    if op == "on":
        if lit:
            return 0.0, master
        return None, 0.0 if stored is None else stored
    # off: restore only a blackout that is still in force
    if stored is not None and not lit:
        return stored, None
    return None, None


# ---------------------------------------------------------------------------------------------- the fallback loop
def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class ClipProbe:
    """Why a playing clip cannot be shown, from the cache's public `status` and `get` and the library path.

    `path_of(clip_id)` is the engine's clip path lookup (None when the library does not know the clip; `request(clip_id)`,
    the engine's rate-limited `request_path`, is then asked to look it up, because a replaced draw never reaches the
    compositor, which would have asked). A file check
    is reused for EXISTS_TTL seconds, so the loop does not touch the disk every frame."""

    def __init__(self, cache, path_of, exists=os.path.exists, now=time.monotonic, request=None, background=False,
                 models_dir=None):
        self.cache, self.path_of, self._exists, self._now, self._request = cache, path_of, exists, now, request
        self.models_dir = models_dir                   # 3D model clips: broken when their .glb is not there
        self._seen = {}
        self._failed = {}                    # clips that failed to decode and have not shown a frame since (M12)
        # background=True (the app): the file check runs on a worker thread, never on the render thread (a sleeping USB
        # or network drive can take seconds); until its first answer a path counts as there
        self._bg = bool(background)
        self._bg_lock = threading.Lock()
        self._bg_q, self._bg_pending, self._bg_thread = None, set(), None

    def _check(self, path):
        try:
            return bool(self._exists(path))
        except Exception:
            return False

    def _bg_work(self):
        while True:
            path = self._bg_q.get()
            ok = self._check(path)
            with self._bg_lock:
                if len(self._seen) > 256:
                    self._seen.clear()
                self._seen[path] = (self._now(), ok)
                self._bg_pending.discard(path)

    def _file_there(self, path):
        t = self._now()
        with self._bg_lock:
            hit = self._seen.get(path)
        if hit is not None and t - hit[0] < EXISTS_TTL:
            return hit[1]
        if self._bg:
            with self._bg_lock:
                if path not in self._bg_pending:
                    self._bg_pending.add(path)
                    if self._bg_thread is None:
                        import queue
                        self._bg_q = queue.Queue()
                        self._bg_thread = threading.Thread(target=self._bg_work, name="stage-clip-probe", daemon=True)
                        self._bg_thread.start()
                    self._bg_q.put(path)
            return hit[1] if hit is not None else True
        ok = self._check(path)
        if len(self._seen) > 256:
            self._seen.clear()
        self._seen[path] = (t, ok)
        return ok

    def _status(self, cid):
        try:
            return self.cache.status(cid)
        except Exception:
            return None

    def _live_reason(self, cid):
        """A live source (Spout sender, camera) has no file: it is fine while it is ready or has no frame yet (it is
        skipped like a clip that is still loading, never replaced), and an issue only when its status says failed."""
        st = self._status(cid)
        if st is None or getattr(st, "state", None) != "failed":
            return None
        try:
            self.cache.want(cid, None)                  # keeps the source's retry going while the fallback is shown
        except Exception:
            pass
        detail = " ".join(str(getattr(st, "detail", "") or "").split())
        err = " ".join(str(getattr(st, "error", "") or "").split())
        if cid.startswith(LIVE_PREFIX + "spout:") and detail in ("no such sender", "sender gone"):
            return "sender not found"
        if cid.startswith(LIVE_PREFIX + "camera:") and detail.startswith("camera lost"):
            return "camera lost"
        why = err or detail
        return ("live source failed: " + why)[:REASON_MAX + 20] if why else "live source failed"

    def reason(self, cid):
        """None when the clip is fine (or only still loading), else a short reason."""
        if isinstance(cid, str) and cid.startswith(GEN_PREFIX):
            fn = getattr(self, "gen_reason", None)      # an ISF generator can fail (set by the app: stage.isf_live)
            return fn(cid) if fn is not None else None  # any other is drawn by the compositor itself: nothing to lose
        if isinstance(cid, str) and cid.startswith(MODEL_PREFIX):
            if self.models_dir is None:
                return None
            from .meshes import path_of
            p = path_of(self.models_dir, cid)
            try:
                there = p is not None and self._file_there(str(p))     # cached, and on the probe's worker when background
            except Exception:
                there = True
            return None if there else "3D model file missing"
        if isinstance(cid, str) and cid.startswith(LIVE_PREFIX):
            return self._live_reason(cid)
        try:
            path = self.path_of(cid)
        except Exception:
            path = None
        if not path:
            if self._request is not None:              # the compositor would have asked; it never sees a replaced draw
                try:
                    self._request(cid)
                except Exception:
                    pass
            return "not in the library"
        if not self._file_there(path):
            return "file missing"
        st = self._status(cid)
        if st is not None and getattr(st, "state", None) == "failed":
            try:
                self.cache.want(cid, path)             # keeps the cache's retry timer running while the fallback is shown
            except Exception:
                pass
            if cid not in self._failed and len(self._failed) >= 256:
                self._failed.clear()
            err = " ".join(str(getattr(st, "error", "") or "").split())[:REASON_MAX]
            self._failed[cid] = err
            return "decode failed: " + err if err else "decode failed"
        if cid in self._failed:                        # it failed and the cache is trying it again: keep the fallback
            try:                                       # until it really delivers a frame (no black blink every retry)
                ready = self.cache.get(cid) is not None
            except Exception:
                ready = False
            if not ready:
                err = self._failed[cid]
                return "decode failed, retrying: " + err if err else "decode failed, retrying"
            del self._failed[cid]
        return None

    def fallback_frames(self, cid):
        """The fallback clip's frame count once it can be drawn, else None (it is asked for, so it will be soon)."""
        try:
            path = self.path_of(cid)
        except Exception:
            path = None
        if not path or not self._file_there(path):
            return None
        st = self._status(cid)
        if st is None or getattr(st, "state", None) == "failed":
            try:
                self.cache.want(cid, path)
            except Exception:
                pass
            return None
        try:
            if self.cache.get(cid) is None:
                return None
            n = int(st.frames)
        except Exception:
            return None
        return n if n > 0 else None


def substitute(plan, fallback_id, probe, max_issues=MAX_ISSUES):
    """(plan to render, clip issues). Draws of the live layers whose clip cannot be shown are rewritten to the fallback
    clip (clip_id, frames and the frame picked from the draw's position); everything else about the draw is kept. The
    given plan is never changed: layers and draws that change are copies. With no fallback, or one that cannot be shown
    either, the plan is returned as it is (those draws are skipped by the compositor, as before)."""
    layers = plan.get("layers") if isinstance(plan, dict) else None
    if not isinstance(layers, list):
        return plan, []
    issues, listed = [], set()
    new_layers, fb_frames, fb_known = None, None, False
    for li, layer in enumerate(layers):
        draws = layer.get("draws") if isinstance(layer, dict) else None
        if not isinstance(draws, list):
            continue
        new_draws = None
        for di, d in enumerate(draws):
            cid = d.get("clip_id") if isinstance(d, dict) else None
            if not isinstance(cid, str) or not cid:
                continue
            why = probe.reason(cid)
            if why is None:
                continue
            if cid not in listed and len(issues) < max_issues:
                listed.add(cid)
                name = d.get("name")
                issues.append(dict(clip_id=cid, name=name if isinstance(name, str) else "", reason=why))
            if not fallback_id or cid == fallback_id:
                continue
            if not fb_known:
                fb_frames, fb_known = probe.fallback_frames(fallback_id), True
            if not fb_frames:
                continue
            pos = d.get("position")
            pos = min(max(float(pos), 0.0), 1.0) if _finite(pos) else 0.0
            if new_draws is None:
                new_draws = list(draws)
            new_draws[di] = dict(d, clip_id=fallback_id, frames=fb_frames, frame=min(int(pos * fb_frames), fb_frames - 1))
        if new_draws is not None:
            if new_layers is None:
                new_layers = list(layers)
            new_layers[li] = dict(layer, draws=new_draws)
    if new_layers is None:
        return plan, issues
    return dict(plan, layers=new_layers), issues


# ---------------------------------------------------------------------------------------------- health and watchdog
HELD_BACK = 0.6             # the processor below this share of its nominal speed is being held back (stage.cpu_speed)


class Health:
    """Frame-time statistics over the last `window` frames and the packet the panel shows (`health`).

    `record(dt)` is cheap and runs every frame; `snapshot(comp_stats, cache_stats)` returns the cached packet and
    rebuilds it (calling the two stats functions) at most every EVERY seconds. The watchdog logs one `[stage]` line when
    the 95th percentile frame time stays above P95_LIMIT_MS for WATCH_S seconds, and again only after a recovery."""

    LATE_MS = 25.0
    P95_LIMIT_MS = 20.0
    WATCH_S = 5.0
    EVERY = 0.5
    MIN_SAMPLES = 20

    def __init__(self, now=time.monotonic, log=print, window=300, watchdog=True, cpu=None,
                 p95_limit_ms=None, late_ms=None, memory_watchdog=None):
        self._now, self._log, self._watch = now, log, bool(watchdog)
        self._cpu = cpu                              # a function: the processor's speed as a share of nominal, or None
        self._p95_limit = float(p95_limit_ms) if p95_limit_ms is not None and float(p95_limit_ms) > 0 else self.P95_LIMIT_MS
        if late_ms is not None and float(late_ms) > 0:
            self._late_ms = float(late_ms)
        elif p95_limit_ms is not None and float(p95_limit_ms) > self.P95_LIMIT_MS:
            self._late_ms = max(self.LATE_MS, round(self._p95_limit * 1.25, 1))
        else:
            self._late_ms = self.LATE_MS
        self._mem_dog = memory_watchdog
        self._ms = []
        self._cap = max(int(window), 2)
        self._late = 0
        self._t0 = now()
        self._built = None
        self._at = -math.inf
        self._over = None
        self._fired = False

    def record(self, dt):
        if not _finite(dt) or dt <= 0.0 or dt > 5.0:
            return
        ms = dt * 1000.0
        self._ms.append(ms)
        if len(self._ms) > self._cap:
            del self._ms[0]
        if ms > self._late_ms:
            self._late += 1

    def _p95(self):
        if not self._ms:
            return 0.0
        s = sorted(self._ms)
        return s[max(0, math.ceil(0.95 * len(s)) - 1)]

    @staticmethod
    def _stats(fn):
        try:
            out = fn()
            return out if isinstance(out, dict) else {}
        except Exception:
            return {}

    def snapshot(self, comp_stats, cache_stats):
        t = self._now()
        if self._built is not None and t - self._at < self.EVERY:
            return self._built
        comp, cache = self._stats(comp_stats), self._stats(cache_stats)
        live = cache.get("live_sources")
        live = [x for x in live if isinstance(x, dict)][:MAX_LIVE] if isinstance(live, list) else []
        fl = comp.get("flash_limit") if isinstance(comp.get("flash_limit"), dict) else {}
        p95 = self._p95()
        total = sum(self._ms)
        mb = 1048576.0
        num = lambda v: float(v) if _finite(v) else 0.0                      # noqa: E731
        self._built = dict(
            fps=round(1000.0 * len(self._ms) / total, 1) if total > 0 else 0.0,
            frame_ms_p95=round(p95, 1), late_frames=self._late,
            cache=dict(clips=int(num(cache.get("clips"))), loading=int(num(cache.get("loading"))),
                       failed=int(num(cache.get("failed"))), vram_mb=round(num(cache.get("bytes")) / mb, 1),
                       budget_mb=round(num(cache.get("budget")) / mb, 1)),
            flash_limit=dict(engaged=bool(fl.get("engaged", False)), engaged_s=round(num(fl.get("engaged_s")), 2)),
            uptime_s=round(max(0.0, t - self._t0), 1), live_sources=live)
        if self._mem_dog is not None:
            try:
                self._built["memory"] = self._mem_dog.sample()
            except Exception:
                pass
        isf = comp.get("isf") if isinstance(comp.get("isf"), dict) else {}
        if isf.get("issues"):                        # ISF shaders that are left out, by name (stage.render.isf_gl)
            self._built["isf_issues"] = isf["issues"]
        models = comp.get("models") if isinstance(comp.get("models"), dict) else {}
        flying = [dict(clip_id=str(f.get("clip_id")), at=round(num(f.get("at")), 4))
                  for f in (models.get("flying") or []) if isinstance(f, dict)][:8]
        if flying:                                   # only while a model is flown through: where in its segment the camera is
            self._built["flying"] = flying
        speed = self._speed()
        if speed is not None:                        # 0.35: a laptop holding its processor back (heat, power saving)
            self._built["cpu_speed"] = round(speed, 2)
            if speed < HELD_BACK:                    # the one place that says so: the panel and the agents read this
                self._built["cpu_held"] = True
        self._at = t
        self._dog(t, p95, speed)
        return self._built

    def _speed(self):
        if self._cpu is None:
            return None
        try:
            v = self._cpu()
            return float(v) if _finite(v) and v > 0 else None
        except Exception:
            return None

    def _dog(self, t, p95, speed=None):
        if not self._watch or len(self._ms) < self.MIN_SAMPLES:
            return
        if p95 > self._p95_limit:
            if self._over is None:
                self._over = t
            elif t - self._over >= self.WATCH_S and not self._fired:
                self._fired = True
                try:
                    head = f"[stage] frame time p95 is {p95:.0f} ms, above {self._p95_limit:.0f} ms for {t - self._over:.0f} s: "
                    if speed is not None and speed < HELD_BACK:
                        self._log(head + f"the processor is running at {100 * speed:.0f}% of its speed, so the computer is "
                                  "holding it back, which slows every part of the picture (heat: give it air, raise it off "
                                  "the table, lower the room's heat; power: plug it in and choose the best performance power mode)")
                    else:
                        self._log(head + "the picture may stutter (close other programs, check the graphics card and clip sizes; on a laptop, an output "
                                  "window on the built-in screen can be slow: put it on the projector with --monitor)")
                except Exception:
                    pass
        else:
            self._over, self._fired = None, False


class Guard:
    """What the frame loop calls: `plan()` before the compositor sees the plan, `frame()` once per frame. It writes
    `clip_issues` and `health` on the engine (read by its live packet) and never raises."""

    def __init__(self, engine, pipeline, health, probe):
        self.engine, self.pipeline, self.health, self.probe = engine, pipeline, health, probe

    def plan(self, plan):
        """The plan to draw: broken clips replaced by the fallback clip when one is set."""
        if self.probe is None:
            return plan
        try:
            shown, issues = substitute(plan, getattr(self.engine, "fallback_clip", None), self.probe)
            self.engine.clip_issues = issues
            return shown
        except Exception:
            return plan

    def _stats(self, owner):
        def fn():
            return getattr(self.pipeline, owner).stats()
        return fn

    def frame(self, dt, visible):
        """Record the frame time (only when something was drawn) and refresh the engine's health packet."""
        try:
            if visible:
                self.health.record(dt)
            self.engine.health = self.health.snapshot(self._stats("comp"), self._stats("cache"))
        except Exception:
            pass
