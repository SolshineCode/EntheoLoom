"""Offline (non-real-time) render for recorded demos: `entheoloom demo-pilot --offline`. Never used by a live show.

A real-time recording repeats a frame whenever the machine is late (the recorder keeps wall time). Offline, nothing
keeps wall time: a fixed-step clock (1/fps a frame) is the engine's clock, the beat clock's, the 3D models' and the
demo pilot's, and every frame is rendered and written exactly once, however long it takes. So the file is as smooth
on a slow laptop as on a fast one, and the same plan and seed give the same frames.

  clock     FixedStepClock: now() = t0 + frame / fps, computed from the frame count (no drift); step() moves one frame.
  frames    OfflineRender: engine.frame(1/fps) -> render that plan with the same step -> write -> step. advance(s)
            renders exactly the frames that cover s seconds of frame time. It is the pilot's `sleep`.
  model     the pilot asks the model inside its tick, between frames: no frame is rendered and the clock does not
            move while it waits, so a slow answer is never a stutter.
  clips     GLRenderer (the bake runner's set-up: a standalone GL context, Stage's ClipCache and Compositor, no window)
            loads every clip a plan draws completely before drawing it, so the frame the transport chose for that
            time is the frame drawn. A clip that cannot load stops the render; nothing is drawn clamped.
  safety    the output flash limiter is opt-in, as in a live show: --flash-limit turns it on for every frame (it steps
            in frame time); without it the engine's own rule decides, frame by frame.
  silent    frames go to ffmpeg as raw video with no audio input (-an). With --audio FILE the soundtrack drives the take
            and is muxed in afterwards (stage.offline_audio).

It is a separate command and never a switch on a running show. It refuses live output options (--headless, a
monitor, a host or port), refuses to start while a live Stage plays in the state folder, and opens no window, no
panel, no server and no sound capture (a soundtrack is a file, never a device). See OFFLINE_DESIGN.md."""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import demo_pilot as dp

T0 = 1000.0                        # the offline clock's start (any value: the engine only compares times)
MAX_FPS = 240
PREROLL = 1.0                      # seconds of frame time rendered (not written) after the clips are put in place
READY_TIMEOUT = 120.0              # wall seconds a clip may take to load completely before the render gives up
LIVE_OPTIONS = ("--headless", "--monitor", "--fullscreen", "--host", "--port", "--windowed", "--hidden", "--projector",
                "--output", "--outputs")


class OfflineError(RuntimeError):
    pass


def _tm_modes():
    from .tempomatch import MODES            # off, auto, half-double and the +vision forms
    return MODES


def _err(text):
    print(text, file=sys.stderr)


# ------------------------------------------------------------------------------------------------ the clock
class FixedStepClock:
    """A clock that only moves when told: one frame of 1/fps seconds per step(). Call it for the time."""

    def __init__(self, fps, t0=T0):
        try:
            f = float(fps)
        except (TypeError, ValueError):
            raise ValueError(f"bad frame rate {fps!r}") from None
        if not math.isfinite(f) or f <= 0 or f > MAX_FPS:
            raise ValueError(f"frame rate must be above 0 and at most {MAX_FPS}, not {fps!r}")
        self.fps, self.t0, self.frame = f, float(t0), 0

    @property
    def dt(self):
        return 1.0 / self.fps

    def __call__(self):
        return self.t0 + self.frame / self.fps

    now = __call__

    def step(self):
        self.frame += 1


# ------------------------------------------------------------------------------------------------ the frame loop
class OfflineRender:
    """Steps an engine on a FixedStepClock and writes every rendered frame once. `limit`: frames to write; after
    that the engine still keeps time (the pilot may still be finishing a tick) but nothing is rendered or written."""

    def __init__(self, engine, renderer, sink, clock, recording=True, limit=None):
        self.engine, self.renderer, self.sink, self.clock = engine, renderer, sink, clock
        self.recording, self.limit = bool(recording), (None if limit is None else int(limit))
        self.frames_rendered = self.frames_written = 0
        self._start, self._target = clock.frame, 0.0

    @property
    def done(self):
        return self.limit is not None and self.frames_written >= self.limit

    def frame(self):
        dt = self.clock.dt
        plan = self.engine.frame(dt)
        if not self.done:
            pic = self.renderer(plan, dt)
            self.frames_rendered += 1
            if self.recording:
                self.sink.write(pic)
                self.frames_written += 1
        self.clock.step()

    def advance(self, seconds):
        """Render the frames that bring frame time `seconds` further (the pilot's sleep). Exact over many calls."""
        try:
            s = float(seconds)
        except (TypeError, ValueError):
            return
        if math.isfinite(s) and s > 0:
            self._target += s
        want = int(round(self._target * self.clock.fps))
        while self.clock.frame - self._start < want:
            self.frame()

    def finish(self):
        """Render and write until `limit` frames are written (the take's full length)."""
        while self.limit is not None and not self.done:
            if not self.recording:
                raise OfflineError("finish() while not recording would never end")
            self.frame()


# ------------------------------------------------------------------------------------------------ the pilot, offline
def engine_post(engine):
    """What Stage's /api/cmd does: queue each command (applied on the next frame); True once queued."""
    def post(cmds):
        for c in cmds:
            try:
                engine.submit(c, source="demopilot", who=dict(via="offline"))   # automatic: protected clips play to their end
            except TypeError:
                engine.submit(c)
        return True
    return post


def library_ids(library):
    """{slug: id} of the clips in a stage.library.Library (as Stage's /api/library lists them)."""
    return {r.slug: r.id for r in library.search(limit=1_000_000)}


def drive_pilot(engine, library, render, clock, ask, required, extras, seconds, rng, log, layers=2,
                focus_opacity=dp.FOCUS_OPACITY, force_after=dp.FORCE_AFTER, settle=1.0, preroll=PREROLL, constrained=True,
                descriptions=None):
    """The demo pilot on an offline render: put the clips in place, pre-roll, warm the model, then record while the
    pilot ticks on frame time. Returns the pilot's Report."""
    pilot = dp.Pilot(required, extras, ask, engine_post(engine), live=engine.live, layers=layers, rng=rng, log=log,
                     sleep=render.advance, settle=settle, focus_opacity=focus_opacity, force_after=force_after,
                     clock=clock, ids=library_ids(library), constrained=constrained, descriptions=dict(descriptions or {}))
    missing = [c for c in pilot.library if c not in pilot.ids]
    if missing:
        raise OfflineError("the library does not list: " + ", ".join(missing))
    pilot.setup()
    render.advance(preroll)
    pilot.warm()
    render.recording = True
    ticks = len(pilot.library) + 3                 # as in real time: a few spare ticks before the pilot steps in
    rep = pilot.run(ticks, float(seconds) / ticks)
    render.finish()
    return rep


# ------------------------------------------------------------------------------------------------ GL
def _clip_ids(plan):
    from .app import clip_ids
    return clip_ids(plan)


def _has_models(plan):
    for layer in plan.get("layers") or ():
        for d in layer.get("draws") or ():
            if isinstance(d.get("clip_id"), str) and d["clip_id"].startswith("model:"):
                return True
    return False


def _make_gl(library_root, size):
    """The bake runner's offline set-up (stage.bake.runner.StageCompositorRenderer): no window."""
    import moderngl
    from loopkit import library as lk_lib
    from .decode.cache import ClipCache
    from .decode.loader import LoopLoader
    from .render.compositor import Compositor
    root = Path(library_root)
    paths = {}
    for c in lk_lib.scan(root).clips:
        paths[c.data["id"]] = str(root / c.rel_video)
    ctx = moderngl.create_standalone_context(require=330)
    loader = LoopLoader(max_workers=2)
    cache = ClipCache(ctx, loader)
    tex = ctx.texture(tuple(size), 4)
    fbo = ctx.framebuffer([tex])
    comp = Compositor(ctx, cache, tuple(size), resolve_path=paths.get, models_dir=root / "models", preview_rate=None,
                      flash_limit=False)
    return dict(ctx=ctx, cache=cache, comp=comp, fbo=fbo, tex=tex, loader=loader, paths=paths)


class GLRenderer:
    """Stage's own compositor on a standalone context. `parts` (tests) replaces the GL set-up."""

    ready_timeout = READY_TIMEOUT

    def __init__(self, library_root, size, clock, parts=None, flash_limit=False):
        self.flash_limit = flash_limit             # a bool, or a function asked every frame (the engine's rule)
        p = parts if parts is not None else _make_gl(library_root, size)
        self.ctx, self.cache, self.comp, self.fbo = p["ctx"], p["cache"], p["comp"], p["fbo"]
        self.tex, self.loader, self.paths = p.get("tex"), p.get("loader"), dict(p["paths"])
        models = getattr(self.comp, "_models", None)
        if models is not None:
            models._clock = clock                  # the 3D camera's glide follows frame time, not the wall clock
        if getattr(self.comp, "_text", None) is not None:
            self.comp._text.wait = True            # a text cell's letters are ready on the frame it starts

    def _wait_ready(self, ids):
        end = time.monotonic() + self.ready_timeout       # wall time bounds the wait; it never moves frame time
        while True:
            self.cache.service()
            waiting = []
            for cid in ids:
                st = self.cache.status(cid)
                if st is not None and st.state == "failed":
                    raise OfflineError(f"clip {cid} could not be loaded: {st.error}")
                if st is None or st.frames <= 0 or st.frames_ready < st.frames:
                    waiting.append(cid)
            if not waiting:
                return
            if time.monotonic() >= end:
                raise OfflineError(f"clip(s) {', '.join(waiting)} did not finish loading in {self.ready_timeout:g} s")
            time.sleep(0.002)

    def _wait_models(self, plan):
        if not _has_models(plan):
            return
        end = time.monotonic() + self.ready_timeout
        while (self.comp.stats().get("models") or {}).get("loading", 0):
            if time.monotonic() >= end:
                raise OfflineError("3D models did not finish loading")
            self.comp.render(plan, target=self.fbo, dt=0.0)   # as the bake runner: a probe that moves no time
            time.sleep(0.005)

    def __call__(self, plan, dt):
        ids = sorted(_clip_ids(plan))
        for cid in ids:
            if not self.paths.get(cid):
                raise OfflineError(f"clip {cid} has no file in the library")
        self.cache.pin(ids)
        for cid in ids:
            self.cache.want(cid, self.paths[cid])
        self._wait_ready(ids)
        self._wait_models(plan)
        on = self.flash_limit() if callable(self.flash_limit) else self.flash_limit
        self.comp.set_flash_limit(bool(on))
        self.comp.render(plan, target=self.fbo, dt=dt)
        w, h = self.fbo.size
        rgba = np.frombuffer(self.fbo.read(components=4), np.uint8).reshape(h, w, 4)[::-1]
        return np.ascontiguousarray(rgba[..., :3])

    def close(self):
        for part in (self.comp, self.fbo, self.tex, self.cache):
            try:
                if part is not None:
                    part.release()
            except Exception:
                pass
        if self.loader is not None:
            self.loader.close()
        if self.ctx is not None:
            self.ctx.release()


# ------------------------------------------------------------------------------------------------ the encoder
def encode_cmd(ffmpeg, out, size, fps):
    w, h = size
    return [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]


class FfmpegSink:
    """Raw RGB frames to ffmpeg's stdin, one write per frame."""

    def __init__(self, ffmpeg, out, size, fps, popen=subprocess.Popen):
        self.size, self.frames = tuple(size), 0
        self._errf = tempfile.TemporaryFile()
        self.proc = popen(encode_cmd(ffmpeg, out, size, fps), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=self._errf)

    def _why(self):
        try:
            self._errf.seek(0)
            return self._errf.read().decode("utf-8", "replace").strip()[-400:]
        except Exception:
            return ""

    def write(self, frame):
        a = np.asarray(frame, dtype=np.uint8)
        w, h = self.size
        if a.shape != (h, w, 3):
            raise OfflineError(f"frame of shape {a.shape}, expected {(h, w, 3)}")
        try:
            self.proc.stdin.write(np.ascontiguousarray(a).tobytes())
        except (BrokenPipeError, OSError) as ex:
            raise OfflineError(f"the encoder stopped ({ex}): {self._why()}") from None
        self.frames += 1

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        rc = self.proc.wait(timeout=600)
        why = self._why() if rc else ""
        try:
            self._errf.close()
        except Exception:
            pass
        if rc:
            raise OfflineError(f"the encoder failed (exit {rc}): {why}")


# ------------------------------------------------------------------------------------------------ the command
def live_stage(state):
    """The run note of a live Stage playing in this state folder, or None."""
    from entheoloom import cli
    run, live = cli._running(Path(state))
    return run if live else None


def parse_args(argv):
    ap = dp.build_parser()
    ap.prog = "entheoloom demo-pilot --offline"
    ap.allow_abbrev = False                    # an abbreviation must never sneak a live option past the check
    ap.add_argument("--fps", type=int, default=30, help="frames a second of the file (default 30)")
    ap.add_argument("--flash-limit", dest="flash_limit", action="store_true", default=False,
                    help="turn the output flash limiter on for the render (opt-in, as in a live show; default off)")
    ap.add_argument("--size", default="1280x720", help="picture size WxH (default 1280x720)")
    ap.add_argument("--state", default=None,
                    help="the state folder of a live Stage to check for (default: this project's); it is never written")
    g = ap.add_argument_group("soundtrack (music videos; see stage/offline_audio.py)")
    g.add_argument("--audio", default=None, metavar="FILE",
                   help="a soundtrack: analysed by Stage's own sound analysis in frame time, so drivers and effects react "
                        "as they do live, and muxed into the file sample-aligned to frame 0")
    g.add_argument("--bpm", type=float, default=None, help="tempo of the soundtrack (default: Stage's estimate from the file)")
    g.add_argument("--downbeat", type=float, default=None, metavar="SECONDS",
                   help="where the first downbeat (beat 0) is in the file (default: fitted to the file's onsets)")
    g.add_argument("--loop-audio-beats", type=int, default=None, metavar="N",
                   help="loop the file's first N beats to --seconds, with 5 ms crossfades at the seams")
    g.add_argument("--hero", default=None, metavar="CLIP",
                   help="a clip that opens the video, returns every --hero-every bars and closes it")
    g.add_argument("--hero-every", type=int, default=None, metavar="BARS", help="bars between hero returns (default 8)")
    g.add_argument("--hero-continue", dest="hero_continue", action="store_true", default=False,
                   help="hold the hero on the stable layer as a long clip: launched once, never restarted; each return "
                        "resumes it where it left off, so it plays through to its end")
    g.add_argument("--cut-bars", type=int, default=None, metavar="BARS", help="bars between cuts (default 4, a phrase)")
    g.add_argument("--reactive", choices=("rich", "mv", "off"), default=None,
                   help="the audio-reactive effect preset (default rich with --audio: kick punch and warp, snare split and "
                        "zoom blur, hat edge glow, mids and brightness to colour, loudness and onset density to trails and "
                        "kaleidoscope, beat-locked camera, restrained in breakdowns and big on drops; mv is the earlier "
                        "single kick pulse; off leaves the chain empty)")
    g.add_argument("--reactivity", type=float, default=None, metavar="0..2",
                   help="how strongly the rich preset moves: 0 still, 1.0 the intended look (default), 2 double. The chain is "
                        "uncapped by default; with the opt-in --flash-limit on, its brightness pulse is also held to a quarter "
                        "of full brightness and at most 3 a second. Nothing here turns --flash-limit on")
    g.add_argument("--lookahead", choices=("auto", "off"), default=None,
                   help="where the rich preset's kick, snare and hat hits come from (default auto: a whole-file schedule, "
                        "placed on the frame that holds each hit, sized against its own passage; off: the live analyser's "
                        "causal counters, a block late, as a live show hears)")
    g.add_argument("--kick-grid", dest="kick_grid", choices=("auto", "on", "off"), default=None,
                   help="how the lookahead finds kicks (default auto: when fewer than half of the detector's kicks sit on the "
                        "beat grid, as with a rolling bass under four-on-the-floor kicks, fit the grid to the audio, put a kick "
                        "on every beat that has one, snap them and fill a masked kick inside a steady bar; kicks the detector "
                        "already finds on the beat are left exactly as they were; on: always do the fit; off: never; see "
                        "stage/kickgrid.py)")
    g.add_argument("--footage-pulse", dest="footage_pulse", choices=("off", "subtle", "strong"), default=None,
                   help="a speed swell of the footage on each kick (default: see stage/offline_audio.py DEFAULT_FOOTAGE_PULSE): "
                        "+8 % (subtle) or +45 % (strong) at the kick, crossing zero half a beat later and ending at the same "
                        "amount below normal a beat on, so the clips' phase stays on the beat grid. Off leaves the footage on "
                        "the beat clock exactly, as before")
    g.add_argument("--footage-sync", dest="footage_sync", choices=("off", "on"), default=None,
                   help="plan every shot so the clip's own key moments (its beat map or vision events, else its motion) land on the "
                        "beats that matter: drops, phrase starts, bar lines (default off). Clips that fit a shot are preferred, "
                        "the best one is kept for the drop, and the effects follow the footage's moments. It replaces "
                        "--tempo-match for the planned clips; see stage/footagesync.py")
    g.add_argument("--tempo-match", dest="tempo_match", choices=_tm_modes(), default=None,
                   help="play each clip with a known tempo against the soundtrack's tempo (default off): auto folds the "
                        "ratio by powers of two into 0.7-1.4x so the clip's beats land on the music's beats and locks the "
                        "clip's motion peaks to the beat grid; half-double folds at most one octave. Clips with no "
                        "tempo reading keep their beats count (see stage/tempomatch.py)")
    ap.set_defaults(seconds=None)
    return ap.parse_args(argv)


def _size(text):
    try:
        w, h = (int(x) for x in str(text).lower().split("x"))
    except ValueError:
        raise OfflineError(f"--size must look like 1280x720, not {text!r}") from None
    if not (160 <= w <= 7680 and 90 <= h <= 4320) or w % 2 or h % 2:
        raise OfflineError(f"--size must be even and between 160x90 and 7680x4320, not {text!r}")
    return w, h


def main(argv, deps=None):
    """`entheoloom demo-pilot --offline ...` (the flag already taken off). 0 ok, 1 finished with problems, 2 refused."""
    argv = [str(a) for a in argv]
    live_opts = [a for a in argv if a.split("=", 1)[0] in LIVE_OPTIONS]
    if live_opts:
        _err(f"An offline render never drives a live output ({', '.join(live_opts)} is not allowed): it opens no "
             "window, projector or panel. Nothing was started.")
        return 2
    o = parse_args(argv)
    if o.lean == "on":
        _err("Lean Mode is a live-show mode; an offline render does not run in it. Nothing was started.")
        return 2
    if not o.no_audio:
        _err("An offline render never captures sound: it is silent unless you give it a soundtrack with --audio FILE. "
             "Leave out --with-audio. Nothing was started.")
        return 2
    music = [n for n, v in (("--bpm", o.bpm), ("--downbeat", o.downbeat), ("--loop-audio-beats", o.loop_audio_beats),
                            ("--hero", o.hero), ("--hero-every", o.hero_every), ("--cut-bars", o.cut_bars),
                            ("--reactive", o.reactive), ("--reactivity", o.reactivity), ("--lookahead", o.lookahead), ("--kick-grid", o.kick_grid), ("--footage-pulse", o.footage_pulse), ("--footage-sync", o.footage_sync), ("--tempo-match", o.tempo_match)) if v is not None]
    if music and not o.audio:
        _err(f"{', '.join(music)} need a soundtrack: add --audio FILE. Nothing was started.")
        return 2
    from entheoloom import cli
    state = Path(o.state) if o.state else cli.default_state()
    run = live_stage(state)
    if run:
        _err(f"A live Stage is playing (process {run.get('pid')}, state {state}). An offline render never runs beside a "
             "live show. Stop the show first (entheoloom stop). Nothing was started.")
        return 2
    if o.audio:
        from . import offline_audio
        return offline_audio.main(o, dict(deps or {}))
    if o.seconds is None:
        o.seconds = 120.0
    return _run(o, dict(deps or {}))



def _check_model(model):
    from . import localmodel as lm
    try:
        asker = dp.OllamaAsk(model)
        if not asker.plan.allowed:
            return None, asker.plan.reason
        if not lm.has_model(lm.local_models(), model):
            return None, f"The model {model} is not on this computer. {lm.SETUP_HINT}"
    except (OSError, ValueError) as ex:
        return None, f"Ollama is not answering on this computer ({ex}). Start it, or {lm.SETUP_HINT}"
    return asker, ""


def _run(o, deps):
    from entheoloom import cli
    from .engine import Engine
    from .library import Library
    library_root = Path(o.library) if o.library else cli.default_library()
    names = list(dict.fromkeys(o.clips + o.extra_clips))
    missing = [c for c in names if not (library_root / "clips" / c).is_dir()]
    if missing or not o.clips:
        _err(f"Not in the library {library_root}: {', '.join(missing) or '(no clips named)'}. List them with: entheoloom library")
        return 2
    if len(names) > o.layers * 8:
        _err(f"{len(names)} clips do not fit {o.layers} layers of 8 columns: use fewer clips or --layers")
        return 2
    try:
        size = _size(o.size)
        clock = FixedStepClock(o.fps)
    except (OfflineError, ValueError) as ex:
        _err(str(ex))
        return 2
    asker = deps.get("asker")
    if asker is None:
        asker, why = _check_model(dp.pilot_model(o))
        if asker is None:
            _err(why)
            return 2
    ffmpeg = deps.get("ffmpeg")
    if ffmpeg is None:
        from . import recorder as rec
        ffmpeg = rec.find_ffmpeg()
        if not ffmpeg:
            _err("ffmpeg was not found on the PATH: it is needed to write the recording")
            return 2
    out = Path(o.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".partial" + out.suffix)
    pick_log = Path(o.log) if o.log else out.with_suffix(".picks.jsonl")
    work = Path(tempfile.mkdtemp(prefix="entheoloom_offline_"))
    library = engine = renderer = sink = None
    seed = o.seed if o.seed is not None else time.time_ns()
    t_wall = time.monotonic()
    try:
        lines = open(pick_log, "w", encoding="utf-8")

        def log(line):
            import json
            lines.write(line + "\n")
            lines.flush()
            r = json.loads(line)
            if r.get("tick"):
                print(f"  tick {r['tick']}: {r.get('choice', '-')}{' (forced)' if r['forced'] else ''}"
                      f"{' [skipped]' if r['skipped'] else ''}")
        print(f"Offline render: {o.seconds:g} s at {clock.fps:g} fps, {size[0]}x{size[1]}, silent (no window, no panel)")
        library = Library(library_root)
        library.rescan()
        engine = Engine(library_root, work / "state", now=clock, library=library)
        engine.flash_limit = bool(o.flash_limit)                   # opt-in; this engine only, no setting is written
        renderer = (deps.get("renderer") or GLRenderer)(library_root, size, clock, flash_limit=engine.flash_limit_in_force)
        sink = (deps.get("sink") or FfmpegSink)(ffmpeg, part, size, clock.fps)
        render = OfflineRender(engine, renderer, sink, clock, recording=False, limit=int(round(o.seconds * clock.fps)))
        import random
        descs = {}
        if o.vision:                                   # as in the real-time path: described once, from the thumbnails
            from . import localmodel as lm
            describe = deps.get("descriptions") or (lambda: dp.clip_descriptions(
                library_root, names, o.vision_model or lm.DEFAULT_MODEL, getattr(asker, "plan", None)))
            descs = describe()
            print(f"Clip descriptions: {len(descs)} of {len(names)}")
        report = drive_pilot(engine, library, render, clock, asker, o.clips, o.extra_clips, o.seconds,
                             random.Random(seed), log, layers=o.layers, focus_opacity=o.focus_opacity,
                             force_after=o.force_after, constrained=o.constrained, descriptions=descs)
        lines.close()
        sink.close()
        sink = None
        if part.exists():
            os.replace(part, out)
    except Exception as ex:
        _err(f"offline render failed: {type(ex).__name__}: {ex}")
        if sink is not None:
            try:
                sink.close()
            except Exception:
                pass
        part.unlink(missing_ok=True)
        return 1
    finally:
        for fn in (getattr(renderer, "close", None), getattr(engine, "close", None), getattr(library, "close", None)):
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
        shutil.rmtree(work, ignore_errors=True)
    print(f"Rendered {render.frames_written} frames in {time.monotonic() - t_wall:.0f} s of wall time")
    problems = []
    try:
        (deps.get("finish") or dp.make_silent)(out, ffmpeg)       # belt and braces: the encoder had no audio input
    except RuntimeError as ex:
        problems.append(str(ex))
    stats = (deps.get("check") or dp.check_recording)(out, ffmpeg)
    print(f"Frames {stats['frames']} (leading black {stats['leading_black']}): {stats['pct']:.1f}% repeated, "
          f"longest freeze {stats['longest']} frames")
    why = dp.frame_verdict(stats, expected=int(round(o.seconds * clock.fps)), fps=clock.fps)    # main's black gates too
    if why:
        problems.append("frame check failed: " + why)
    if report.forced:
        print("Picked by the pilot, not the model: " + ", ".join(report.forced))
    if report.missing:
        problems.append("did not play: " + ", ".join(report.missing))
    print(f"Played {len(report.played)} of {len(report.required)} required clips. Wrote {out}")
    for p in problems:
        _err("FAILED: " + p)
    return 1 if problems else 0
