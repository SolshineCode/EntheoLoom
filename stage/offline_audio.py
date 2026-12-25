"""Audio-driven offline render for music videos: `entheoloom demo-pilot --offline --audio SONG ...`. Never used live.

The plain offline render (stage.offline) is silent. With `--audio FILE` the soundtrack drives the take the way a live
show's sound input drives Stage, and the finished file carries that soundtrack:

  analysis  the file is decoded (48 kHz) and handed to Stage's own `stage.audio.Analyzer`, the class the live sound
            input feeds, in the live input's 512-sample blocks. A block is handed over when frame time passes the
            moment its last sample would have been captured, and the Analyzer's clock reads that moment while it takes
            the block, then frame time while the engine reads its features. So every frame's level, bands, flux, kick,
            snare and hat counters, pulses and tempo suggestion are exactly what a live show would have seen at that
            moment (a test compares them with stage.audio.LoopbackSource fed the same samples). Drivers, effects and
            reactive controls then respond as they do live; nothing here imitates a reaction.
  grid      tempo is --bpm, else the Analyzer's own tempo estimate over the whole file (its most confident reading;
            above about 160 BPM it may read half the tempo, so give --bpm). Beat 0 is the file's first downbeat:
            --downbeat SECONDS, else the beat phase that best fits the file's onsets (kick 1, snare 0.6, hat 0.3, within
            35 ms, onsets taken 15 ms before the block that counted them), placed on the first beat at or after the
            first onset. The engine's beat clock is reset one bar before the downbeat (so the opening frames already
            have the right bar phase) and again exactly on it, each reset placed at its exact time inside the frame,
            so the engine's beat is 0.0 on the downbeat and (t - downbeat) * bpm / 60 after it.
  cuts      a cut every --cut-bars bars (default 4: a phrase) from the downbeat. Each launch is sent a beat early with
            unit "bar", so the transport's own quantization fires it on the first frame at or after the bar line. The
            layer's transition is a cut.
  hero      --hero CLIP opens the take (on screen from frame 0), relaunches on the downbeat, returns every
            --hero-every bars (a whole number of cuts) and takes the last cut, so it also closes the video. The other
            cuts are the demo pilot's picks (stage.demo_pilot.Pilot: the local model, constrained to the menu by
            default, with the pilot's coverage rule); a pick of "do nothing" or a skipped answer still cuts, to the
            first required clip not yet shown (logged as forced). Clips go on one layer, so each launch is a clean cut.
            --hero-continue holds the hero instead as a long clip on the stable layer above the cuts (layer 1; the
            cut layer is hidden while it shows): launched once at its own frame rate (free, so the downbeat's resync cannot move it), protected,
            never relaunched. A return shows it (opacity and speed 1) on the bar; between returns it is hidden and
            paused, so each return resumes on the frame it left and across its returns it plays through to its end.
  loop      --loop-audio-beats N repeats the file's first N beats (at the grid's tempo) up to --seconds; at each seam
            the previous copy's own continuation fades out under the next copy's head over LOOP_XFADE (5 ms, equal
            power), so the timing stays exact and nothing clicks. Without it a short file is padded with silence.
  lookahead the rich preset's hits (kick, snare, hat) come from a whole-file schedule (stage/lookahead.py: exact onset times,
            strength against the local passage, off-grid kicks weighted down) instead of the live analyser's causal counters,
            so an effect lands on the frame that holds the hit and never trails it. --lookahead off hears the song the way a
            live show would.
  kick-grid --kick-grid auto (default) refines the lookahead's kicks for four-on-the-floor music under a rolling bass, only
            when under half the detector's kicks sit on the grid (on forces it, off never; stage/kickgrid.py): the grid is fitted to the audio, every beat with a low thump AND a click is a kick snapped
            exactly on the grid, a masked kick in a steady bar is filled; off-beat hits stay as detected.
            off keeps the detector's own kicks.
  footage   --footage-pulse off|subtle|strong: the clips' own playback speed swells on each kick (+8 % / +45 % at the kick,
            back through 0 after half a beat, the same below normal at the end of the beat: zero net displacement, so every
            clip stays on its beat-clock phase). It only follows kicks the schedule trusts (stage/reactivity.py rx.pulse).
  sync      --footage-sync on (default off): every shot is planned from the clip's own key moments (stage/footagesync.py), so
            they land on drops, phrase starts and bar lines; a cut that would fall on a drop comes half a cut earlier, clips
            that fit the shot are preferred, the best one is kept for the drop, and the effects follow the footage's moments.
  reactive  --reactive rich (the default with --audio; stage/reactivity.py describes it, --reactivity 0..2 scales it) is a
            multi-band, section-aware chain. --reactive mv, the earlier preset, adds a composition effect chain driven by Stage's own drivers:
            kick -> zoom pulse (2^0.12, about 9 %) and brightness (+12 %), decaying over a quarter beat; the hat -> a
            small zoom tick (about 2 %) and an RGB split (0.2), decaying over an eighth of a beat (short tails keep
            the picture's movement on the onsets); the mid band -> a hue
            shift of at most 0.08; the low band -> trails (feedback) up to 0.29. (Trails follow the low band, not the
            high one: feedback smears motion, so tying it to the hats would damp the picture exactly when the music
            is busiest.) No strobe, no invert, no new rendering. --reactive off leaves the chain empty.
  tempo     --tempo-match auto|half-double (default off) folds each clip's own tempo (the sidecar's beats / fps / frames)
            against --bpm by powers of two into 0.7 to 1.4x and starts it so a motion peak (loopkit.tempo) lands on the
            beat grid; see stage/tempomatch.py. Off leaves every clip on its beats count, as before.
  limiter   the output flash limiter is opt-in, as in a live show (--flash-limit turns it on for the render); the
            renderer asks the engine's own rule every frame. Nothing in the music-video path turns it on.
  sound     the soundtrack (16-bit, exactly frames / fps long) is muxed into the MP4 as AAC with the video copied;
            sample 0 is frame 0's moment.

Afterwards the file is measured by stage.avsync (reactivity and beat sync, printed and saved beside the file)."""
import json
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import demo_pilot as dp
from .audio import COUNTER_KEYS, Analyzer
from .clock import Clock
from .offline import PREROLL, OfflineError, engine_post, library_ids

SR = 48000
DEFAULT_FOOTAGE_PULSE = "off"       # decided by measurement: see README "Footage pulse"
BLOCK = 512                       # the live input's block (stage.audio._default_capture)
LOOP_XFADE = 0.005                # seconds of crossfade at each loop seam
ONSET_LATENCY = 0.015             # an onset is counted about this long after it happens (stage.audio's measurement)
PHASE_TOL = 0.035                 # seconds: an onset this close to a beat counts for the phase fit
LEAD_MARGIN = 0.5                 # seconds of pre-roll before the lead-in reset
BEATS_PER_BAR = 4
ONSET_WEIGHTS = {"kick": 1.0, "snare": 0.6, "hat": 0.3}
KEEP = ("level", "low", "mid", "high", "flux", "kick", "snare", "hat", "kick_n", "snare_n", "hat_n", "onset_n", "silence")
RX_KEEP = ("rx.kick", "rx.snare", "rx.hat", "rx.bass", "rx.mid", "rx.centroid", "rx.energy", "rx.density", "rx.beat", "rx.roll",
           "rx.accent", "rx.phrase", "rx.flash", "rx.drop", "rx.build", "rx.gain")


# ------------------------------------------------------------------------------------------------ the soundtrack
def decode_audio(path, ffmpeg, sr=SR, run=subprocess.run):
    """(n, 2) float32 samples of a file's first audio stream at `sr`, from 16-bit (so they are what the WAV holds)."""
    r = run([str(ffmpeg), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "2", "-ar", str(sr), "-f", "s16le",
             "-"], capture_output=True)
    if r.returncode != 0 or not r.stdout:
        why = (r.stderr or b"").decode("utf-8", "replace").strip()[-300:]
        raise OfflineError(f"could not read the soundtrack {path}: {why or 'no audio stream'}")
    return (np.frombuffer(r.stdout, np.int16).reshape(-1, 2).astype(np.float32) / 32768.0)


def quantize16(x):
    """The samples as a 16-bit file holds them (so the analysis sees exactly the muxed sound)."""
    q = np.clip(np.round(np.asarray(x, np.float64) * 32768.0), -32768, 32767)
    return (q / 32768.0).astype(np.float32)


def _fade_in(n):
    return np.sin(np.linspace(0.0, np.pi / 2, n)) if n > 0 else np.zeros(0)


def _fade_out(n):
    return np.cos(np.linspace(0.0, np.pi / 2, n)) if n > 0 else np.zeros(0)


def loop_audio(x, sr, bpm, beats, seconds):
    """The first `beats` beats of `x` repeated to `seconds` (see the module text)."""
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = x[:, None]
    L = int(round(float(beats) * 60.0 / float(bpm) * sr))
    xf = int(round(LOOP_XFADE * sr))
    if L <= 0 or L + xf > len(x):
        raise OfflineError(f"--loop-audio-beats {beats} at {bpm:g} BPM is {L / sr:.3f} s, longer than the file "
                           f"({len(x) / sr:.3f} s) less the {LOOP_XFADE * 1000:g} ms crossfade")
    n = int(round(float(seconds) * sr))
    y = np.zeros((n + L + xf, x.shape[1]), np.float64)
    fi, fo = _fade_in(xf)[:, None], _fade_out(xf)[:, None]
    for k in range(n // L + 1):
        a = k * L
        seg = x[:L].astype(np.float64)
        if k > 0:
            seg[:xf] = seg[:xf] * fi + x[L:L + xf] * fo                     # the old copy's own tail, fading out
        y[a:a + L] = seg
    return y[:n].astype(np.float32)


def fit_length(x, sr, seconds):
    """Trimmed to `seconds`, or padded with silence."""
    n = int(round(float(seconds) * sr))
    if len(x) >= n:
        return x[:n]
    return np.concatenate((x, np.zeros((n - len(x),) + x.shape[1:], x.dtype)))


def write_wav(path, x, sr, frames, fps):
    """16-bit WAV of exactly frames / fps seconds."""
    a = fit_length(np.asarray(x, np.float32).reshape(len(x), -1), sr, frames / float(fps))
    q = np.clip(np.round(a.astype(np.float64) * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(q.tobytes())


def mux_cmd(ffmpeg, video, wav, out):
    """The video copied, the soundtrack as AAC; both start at time 0 (MP4's edit list hides the encoder's priming)."""
    return [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-i", str(wav),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(out)]


def mux(ffmpeg, video, wav, out, run=subprocess.run):
    r = run(mux_cmd(ffmpeg, video, wav, out), capture_output=True)
    if r.returncode != 0:
        raise OfflineError("could not add the soundtrack: " + (r.stderr or b"").decode("utf-8", "replace")[-300:])


# ------------------------------------------------------------------------------------------------ the feed
class FileAudio:
    """Hands a file's samples to an Analyzer as a live capture would: 512-sample blocks, each once frame time has passed
    the moment its last sample is captured. `now` is the Analyzer's clock. `start`: the engine time of sample 0."""

    def __init__(self, samples, sr, start, clock, block=BLOCK):
        self.x = np.asarray(samples, np.float32)
        self.sr, self.start, self.clock, self.block = int(sr), float(start), clock, int(block)
        self.pos = 0
        self._t = None

    def now(self):
        return self._t if self._t is not None else self.clock()

    def advance(self, analyzer):
        """Feed every block captured by now (the frame clock's time)."""
        upto = math.floor((self.clock() - self.start) * self.sr + 1e-6)
        n = min(upto, len(self.x))
        try:
            while self.pos + self.block <= n:
                self._t = self.start + (self.pos + self.block) / self.sr
                analyzer.feed(self.x[self.pos:self.pos + self.block])
                self.pos += self.block
        finally:
            self._t = None


def analyse_file(x, sr=SR):
    """The Analyzer over the whole file, as a live input would hear it: {tempo, tempo_confidence, onsets: [(t, name)]}.
    Onset times are the block's end less ONSET_LATENCY."""
    t = [0.0]
    an = Analyzer(sample_rate=sr, now=lambda: t[0])
    last = {k: 0.0 for k in COUNTER_KEYS}
    onsets, best = [], (0.0, 0.0)
    for i in range(0, len(x) - BLOCK + 1, BLOCK):
        t[0] = (i + BLOCK) / sr
        an.feed(x[i:i + BLOCK])
        f = an.features()
        for name in ONSET_WEIGHTS:
            k = f[f"{name}_n"]
            if k > last[f"{name}_n"]:
                onsets.append((max(0.0, t[0] - ONSET_LATENCY), name))
            last[f"{name}_n"] = k
        if f["tempo"] and f["tempo_confidence"] >= best[0]:
            best = (f["tempo_confidence"], f["tempo"])
    return dict(tempo=float(best[1]), tempo_confidence=float(best[0]), onsets=onsets)


def estimate_downbeat(onsets, bpm, tol=PHASE_TOL):
    """Seconds of the first downbeat: the beat phase that fits the weighted onsets best, on the first beat at or after
    the first onset. None without onsets."""
    if not onsets or not bpm:
        return None
    P = 60.0 / float(bpm)
    ts = np.array([t for t, _ in onsets])
    w = np.array([ONSET_WEIGHTS.get(n, 0.3) for _, n in onsets])
    phases = np.arange(0.0, P, 0.002)
    d = np.abs(((ts[None, :] - phases[:, None]) / P + 0.5) % 1.0 - 0.5) * P
    score = (w[None, :] * np.clip(1.0 - d / tol, 0.0, None)).sum(axis=1)
    ph = float(phases[int(np.argmax(score))])
    first = float(ts.min())
    k = math.ceil((first - tol - ph) / P)
    return ph + k * P


@dataclass(frozen=True)
class BeatGrid:
    bpm: float
    downbeat: float
    beats_per_bar: int = BEATS_PER_BAR

    @property
    def period(self):
        return 60.0 / self.bpm

    def time_of(self, beat):
        return self.downbeat + beat * self.period

    def beat_at(self, t):
        return (t - self.downbeat) / self.period

    def frame_of(self, beat, fps):
        """The first frame at or after a beat (frame 0 is the soundtrack's sample 0)."""
        return int(math.ceil(self.time_of(beat) * fps - 1e-9))


@dataclass(frozen=True)
class Slot:
    bar: int
    hero: bool


def schedule(seconds, grid, cut_bars=4, hero_every=None):
    """The cuts from the downbeat on: one every `cut_bars` bars while it starts before `seconds`. With `hero_every`, the
    first, every `hero_every` bars and the last are the hero's."""
    for name, v in (("--cut-bars", cut_bars), ("--hero-every", hero_every)):
        if v is not None and (not isinstance(v, int) or v < 1):
            raise OfflineError(f"{name} must be a whole number of bars, at least 1")
    if hero_every is not None and hero_every % cut_bars:
        raise OfflineError(f"--hero-every {hero_every} must be a whole number of cuts (--cut-bars {cut_bars})")
    bars, b = [], 0
    while grid.time_of(b * grid.beats_per_bar) < seconds - 1e-9:
        bars.append(b)
        b += cut_bars
    if not bars:
        raise OfflineError("the take ends before its first downbeat")
    return [Slot(bar, hero_every is not None and (bar % hero_every == 0 or i == len(bars) - 1))
            for i, bar in enumerate(bars)]


def shots_short(slots, clips, hero=None):
    """How many of the required `clips` cannot be shown because the take has fewer shots than clips (0: there is room)."""
    need = len([c for c in dict.fromkeys(clips) if c != hero])
    room = len([s for s in slots[1:] if not s.hero]) + (0 if hero else 1)
    return max(0, need - room)


# ------------------------------------------------------------------------------------------------ the reactive preset
def reactive_preset(name="mv"):
    """Commands for a composition effect chain driven by the sound (see the module text). Existing effects and
    drivers only."""
    if name in (None, "off"):
        return []
    if name == "rich":
        from . import reactivity
        return reactivity.preset("rich")
    if name != "mv":
        raise OfflineError(f"unknown --reactive preset {name!r} (rich, mv or off)")
    fx = ("zoom", "levels", "hue", "trails", "rgb_split")
    cmds = [dict(cmd="fx_add", target="comp", type=t) for t in fx]
    cmds += [dict(cmd="set", path="comp/fx/3/amount", value=0.0),          # trails and the split rest at 0
             dict(cmd="set", path="comp/fx/4/amount", value=0.0)]

    def drive(path, spec):
        cmds.append(dict(cmd="driver_add", path=path, spec=dict(spec)))
    drive("comp/fx/0/amount", dict(kind="trigger", source="kick", mode="add", amount=0.06, decay_beats=0.25))
    drive("comp/fx/1/brightness", dict(kind="trigger", source="kick", mode="add", amount=0.06, decay_beats=0.25))
    drive("comp/fx/2/amount", dict(kind="audio", source="mid", mode="add", amount=0.08, attack_ms=30.0, release_ms=400.0))
    drive("comp/fx/0/amount", dict(kind="trigger", source="hat", mode="add", amount=0.015, decay_beats=0.125))
    drive("comp/fx/3/amount", dict(kind="audio", source="low", mode="add", amount=0.3, attack_ms=40.0, release_ms=400.0))
    drive("comp/fx/4/amount", dict(kind="trigger", source="hat", mode="add", amount=0.2, decay_beats=0.125))
    return cmds


def clips_with_beat_maps(library_root, slugs):
    """The clips whose sidecar holds a beat map with points: the only ones `--tempo-match ...+beatwarp` can act on."""
    out = set()
    for slug in slugs:
        try:
            with open(Path(library_root) / "clips" / slug / f"{slug}.loop.json", encoding="utf-8-sig") as f:
                if (json.load(f).get("beatmap") or {}).get("points"):
                    out.add(slug)
        except (OSError, ValueError, AttributeError):
            continue
    return out


# ------------------------------------------------------------------------------------------------ the take
HERO_LAYER = 1                   # --hero-continue: the stable layer the held hero plays on, above the cuts on layer 0


class _PlacedTime:
    """The beat clock's time: frame time, except while a reset is posted at its exact moment inside a frame."""

    def __init__(self, clock):
        self.clock, self.at = clock, None

    def __call__(self):
        return self.at if self.at is not None else self.clock()


class MusicVideo:
    """One audio-driven offline take. Build it, make the renderer (it follows `engine.flash_limit_in_force`), then
    `run`. `start` is the engine time of the recording's frame 0 and the soundtrack's sample 0."""

    def __init__(self, library_root, state_dir, clock, samples, sr, grid, library=None, flash_limit=False,
                 tempo_match="off", reactivity=None, lookahead="auto", kick_grid="auto", footage_pulse=None,
                 footage_sync="off", ffmpeg=None, clip_of=None):
        from .engine import Engine
        self.clock, self.grid, self.sr = clock, grid, int(sr)
        lead = grid.period * grid.beats_per_bar
        pre = max(PREROLL, LEAD_MARGIN + lead - grid.downbeat)
        self.start_frame = int(math.ceil(pre * clock.fps))
        self.start = clock.t0 + self.start_frame / clock.fps
        self.samples = np.asarray(samples, np.float32)
        self.audio = FileAudio(self.samples, sr, self.start, clock)
        self.analyzer = Analyzer(sample_rate=sr, now=self.audio.now)
        self._beat_time = _PlacedTime(clock)
        self.beat_clock = Clock(bpm=grid.bpm, now=self._beat_time, beats_per_bar=grid.beats_per_bar)
        self.engine = Engine(library_root, state_dir, analyzer=self.analyzer, clock=self.beat_clock, now=clock,
                             library=library)
        self.engine.flash_limit = bool(flash_limit)        # opt-in, this engine only; nothing turns it on by itself
        from .tempomatch import parse_mode
        self.engine.tempo_match = parse_mode(tempo_match)  # opt-in too: the soundtrack's tempo is the clock's, so it is known
        if self.engine.tempo_match != "off":
            self.engine.set_music_tempo_known("soundtrack")
        from . import reactivity as _rx
        self.engine.reactivity = _rx.parse_level(reactivity)
        self.engine.reactor.set_level(self.engine.reactivity)
        self.lookahead = None
        if lookahead != "off":                              # the render sees the whole song: hits are placed on their frame
            from . import lookahead as _la
            self.lookahead = _la.schedule(self.samples, self.sr, grid.bpm, grid.downbeat, kick_grid=kick_grid)
            self.engine.reactor.set_schedule(self.lookahead)
            self.engine.reactor.set_loudness(*_la.loudness(self.samples, self.sr, grid.downbeat))
        self.engine.reactor.set_footage_pulse(DEFAULT_FOOTAGE_PULSE if footage_pulse is None else footage_pulse)
        self.library = library
        self.sync = None
        self.mapped = None                                  # --tempo-match +beatwarp: the clips it can act on
        from .tempomatch import uses_beatwarp
        if uses_beatwarp(self.engine.tempo_match) and library is not None:
            self.mapped = clips_with_beat_maps(library_root, library_ids(library))
        if footage_sync not in (None, "off"):
            from . import footagesync as _fs
            from . import lookahead as _la
            kicks = (self.lookahead or _la.schedule(self.samples, self.sr, grid.bpm, grid.downbeat, kick_grid=kick_grid))["kick"]
            weights, drops = _fs.beat_weights(self.samples, self.sr, grid.bpm, grid.downbeat, kicks, grid.beats_per_bar)
            on = [int(round(t / grid.period)) for t in kicks["t"] if abs(t - round(t / grid.period) * grid.period) <= 0.05]
            clip_of = clip_of or _fs.clip_loader(library_root, ffmpeg, library_ids(library) if library is not None else {})
            self.sync = _fs.FootageSync(clip_of, grid.bpm, weights, drops, on, grid.beats_per_bar,
                                        _fs.beat_levels(self.samples, self.sr, grid.bpm, grid.downbeat))
            self._lead_in = True                          # until the downbeat the clock counts 0..4, not -4..0
            self.engine.transport.footage_at = lambda cid, beat: self.sync.position(
                cid, beat - grid.beats_per_bar if self._lead_in else beat)
        self._library_root = Path(library_root)
        self._clip_folders = {}
        self._post = engine_post(self.engine)

    def _content_for(self, drawn):
        """Tell the reactor what the clips now on screen can take (stage.clipcontent); the most restrained of them rules."""
        if self.library is None:
            return
        from . import clipcontent
        chroma = roll = 1.0
        for cid in drawn:
            folder = self._clip_folders.get(cid)
            if folder is None:
                folder = self._clip_folders[cid] = self._folder_of(cid)
            r = clipcontent.restraint(folder) if folder is not None else dict(chroma=1.0, roll=1.0)
            chroma, roll = min(chroma, r["chroma"]), min(roll, r["roll"])
        self.engine.reactor.set_content(chroma, roll)

    def _folder_of(self, cid):
        try:
            for slug, cid2 in library_ids(self.library).items():
                if cid2 == cid:
                    return self._library_root / "clips" / slug
        except Exception:
            pass
        return None

    def close(self):
        try:
            self.engine.close()
        except Exception:
            pass

    def _reset_at(self, t):
        self._beat_time.at = t
        try:
            self.beat_clock.resync()
        finally:
            self._beat_time.at = None

    def run(self, renderer, sink, ask, hero, clips, extras, seconds, cut_bars=4, hero_every=None, preset="mv",
            log=print, rng=None, force_after=dp.FORCE_AFTER, constrained=True, hero_continue=False,
            descriptions=None):
        import random
        clock, grid, eng = self.clock, self.grid, self.engine
        fps, bpb = clock.fps, grid.beats_per_bar
        rng = rng or random.Random(0)
        ids = library_ids(self.library) if self.library is not None else {}
        clips = [c for c in clips if c != hero]
        extras = [c for c in extras if c != hero and c not in clips]
        if len(clips) + len(extras) + (1 if hero else 0) > 8:
            raise OfflineError("a music video takes at most 8 clips (one layer of 8 columns), the hero included")
        names = clips + extras + ([hero] if hero else [])
        missing = [c for c in names if c not in ids]
        if missing:
            raise OfflineError("the library does not list: " + ", ".join(missing))
        at = [None]
        held = bool(hero and hero_continue)            # --hero-continue: the hero is held on the stable layer

        def post(cmds):                                   # the pilot's launches wait for the slot's beat
            out = []
            for c in cmds:
                if held and c.get("cmd") == "set" and c.get("path") == "layer/0/opacity":
                    continue                              # the held hero decides when the cut layer is seen
                if c.get("cmd") == "launch_cell" and at[0] == "now":
                    c = dict(c, unit="now")
                elif c.get("cmd") == "launch_cell" and at[0] is not None:
                    c = dict(c, unit="bar")              # sent a beat early: the transport fires it on the bar
                out.append(c)
            return self._post(out)
        pilot = dp.Pilot(clips, extras, ask, post, live=None, layers=1, rng=rng, log=log, sleep=lambda s: None,
                         settle=0.0, focus_opacity=1.0, force_after=force_after, clock=clock, ids=ids,
                         constrained=constrained, descriptions=dict(descriptions or {}), prefer=(lambda cs: prefer(cs)) if self.sync is not None or self.mapped is not None else None)
        hero_col = len(pilot.library)
        slots = schedule(seconds, grid, cut_bars, hero_every if hero else None)
        end_beat = grid.beat_at(seconds)
        now_i, keep = [0], {}                             # the shot being picked; {shot: the clip kept for its drop}
        if self.sync is not None:
            from . import footagesync as _fs
            bars = _fs.move_cuts_off_drops([s.bar for s in slots], self.sync.drops, bpb, cut_bars)
            slots = [Slot(b, s.hero) for b, s in zip(bars, slots)]

        def shot_of(i):
            return slots[i].bar * bpb, (slots[i + 1].bar * bpb if i + 1 < len(slots) else end_beat)

        if self.sync is not None:
            on = [i for i in range(1, len(slots)) if not slots[i].hero and self.sync.has_drop(*shot_of(i))]
            for i in sorted(on, key=lambda i: -self.sync.drop_size(*shot_of(i))):        # the biggest drop chooses first
                free = [c for c in clips + extras if c not in keep.values()]
                if len(free) > 1:
                    keep[i] = self.sync.for_drop(free, *shot_of(i))

        def prefer(cs):
            if self.sync is None:                         # beat warp alone: a clip with a beat map before one without
                return [c for c in cs if c in self.mapped] or cs
            i = now_i[0]
            if keep.get(i) in cs:
                return [keep[i]]
            return self.sync.prefer(cs, *shot_of(i), keep_for=[c for j, c in keep.items() if j > i])

        def film(i, slug):                                # the shot's clip is known: plan it, and tell the effects its moments
            if self.sync is None or slug is None:
                return
            sh = self.sync.add(slug, *shot_of(i))
            if sh is not None:
                eng.reactor.add_moments([(b * grid.period, min(1.0, m["strength"] * min(1.0, 0.4 + 0.6 * self.sync.weights[b])))
                                         for b, m in sh.hits])
        frames_total = int(round(seconds * fps))
        pilot.setup()
        self._post([dict(cmd="layer_set", layer=0, transition=dict(kind="cut"))])     # every launch is a clean cut
        if held:
            # --hero-continue: a long clip held on the stable layer above the cuts. Launched once, at its own frame
            # rate (free, so the downbeat's resync cannot move it), protected. The cut layer is hidden while it shows.
            self._post([dict(cmd="layer_set", layer=HERO_LAYER, transition=dict(kind="cut"), stable=True),
                        dict(cmd="slot_from_library", deck=0, layer=HERO_LAYER, column=0, clip_id=ids[hero]),
                        dict(cmd="slot_opts", deck=0, layer=HERO_LAYER, column=0, sync="free", play="loop",
                             protect=True)])
        elif hero:
            self._post([dict(cmd="slot_from_library", deck=0, layer=0, column=hero_col, clip_id=ids[hero])])
        self._post(reactive_preset(preset))

        def show_hero(on):
            """--hero-continue: a return shows the held hero and lets it run on; between returns it is hidden and
            paused, so the next return resumes it on the frame it left."""
            v = 1.0 if on else 0.0
            self._post([dict(cmd="set", path=f"layer/{HERO_LAYER}/opacity", value=v),
                        dict(cmd="set", path="layer/0/opacity", value=1.0 - v),    # nothing mixes into the hero
                        dict(cmd="set", path=f"clip/0/{HERO_LAYER}/0/speed", value=v)])
            hero_on[0] = on

        hero_on = [False]

        def launch_hero(beat=None):
            if held:
                if beat is None and not hero_on[1:]:
                    self._post([dict(cmd="launch_cell", deck=0, layer=HERO_LAYER, column=0, unit="now")])
                    hero_on.append(True)                  # launched: never again
                if beat is None:
                    show_hero(True)
                return                                    # a return on the bar: show_hero at the bar's time
            c = dict(cmd="launch_cell", deck=0, layer=0, column=hero_col)
            c["unit"] = "now" if beat is None else "bar"
            self._post([c])
            pilot.scene[0] = hero

        state = dict(opening=None, played=[hero] if hero else [], forced=[], cuts=[])
        normal = [s for s in slots[1:] if not s.hero]

        def open_take():
            if held:                                      # launched on the recording's frame 0 (below): the pre-roll
                state["opening"] = hero                   # must not use up its first frames
            elif hero:
                launch_hero()
                state["opening"] = hero
            else:
                at[0] = "now"
                rec = pilot.tick(0, ticks_left=0)
                at[0] = None
                state["opening"] = rec.get("choice")
            film(0, state["opening"])

        def downbeat():
            self._reset_at(self.start + grid.downbeat)    # beat 0.0 exactly on the downbeat
            self._lead_in = False
            col = hero_col if hero else (pilot.slot[state["opening"]][1] if state["opening"] in pilot.slot else None)
            if col is not None and not held:              # a held hero runs on through the downbeat
                self._post([dict(cmd="launch_cell", deck=0, layer=0, column=col, unit="now")])
            log(json.dumps(dict(tick=0, bar=0, choice=state["opening"], hero=bool(hero), scheduled=True)))

        def cut(i, s):
            beat = s.bar * bpb
            now_i[0] = i
            if s.hero:
                launch_hero(beat)
                film(i, hero)
                log(json.dumps(dict(tick=i, bar=s.bar, choice=hero, hero=True, scheduled=True)))
                return
            at[0] = beat
            left = len([n for n in normal if n.bar >= s.bar])
            rec = pilot.tick(i, left)
            if not (rec.get("choice") in pilot.slot and rec.get("confirmed")):   # "do nothing" or no answer: still cut
                todo = pilot.todo()
                pool = [c for c in pilot.library if c != pilot.scene.get(0)]
                if self.sync is not None:
                    pool = prefer(pool)
                    todo = [c for c in todo if c in pool] or todo
                    pick = todo[0] if todo else pool[0]
                else:
                    pick = todo[0] if todo else rng.choice(pool)
                post([dict(cmd="launch_cell", deck=0, layer=0, column=pilot.slot[pick][1])])
                pilot.scene[0] = pick
                if pick in todo:
                    pilot.played.append(pick)
                state["forced"].append(pick)
                log(json.dumps(dict(tick=i, bar=s.bar, choice=pick, forced=True, fallback=True)))
            at[0] = None
            film(i, pilot.scene.get(0))

        actions = [(clock.t0, 0, open_take)] + ([(self.start, 0, launch_hero)] if held else []) + [
                   (self.start + grid.downbeat - grid.period * bpb, 1, lambda: self._reset_at(
                       self.start + grid.downbeat - grid.period * bpb)),
                   (self.start + grid.downbeat, 2, downbeat)]
        for i, s in enumerate(slots[1:], 1):
            actions.append((self.start + grid.time_of(s.bar * bpb - 1), 3, (lambda i=i, s=s: cut(i, s))))
            if held:                                      # on the bar itself: the hero shows (and runs) or hides (paused)
                actions.append((self.start + grid.time_of(s.bar * bpb), 4, (lambda on=s.hero: show_hero(on))))
        actions.sort(key=lambda a: (a[0], a[1]))
        pilot.warm()

        signals, flash, prev, written = [], 0, None, 0
        f = 0
        while written < frames_total:
            t = clock()
            while actions and actions[0][0] <= t + 1e-12:
                _, _, fn = actions.pop(0)
                fn()                                       # between frames: the clock does not move while it runs
            self.audio.advance(self.analyzer)
            plan = eng.frame(clock.dt)
            on = bool(eng.flash_limit_in_force())
            pic = renderer(plan, clock.dt)
            if f >= self.start_frame:
                sig = eng._last_signals
                signals.append({k: round(float(sig.get(k, 0.0)), 6) for k in KEEP + RX_KEEP} | {"beat": round(float(plan.get("beat", 0.0)), 6)})
                flash += on
                drawn = tuple(d.get("clip_id") for layer in plan.get("layers") or () for d in layer.get("draws") or ()
                              if float(layer.get("opacity", 1.0)) > 1e-6)
                if prev is not None and drawn != prev:
                    state["cuts"].append(written)
                if drawn != prev:                          # a new picture on screen: hold back what it cannot take
                    self._content_for(drawn)
                prev = drawn
                sink.write(pic)
                written += 1
            clock.step()
            f += 1
        for c in pilot.played:
            if c not in state["played"]:
                state["played"].append(c)
        forced = list(dict.fromkeys(pilot.forced + state["forced"]))
        required = ([hero] if hero else []) + clips
        rep = dict(frames=written, fps=fps, bpm=grid.bpm, downbeat=grid.downbeat, start=self.start,
                   slots=slots, played=state["played"], forced=forced, skipped=pilot.skipped,
                   missing=[c for c in required if c not in state["played"]], cuts=state["cuts"],
                   flash_limit_frames=flash, signals=signals, hero=hero, opening=state["opening"],
                   shots=self.sync.report() if self.sync is not None else [])
        log(json.dumps(dict(final=True, played=rep["played"], forced=forced, missing=rep["missing"],
                            slots=[[s.bar, s.hero] for s in slots])))
        return rep


# ------------------------------------------------------------------------------------------------ the command
def footage_lock(path, ffmpeg, bpm, downbeat, fps, cuts):
    from . import avsync, footagesync, tempo_align
    return footagesync.beat_lock(tempo_align.pair_energy(avsync.decode_gray(path, ffmpeg, tempo_align.CHECK_SIZE)), fps, bpm, downbeat,
                                 [c / float(fps) for c in cuts])


def _err(text):
    import sys
    print(text, file=sys.stderr)


def main(o, deps):
    """`entheoloom demo-pilot --offline --audio FILE ...` (parsed by stage.offline). 0 ok, 1 finished with problems,
    2 refused before anything was rendered."""
    import random
    import shutil
    import tempfile
    import time
    from entheoloom import cli
    from . import offline as off
    from .library import Library
    library_root = Path(o.library) if o.library else cli.default_library()
    hero = o.hero
    names = list(dict.fromkeys(([hero] if hero else []) + o.clips + o.extra_clips))
    missing = [c for c in names if not (library_root / "clips" / c).is_dir()]
    if missing:
        _err(f"Not in the library {library_root}: {', '.join(missing)}. List them with: entheoloom library")
        return 2
    try:
        size = off._size(o.size)
        clock = off.FixedStepClock(o.fps)
    except (OfflineError, ValueError) as ex:
        _err(str(ex))
        return 2
    ffmpeg = deps.get("ffmpeg")
    if ffmpeg is None:
        from . import recorder as rec
        ffmpeg = rec.find_ffmpeg()
        if not ffmpeg:
            _err("ffmpeg was not found on the PATH: it is needed to read the soundtrack and write the video")
            return 2
    try:
        src = (deps.get("decode") or decode_audio)(o.audio, ffmpeg)
        info = analyse_file(src, SR) if (o.bpm is None or o.downbeat is None) else dict(tempo=0.0, onsets=[])
        bpm = float(o.bpm) if o.bpm else info["tempo"]
        if not bpm or not 20.0 <= bpm <= 400.0:
            raise OfflineError("no tempo could be read from the soundtrack: give it with --bpm")
        seconds = float(o.seconds) if o.seconds else len(src) / SR
        x = loop_audio(src, SR, bpm, o.loop_audio_beats, seconds) if o.loop_audio_beats else fit_length(src, SR, seconds)
        x = quantize16(x)
        down = float(o.downbeat) if o.downbeat is not None else estimate_downbeat(info["onsets"], bpm)
        if down is None:
            raise OfflineError("no onset was heard in the soundtrack to place the downbeat: give it with --downbeat")
        grid = BeatGrid(bpm, down)
        cut_bars = o.cut_bars or 4
        hero_every = (o.hero_every or 8) if hero else None
        slots = schedule(seconds, grid, cut_bars, hero_every)          # options checked before anything starts
        short = shots_short(slots, o.clips, hero)
        preset = o.reactive or "rich"
        from . import reactivity as _rx
        _rx.parse_level(getattr(o, "reactivity", None))
        reactive_preset(preset)
    except OfflineError as ex:
        _err(str(ex))
        return 2
    asker = deps.get("asker")
    if asker is None:
        asker, why = off._check_model(dp.pilot_model(o))
        if asker is None:
            _err(why)
            return 2
    out = Path(o.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    video = out.with_name(out.stem + ".video.partial" + out.suffix)
    wav = out.with_name(out.stem + ".soundtrack.wav")
    pick_log = Path(o.log) if o.log else out.with_suffix(".picks.jsonl")
    work = Path(tempfile.mkdtemp(prefix="entheoloom_offline_"))
    library = mv = renderer = sink = None
    seed = o.seed if o.seed is not None else time.time_ns()
    t_wall = time.monotonic()
    lines = open(pick_log, "w", encoding="utf-8")

    def log(line):
        lines.write(line + "\n")
        lines.flush()
        r = json.loads(line)
        if "tick" in r:
            print(f"  cut {r['tick']} (bar {r.get('bar', '-')}): {r.get('choice', '-')}"
                  f"{' [hero]' if r.get('hero') else ''}{' (forced)' if r.get('forced') else ''}")
    print(f"Offline render with a soundtrack: {seconds:g} s at {clock.fps:g} fps, {size[0]}x{size[1]}, "
          f"{bpm:g} BPM, downbeat {down:.3f} s, a cut every {cut_bars} bars"
          + (f", hero {hero} every {hero_every} bars" if hero else "") + f", preset {preset}, flash limiter "
          + ("on" if o.flash_limit else "off"))
    if short:
        print(f"Note: this take has room for {len(set(o.clips) - {hero}) - short} of the {len(set(o.clips) - {hero})} clips in --clips "
              f"(besides the hero), so {short} will not be shown. For all of them use a longer --seconds, fewer --cut-bars or a "
              "larger --hero-every.")
    try:
        library = Library(library_root)
        library.rescan()
        mv = MusicVideo(library_root, work / "state", clock, x, SR, grid, library=library, flash_limit=o.flash_limit,
                        tempo_match=o.tempo_match, reactivity=getattr(o, "reactivity", None),
                        lookahead=getattr(o, "lookahead", None) or "auto",
                        kick_grid=getattr(o, "kick_grid", None) or "auto", footage_pulse=getattr(o, "footage_pulse", None),
                        footage_sync=getattr(o, "footage_sync", None) or "off", ffmpeg=ffmpeg)
        if mv.mapped is not None and mv.sync is None:
            bare = [c for c in names if c not in mv.mapped]
            if bare:
                print(f"Note: beat warp does nothing for {len(bare)} of these {len(names)} clips, they have no beat map: "
                      f"{', '.join(bare)}. Make one with: entheoloom vision CLIP --write, or use --footage-sync on, which reads "
                      "a clip's motion when it has no map.")
        renderer = (deps.get("renderer") or off.GLRenderer)(library_root, size, clock,
                                                            flash_limit=mv.engine.flash_limit_in_force)
        sink = (deps.get("sink") or off.FfmpegSink)(ffmpeg, video, size, clock.fps)
        descs = {}
        if getattr(o, "vision", False):              # as in the real-time path: described once, from the thumbnails
            from . import localmodel as lm
            describe = deps.get("descriptions") or (lambda: dp.clip_descriptions(
                library_root, names, o.vision_model or lm.DEFAULT_MODEL, getattr(asker, "plan", None)))
            descs = describe()
            print(f"Clip descriptions: {len(descs)} of {len(names)}")
        rep = mv.run(renderer, sink, asker, hero, o.clips, o.extra_clips, seconds, cut_bars, hero_every, preset, log,
                     rng=random.Random(seed), force_after=o.force_after, constrained=getattr(o, "constrained", True),
                     hero_continue=bool(getattr(o, "hero_continue", False)), descriptions=descs)
        lines.close()
        sink.close()
        sink = None
        write_wav(wav, x, SR, rep["frames"], clock.fps)
        (deps.get("mux") or mux)(ffmpeg, video, wav, out)
    except Exception as ex:
        _err(f"offline render failed: {type(ex).__name__}: {ex}")
        if sink is not None:
            try:
                sink.close()
            except Exception:
                pass
        video.unlink(missing_ok=True)
        return 1
    finally:
        if not lines.closed:
            lines.close()
        for fn in (getattr(renderer, "close", None), getattr(mv, "close", None), getattr(library, "close", None)):
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
        shutil.rmtree(work, ignore_errors=True)
    video.unlink(missing_ok=True)
    print(f"Rendered {rep['frames']} frames in {time.monotonic() - t_wall:.0f} s of wall time; soundtrack muxed")
    problems = []
    stats = (deps.get("check") or dp.check_recording)(out, ffmpeg)
    print(f"Frames {stats['frames']} (leading black {stats['leading_black']}): {stats['pct']:.1f}% repeated, "
          f"longest freeze {stats['longest']} frames")
    why = dp.frame_verdict(stats)
    if why:
        problems.append("frame check failed: " + why)
    from . import avsync
    m = (deps.get("measure") or avsync.measure)(out, ffmpeg, bpm, down, clock.fps)
    r, s = m["reactivity"], m["sync"]
    print(f"Reactivity r={r['r']} (shuffled mean {r['shuffled_mean']}, p99 {r['shuffled_p99']}); "
          f"sync median {s['median_frames']} frames ({s['matched']} of {s['onsets']} beat onsets)")
    q = m.get("response")
    if q:
        print(f"Kick response: {q['onsets']} kicks, z={q['z']} at {q['peak_lag_ms']} ms" + (" (too few kicks to judge, not failed)" if q.get("inconclusive") else ""))
    lock = None
    if rep.get("shots"):                                   # judged by what it is for: does the footage's motion sit on the beat?
        lock = (deps.get("lock") or footage_lock)(out, ffmpeg, bpm, down, clock.fps, rep["cuts"])
        print(f"Footage lock: motion {'peaks on' if lock['aligned'] > 0 else 'is weakest on'} the beat ({lock['aligned']:+.3f}); "
              f"{lock['chance'] * 100:.1f}% of wrong beat grids lock as well")
    if m.get("verdict") and lock is not None and lock["passed"]:
        print("Note: effects are held back while the footage carries the beat, so the kick response of the effects is not judged ("
              + m["verdict"] + ")")
    elif m.get("verdict"):
        problems.append("audio check failed: " + m["verdict"])
    side = dict(bpm=bpm, downbeat=down, fps=clock.fps, seconds=seconds, cut_bars=cut_bars, hero=hero,
                hero_every=hero_every, preset=preset, flash_limit=bool(o.flash_limit), frames=rep["frames"],
                slots=[[s_.bar, s_.hero] for s_ in rep["slots"]], cuts=rep["cuts"], played=rep["played"],
                forced=rep["forced"], missing=rep["missing"], flash_limit_frames=rep["flash_limit_frames"],
                measure={k: v for k, v in m.items() if k != "file"}, signals=rep["signals"])
    if rep.get("shots"):
        side["footage_lock"] = lock
        side["shots"] = rep["shots"]
        for s_ in rep["shots"]:
            print(f"  shot {s_['clip']} [{s_['source']}] beats {s_['beats'][0]:g}-{s_['beats'][1]:g}: "
                  + (", ".join(f"frame {h['frame']} on beat {h['beat']}" for h in s_["hits"]) or "no key moments"))
    out.with_suffix(".av.json").write_text(json.dumps(side), encoding="utf-8")
    if rep["forced"]:
        print("Picked by the pilot, not the model: " + ", ".join(rep["forced"]))
    if rep["missing"]:
        text = "did not play: " + ", ".join(rep["missing"])
        if len(rep["missing"]) <= short:                               # said before the render: there were not enough shots
            print("Not shown (more clips than shots): " + ", ".join(rep["missing"]))
        else:
            problems.append(text)
    print(f"Played {len(rep['played'])} clips. Wrote {out}")
    for p in problems:
        _err("FAILED: " + p)
    return 1 if problems else 0
