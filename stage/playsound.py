"""Listening to one instrument through a microphone or a sound input: when it is hit, how hard, how high, how loud, how bright.

`SoundFollower` takes the place of stage.audio.Analyzer behind a stage.audio_input.AudioInput (`sample_rate`, `feed`, `skipped`), so the capture,
its restarts and its device list are the ones Stage has. It keeps a third of a second of sound in memory, writes nothing, and hands out numbers
(`take`). `Permit` is the switch in front of it: no input is opened before a person said yes.

Made for a quiet microphone in a room: every band is judged against its own background noise, and loudness against the loudest playing
lately, so nobody sets a level. Made for one instrument: two people talking beside it are hits too. tools/play_sound_check.py measures misses,
false hits, delay and cost on made-up notes with noise."""
import collections
import math
import threading
import time

import numpy as np

N, HOP = 1024, 512                     # 21 ms seen, every 10.7 ms (one block of the capture), at 48 kHz
BANDS, LO_HZ, HI_HZ = 22, 70.0, 9000.0
START_S = 0.35                         # the room is listened to first: no hits before
GAP_S = 0.07                           # the least time between two hits
MOST = 6                               # bands that must rise together: a new note in the ringing of the last one is new in a few only
SOON_S, SOON_BY = 0.16, 1.6            # so soon after a hit a second one must be that much clearer: notes shake at first
RISE_DB = 2.1                          # their mean rise that is a hit, at least ...
RISE_OVER = 2.2                        # ... and this many times the usual flutter
SMOOTH = 20.0                          # how many times the background is added before comparing: more is calmer and hears less
SLOW, SLOW_BY = (6, 7), 0.8            # a note that swells in is judged over 70 ms, a little more strictly
LAG = (2, 3)                           # a rise is measured against the louder of the frames this many steps back
OPEN_DB, SHUT_DB = 7.0, 4.0            # over the background: something sounds / it has ended
RANGE_DB = 24.0                        # the loudest playing lately stands at least this far over the background
GONE_S = 0.5
SETTLE_S = 0.04                        # how hard a hit was is known a little after the hit
PITCH_N, PITCH_EVERY, DOWN = 768, 2, 4       # 64 ms at 12 kHz, every 21 ms
PITCH_LO, PITCH_HI, CLEAR = 38.0, 2200.0, 0.72


class SoundFollower:
    def __init__(self, sample_rate=48000, now=time.monotonic):
        self.sample_rate, self._now = int(sample_rate), now
        self._win = np.hanning(N + 2)[1:-1].astype(np.float32)
        f = np.fft.rfftfreq(N, 1.0 / self.sample_rate)
        edges = np.geomspace(LO_HZ, min(HI_HZ, 0.45 * self.sample_rate), BANDS + 1)
        self._m = np.zeros((BANDS, len(f)), np.float32)
        for i in range(BANDS):
            inside = (f >= edges[i]) & (f < edges[i + 1])
            if not inside.any():
                inside[np.argmin(np.abs(f - math.sqrt(edges[i] * edges[i + 1])))] = True
            self._m[i, inside] = 1.0 / inside.sum()
        self._mid = np.log2(np.sqrt(edges[1:] * edges[:-1]))
        self._dt = HOP / self.sample_rate
        t = (np.arange(4 * DOWN + 1) - 2 * DOWN) / DOWN
        fir = np.sinc(t * 0.9) * np.hanning(4 * DOWN + 3)[1:-1]
        self._fir = (fir / fir.sum()).astype(np.float32)
        self._rate = self.sample_rate / DOWN
        self._pwin = np.hanning(PITCH_N).astype(np.float32)
        ac = np.fft.irfft(np.abs(np.fft.rfft(self._pwin, 2 * PITCH_N)) ** 2)[:PITCH_N]
        self._pnorm = np.maximum(ac / ac[0], 0.05)
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """A new input: nothing learnt from the last one counts."""
        with self._lock:
            self._ring = np.zeros(N, np.float32)
            self._slow = np.zeros(PITCH_N, np.float32)   # the same sound at a quarter of the rate, for the pitch
            self._pend = np.zeros(0, np.float32)
            self._floor, self._seen = np.full(BANDS, 1e-9), []
            self._g = collections.deque(maxlen=max(SLOW) + 1)
            self._steps, self._flutter, self._armed, self._last = 0, 0.3, True, -1e9
            self._top, self._level, self._held, self._bright = -60.0, 0.0, False, 0.0
            self._note, self._note0, self._bend = None, None, 0.5
            self._hits, self._hard, self._settle = [], 0.0, 0.0
            self._fed = float(self._now())
            self.cost_s, self.heard_s = 0.0, 0.0         # what the analysis took, for how much sound

    # ---- what the capture calls
    def skipped(self, n):
        """Samples that never came: what follows is not compared with what was before."""
        with self._lock:
            self._g.clear()

    def feed(self, block):
        a = time.perf_counter()
        x = np.asarray(block, np.float32)
        if x.ndim == 2:
            x = x.mean(1)
        if not x.size:
            return
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = np.clip(x, -8.0, 8.0)                        # a broken driver's giant number must not stay in the averages
        with self._lock:
            t = self._fed = float(self._now())
            pend = np.concatenate((self._pend, x)) if self._pend.size else x
            k, n = 0, len(pend)
            while n - k >= HOP:
                self._ring[:-HOP] = self._ring[HOP:]
                self._ring[-HOP:] = pend[k:k + HOP]
                k += HOP
                self._step(t - (n - k) / self.sample_rate)
            self._pend = pend[k:].copy()
            self.heard_s += len(x) / self.sample_rate
            self.cost_s += time.perf_counter() - a

    # ---- what the render thread calls
    def take(self):
        """([(when, how hard)] since the last call, what is heard now)."""
        with self._lock:
            hits, self._hits = self._hits, []
            if self._now() - self._fed > GONE_S:             # nothing arrives any more: the input was pulled out, or is starting again
                self._level, self._held = 0.0, False
            return hits, dict(level=self._level, held=self._held, note=self._note, bright=self._bright, bend=self._bend, hard=self._hard)

    # ---------------------------------------------------------------- one step of 10.7 ms
    def _step(self, t):
        self._steps += 1
        few = HOP // DOWN
        self._slow[:-few] = self._slow[few:]
        self._slow[-few:] = np.convolve(self._ring[-(HOP + len(self._fir) - 1):], self._fir, "valid")[::DOWN]
        spec = np.fft.rfft(self._ring * self._win)
        e = self._m @ (spec.real ** 2 + spec.imag ** 2).astype(np.float32) + 1e-9
        if self._steps * self._dt < START_S:
            self._seen.append(e)
            return
        if self._seen is not None:                       # the quieter half of the first moments is the room
            self._floor = np.maximum(np.median(np.array(self._seen[2:]), 0), 1e-9)
            self._seen = None
        fl = self._floor
        down = e < fl
        fl += np.where(down, (e - fl) * 0.02, fl * 0.35 * self._dt)      # it follows a quieter room at once, a louder one slowly (1.3 dB a second)
        db = 10.0 * math.log10(float(e.sum())) - (base := 10.0 * math.log10(float(fl.sum())))
        g = 10.0 * np.log10(e + SMOOTH * fl)
        rise = 0.0
        if len(self._g) > max(LAG):
            rise = self._rise(g, LAG)
            if len(self._g) > max(SLOW):
                rise = max(rise, SLOW_BY * self._rise(g, SLOW))
        self._g.append(g)
        self._top = max(self._top - 0.8 * self._dt, base + db)
        span = max(self._top - base, RANGE_DB)
        loud = min(max((db - 3.0) / (span - 3.0), 0.0), 1.0)
        need = max(RISE_DB, RISE_OVER * self._flutter)
        if t - self._last < SOON_S:
            need *= SOON_BY
        if rise > need and self._armed and t - self._last >= GAP_S and db > OPEN_DB:
            self._armed, self._last = False, t
            self._hard = self._strength(db, span)
            self._hits.append((t, self._hard))
            self._settle, self._held, self._note0 = t + SETTLE_S, True, None
        else:
            if rise < 0.6 * need:
                self._armed = True
            if t < self._settle:
                self._hard = max(self._hard, self._strength(db, span))
            elif rise < need:
                self._flutter += (rise - self._flutter) * (self._dt / 1.0)
        if db < SHUT_DB:
            self._held = False
        want = loud if self._held else 0.0
        self._level += (want - self._level) * (1.0 - math.exp(-self._dt / (0.01 if want > self._level else 0.12)))
        if self._held and db > OPEN_DB:
            w = np.maximum(e - 2.0 * fl, 0.0) ** 0.5
            s = float(w.sum())
            if s > 0:
                c = min(max((float(w @ self._mid) / s - math.log2(250.0)) / math.log2(16.0), 0.0), 1.0)       # 250 Hz to 4 kHz
                self._bright += (c - self._bright) * 0.2
            if self._steps % PITCH_EVERY == 0:
                self._find_pitch(t)

    def _rise(self, g, lag):
        """dB: the mean of the MOST bands that rose most since the louder of two earlier frames."""
        d = np.maximum(g - np.maximum(self._g[-lag[0]], self._g[-lag[1]]), 0.0)
        return float(np.partition(d, BANDS - MOST)[BANDS - MOST:].sum()) / MOST

    @staticmethod
    def _strength(db, span):
        return min(max((db - 5.0) / (span - 5.0), 0.05), 1.0) ** 1.5

    def _find_pitch(self, t):
        y = self._slow * self._pwin
        s = np.fft.rfft(y, 2 * PITCH_N)
        p = s.real ** 2 + s.imag ** 2
        ac = np.fft.irfft(p)[:PITCH_N]
        if ac[0] <= 1e-12:
            return
        ac = ac / ac[0] / self._pnorm
        a, b = int(self._rate / PITCH_HI), min(int(self._rate / PITCH_LO) + 1, PITCH_N * 5 // 8)
        below = np.nonzero(ac[:b] < 0.3)[0]                   # past the peak at nothing
        if not below.size:
            return
        a = max(a, int(below[0]))
        seg = ac[a:b]
        if len(seg) < 3:
            return
        best = float(seg.max())
        if best < CLEAR:                                      # several notes at once, or a bell: the strongest tone
            return self._strongest(t, p, 3, len(p) - 1)
        peaks = np.nonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] > 0.9 * best))[0]
        if not peaks.size:
            return
        i = a + 1 + int(peaks[0])                             # the first nearly-highest peak: not an octave too low
        l, m, r = ac[i - 1], ac[i], ac[i + 1]
        d = l - 2 * m + r
        i = i + (0.5 * (l - r) / d if abs(d) > 1e-9 else 0.0)
        k = 2 * PITCH_N / i                                   # where that tone, and the one above it, would stand in the spectrum
        near = [float(p[max(int(n * k) - 2, 0):int(n * k) + 4].sum()) for n in (1, 2)]
        if sum(near) < 0.12 * p.sum():                        # nothing there: a bell's tones only seem to share it
            return self._strongest(t, p, 3, len(p) - 1)
        if k > 20 and near[0] > 0.2 * p.sum():
            return self._strongest(t, p, int(k * 0.95), int(k * 1.06) + 1)       # read more exactly in the spectrum
        self._heard_note(t, self._rate / i)

    def _strongest(self, t, p, a, b):
        i = a + int(np.argmax(p[a:b]))
        if i + 1 >= len(p) or p[i] < 0.08 * p.sum():
            return
        l, m, r = (math.log(float(v) + 1e-20) for v in p[i - 1:i + 2])
        d = l - 2 * m + r
        self._heard_note(t, (i + (0.5 * (l - r) / d if abs(d) > 1e-9 else 0.0)) * self._rate / (2 * PITCH_N))

    def _heard_note(self, t, hz):
        note = 69.0 + 12.0 * math.log2(hz / 440.0)
        self._note = note
        if t - self._last < 0.07:
            self._note0 = None                               # the hit's own noise is still in the picture
        elif self._note0 is None or abs(note - self._note0) > 3.0:
            self._note0, self._bend = note, 0.5
        else:
            self._bend = min(max(0.5 + (note - self._note0) / 4.0, 0.0), 1.0)      # two semitones either way


# ---------------------------------------------------------------- the switch in front of it
HOLD_S = 600.0
REFUSED = "The microphone is off. Allow it first on the Play along card (it is switched off again by itself)."


class Permit:
    """May a microphone or sound input be opened for Play along? Off at every start and never saved. On only by a person's yes; off by the
    same switch, and by itself when nothing was played for ten minutes."""

    def __init__(self, now=time.monotonic):
        self.now, self.on, self.until = now, False, 0.0

    def allow(self):
        self.on, self.until = True, self.now() + HOLD_S

    def forbid(self):
        self.on = False

    def used(self):
        if self.on:
            self.until = self.now() + HOLD_S

    def over(self):
        return self.on and self.now() >= self.until

    def check(self):
        if not self.on:
            raise ValueError(REFUSED)

    def packet(self):
        return dict(on=self.on, left_s=max(0, round(self.until - self.now())) if self.on else 0)
