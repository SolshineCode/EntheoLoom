"""What a person plays, as signals any control can follow: "Play along".

One instrument, played by one person, arrives in one of two ways: as MIDI messages (stage.midi) or as sound (stage.playsound).
Either way the same names come out, all 0..1 (docs/PLAY_ALONG.md lists them in plain words):

  play.hit      jumps up on each hit and falls away          play.hard    how hard the last hit was
  play.held     1 while a note is held                       play.since   how long since the last hit (1 = 4 seconds or more)
  play.pitch    low to high                                  play.bright  dull to bright
  play.level    how loud, while it sounds                    play.busy    how many hits a second (1 = 8 or more)
  play.bend     pitch bend, 0.5 = none                       play.press   pressing on after the hit
  play.light    for brightness: like `hit`, but it never rises more than 2.5 times a second, however fast somebody drums
  play.turn     goes round and round, faster while played    play.age1..5, power1..5, place1..5   the last five rings (gen:ripples)
  play.pad, play.pad1..8                 MIDI only: which note, in the order they were first hit
  play.move, play.move1..4               MIDI only: movement controllers, in the order they first moved

Nothing is assumed about an instrument: no channel, note or controller number. What the MIDI standard itself fixes is used: the
"all notes off" messages end every note, and bank, data-entry and parameter-number messages are settings, not movement. MPE puts each
note on a channel of its own; all channels are one instrument here.

Pure Python. `midi` and `step` belong to the render thread. With no source `step` returns IDLE, one shared dict, and does nothing."""
import math

PADS, MOVES, RINGS = 8, 4, 5
LOW_NOTE, HIGH_NOTE = 28, 96           # E1 to C7: 0 and 1 of play.pitch
HIT_S = 0.18                           # play.hit falls to a third in this time
SINCE_S = 4.0
STUCK_S = 20.0                         # a held note nothing is heard of for this long is let go
BUSY_S, BUSY_FULL = 1.5, 8.0
RING_S, RING_GAP_S = 1.6, 0.2          # how long a ring runs, and the least time between two: a sixth ring never cuts a bright one
RING_FULL_S = 0.5                      # so long after the last one a ring has its full strength again
LIGHT_GAP_S, LIGHT_RISE_S, LIGHT_FALL_S = 0.4, 0.1, 0.5      # 2.5 rises a second at most: below the 3 flashes the safety rules allow
SETTINGS_CC = frozenset((0, 6, 32, 38, 96, 97, 98, 99, 100, 101)) | frozenset(range(120, 128))     # the MIDI standard's own meanings
SOURCES = ("none", "orba", "midi", "sound")

_PADS = tuple(f"play.pad{i}" for i in range(1, PADS + 1))
_MOVES = tuple(f"play.move{i}" for i in range(1, MOVES + 1))
_RING = tuple((f"play.age{i}", f"play.power{i}", f"play.place{i}") for i in range(1, RINGS + 1))
SIGNALS = (("play.hit", "play.hard", "play.held", "play.since", "play.pitch", "play.bright", "play.level", "play.busy", "play.bend", "play.press",
            "play.light", "play.turn", "play.pad") + _PADS + ("play.move",) + _MOVES + tuple(n for r in _RING for n in r))
TRIGGERS = ("play.hit",) + _PADS
COUNTERS = {k: k + "_n" for k in TRIGGERS}
JUMPS = frozenset(("play.hit", "play.hard", "play.held", "play.level", "play.press", "play.pitch", "play.bright", "play.pad") + _PADS)   # move at once

IDLE = {**{k: 0.0 for k in SIGNALS}, "play.since": 1.0, "play.bend": 0.5, "play.pitch": 0.5,
        **{r[0]: 1.0 for r in _RING}, **{r[2]: 0.5 for r in _RING}, **{n: 0.0 for n in COUNTERS.values()}}


def _unit(v):
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def pitch01(note):
    return _unit((note - LOW_NOTE) / (HIGH_NOTE - LOW_NOTE))


class Player:
    def __init__(self):
        self.source, self.sound = "none", None
        self.reset(0.0)

    def reset(self, t):
        self.notes = {}                                  # (port, channel, note) -> [when it was last heard of, how hard]
        self.pads, self.pad_env, self.pad_n = [], [(-1e9, 0.0)] * PADS, [0] * PADS
        self.pad_used = [-1e9] * PADS
        self.moves, self.cc = [], {}                     # controller numbers in the order they moved; number -> its value 0..1
        self.bends, self.bend_last, self.chan_press, self.poly_press = {}, None, {}, {}
        self.n, self.hit_t, self.hit_v, self.hard = 0, -1e9, 0.0, 0.0
        self.pitch, self.bright, self.level, self.rate, self.move = 0.5, 0.0, 0.0, 0.0, 0.0
        self.light, self.light_to, self.light_t, self.turn, self.whirl, self.pad = 0.0, 0.0, -1e9, 0.0, 0.0, 0
        self.rings, self.ring_i, self.ring_t = [(-1e9, 0.0, 0.5)] * RINGS, 0, -1e9
        self.s_level, self.s_held, self.s_bend = 0.0, False, 0.5
        self.t, self.heard = t, ""

    def use(self, source, t, sound=None):
        """Choose what is listened to. Everything starts afresh, so nothing of the last instrument is left behind."""
        if source not in SOURCES:
            raise ValueError("play: source must be one of " + ", ".join(SOURCES))
        self.source, self.sound = source, sound
        self.reset(t)

    # ---------------------------------------------------------------- what arrives
    def midi(self, m):
        """One stage.midi.Msg. Anything odd is dropped."""
        if self.source not in ("orba", "midi"):
            return
        try:
            self._midi(m)
        except Exception:                                # noqa: BLE001  an instrument must never stop a show
            pass

    def _midi(self, m):
        kind, t = m.kind, float(m.t)
        if not math.isfinite(t):
            return
        self.heard = m.port
        if kind == "note_on":
            hard = _unit(m.val / 127.0)
            self.notes[(m.port, m.ch, m.num)] = [t, hard]
            self.poly_press.pop((m.ch, m.num), None)
            self.pitch = pitch01(m.num)
            self._pad(m.num, t, hard)
            self.hit(t, hard)
        elif kind == "note_off":
            self.notes.pop((m.port, m.ch, m.num), None)
            if self.notes:
                self.pitch = pitch01(next(reversed(self.notes))[2])
        elif kind == "pitchbend":
            v = m.val / 16383.0
            self._moved(abs(v - self.bends.get(m.ch, 0.5)))
            self.bends[m.ch], self.bend_last = v, m.ch
            self._alive(m.ch, t)
        elif kind == "chanpress":
            self.chan_press[m.ch] = m.val / 127.0
            self._alive(m.ch, t)
        elif kind == "polypress":
            self.poly_press[(m.ch, m.num)] = m.val / 127.0
            for k, n in self.notes.items():
                if k[1:] == (m.ch, m.num):
                    n[0] = t
        elif kind == "cc" and m.num in (120, 123):
            self.notes = {k: n for k, n in self.notes.items() if k[0] != m.port}
        elif kind == "cc" and m.num not in SETTINGS_CC:
            v = m.val / 127.0
            old = self.cc.get(m.num)
            self.cc[m.num] = v
            if old is not None and old != v:             # the first value alone may be a setting sent at switch-on
                if m.num not in self.moves and len(self.moves) < MOVES:
                    self.moves.append(m.num)
                self._moved(abs(v - old))

    def _alive(self, ch, t):
        for k, n in self.notes.items():
            if k[1] == ch:
                n[0] = t

    def _moved(self, d):
        self.move = min(1.0, self.move + 2.0 * d)

    def _pad(self, note, t, hard):
        if note in self.pads:
            i = self.pads.index(note)
        elif len(self.pads) < PADS:
            i = len(self.pads)
            self.pads.append(note)
        else:
            i = min(range(PADS), key=lambda k: self.pad_used[k])
            self.pads[i] = note
        self.pad, self.pad_used[i], self.pad_env[i] = i, t, (t, 0.3 + 0.7 * hard)
        self.pad_n[i] += 1

    def release_all(self, t):
        self.notes.clear()
        self.s_held = False

    def hit(self, t, hard):
        """A hit at time t, 0..1 hard. Both ways of listening end here."""
        self.n += 1
        self.hard = hard = _unit(hard)
        v, left = 0.3 + 0.7 * hard, self.hit_v * math.exp(-max(t - self.hit_t, 0.0) / HIT_S)
        self.hit_t, self.hit_v = t, max(v, left)
        self.rate += 1.0 / BUSY_S
        if t - self.ring_t >= RING_GAP_S - 1e-3:
            fresh = min(max((t - self.ring_t) / RING_FULL_S, 0.0), 1.0)      # rings that follow closely are weaker: many bright ones at once flicker
            self.rings[self.ring_i] = (t, v * (0.4 + 0.6 * fresh), self.pitch)
            self.ring_i, self.ring_t = (self.ring_i + 1) % RINGS, t
        peak = 0.4 + 0.6 * hard
        if t - self.light_t >= LIGHT_GAP_S and peak > self.light:
            self.light_t, self.light_to = t, peak

    # ---------------------------------------------------------------- once a frame
    def step(self, t):
        if self.source == "none":
            return IDLE
        if not math.isfinite(t):
            t = self.t
        dt = min(max(t - self.t, 0.0), 0.25)
        self.t = t
        sound = self.source == "sound"
        if sound:
            self._listen()
        else:
            for k in [k for k, n in self.notes.items() if t - n[0] > STUCK_S]:
                del self.notes[k]
        held = self.s_held if sound else bool(self.notes)
        press, bend = self._press_bend(sound, held)
        if sound:
            self.level = self.s_level
        else:
            want = max(self.hard * (0.5 + 0.5 * math.exp(-max(t - self.hit_t, 0.0) / 0.8)), press) if held else 0.0
            self.level += (want - self.level) * (1.0 - math.exp(-dt / (0.015 if want > self.level else 0.25)))
            if held:
                self.bright = _unit(0.5 * self.hard + 0.25 * self.pitch + 0.25 * press)
        self.rate *= math.exp(-dt / BUSY_S)
        self.move *= math.exp(-dt / 0.4)
        if self.light < self.light_to:
            self.light = min(self.light_to, self.light + dt / LIGHT_RISE_S)
            if self.light >= self.light_to:
                self.light_to = 0.0
        else:
            self.light_to = 0.0
            self.light *= math.exp(-dt / LIGHT_FALL_S)
        env = self.hit_v * math.exp(-max(t - self.hit_t, 0.0) / HIT_S)
        self.whirl += (max(env, 0.5 * self.level) - self.whirl) * (1.0 - math.exp(-dt / 0.6))
        self.turn = (self.turn + dt * (0.01 + 0.11 * self.whirl)) % 1.0
        out = {"play.hit": env, "play.hard": self.hard, "play.held": 1.0 if held else 0.0, "play.since": _unit((t - self.hit_t) / SINCE_S),
               "play.pitch": self.pitch, "play.bright": self.bright, "play.level": _unit(self.level), "play.busy": _unit(self.rate / BUSY_FULL),
               "play.bend": bend, "play.press": press, "play.light": self.light, "play.turn": self.turn, "play.pad": self.pad / (PADS - 1),
               "play.move": self.move, "play.hit_n": self.n}
        for i in range(PADS):
            t0, v = self.pad_env[i]
            out[_PADS[i]] = v * math.exp(-max(t - t0, 0.0) / HIT_S) if v else 0.0
            out[_PADS[i] + "_n"] = self.pad_n[i]
        for i in range(MOVES):
            out[_MOVES[i]] = self.cc[self.moves[i]] if i < len(self.moves) else 0.0
        for (age, power, place), (t0, v, where) in zip(_RING, self.rings):
            out[age], out[power], out[place] = _unit((t - t0) / RING_S), v, where
        return out

    def _press_bend(self, sound, held):
        if sound:
            return (self.s_level if held else 0.0), self.s_bend
        if not self.notes:
            return 0.0, self.bends.get(self.bend_last, 0.5)
        _, ch, note = next(reversed(self.notes))
        return (max(self.poly_press.get((ch, note), 0.0), self.chan_press.get(ch, 0.0)),
                self.bends.get(ch, self.bends.get(self.bend_last, 0.5)))

    def _listen(self):
        if self.sound is None:
            return
        hits, now = self.sound.take()
        self.s_level, self.s_held, self.bright, self.s_bend = now["level"], now["held"], now["bright"], now["bend"]
        if now["note"] is not None:
            self.pitch = pitch01(now["note"])
        for t, hard in hits:
            self.hit(t, hard)
        if now["held"] and now["hard"] > self.hard:           # how hard it was shows a moment after the hit itself
            self.hard = now["hard"]
            self.hit_v = max(self.hit_v, 0.3 + 0.7 * self.hard)
            if self.light < self.light_to:
                self.light_to = max(self.light_to, 0.4 + 0.6 * self.hard)

    # ---------------------------------------------------------------- for the card's meter
    def packet(self, t):
        if self.source == "none":
            return dict(source="none")
        held = self.s_held if self.source == "sound" else bool(self.notes)
        return dict(source=self.source, hits=self.n, ago=round(min(max(t - self.hit_t, 0.0), 99.0), 2), hard=round(self.hard, 2), held=held,
                    pitch=round(self.pitch, 3), bright=round(self.bright, 2), level=round(_unit(self.level), 2), busy=round(_unit(self.rate / BUSY_FULL), 2),
                    pad=self.pad + 1 if self.pads else 0, pads=len(self.pads), moves=[f"CC {n}" for n in self.moves],
                    bends=bool(self.bends), presses=bool(self.chan_press or self.poly_press), heard=self.heard)
