"""Text layers: what a text cell holds, how its lines are laid out, and what its animation shows at a beat. Pure Python and
numpy: no fonts are opened here (stage.glyphs does that) and nothing is drawn (stage.render.textlayer).

A text cell is the generator "text" (clip id "gen:text", controls stage.effects.GENERATORS["text"]) plus the slot
option `text`: {text, font, lyrics}. Until something is typed into it, it draws nothing at all.

Units: the frame is 2 high (y up, -1 .. 1) and 2 * aspect wide, as for every generator. `size` is the letters' em
height as a share of the frame height, so one em is 2 * size units.
"""
import math
import textwrap

import numpy as np

GEN = "text"
CLIP_ID = "gen:" + GEN
MAX_TEXT, MAX_LINES, MAX_FONT = 500, 12, 80
DEFAULT_FONT = "Montserrat Bold"            # bundled (stage/textfonts), so a show looks the same on another PC
ALIGNS = ("left", "center", "right")
ANIMS = ("none", "ticker", "scroll_up", "typewriter", "words", "one_word", "fade")
A_NONE, A_TICKER, A_SCROLL, A_TYPE, A_WORDS, A_ONE, A_FADE = range(len(ANIMS))
LAYER_NAME = "Text"                         # the layer the quick action makes on top of the others
LYRIC_WRAP, LYRIC_LINES = 32, 3
TYPE_PER_BEAT = 4.0                         # typewriter: letters a beat at speed 1
TICKER_BEATS = 16.0                         # ticker: beats to cross one frame width at speed 1
SCROLL_BEATS = 16.0                         # scroll up: beats to cross one frame height at speed 1
HOLD_TICKS = 4                              # `repeat`: at least this many beats (words) or letters' beats before it starts again
FADE_IN, FADE_HOLD, FADE_OUT, FADE_DARK = 4.0, 6.0, 4.0, 2.0       # beats at speed 1
TICKER_GAP = "   \u2022   "                 # between the lines of a text that runs along one line


def clean_text(v):
    """The text as it is kept: line breaks stay, tabs become spaces, control characters go; at most MAX_TEXT characters
    and MAX_LINES lines. Raises ValueError for anything that is not text or is too long (never cut silently)."""
    if v is None:
        return ""
    if not isinstance(v, str):
        raise ValueError("text must be text")
    if len(v) > 4 * MAX_TEXT:
        raise ValueError(f"text: at most {MAX_TEXT} characters")
    v = v.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n").replace("\t", "    ")
    import unicodedata
    # joiners (Cf: ZWJ, ZWNJ) stay; other invisible formatting, controls and lone surrogates go
    v = "".join(ch for ch in v if ch == "\n" or ch in "\u200c\u200d" or unicodedata.category(ch)[0] != "C")
    v = unicodedata.normalize("NFC", v)
    if len(v) > MAX_TEXT:
        raise ValueError(f"text: at most {MAX_TEXT} characters")
    if v.count("\n") >= MAX_LINES:
        raise ValueError(f"text: at most {MAX_LINES} lines")
    return v


def clean_font(v):
    if v is None:
        return ""
    if not isinstance(v, str) or len(v) > MAX_FONT or any(ord(ch) < 32 for ch in v):
        raise ValueError(f"font must be a font name of at most {MAX_FONT} characters")
    v = v.strip()
    if any(ch in v for ch in "\\/:"):
        raise ValueError("font is the name of an installed font, not a file")
    return v


DEFAULT = dict(text="", font="", lyrics=False)


def clean_slot(v, slot=None):
    """The slot option `text`: {text, font, lyrics}. A partial dict keeps the rest of what the slot has; None empties it.
    Only a text cell takes it."""
    if v is None:
        return None
    if slot is not None and getattr(slot, "clip_id", None) != CLIP_ID:
        raise ValueError("text: only a text cell takes text (put the generator \"text\" there first)")
    if not isinstance(v, dict):
        raise ValueError("text must be an object {text, font, lyrics}")
    bad = [k for k in v if k not in DEFAULT]
    if bad:
        raise ValueError(f"text: unknown field {str(bad[0])[:32]!r}")
    out = dict(DEFAULT, **(getattr(slot, "text", None) or {}))
    if "text" in v:
        out["text"] = clean_text(v["text"])
    if "font" in v:
        out["font"] = clean_font(v["font"])
    if "lyrics" in v:
        if not isinstance(v["lyrics"], bool):
            raise ValueError("lyrics must be true or false")
        out["lyrics"] = v["lyrics"]
    return out


def shown_text(opt, lyric_line=""):
    """What the cell shows now: its text, or (with `lyrics` on) the last heard line, wrapped."""
    if not isinstance(opt, dict):
        return ""
    if opt.get("lyrics"):
        line = " ".join(str(lyric_line or "").split())
        return "\n".join(textwrap.wrap(line, LYRIC_WRAP, max_lines=LYRIC_LINES, placeholder=" \u2026"))
    return opt.get("text") or ""


def fit_size(text, size=0.16, aspect=16.0 / 9.0):
    """A size at which a text of this shape stays inside the frame (an estimate: a wide letter is about 0.72 em). Used by the
    quick action only, once; the size control is never touched behind the operator's back."""
    lines = text.split("\n") or [""]
    longest = max(len(x) for x in lines) or 1
    return round(max(0.03, min(size, 0.9 * aspect / (0.72 * longest), 0.8 / (1.15 * len(lines)))), 4)


# ------------------------------------------------------------------------------------------------ clusters and layout

def clusters(line):
    """The line as user-visible letters: a base character with the marks, joiners and variation selectors that follow
    it. (No shaping: Arabic and Indic scripts are drawn letter by letter, see README, known limits.)"""
    import unicodedata
    out = []
    join = False
    for ch in line:
        glue = unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Mc") or ch in "\u200d\u200c\ufe0e\ufe0f"
        if out and (glue or join):
            out[-1] += ch
        else:
            out.append(ch)
        join = ch == "\u200d"
    return out


def _by_word(cl, choose):
    out, run = [], []
    for ch in cl + [" "]:
        if not ch.isspace():
            run.append(ch)
            continue
        if run:
            out += choose(run)
            run = []
        out.append(ch)
    return out[:-1]


def one_line(text):
    """A text of several lines on one line, for the ticker."""
    return TICKER_GAP.join(x.strip() for x in text.split("\n") if x.strip())


class Layout:
    """Where every visible letter of a text sits, in em, before letter spacing: arrays over the drawn letters.
    `measure(cluster) -> advance` comes from the font (stage.glyphs). Letter and line spacing, size and alignment are
    applied by `place`, so they can move with the music at no cost."""

    def __init__(self, text, measure, choose=None):
        """`choose(the letters of one word)` may replace each by a key of its own (the letter and its font), which is then
        what `measure` gets and `glyphs` holds: a word is never drawn in two fonts when one has all of it."""
        self.lines = text.split("\n")
        glyph, x, idx, line, word, char = [], [], [], [], [], []
        self.widths, self.counts = [], []
        w = c = 0
        for li, s in enumerate(self.lines):
            pen, inword = 0.0, False
            cl = clusters(s)
            if choose is not None:
                cl = _by_word(cl, choose)
            for i, ch in enumerate(cl):
                space = isinstance(ch, str) and ch.isspace()
                if space:
                    if inword:
                        w += 1
                    inword = False
                else:
                    inword = True
                if not space:
                    glyph.append(ch); x.append(pen); idx.append(i); line.append(li); word.append(w); char.append(c)
                pen += measure(ch)
                c += 1
            if inword:
                w += 1
            self.widths.append(pen)
            self.counts.append(len(cl))
        self.glyphs = glyph
        self.x, self.i = np.array(x, np.float32), np.array(idx, np.float32)
        self.line, self.word = np.array(line, np.int32), np.array(word, np.int32)
        self.char = np.array(char, np.int32)
        self.words, self.chars = w, c
        self.width0, self.count0 = np.array(self.widths, np.float32), np.array(self.counts, np.float32)

    def place(self, align=1, spacing=0.0, line=1.15, cap=0.7):
        """(x, y, width, height) in em: the pen position of every letter, the whole block centred on (0, 0)."""
        widths = self.width0 + np.maximum(self.count0 - 1.0, 0.0) * spacing
        total = float(widths.max()) if len(widths) else 0.0
        a = min(max(int(align), 0), 2)
        left = -0.5 * total + (total - widths) * (0.5 * a)
        n = len(self.lines)
        height = (n - 1) * line + cap
        top = 0.5 * height - cap                         # the first line's baseline
        if not len(self.x):
            return self.x, self.x, total, height
        return left[self.line] + self.x + self.i * spacing, top - self.line * np.float32(line), total, height


# ------------------------------------------------------------------------------------------------ animation

class Anim:
    """The animation's own clock for one playing text cell, stepped once a frame by the transport. `run` is beats times speed
    since the launch (so a driven speed never jumps); `ticks` counts beat lines passed (the words land on the beat even
    when the clip was launched between two)."""

    def __init__(self):
        self.run = 0.0
        self.ticks, self.since = 0, 0.0
        self._last = None
        self._sig = None

    def step(self, beat, dbeat, speed, sig=None):
        """beat: the clock now; dbeat: beats since the last step (since the launch line on the first). A new `sig` (another
        text or another animation) starts again."""
        if sig != self._sig:
            self._sig, self.run, self.ticks, self.since, self._last = sig, 0.0, 0, 0.0, None
        dbeat = dbeat if math.isfinite(dbeat) and dbeat > 0.0 else 0.0
        self.run += dbeat * speed
        if not math.isfinite(self.run) or abs(self.run) > 1e7:
            self.run = 0.0
        self.since += dbeat
        rate = abs(speed)
        if rate <= 1e-6:
            return
        # the words' grid: 1 a beat at speed 1, on whole multiples of the beat. A driven speed is held between two lines
        n = math.floor(beat * rate + 1e-6)
        last = self._last
        if last is not None and last[1] == rate and n > last[0]:
            self.ticks += n - last[0]
            self.since = max(beat - n / rate, 0.0)
        self._last = (n, rate)

    def state(self):
        return dict(run=self.run, ticks=self.ticks, since=self.since)


def still(kind):
    """(run, ticks) at which an animation shows the whole text (for the preview)."""
    if kind == A_TICKER:
        return TICKER_BEATS * 0.5, 0
    if kind == A_SCROLL:
        return SCROLL_BEATS * 0.5, 0
    return (FADE_IN if kind == A_FADE else 1e6 if kind == A_TYPE else 0.0), (0 if kind == A_ONE else 1 << 20)


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def reveal(kind, lay, st, repeat, speed=1.0):
    """(alpha per letter or None for all of them, whole-text alpha) of an animation at state `st` (Anim.state)."""
    run = abs(st.get("run", 0.0))
    if kind == A_TYPE and lay.chars:
        n = run * TYPE_PER_BEAT
        if repeat:
            n %= lay.chars + HOLD_TICKS * TYPE_PER_BEAT
        return np.clip(n + 1.0 - lay.char, 0.0, 1.0) >= 1.0 - 1e-6, 1.0
    if kind in (A_WORDS, A_ONE) and lay.words:
        k, since = st.get("ticks", 0), st.get("since", 0.0)
        pop = _smooth(0.35 + since * 5.0)                # it lands at once and settles within an eighth of a beat
        if kind == A_ONE:
            return np.where(lay.word == k % lay.words, np.float32(pop), np.float32(0.0)), 1.0
        if repeat:
            k %= 4 * math.ceil((lay.words + HOLD_TICKS - 1) / 4.0)      # a whole number of bars
        return np.where(lay.word < k, np.float32(1.0), np.where(lay.word == k, np.float32(pop), np.float32(0.0))), 1.0
    if kind == A_FADE:
        t = run
        if repeat:
            t %= FADE_IN + FADE_HOLD + FADE_OUT + FADE_DARK
            if t > FADE_IN + FADE_HOLD:
                return None, 1.0 - _smooth((t - FADE_IN - FADE_HOLD) / FADE_OUT)
        return None, _smooth(t / FADE_IN)
    return None, 1.0


def travel(kind, run, width, height, aspect):
    """(dx, dy) in units for the texts that move. The ticker comes in from the right (from the left at a negative speed),
    leaves on the other side and comes round again; so does the upward scroll."""
    if kind == A_TICKER:
        span = 2.0 * aspect + width
        off = (run / TICKER_BEATS * 2.0 * aspect) % span
        return aspect + 0.5 * width - off, 0.0
    if kind == A_SCROLL:
        span = 2.0 + height
        off = (run / SCROLL_BEATS * 2.0) % span
        return 0.0, -1.0 - 0.5 * height + off
    return 0.0, 0.0
