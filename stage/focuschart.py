"""The focus chart: a still picture to turn a projector's lens by before a show.

Letters from large to small, rings in the middle and in the corners, groups of fine lines and a border, made for the output's own pixels
and drawn over everything the window shows, unwarped, one chart pixel on one projector pixel: a scaled or bent chart would be soft by
itself. Only a BLACKOUT is above it. It is drawn after the recorder and the monitors have their picture, so it is never in either.

One command, `focus_chart` (Engine), from the panel, the phone or OSC. Never saved: Stage always starts without it.

    {"cmd": "focus_chart", "on": true, "output": 0, "kind": "bright"}      `output` counts from 0; left out: every output

The picture is made on a thread of its own with Pillow and the font Stage ships; the render thread only uploads it once and draws a triangle.
"""
import threading

KINDS = ("bright", "dim", "inverted", "grid")
WORDS = ("The quick brown fox jumps over the lazy dog", "0123456789")
_INK = {"bright": ((0, 0, 0), (255, 255, 255)), "dim": ((0, 0, 0), (96, 96, 96)), "inverted": ((255, 255, 255), (0, 0, 0)), "grid": ((0, 0, 0), (200, 200, 200))}
MAX_SIDE = 8192


class FocusChart:
    """Which outputs show which chart. Written by the engine's command, read by the windows: one dict, replaced as a whole."""

    def __init__(self):
        self._on = {}                                    # output index -> kind
        self.error = ""                                  # why no chart can be drawn on this computer, in words
        self.charts = Charts(self._failed)

    def _failed(self, why):
        self.error = why

    def command(self, c, outputs=1):
        for k in c:
            if k not in ("cmd", "on", "output", "kind", "g"):
                raise ValueError(f"focus_chart: unknown field {str(k)[:32]!r}")
        if not isinstance(c.get("on"), bool):
            raise ValueError("focus_chart: on must be true or false")
        out = c.get("output")
        if out is not None and (isinstance(out, bool) or not isinstance(out, int) or not 0 <= out < max(1, outputs)):
            raise ValueError("focus_chart: output must be the number of an output, from 0, or left out for all of them")
        kind = c.get("kind")
        if kind is not None and kind not in KINDS:
            raise ValueError("focus_chart: kind must be one of " + ", ".join(KINDS))
        which = range(max(1, outputs)) if out is None else (out,)
        new = {} if out is None else dict(self._on)
        for k in which:
            if c["on"]:
                new[k] = kind or self._on.get(k) or KINDS[0]
            else:
                new.pop(k, None)
        self.error = ""
        self._on = new

    def kind(self, output):
        """The chart this output shows now, or None."""
        return self._on.get(output)

    def packet(self):
        on = self._on
        return dict(on=bool(on), outputs=sorted(on), kind=next(iter(on.values()), KINDS[0]), kinds=list(KINDS), error=self.error)


class Charts:
    """The pictures, made off the render thread and kept for the last few sizes. `get` never waits."""

    def __init__(self, failed=lambda why: None, keep=3):
        self._lock, self._made, self._making, self._failed, self._keep = threading.Lock(), {}, set(), failed, keep

    def get(self, w, h, kind):
        """RGB bytes of the chart, top row first, or None while it is being made."""
        key = (int(w), int(h), kind)
        with self._lock:
            if key in self._made:
                return self._made[key]
            if key in self._making or not (0 < key[0] <= MAX_SIDE and 0 < key[1] <= MAX_SIDE):
                return None
            self._making.add(key)
        threading.Thread(target=self._make, args=(key,), name="focus chart", daemon=True).start()
        return None

    def _make(self, key):
        data = None
        try:
            data = chart(*key).tobytes()
        except Exception as ex:
            self._failed(f"the focus chart could not be made: {type(ex).__name__}: {ex}")
        with self._lock:
            self._making.discard(key)
            self._made[key] = data                       # None too: a computer that cannot make it is not asked again
            while len(self._made) > self._keep:
                self._made.pop(next(iter(self._made)))


def _font(size):
    from PIL import ImageFont

    from .glyphs import BUNDLED, BUNDLED_DIR
    name, weight = BUNDLED["Montserrat Bold"]
    f = ImageFont.truetype(str(BUNDLED_DIR / name), size)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass                                             # a FreeType without variable fonts: the plain weight is as good to focus by
    return f


def chart(w, h, kind="bright"):
    """The chart as a Pillow RGB image of exactly w x h. Fine lines are 1, 2 and 3 real pixels at any size; the rest scales."""
    from PIL import Image, ImageDraw
    back, ink = _INK[kind]
    im = Image.new("RGB", (w, h), back)
    d = ImageDraw.Draw(im)
    k = min(w / 1920.0, h / 1080.0)
    px = lambda v: max(1, int(round(v * k)))             # noqa: E731
    cx, cy = w // 2, int(h * 0.53)

    def rings(x, y, r, n=7):
        for i in range(1, n + 1):
            q = r * i / n
            d.ellipse((x - q, y - q, x + q, y + q), outline=ink, width=max(1, px(2)))
        d.line((x - r, y, x + r, y), fill=ink)
        d.line((x, y - r, x, y + r), fill=ink)

    def line(y, text, size):
        size = max(9, int(round(size * k)))
        f = _font(size)
        while size > 9 and d.textlength(text, font=f) > w * 0.8:
            size -= 1
            f = _font(size)
        d.text((cx, y), text, font=f, fill=ink, anchor="ma")
        return y + int(size * 1.35)

    d.rectangle((0, 0, w - 1, h - 1), outline=ink, width=max(1, px(2)))      # the outermost pixels: is all of the picture on the wall?
    m, r = px(110), px(84)
    if kind == "grid":                                    # keystone: straight lines, square cells, round circles
        step = h / 9.0
        for i in range(-int(w / step), int(w / step) + 1):
            x = w / 2.0 + i * step
            if 0 < x < w:
                d.line((x, 0, x, h), fill=ink, width=max(1, px(2)) if i == 0 else 1)
        for i in range(1, 9):
            d.line((0, i * step, w, i * step), fill=ink)
        d.line((0, h / 2.0, w, h / 2.0), fill=ink, width=max(1, px(2)))
        d.line((0, 0, w, h), fill=ink)
        d.line((0, h, w, 0), fill=ink)
        for x, y, q in ((w / 2.0, h / 2.0, h * 4 / 9.0), (w / 2.0, h / 2.0, h * 2 / 9.0), (step, step, step), (w - step, step, step),
                        (step, h - step, step), (w - step, h - step, step)):
            d.ellipse((x - q, y - q, x + q, y + q), outline=ink, width=max(2, px(3)))
        f = _font(max(9, px(34)))
        text = "Straight: lines are straight and circles are round"
        half = d.textlength(text, font=f) / 2 + px(14)
        d.rectangle((cx - half, h / 2.0 - px(34), cx + half, h / 2.0 + px(34)), fill=back, outline=ink)
        d.text((cx, h / 2.0), text, font=f, fill=ink, anchor="mm")
        return im
    for x, y in ((m, m), (w - 1 - m, m), (m, h - 1 - m), (w - 1 - m, h - 1 - m), (cx, cy)):
        rings(x, y, r)
    y = px(50)
    for size, text in ((120, "FOCUS"), (72, "Turn the lens until this is sharp"), (48, WORDS[0]), (34, " ".join(WORDS)), (24, " ".join(WORDS))):
        y = line(y, text, size)
    y = cy + r + px(26)
    for size in (24, 34, 48, 72):
        y = line(y, "Sharp edges, thin lines, small letters", size)
    for side in (0.17, 0.83):                             # upright and lying lines, 1, 2 and 3 real pixels thick with gaps as wide
        x0, y0, high = int(w * side - 34), int(cy - px(60)), max(12, px(48))
        x = x0
        for t in (1, 2, 3):
            for i in range(6):
                d.rectangle((x, y0, x + t - 1, y0 + high), fill=ink)
                x += 2 * t
            x += 6
        y = y0 + high + px(16)
        for t in (1, 2, 3):
            for i in range(5):
                d.rectangle((x0, y, x0 + max(24, px(90)), y + t - 1), fill=ink)
                y += 2 * t
            y += 4
    return im


_VERT = "#version 330\nvoid main() { vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }"
_FRAG = """#version 330
uniform sampler2D tex; uniform int high; out vec4 color;
void main() { ivec2 p = ivec2(gl_FragCoord.xy); color = vec4(texelFetch(tex, ivec2(p.x, high - 1 - p.y), 0).rgb, 1.0); }"""


class FocusPainter:
    """Draws the chart into one window's back buffer, pixel for pixel. That window's thread and context only."""

    def __init__(self, ctx, charts):
        self.ctx, self.charts = ctx, charts
        self.prog = self.vao = self.tex = self._key = None

    def draw(self, target, fw, fh, kind):
        """True when it was drawn (the first frames after switching it on, the picture may not be ready yet)."""
        key = (int(fw), int(fh), kind)
        if self.tex is None or self._key != key:
            data = self.charts.get(*key)
            if data is None:
                return False
            if self.prog is None:
                self.prog = self.ctx.program(vertex_shader=_VERT, fragment_shader=_FRAG)
                self.vao = self.ctx.vertex_array(self.prog, [])
            if self.tex is not None:
                self.tex.release()
            self.tex, self._key = self.ctx.texture(key[:2], 3, data, alignment=1), key
        import moderngl
        target.use()
        self.ctx.viewport = (0, 0, key[0], key[1])
        self.ctx.disable(moderngl.BLEND)
        self.tex.use(0)
        self.prog["tex"].value, self.prog["high"].value = 0, key[1]
        self.vao.render(moderngl.TRIANGLES, vertices=3)
        return True

    def release(self):
        for part in (self.tex, self.vao, self.prog):
            if part is not None:
                part.release()
        self.prog = self.vao = self.tex = self._key = None
