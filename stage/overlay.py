"""The help overlay of the output window: a list of keys, drawn over the picture while H is held or toggled.

The text is rendered once with Pillow into an RGBA image and kept as a texture, so showing it costs one textured quad
and no text drawing at all. It is drawn by the app AFTER the recorder and the monitor have taken their picture, so it
is never in a recording or in the panel's monitor frame.
"""

MARGIN = 24
PAD = 18
SIZE_PX = 24


def _font(size):
    from PIL import ImageFont
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def help_image(lines, size=SIZE_PX):
    """(width, height, RGBA bytes) of the key list on a dark, half-transparent panel, or None without Pillow."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None
    font = _font(size)
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    boxes = [probe.textbbox((0, 0), ln or " ", font=font) for ln in lines]
    lh = max((b[3] for b in boxes), default=size) + 6
    w = max((b[2] for b in boxes), default=40) + 2 * PAD
    h = lh * len(lines) + 2 * PAD
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=14, fill=(8, 8, 12, 215), outline=(255, 180, 60, 255), width=2)
    for i, ln in enumerate(lines):
        d.text((PAD, PAD + i * lh), ln, font=font, fill=(255, 255, 255, 255) if i else (255, 190, 80, 255))
    return w, h, img.tobytes()


VERT = """#version 330
in vec2 pos; in vec2 uv; out vec2 v_uv;
void main() { v_uv = uv; gl_Position = vec4(pos, 0.0, 1.0); }
"""
FRAG = """#version 330
uniform sampler2D tex; in vec2 v_uv; out vec4 color;
void main() { color = texture(tex, v_uv); }
"""


class OverlayPainter:
    """Draws one RGBA image at the top left of the screen framebuffer. Render thread only (GL)."""

    def __init__(self, ctx):
        import moderngl
        self.ctx, self._gl = ctx, moderngl
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.vbo = ctx.buffer(reserve=16 * 4)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f 2f", "pos", "uv")])
        self.tex, self._key = None, None

    def draw(self, fw, fh, key, make_image):
        """key identifies the image (a new key makes a new texture); make_image() -> (w, h, bytes) is called only then."""
        if self.tex is None or self._key != key:
            img = make_image()
            if img is None:
                return False
            if self.tex is not None:
                self.tex.release()
            w, h, data = img
            self.tex = self.ctx.texture((w, h), 4, data)
            self.tex.filter = (self._gl.LINEAR, self._gl.LINEAR)
            self._key = key
        w, h = self.tex.size
        k = min(1.0, (fw - 2 * MARGIN) / float(w), (fh - 2 * MARGIN) / float(h))
        if k <= 0:
            return False
        x0, y0, x1, y1 = MARGIN, MARGIN, MARGIN + w * k, MARGIN + h * k
        nx = lambda px: px / fw * 2.0 - 1.0                               # noqa: E731
        ny = lambda py: 1.0 - py / fh * 2.0                               # noqa: E731
        quad = (nx(x0), ny(y0), 0.0, 0.0, nx(x0), ny(y1), 0.0, 1.0, nx(x1), ny(y0), 1.0, 0.0, nx(x1), ny(y1), 1.0, 1.0)
        import struct
        self.vbo.write(struct.pack("16f", *quad))
        ctx = self.ctx
        ctx.screen.use()
        ctx.viewport = (0, 0, fw, fh)
        ctx.enable(self._gl.BLEND)
        ctx.blend_func = self._gl.SRC_ALPHA, self._gl.ONE_MINUS_SRC_ALPHA
        self.tex.use(0)
        self.prog["tex"].value = 0
        self.vao.render(self._gl.TRIANGLE_STRIP)
        ctx.disable(self._gl.BLEND)
        ctx.blend_func = self._gl.DEFAULT_BLENDING
        return True

    def release(self):
        for part in (self.tex, self.vao, self.vbo, self.prog):
            try:
                if part is not None:
                    part.release()
            except Exception:
                pass
        self.tex = None
