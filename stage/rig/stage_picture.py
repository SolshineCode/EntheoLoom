"""Stage's own mapped picture as an array: the output pass (stage.mapping.output_pass) over a picture we hand it."""
import numpy as np


class StagePicture:
    """`draw(store, rgb, size)` -> the projector's picture (h, w, 3). Without a context it makes one of its own, off screen."""

    def __init__(self, ctx=None):
        import moderngl
        self.own = ctx is None
        self.ctx = ctx or moderngl.create_standalone_context(require=330)
        self.tex = self.win = None

    def draw(self, store, rgb, size):
        from stage.mapping.output_pass import OutputView
        rgb = np.asarray(rgb)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        h, w = rgb.shape[:2]
        tex = self.ctx.texture((w, h), 3, np.ascontiguousarray(rgb[::-1]).tobytes(), alignment=1)
        tex.repeat_x = tex.repeat_y = False
        col = self.ctx.texture(size, 4)
        fbo = self.ctx.framebuffer([col])
        view = OutputView(self.ctx, store, tex, (w, h))
        try:
            mode = view.draw(fbo, size[0], size[1], 1 / 60)
            if mode != "mapped":
                raise RuntimeError(f"Stage drew the picture as '{mode}', not mapped")
            a = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8).reshape(size[1], size[0], 3)
            return a[::-1].copy()
        finally:
            view.release()
            for o in (fbo, col, tex):
                o.release()

    __call__ = draw

    def close(self):
        if self.own:
            self.ctx.release()
