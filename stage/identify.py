"""A big number in the middle of every screen for a few seconds: `python -m stage.identify [--seconds 4]`.

Stage starts it when someone presses "Show the numbers" (the `output_place` command, op identify). It is a process of
its own, so opening its small windows cannot hold up a frame of the show. The numbers are 1, 2, 3 ... in the order the
panel lists the screens. The windows never take the focus and let clicks through. Drawn with plain cleared rectangles
(a seven-segment digit): no shader, no font.
"""
import argparse
import sys
import time

SIDE = 320                                        # pixels, less on a small screen
BACK, INK = (0.05, 0.07, 0.10), (1.0, 0.69, 0.34)
#      a top, b right top, c right bottom, d bottom, e left bottom, f left top, g middle
SEGMENTS = ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcdfg")


def digit_bars(n, w, h):
    """[(x, y, w, h)] of the bars of digit n in a w x h window, y up from the bottom (as OpenGL counts)."""
    t = max(2, int(min(w, h) * 0.10))
    dw, dh = int(min(w, h) * 0.40), int(min(w, h) * 0.72)
    x0, y0 = (w - dw) // 2, (h - dh) // 2
    half = dh // 2
    bars = dict(a=(x0, y0 + dh - t, dw, t), d=(x0, y0, dw, t), g=(x0, y0 + half - t // 2, dw, t),
                b=(x0 + dw - t, y0 + half, t, dh - half), c=(x0 + dw - t, y0, t, half),
                f=(x0, y0 + half, t, dh - half), e=(x0, y0, t, half))
    return [bars[s] for s in SEGMENTS[n % 10]]


def place_of(info):
    """(x, y, w, h) of the number window on a display (name, w, h, x, y)."""
    _name, w, h, x, y = info
    side = min(SIDE, w // 2, h // 2)
    return x + (w - side) // 2, y + (h - side) // 2, side, side


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m stage.identify", description="Show a number on every screen.")
    ap.add_argument("--seconds", type=float, default=4.0)
    args = ap.parse_args(argv)
    import glfw
    import moderngl
    from .extra_outputs import _infos
    if not glfw.init():
        return 1
    try:
        wins = []
        for i, info in enumerate(_infos(glfw)):
            x, y, w, h = place_of(info)
            glfw.default_window_hints()
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
            for hint, on in ((glfw.DECORATED, False), (glfw.FLOATING, True), (glfw.FOCUSED, False), (glfw.FOCUS_ON_SHOW, False),
                             (glfw.VISIBLE, False), (glfw.AUTO_ICONIFY, False), (glfw.MOUSE_PASSTHROUGH, True)):
                glfw.window_hint(hint, on)
            win = glfw.create_window(w, h, f"Screen {i + 1}", None, None)
            if not win:
                return 1
            glfw.set_window_pos(win, x, y)
            glfw.set_window_size(win, w, h)                       # again: a screen with another scale may have changed it
            glfw.make_context_current(win)
            wins.append((win, moderngl.create_context(), i + 1))
        end = time.monotonic() + max(0.5, min(args.seconds, 30.0))
        for win, _ctx, _n in wins:
            glfw.show_window(win)
        while time.monotonic() < end:
            for win, ctx, n in wins:
                glfw.make_context_current(win)
                fw, fh = glfw.get_framebuffer_size(win)
                ctx.screen.clear(*BACK, viewport=(0, 0, fw, fh))
                for bar in digit_bars(n, fw, fh):
                    ctx.screen.clear(*INK, viewport=bar)
                glfw.swap_buffers(win)
            glfw.wait_events_timeout(0.1)
    finally:
        glfw.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
