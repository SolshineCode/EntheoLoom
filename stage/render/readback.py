"""Asynchronous framebuffer readback that never waits on the GPU: a ring of pixel buffer objects, each with a fence.

What it is: `Readback.start(fbo, tag)` copies a framebuffer into the next free pixel buffer and drops a fence behind
the copy; `poll()` returns the copies whose fence has already passed (checked with a zero timeout), oldest first,
as (tag, bytes). If the GPU is still busy the copy simply stays in the ring for a later frame, and if the ring is
full `start` skips (counted in `skipped`) instead of waiting. Fences go through PyOpenGL on the current context. When
PyOpenGL's error check reports an error that other GL code left behind (moderngl never reads glGetError), the call
itself still succeeded: its result is taken from the error and the copy goes on.

What it is not: it decides nothing about what is read or when; callers (the monitor thumbnails and the output
flash limiter) do that. All calls must come from the thread that owns the GL context.
"""
from OpenGL import GL
from OpenGL.error import GLError
from OpenGL.raw.GL.VERSION.GL_3_2 import glClientWaitSync, glDeleteSync, glFenceSync

_READY = (int(GL.GL_ALREADY_SIGNALED), int(GL.GL_CONDITION_SATISFIED))
_FLUSH, _GPU_DONE = int(GL.GL_SYNC_FLUSH_COMMANDS_BIT), int(GL.GL_SYNC_GPU_COMMANDS_COMPLETE)


def _gl(fn, *args):
    """Call fn; if only a stale error from earlier GL code is reported, return the call's own result anyway."""
    try:
        return fn(*args)
    except GLError as e:
        return e.result


class Readback:
    def __init__(self, ctx, created, size, components=4, dtype="f1", ring=3):
        self.ctx, self.size, self.components, self.dtype = ctx, tuple(size), components, dtype
        nbytes = size[0] * size[1] * components * (4 if dtype == "f4" else 2 if dtype == "f2" else 1)
        self.bufs = [ctx.buffer(reserve=nbytes) for _ in range(ring)]
        created["readback"] += ring
        self.nbytes = nbytes * ring
        self._busy = []                      # [(buffer index, fence, tag)] oldest first
        self._free = list(range(ring))
        self.skipped = 0
        self.collected = 0

    def start(self, fbo, tag=None, viewport=None):
        if not self._free:
            self.skipped += 1
            return False
        i = self._free.pop(0)
        fbo.read_into(self.bufs[i], viewport=viewport, components=self.components, dtype=self.dtype, alignment=1)
        fence = _gl(glFenceSync, _GPU_DONE, 0)
        self._busy.append((i, fence, tag))
        return True

    def poll(self, want=None):
        """Copies that are complete, oldest first. want(tag) -> False drops a copy without reading it."""
        out = []
        while self._busy:
            i, fence, tag = self._busy[0]
            if int(_gl(glClientWaitSync, fence, _FLUSH, 0) or 0) not in _READY:
                break
            self._busy.pop(0)
            _gl(glDeleteSync, fence)
            if want is None or want(tag):
                out.append((tag, self.bufs[i].read()))
                self.collected += 1
            self._free.append(i)
        return out

    def release(self):
        for _, fence, _ in self._busy:
            try:
                glDeleteSync(fence)
            except Exception:
                pass
        self._busy = []
        for b in self.bufs:
            b.release()
        self.bufs = []
