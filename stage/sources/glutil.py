"""GL helpers shared by the live sources: the texture a source draws into, the handle the compositor binds, and the
state save / restore around the few GL calls a source makes.

The compositor samples a `sampler2DArray`, a Spout texture and a camera upload are plain 2D textures. `LiveTexture`
therefore keeps ONE immutable 2D texture (the thing Spout copies into, or a camera uploads into) and exposes it to the
shader as a one-layer array. With GL_ARB_texture_view (core 4.3, present on NVIDIA 3.3 contexts too) the array is a
*view* of the same storage: no copy at all. Without it the array is a separate texture and `publish()` copies the 2D
texture into layer 0 on the GPU (glCopyImageSubData, or an FBO and glCopyTexSubImage3D on older drivers).

Every GL call here must be made on the render thread that owns the context.
"""
import logging
import sys

import OpenGL

if "OpenGL.GL" not in sys.modules:  # the same per call glGetError saving the clip cache makes
    OpenGL.ERROR_CHECKING = False
    OpenGL.ERROR_LOGGING = False
from OpenGL import GL as gl  # noqa: E402

log = logging.getLogger("stage.sources.gl")

FORMAT_LIVE = "live"
FORMAT_LIVE_ID = 3        # hap 0, hap_alpha 1, hap_q 2 are the clip cache's


def save_state():
    """The GL state a source touches: active unit, 2D and 2D-array bindings, draw / read framebuffer, unpack buffer."""
    g = gl.glGetIntegerv
    return (int(g(gl.GL_ACTIVE_TEXTURE)), int(g(gl.GL_TEXTURE_BINDING_2D)), int(g(gl.GL_TEXTURE_BINDING_2D_ARRAY)),
            int(g(gl.GL_DRAW_FRAMEBUFFER_BINDING)), int(g(gl.GL_READ_FRAMEBUFFER_BINDING)),
            int(g(gl.GL_PIXEL_UNPACK_BUFFER_BINDING)))


def restore_state(s):
    active, b2d, b2da, draw, read, pbo = s
    gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, draw)
    gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, read)
    gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, pbo)
    gl.glActiveTexture(active)                   # the bindings below were read from this unit
    gl.glBindTexture(gl.GL_TEXTURE_2D, b2d)
    gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, b2da)


def drain_errors():
    first = 0
    for _ in range(16):
        e = gl.glGetError()
        if e == 0:
            break
        first = first or e
    return first


class LiveTexture:
    """RGBA8 picture storage for one live source. `tex2d` is the 2D texture to fill; `array` is what the
    compositor binds (a one-layer 2D array texture). Row 0 is the TOP of the picture, like a clip's layer."""

    def __init__(self, ctx, width, height, force_copy=False):
        self.width, self.height = int(width), int(height)
        ext = getattr(ctx, "extensions", None) or set()
        ver = int(getattr(ctx, "version_code", 330) or 330)
        storage = ver >= 420 or "GL_ARB_texture_storage" in ext
        view = storage and not force_copy and (ver >= 430 or "GL_ARB_texture_view" in ext)
        self._copy_image = ver >= 430 or "GL_ARB_copy_image" in ext
        self.nbytes = self.width * self.height * 4 * (1 if view else 2)
        saved = save_state()
        self.tex2d = self.array = self._fbo = None
        try:
            drain_errors()
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
            self.tex2d = int(gl.glGenTextures(1))
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.tex2d)
            if storage:
                gl.glTexStorage2D(gl.GL_TEXTURE_2D, 1, gl.GL_RGBA8, self.width, self.height)
            else:
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, self.width, self.height, 0, gl.GL_RGBA,
                                gl.GL_UNSIGNED_BYTE, None)
            self._params(gl.GL_TEXTURE_2D)
            self.array = int(gl.glGenTextures(1))
            self.mode = "copy"
            if view:
                gl.glTextureView(self.array, gl.GL_TEXTURE_2D_ARRAY, self.tex2d, gl.GL_RGBA8, 0, 1, 0, 1)
                if drain_errors() == 0:
                    self.mode = "view"
            if self.mode == "copy":
                self.nbytes = self.width * self.height * 8
                if view:                                  # the view call failed: use a fresh name for storage
                    gl.glDeleteTextures(1, [self.array])
                    self.array = int(gl.glGenTextures(1))
                gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self.array)
                if storage:
                    gl.glTexStorage3D(gl.GL_TEXTURE_2D_ARRAY, 1, gl.GL_RGBA8, self.width, self.height, 1)
                else:
                    gl.glTexImage3D(gl.GL_TEXTURE_2D_ARRAY, 0, gl.GL_RGBA8, self.width, self.height, 1, 0, gl.GL_RGBA,
                                    gl.GL_UNSIGNED_BYTE, None)
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self.array)
            self._params(gl.GL_TEXTURE_2D_ARRAY)
            err = drain_errors()
            if err:
                raise RuntimeError("could not allocate a live texture" +
                                   (" (out of video memory)" if err == 0x505 else f" (GL error 0x{err:X})"))
        except BaseException:
            self.release()
            raise
        finally:
            restore_state(saved)

    @staticmethod
    def _params(target):
        for p, v in ((gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR),
                     (gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE), (gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE),
                     (gl.GL_TEXTURE_BASE_LEVEL, 0), (gl.GL_TEXTURE_MAX_LEVEL, 0)):
            gl.glTexParameteri(target, p, v)

    def publish(self):
        """Make what was written into `tex2d` visible through `array`. Free in view mode; a GPU copy otherwise.
        Call with the state saved (it binds framebuffers in the fallback)."""
        if self.mode == "view":
            return
        if self._copy_image:
            gl.glCopyImageSubData(self.tex2d, gl.GL_TEXTURE_2D, 0, 0, 0, 0, self.array, gl.GL_TEXTURE_2D_ARRAY, 0,
                                  0, 0, 0, self.width, self.height, 1)
            return
        if self._fbo is None:
            self._fbo = int(gl.glGenFramebuffers(1))
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, self._fbo)
        gl.glFramebufferTexture2D(gl.GL_READ_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self.tex2d, 0)
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self.array)
        gl.glCopyTexSubImage3D(gl.GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 0, 0, self.width, self.height)

    def release(self):
        for name, fn in (("array", gl.glDeleteTextures), ("tex2d", gl.glDeleteTextures)):
            tid = getattr(self, name, None)
            if tid is not None:
                try:
                    fn(1, [tid])
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, name, None)
        if getattr(self, "_fbo", None) is not None:
            try:
                gl.glDeleteFramebuffers(1, [self._fbo])
            except Exception:  # noqa: BLE001
                pass
            self._fbo = None


class LiveHandle:
    """The cache-handle interface the compositor reads: `frames_ready`, `frames`, `width`, `height`, `format`,
    `format_id`, `bind(unit)`. A live view of its source, so it stays valid across size changes."""
    frames = 1
    format = FORMAT_LIVE
    format_id = FORMAT_LIVE_ID
    has_alpha = False
    premultiplied = False

    def __init__(self, source):
        self._s = source

    @property
    def frames_ready(self):
        return self._s.frames_ready

    complete = property(lambda self: self._s.frames_ready >= 1)
    width = property(lambda self: self._s.width)
    height = property(lambda self: self._s.height)
    glo = property(lambda self: self._s.texture_id)

    def bind(self, unit=0):
        """Bind the array texture to `unit` and leave that unit active (as the clip handle does)."""
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, self._s.texture_id or 0)
