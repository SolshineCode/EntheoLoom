"""Wait for the graphics card with Python's lock released.

When the card is busy, the driver makes some ordinary drawing call wait for it. moderngl keeps Python's lock during
its calls, so the wait also stops every other thread, the sound analysis among them: on a heavy scene the audio fell
behind, the picture reacted late and recordings had holes. Waiting here, at the end of the frame, through ctypes
(which releases the lock) means the next frame's drawing calls find the card ready."""
import ctypes
import sys

LOAD = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL


def library_name(platform=sys.platform):
    if platform == "win32":
        return "opengl32"
    if platform == "darwin":
        return "/System/Library/Frameworks/OpenGL.framework/OpenGL"
    return "libGL.so.1"


def make_finish(load=LOAD):
    """A function that returns when the card has drawn everything asked of it (the current context's glFinish)."""
    state = []

    def finish():
        if not state:
            try:
                state.append(load(library_name()).glFinish)
            except (OSError, AttributeError):
                state.append(None)                        # no such library here: run without the wait
        if state[0] is not None:
            state[0]()

    return finish


finish = make_finish()
