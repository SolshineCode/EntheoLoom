"""stage.gpu_wait: wait for the graphics card with Python's lock released, so the audio thread keeps running."""
import ctypes

import pytest

from stage import gpu_wait


@pytest.mark.parametrize("platform, name", [("win32", "opengl32"), ("linux", "libGL.so.1"),
                                            ("darwin", "/System/Library/Frameworks/OpenGL.framework/OpenGL")])
def test_the_library_for_each_platform(platform, name):
    assert gpu_wait.library_name(platform) == name


class Lib:
    def __init__(self):
        self.calls = 0

    def glFinish(self):
        self.calls += 1


def test_finish_calls_glfinish_and_loads_the_library_once():
    lib, loads = Lib(), []
    finish = gpu_wait.make_finish(lambda name: loads.append(name) or lib)
    finish()
    finish()
    assert lib.calls == 2 and len(loads) == 1


def test_a_machine_without_the_library_runs_without_the_wait():
    loads = []

    def missing(name):
        loads.append(name)
        raise OSError("no such library")

    finish = gpu_wait.make_finish(missing)
    finish()
    finish()
    assert len(loads) == 1


def test_the_default_loader_is_one_that_releases_the_lock():
    assert gpu_wait.LOAD is not ctypes.PyDLL          # PyDLL would hold the lock through the call
    assert gpu_wait.LOAD in (ctypes.CDLL, getattr(ctypes, "WinDLL", ctypes.CDLL))
