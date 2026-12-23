"""A worker of the speed test that notices when the window it was started from is gone (closed with the X, or killed): it stops, and
takes the temporary folder with it. The parent holds the worker's standard input open and never writes to it."""
import os
import shutil
import sys
import threading
import time


def watch(on_gone, folder, stream=None, grace=8.0, leave=os._exit):
    """Calls `on_gone` when the parent has gone, waits `grace` seconds for an orderly end, then clears up and leaves whatever hangs."""
    stream = stream or sys.stdin.buffer

    def wait():
        try:
            stream.read()
        except (OSError, ValueError):
            pass
        try:
            on_gone()
        finally:
            time.sleep(grace)
            shutil.rmtree(folder, ignore_errors=True)
            leave(1)
    t = threading.Thread(target=wait, name="speed-test-orphan", daemon=True)
    t.start()
    return t
