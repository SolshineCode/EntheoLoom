"""A worker of the speed test that notices when the window it was started from is gone (closed with the X, or killed): it stops, and
takes the temporary folder with it. The parent holds the worker's standard input open and never writes to it."""
import os
import shutil
import sys
import threading
import time


def watch(on_gone, folder, read=None, grace=8.0, leave=os._exit):
    """Calls `on_gone` when the parent has gone, waits `grace` seconds for an orderly end, then clears up and leaves whatever hangs."""
    if read is None:
        fd = sys.stdin.fileno()

        def read():                                              # not sys.stdin: Python ends with a crash while a thread waits inside it
            return os.read(fd, 1)

    def wait():
        try:
            while read():
                pass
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
