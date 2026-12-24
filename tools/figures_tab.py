"""The Figures tab with its real picture, without a running Stage: the panel's stand-in server, and the program's own drawing beside it. For working on the tab and for its screenshots.

    python tools/figures_tab.py                 serves the panel and prints its address, until Ctrl+C
    with serve() as (address, mock): ...        the same for a script"""
import contextlib
import io
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _draw(mock, stop):
    import moderngl
    from PIL import Image
    from stage.play.draw import Drawer
    ctx = moderngl.create_standalone_context()
    d, size = Drawer(ctx), (800, 500)
    keep = ctx.simple_framebuffer((4, 4))
    fbo = ctx.framebuffer([ctx.texture(size, 4)])
    while not stop.is_set():
        show = mock.figures.show
        if show is not None:
            keep.use()
            tex = d.draw(show, size)
            fbo.use()
            fbo.clear(0, 0, 0, 1)
            if tex is not None:
                d.lay(tex, fbo, size, 1.0)
            b = io.BytesIO()
            Image.frombytes("RGB", size, fbo.read(components=3, alignment=1)).transpose(Image.FLIP_TOP_BOTTOM).save(b, "JPEG", quality=82)
            mock.figures_jpg = b.getvalue()
        time.sleep(0.05)


@contextlib.contextmanager
def serve(token="figures", mapped=False):
    from stage.panel import dev_server
    from stage.play import testroom
    httpd, mock, stop = dev_server.serve(0, token, silent=False, monitors=True, quiet=True)
    if mapped:
        mock.mapping.command(dict(cmd="surf", op="replace", surfaces=testroom.surfaces()))
    end = threading.Event()
    threading.Thread(target=_draw, args=(mock, end), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/?k={token}", mock
    finally:
        end.set()
        stop()


if __name__ == "__main__":
    with serve() as (address, _):
        print(address + "#figures")
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                time.sleep(1)
