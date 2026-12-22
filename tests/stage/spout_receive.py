"""A separate program that receives one Spout sender: `python spout_receive.py NAME SECONDS`. Prints one JSON line:
{size: [w, h] or null, gpu, corners: [top left, top right, bottom left, bottom right] as RGBA}. Used by the tests."""
import json
import sys
import time

import moderngl
import numpy as np
import SpoutGL


def main(name, seconds):
    ctx = moderngl.create_standalone_context(require=330)
    rcv = SpoutGL.SpoutReceiver()
    rcv.setReceiverName(name)
    tex, out, end = None, dict(size=None, gpu=None, corners=None), time.time() + seconds
    while time.time() < end and out["size"] is None:
        if name in rcv.getSenderList():
            ok = rcv.receiveTexture(tex.glo if tex else 0, 0x0DE1, False, 0)
            if rcv.isUpdated():
                tex = ctx.texture((rcv.getSenderWidth(), rcv.getSenderHeight()), 4)
            elif ok and tex is not None:
                fbo = ctx.framebuffer([tex])
                a = np.frombuffer(fbo.read(components=4), np.uint8).reshape(tex.size[1], tex.size[0], 4)     # row 0 = top
                out = dict(size=list(tex.size), gpu=bool(rcv.isGLDXReady()) and not rcv.getCPUshare(),
                           corners=[a[y, x].tolist() for y, x in ((4, 4), (4, -5), (-5, 4), (-5, -5))])
        time.sleep(0.02)
    rcv.releaseReceiver()
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
