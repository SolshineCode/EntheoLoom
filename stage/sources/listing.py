"""`list_sources()`: what the panel's Sources tab shows. Spout senders on this machine and cameras that opened."""
import logging
import threading

from ..spout_out import is_own_sender
from . import registry
from .camera import list_cameras

log = logging.getLogger("stage.sources.listing")

_spout = {"rcv": None}
_lock = threading.Lock()


def list_spout(receiver_factory=None):
    """`[{id, name, kind: 'spout', size, ok}]` for the senders Spout lists right now, without Stage's
    own output (stage.spout_out). No GL context is needed (it
    reads Spout's shared-memory sender list). `ok` is False for a sender whose name is not a valid id (too long for
    the model's 64 character clip id, or control characters), with `error` saying why."""
    out = []
    with _lock:
        try:
            if _spout["rcv"] is None or receiver_factory is not None:
                if receiver_factory is None:
                    import SpoutGL
                    receiver_factory = SpoutGL.SpoutReceiver
                _spout["rcv"] = receiver_factory()
            rcv = _spout["rcv"]
            names = [n for n in rcv.getSenderList() if not is_own_sender(n)]    # Stage's own output: a loop
            infos = {}
            for n in names:
                try:
                    info = rcv.getSenderInfo(n)
                    infos[n] = [int(info.width), int(info.height)] if info is not None else [0, 0]
                except Exception:  # noqa: BLE001
                    infos[n] = [0, 0]
        except Exception as ex:  # noqa: BLE001  SpoutGL missing or broken: no senders, not an error for the panel
            log.debug("spout list failed: %s", ex)
            _spout["rcv"] = None
            return []
    for n in names:
        item = dict(name=n, kind="spout", size=infos.get(n, [0, 0]))
        try:
            item["id"] = registry.make_id("spout", n)
            item["ok"] = item["size"][0] > 0 and item["size"][1] > 0
        except registry.SourceIdError as ex:
            item.update(id=None, ok=False, error=str(ex))
        out.append(item)
    return out


def list_sources(busy_cameras=(), include_cameras=True, camera_cache_s=30.0, camera_timeout=3.0, camera_opener=None,
                 spout_factory=None):
    """`[{id, name, kind: 'spout' | 'camera', size, ok}]`. Cameras are probed with `list_cameras` (an opened device
    lights its LED briefly, so the answer is cached `camera_cache_s` seconds; pass 0 to probe now). `busy_cameras`
    are the indexes a running `CameraSource` holds: they are not probed again and are reported as `ok: True` with
    `busy: True` and the size 0 x 0 unless the caller knows better."""
    out = list_spout(spout_factory)
    if include_cameras:
        busy = set(busy_cameras)
        for c in list_cameras(skip=busy, timeout=camera_timeout, opener=camera_opener, cache_s=camera_cache_s):
            out.append(dict(id=registry.make_id("camera", c["index"]), name=c["name"], kind="camera",
                            size=c["size"], ok=c["ok"]))
        for i in sorted(busy):
            out.append(dict(id=registry.make_id("camera", i), name=f"Camera {i}", kind="camera", size=[0, 0],
                            ok=True, busy=True))
    return out
