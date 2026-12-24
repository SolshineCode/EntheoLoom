"""How a room scene would look on the shapes that are mapped now: one still picture, worked out beside the show without the graphics card. It never goes to the projector.

    jpg = draw(still, fit.surfaces, output, main)

still: the program picture as it was when the scene was saved (rows from the top, RGB), or None. The places are those of the show itself (SurfaceSet.source_matrix); curved grids are drawn as their plain
quad. The Room look and figures are not in it: they lie over the program picture, on the wall."""
import numpy as np

from ..mapping import cutout as K
from ..mapping import surfaces as S

WIDE = 720
BARE = (20, 22, 27)


def draw(still, surfaces, output, main=None, wide=WIDE):
    """(h, w, 3) uint8."""
    import cv2
    W, H = output
    w, h = wide, max(int(round(wide * H / W)), 2)
    k = np.array([[W / w, 0, 0.5 * W / w], [0, H / h, 0.5 * H / h], [0, 0, 1.0]])      # a pixel of the picture -> its place on the output
    out = np.full((h, w, 3), BARE, np.uint8).astype(np.float32)
    sset = S.SurfaceSet.from_dict(dict(output=[W, H], surfaces=surfaces), (W, H))
    for s in sset.surfaces:
        rings = (s.get("cut") or {}).get("rings") if K.active(s) else None
        rings = rings or [sset.polygon(s)]
        if not s["enabled"] or len(rings[0]) < 3:
            continue
        on = np.asarray(K.raster(dict(rings=[[tuple(p) for p in r] for r in rings]), (W, H), (w, h)))[::-1].astype(np.float32) / 255
        light = s["opacity"] * s["brightness"]
        if s["content"] == "main" and still is not None:
            sh, sw = still.shape[:2]
            m = np.array([[sw, 0, -0.5], [0, sh, -0.5], [0, 0, 1.0]]) @ np.asarray(sset.source_matrix(s), float) @ k
            col = cv2.warpPerspective(still, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        elif s["content"] == "main":
            col = np.full((h, w, 3), [90 * (0.35 + c) for c in s["color"]], np.float32)
        elif s["content"] == "solid":
            col = np.full((h, w, 3), [255 * c for c in s["color"]], np.float32)
        else:                                                          # black, or only its edge glows
            col = np.zeros((h, w, 3), np.float32)
        a = on[..., None]
        out = out * (1 - a) + col * light * a
        line = [np.round(np.asarray(r, float) * (w / W, h / H)).astype(np.int32) for r in rings]
        cv2.polylines(out, line, True, (255.0, 176.0, 88.0) if s["id"] == main else (88.0, 96.0, 110.0), 2 if s["id"] == main else 1, cv2.LINE_AA)
    return np.clip(out, 0, 255).astype(np.uint8)


def pack_jpg(rgb, quality=82):
    import cv2
    return cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def unpack_jpg(data):
    import cv2
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    return None if a is None else a[..., ::-1].copy()


def choices(sset, seen=None, most=6):
    """[{id, name, kind, part}]: the surfaces that can be the main one, the largest first; part: the percentage of the projector's picture that is seen of it."""
    from .pack import look_at
    seen = sorted((look_at(sset) if seen is None else seen).items(), key=lambda x: -x[1].area) if sset.surfaces else []
    return [dict(id=i, name=v.thing.name, kind=v.thing.kind, part=max(round(100 * v.area), 1)) for i, v in seen if v.area > 0.02][:most]
