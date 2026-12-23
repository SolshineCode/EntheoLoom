"""How good a mapping looks in a photo, without knowing the truth: all in camera pixels, as the camera sees it.

    straight    how far dots of one row or column lie from their own straight line (rms)
    even        how far all dots lie from the best evenly spaced, straight grid (rms)
    placed      how far they lie from where the picture was meant to be (rms, and the worst)
    edge        how far the lit area's edges lie from the wanted rectangle (rms), and `spill`: light outside it
    evenness    darkest twentieth over brightest twentieth of the lit area, in light
The dots are never used to make the mapping (that comes from the stripes)."""
import numpy as np


def find_dots(photo, dark, wanted, reach):
    """Centres (n, 2) of bright dots near the wanted places; nan where none is clear."""
    d = photo - dark
    out = np.full((len(wanted), 2), np.nan)
    h, w = d.shape
    for k, (x, y) in enumerate(wanted):
        x0, x1, y0, y1 = int(max(x - reach, 0)), int(min(x + reach + 1, w)), int(max(y - reach, 0)), int(min(y + reach + 1, h))
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        p = d[y0:y1, x0:x1]
        lo, hi = np.percentile(p, 20), np.percentile(p, 99)
        if hi - lo < 10.0:
            continue
        m = np.clip(p - (lo + 0.35 * (hi - lo)), 0, None)
        yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
        cx, cy = (m * xx).sum() / m.sum(), (m * yy).sum() / m.sum()
        m = m * (np.hypot(xx - cx, yy - cy) < 0.7 * reach)         # again round the centre, so a neighbour's edge does not pull
        if m.sum() > 0:
            out[k] = (m * xx).sum() / m.sum(), (m * yy).sum() / m.sum()
    return out


def _off_line(p):
    """Distances of points from their best line."""
    c = p - p.mean(0)
    return c @ np.linalg.svd(c, full_matrices=False)[2][1]


def _rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")


def dots(photo, dark, at, cols, rows, rect, lens=None):
    """at: the dots' places in the picture (0..1), row by row; rect: where the picture should be in the photo.
    With a `lens`, `rect` and all numbers are of the straightened view (the dots are still looked for in the photo as it is).
    Returns (numbers, the dots found)."""
    x0, y0, x1, y1 = rect
    want = np.array([x0, y0]) + at * (x1 - x0, y1 - y0)
    got = find_dots(photo, dark, want if lens is None else lens.redo(want), 0.45 * min((x1 - x0) / cols, (y1 - y0) / rows))
    got = got if lens is None else lens.undo(got)
    ok = np.isfinite(got[:, 0])
    out = dict(found=int(ok.sum()), of=len(at))
    if ok.sum() < 0.6 * len(at):
        return dict(out, straight=None, even=None, placed=None, placed_worst=None), got
    G, K = got.reshape(rows, cols, 2), ok.reshape(rows, cols)
    off = [_off_line(G[j][K[j]]) for j in range(rows) if K[j].sum() > 2] + [_off_line(G[:, i][K[:, i]]) for i in range(cols) if K[:, i].sum() > 2]
    A = np.hstack([at[ok], np.ones((ok.sum(), 1))])
    even = got[ok] - A @ np.linalg.lstsq(A, got[ok], rcond=None)[0]
    d = np.linalg.norm(got[ok] - want[ok], axis=1)
    return dict(out, straight=round(_rms(np.concatenate(off)), 3), even=round(_rms(np.linalg.norm(even, axis=1)), 3),
                placed=round(_rms(d), 3), placed_worst=round(float(d.max()), 3)), got


def lit_area(photo, dark, white, rect, gamma=2.2, lens=None):
    """photo: the surface all white; white: the photo of the projector's whole picture white."""
    if lens is not None and lens.bend:
        from .fit import straightened
        photo, dark, white = (straightened(np.asarray(p, np.float32), lens) for p in (photo, dark, white))
    d = photo - dark
    (x0, y0, x1, y1), (h, w) = rect, d.shape

    def light(p):
        return (np.clip(p, 0, 255) / 255) ** gamma
    full = light(white) - light(dark)
    share = (light(photo) - light(dark)) / np.maximum(full, 0.02)    # 1 where the projector gives all it can there
    err, span = [], 14
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    inner = (xx > x0 + 3) & (xx < x1 - 3) & (yy > y0 + 3) & (yy < y1 - 3)
    # `white` also has the light the rest of the lit room throws back, which one small surface does not get: its own middle is the measure
    usual = float(np.median(share[inner])) if inner.any() else 1.0
    share = share / max(usual, 0.05)
    for lines, edge, flip in ((share, x0, False), (share, x1, True), (share.T, y0, False), (share.T, y1, True)):
        lo, hi = (y0, y1) if lines is share else (x0, x1)
        a = int(edge - span)
        if a < 0 or a + 2 * span > lines.shape[1]:
            continue
        for k in range(int(lo + 0.05 * (hi - lo)), int(hi - 0.05 * (hi - lo)), 3):
            line = lines[k, a:a + 2 * span]
            line = line[::-1] if flip else line                     # from outside in
            up = np.nonzero(line > 0.5)[0]
            if not len(up) or up[0] == 0:
                err.append(float(span))
                continue
            i = up[0]
            at = i - 0.5 + (0.5 - line[i - 1]) / max(line[i] - line[i - 1], 1e-3)
            err.append((a + 2 * span - at if flip else a + at) - edge)
    outside = ((xx < x0 - 6) | (xx > x1 + 6) | (yy < y0 - 6) | (yy > y1 + 6)) & (white - dark > 20)
    v = (light(photo) - light(dark))[inner]
    return dict(edge=round(_rms(err), 3), spill=round(float((share[outside] > 0.1).mean()) if outside.any() else 0.0, 4),
                evenness=round(float(np.percentile(v, 5) / max(np.percentile(v, 95), 1e-6)), 3), level=round(float(np.median(d[inner])), 1))


def repeat(a, b):
    """Two scans of the same room: how far their answers differ, in projector pixels."""
    ok = a["ok"] & b["ok"]
    if ok.sum() < 1000:
        return dict(repeat_median=None, repeat_p95=None, both=int(ok.sum()))
    d = np.hypot(a["px"] - b["px"], a["py"] - b["py"])[ok]
    return dict(repeat_median=round(float(np.median(d)), 4), repeat_p95=round(float(np.percentile(d, 95)), 4), both=int(ok.sum()))
