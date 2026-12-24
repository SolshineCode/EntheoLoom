"""Putting everything back onto the wall after the projector was bumped: the surfaces, the measured room, the measured form and the stored scan go together, or none does.

A projector that is TURNED (knocked, tilted) changes its picture by one exact 3 x 3, and the room it sees is the same room, turned. One that is CARRIED sees it from another place:
the surfaces can still be fitted, but the room model and the form are then wrong by what is left over, and a new scan is due. `turning` tells the two apart."""
import json
import os
import shutil
from pathlib import Path

import numpy as np

CARRIED = 5.0                  # projector px that no turning explains: then the projector stands elsewhere
KEEP = ".before"               # the files as they were, for undo


def turning(turn, focal, centre, size):
    """(R: the room's points as the projector sees them now, from how it saw them before; projector px that are left over)."""
    K = np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ np.asarray(turn, float) @ K
    x, y = np.meshgrid(np.linspace(0.05, 0.95, 9) * size[0], np.linspace(0.05, 0.95, 7) * size[1])
    p = np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    a = np.asarray(turn, float) @ p
    a = a[:2] / a[2]
    Kp = np.linalg.inv(K) @ p

    def off(R):
        b = K @ R @ Kp
        return b[:2] / b[2] - a

    def small(w):
        t = float(np.linalg.norm(w))
        if t < 1e-12:
            return np.eye(3)
        X = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / t
        return np.eye(3) + np.sin(t) * X + (1 - np.cos(t)) * X @ X
    # the turning that fits best in projector px, not the one nearest to the matrix: a few px of error at the corners change the matrix much and the best turning hardly
    u, _, v = np.linalg.svd(M / np.cbrt(np.linalg.det(M)))
    found = []
    for R in (np.eye(3), u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v):
        for _ in range(25):
            r = off(R).ravel()
            J = np.stack([(off(small(1e-6 * e) @ R).ravel() - r) / 1e-6 for e in np.eye(3)], 1)
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            R = small(step * min(1.0, 0.3 / max(float(np.linalg.norm(step)), 1e-12))) @ R
            if np.abs(step).max() < 1e-10:
                break
        d = np.linalg.norm(off(R), axis=0)
        found.append((float((d ** 2).sum()), R, float(np.median(d))))
    _, R, rest = min(found, key=lambda q: q[0] if np.isfinite(q[0]) else np.inf)
    return R, rest


def _written(path, write):
    """The new file in place of the old one, which is kept beside it."""
    part = path.with_name(path.stem + ".part" + path.suffix)
    write(part)
    os.replace(path, path.with_name(path.name + KEEP))
    os.replace(part, path)


def _along(turn, rest, size, what):
    """(shall it go along?, words). When turning explains the movement, or at least most of it: left behind it would be further off."""
    if rest <= CARRIED:
        return True, ""
    x, y = np.meshgrid(np.linspace(0.05, 0.95, 9) * size[0], np.linspace(0.05, 0.95, 7) * size[1])
    p = np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
    q = np.asarray(turn, float) @ p
    far = float(np.median(np.linalg.norm(q[:2] / q[2] - p[:2], axis=0)))
    if rest < 0.5 * far:
        return True, f"The measured {what} went along, but fits only to about {rest:.0f} pixels now: the projector was not only turned. Scan again when you can."
    return False, f"The projector stands in another place now, not only turned: the measured {what} no longer fits, and looks that follow it will lie beside the things. Scan again when you can."


def room(path, turn):
    """room3d.json turned with the projector: (was it?, words)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    P = d["projector"]
    R, rest = turning(turn, P["focal"], P["centre"], P["size"])
    go_, words = _along(turn, rest, P["size"], "room")
    if not go_:
        return False, words
    go = lambda v: np.round(R @ np.asarray(v, float), 6).tolist()
    for p in d["parts"]:
        p.update({k: go(p[k]) for k in ("normal", "square", "at") if k in p})
    d["axes"] = [go(a) for a in d["axes"]]
    _written(path, lambda f: f.write_text(json.dumps(d, indent=1), encoding="utf-8"))
    return True, words


def form(path, turn):
    """form.npz or space.npz (the whole room) carried along: what each projector pixel lights now. (was it?, words)."""
    import cv2
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    size, step = d["size"], float(d["step"])
    R, rest = turning(turn, float(d["focal"]), d["centre"], size)
    go_, words = _along(turn, rest, size, "room" if path.stem == "space" else "form")
    if not go_:
        return False, words
    h, w = d["z"].shape
    S = np.array([[step, 0, step / 2], [0, step, step / 2], [0, 0, 1.0]])         # a cell's middle in projector px
    M = np.linalg.inv(S) @ np.asarray(turn, float) @ S
    x, y = np.meshgrid((np.arange(w) + 0.5) * step, (np.arange(h) + 0.5) * step)
    deeper = R[2, 0] * (x - d["centre"][0]) / d["focal"] + R[2, 1] * (y - d["centre"][1]) / d["focal"] + R[2, 2]       # the depth along the axis changes a little as it turns
    for k in ("z", "broad"):
        d[k] = cv2.warpPerspective((d[k] * deeper).astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d["here"] = cv2.warpPerspective(d["here"], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    d["pieces"] = cv2.warpPerspective(d["pieces"].astype(np.int16), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if "light" in d:                                                    # what only the whole room has: how each spot gives light back, the outlines, the walls, the viewer's seat
        d["light"] = cv2.warpPerspective(d["light"], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if "rim" in d:                                                      # hundredths of a px to the nearest outline, on every projector pixel
        t = d["rim"].shape[1] / float(size[0])
        S = np.array([[1 / t, 0, 0.5 / t], [0, 1 / t, 0.5 / t], [0, 0, 1.0]])
        d["rim"] = np.rint(cv2.warpPerspective(d["rim"].astype(np.float32), np.linalg.inv(S) @ np.asarray(turn, float) @ S, d["rim"].shape[::-1], flags=cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_CONSTANT, borderValue=float(d["rim"].min()))).astype(np.int16)
    if "seat" in d:
        d["seat"] = R @ np.asarray(d["seat"], float)
    if "walls" in d and np.ndim(d["walls"]) == 2:
        d["walls"] = np.concatenate([np.asarray(d["walls"])[:, :3] @ R.T, np.asarray(d["walls"])[:, 3:] @ R.T], 1)
    _written(path, lambda f: np.savez_compressed(f, **d))
    return True, words


def scan(folder, turn):
    """The stored scan: which projector px lights each photo place now. Without this the same movement would be found, and corrected, again."""
    import cv2
    path = Path(folder) / "decode.npz"
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    q = cv2.perspectiveTransform(np.stack([d["px"].ravel(), d["py"].ravel()], 1).astype(np.float64)[:, None], np.asarray(turn, float))[:, 0].astype(np.float32)
    d["px"], d["py"] = (q[:, k].reshape(d["px"].shape) for k in (0, 1))
    _written(path, lambda f: np.savez_compressed(f, **d))


def new_scan(folder, save):
    """Another scan in place of the stored one, which is kept beside it for undo. save(folder) writes it; what it does not write (the webcam's lens) is taken over."""
    folder = Path(folder)
    part, old = folder.with_name(folder.name + ".part"), folder.with_name(folder.name + KEEP)
    for p in (part, old):
        shutil.rmtree(p, ignore_errors=True)
    try:
        shutil.copytree(folder, part)
        save(part)
    except Exception:
        shutil.rmtree(part, ignore_errors=True)
        raise
    os.replace(folder, old)
    os.replace(part, folder)


def unsure(surfs, doubt, size):
    """Names of the surfaces with a corner or an edge where a correction with this `doubt` (stage.rig.picture) may be off by more than picture.EXACT."""
    from ..rig import picture as P
    out = []
    for s in surfs:
        p = np.concatenate([np.asarray(r, float).reshape(-1, 2) for r in (s["corners"], *((s.get("cut") or {}).get("rings") or []))])
        p = p[((p > 1) & (p < np.array(size) - 1)).any(1)]              # a corner in the picture's own corner stays there anyway
        if len(p) and P.doubt_at(doubt, p, size).max() > P.EXACT:
            out.append(str(s["name"]))
    return out


def surfaces(surfs, turn, size):
    """(all of them moved, names of those that would lie outside the picture now: these stay as they were, but switched off)."""
    from ..rig.drift import turned
    out, gone = [], []
    for s in surfs:
        t = turned(s, turn, size)
        if t is None:
            gone.append(str(s["name"]))
            t = dict(json.loads(json.dumps(s)), enabled=False)
        out.append(t)
    return out, gone


def files(state, scans, turn, save=None):
    """The files that go along. (paths that were changed, words). A file that cannot be read is left alone and named; nothing is half written."""
    done, say = [], []                                         # when one fails for good, all are as before
    for path, fn in ((Path(state) / "room3d.json", room), (Path(state) / "form.npz", form), (Path(state) / "space.npz", form)):
        if not path.exists():
            continue
        try:
            went, words = fn(path, turn)
        except (OSError, ValueError, KeyError, TypeError) as ex:
            went, words = False, f"{path.name} could not be moved along ({type(ex).__name__})."
        if words and words not in say:
            say.append(words)
        if went:
            done.append(path)
    try:
        if save is not None:                                   # a scan was made just now: it is the truth, the old one need not be carried
            new_scan(scans, save)
            done.append(Path(scans))
        elif (Path(scans) / "decode.npz").exists():
            scan(scans, turn)
            done.append(Path(scans) / "decode.npz")
    except Exception:
        undo(done)
        raise
    return done, say


def undo(paths):
    for p in paths:
        old = p.with_name(p.name + KEEP)
        if old.exists():
            if p.is_dir():
                shutil.rmtree(p)
            os.replace(old, p)
