"""A movement as numbers: what the two hands did, recorded and played as a loop. No picture is in it. One small numpy file each, in the state folder's
`hand_moves`."""
import os
import re
import zipfile
from pathlib import Path

import numpy as np

LONGEST, SHORTEST = 60.0, 0.5  # seconds
RATE = 30                      # pictures a second in a file
WIDTH = 28                     # numbers a hand and picture: pose 17 (15 joints, spread, opposition), turn 9 (row by row), place x y (`Wish` in stage.livehands.desk)
SEAM = 0.5                     # seconds: the end flows into the beginning
MOST = 32
NAME = re.compile(r"[a-z0-9][a-z0-9 _-]{0,31}")


def clean_name(v):
    v = " ".join(v.lower().split()) if isinstance(v, str) else ""
    if not NAME.fullmatch(v):
        raise ValueError("a movement's name is 1 to 32 letters, digits, spaces, - or _")
    return v


class Move:
    """rows: (pictures, 2 hands, WIDTH); there: (pictures, 2) how surely a hand was there, 0..1."""

    def __init__(self, rows, there, name=""):
        self.rows, self.there, self.name = np.asarray(rows, float), np.asarray(there, float), name
        n = len(self.rows)
        if self.rows.shape != (n, 2, WIDTH) or self.there.shape != (n, 2) or not SHORTEST * RATE <= n <= LONGEST * RATE + 1:
            raise ValueError("not a movement of the hands")
        if not np.isfinite(self.rows).all() or not np.isfinite(self.there).all() or abs(self.rows).max() > 50 or self.there.min() < 0 or self.there.max() > 1:
            raise ValueError("not a movement of the hands")

    @property
    def seconds(self):
        return len(self.rows) / RATE

    def at(self, t):
        """[(28 numbers, how surely 0..1), ...] of the two hands t seconds into the loop."""
        n = len(self.rows)
        seam = min(int(SEAM * RATE), n // 3)
        length = n - seam                                             # the last `seam` pictures lie over the first ones
        x = (t * RATE) % length

        def look(y):
            i = min(int(y), n - 1)
            k, j = y - i, min(i + 1, n - 1)
            return self.rows[i] * (1 - k) + self.rows[j] * k, self.there[i] * (1 - k) + self.there[j] * k
        r, w = look(x)
        if x < seam:
            r2, w2 = look(x + length)
            k = x / seam
            k = k * k * (3 - 2 * k)
            r, w = r2 * (1 - k) + r * k, w2 * (1 - k) + w * k
        return [(r[i], float(w[i])) for i in range(2)]


class Recorder:
    """Takes what comes, at any rate, and gives a Move at RATE."""

    def __init__(self):
        self.t, self.rows, self.there = [], [], []

    def add(self, t, rows, there):
        if self.t and t - self.t[-1] < 0.8 / RATE:                    # a window may draw faster than a movement is kept
            return
        self.t.append(t)
        self.rows.append(np.array(rows, float))
        self.there.append(np.array(there, float))

    @property
    def seconds(self):
        return self.t[-1] - self.t[0] if len(self.t) > 1 else 0.0

    @property
    def full(self):
        return self.seconds >= LONGEST

    def done(self, name):
        if self.seconds < SHORTEST or max((float(x.max()) for x in self.there), default=0) < 0.5:
            raise ValueError("no hand was seen for long enough: nothing was recorded")
        ts, rows, there = np.array(self.t) - self.t[0], np.stack(self.rows), np.stack(self.there)
        for h in range(2):                                            # where a hand was away its last place is kept: only `there` says that it is gone
            seen = np.flatnonzero(there[:, h] > 0.01)
            if len(seen):
                rows[:, h] = rows[seen[np.clip(np.searchsorted(seen, np.arange(len(ts)), "right") - 1, 0, None)], h]
        at = np.arange(int(min(ts[-1], LONGEST) * RATE)) / RATE
        flat = np.c_[rows.reshape(len(ts), -1), there]
        out = np.stack([np.interp(at, ts, c) for c in flat.T], 1)
        return Move(out[:, :-2].reshape(-1, 2, WIDTH), np.clip(out[:, -2:], 0, 1), name)


class Shelf:
    """The movements in the state folder. Reading and writing belong on the file worker."""
    LARGEST = 4_000_000        # bytes, unpacked: a minute is 0.4 MB

    def __init__(self, folder):
        self.folder = Path(folder)

    def _file(self, name):
        return self.folder / (clean_name(name).replace(" ", "_") + ".npz")

    def names(self):
        try:
            return sorted(p.stem.replace("_", " ") for p in self.folder.glob("*.npz"))[:MOST]
        except OSError:
            return []

    def save(self, move):
        f = self._file(move.name)
        if not f.exists() and len(self.names()) >= MOST:
            raise ValueError(f"{MOST} movements are kept at most: delete one first")
        self.folder.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")
        with open(part, "wb") as out:
            np.savez_compressed(out, version=1, rate=RATE, rows=move.rows.astype(np.float32), there=move.there.astype(np.float32))
        os.replace(part, f)

    def load(self, name):
        f = self._file(name)
        if not f.is_file():
            raise ValueError(f"there is no movement called {clean_name(name)}")
        try:
            with zipfile.ZipFile(f) as z:                             # looked at before anything is unpacked: a small file can unpack into gigabytes
                if len(z.infolist()) != 4 or sum(i.file_size for i in z.infolist()) > self.LARGEST:
                    raise ValueError
            with np.load(f, allow_pickle=False) as d:
                if int(d["version"]) != 1 or int(d["rate"]) != RATE:
                    raise ValueError
                return Move(d["rows"], d["there"], clean_name(name))
        except Exception:      # noqa: BLE001  whatever is in the file, it is not played
            raise ValueError(f"{clean_name(name)} is not a movement of the hands") from None

    def delete(self, name):
        try:
            self._file(name).unlink()
        except FileNotFoundError:
            raise ValueError(f"there is no movement called {clean_name(name)}") from None
