"""The guided check: a person shows a short series of hands, and Stage counts how well it reads them. In numbers only: no picture is kept.

It answers two questions at once: how reliable are fist, single fingers and touching fingertips with THIS person, camera and light; and what do they look like here, so that the person's
own hands can be the reference from then on (stage.livehands.signs.References).

    Check()           begin(t), then add(...) for every reading and step(t) once a frame, until over
    result()          per step: how often the hand was found, read right, unsure, wrong
    references(side)  the middle of what was seen for open, fist and each touch, from the good light"""
import json

import numpy as np

from . import gesture as G

READY, SHOW = 2.2, 1.6         # seconds: to get the hand there; and to hold it while it counts
FIRST = 1.5                    # more time before the first of a part
_F = {"index": (0, 1, 1, 1), "middle": (1, 0, 1, 1), "ring": (1, 1, 0, 1), "little": (1, 1, 1, 0)}


def _one(hand, what, say, name="", closed=None, touch=(), light="good", part=""):
    return dict(hand=hand, what=what, say=say, name=name, closed=closed, touch=tuple(touch), light=light, part=part)


def steps():
    out = []
    for hand in ("right", "left"):
        h = f"{hand.capitalize()} hand"
        out.append(_one(hand, "open", f"{h}: open, the palm to the camera", "open", (0, 0, 0, 0), part=hand))
        out.append(_one(hand, "fist", f"{h}: a fist", "fist", (1, 1, 1, 1)))
        for f, c in _F.items():
            out.append(_one(hand, f"{f} alone", f"{h}: only the {f} finger stretched out", "point" if f == "index" else "", c))
        for i, f in enumerate(_F):
            out.append(_one(hand, f"touch {i + 1}", f"{h}: the thumb's tip on the {f} finger's tip, the others open", list(G.MUDRAS)[i], tuple(None if k == i else 0 for k in range(4)), (i + 1,)))
    out.append(_one("both", "open", "Both hands: open", "open", (0, 0, 0, 0), part="both"))
    out.append(_one("both", "fist", "Both hands: fists", "fist", (1, 1, 1, 1)))
    for what, say, name, closed, touch in (("open", "open", "open", (0, 0, 0, 0), ()), ("fist", "fists", "fist", (1, 1, 1, 1), ()), ("touch 1", "thumb and index finger touch", "gyan", (None, 0, 0, 0), (1,))):
        out.append(_one("both", what, f"Dim the light. Both hands: {say}" if what == "open" else f"Both hands: {say}", name, closed, touch, light="dim", part="dim" if what == "open" else ""))
    return out


class Check:
    def __init__(self, only=None):
        """only: "reference" for the short series that a reference needs (open, fist, the four touches of each hand)."""
        self.steps = [s for s in steps() if only is None or (s["hand"] != "both" and (s["what"] in ("open", "fist") or s["what"].startswith("touch")))]
        self.rows, self.i, self.t0, self.over = [[] for _ in self.steps], 0, None, False

    def begin(self, t):
        self.t0 = t + FIRST

    def _wait(self):
        return READY + (FIRST if self.steps[self.i]["part"] else 0.0)

    def step(self, t):
        if self.over or self.t0 is None:
            return
        if t - self.t0 >= self._wait() + SHOW:
            self.i, self.t0 = self.i + 1, t
            if self.i == len(self.steps):
                self.i, self.over = self.i - 1, True

    def counting(self, t):
        return not self.over and self.t0 is not None and 0 <= t - self.t0 - self._wait() < SHOW

    def add(self, t, seen, waiting=None):
        """seen: {side: dict(name, sure, closed, touch, signs, near dim?)} of one picture; a hand that was not found is not in it. waiting: the side that was not looked at this time."""
        if self.counting(t):
            s = self.steps[self.i]
            for side in ("left", "right") if s["hand"] == "both" else (s["hand"],):
                if side == waiting:
                    continue
                self.rows[self.i].append(dict(side=side, **seen[side]) if side in seen else dict(side=side, name=None))

    def packet(self, t):
        s = self.steps[self.i]
        wait = 0.0 if self.t0 is None else max(self.t0 + self._wait() - t, 0.0)
        return dict(step=self.i + 1, of=len(self.steps), say=s["say"], hold=self.counting(t), ready_in=round(wait, 1), over=self.over)

    def result(self):
        """One row a step, and the sums the owner wants to know."""
        out = []
        for s, rows in zip(self.steps, self.rows):
            if not rows:
                continue
            found = [r for r in rows if r["name"] is not None]
            right = lambda r: r["name"] == s["name"] if s["name"] else False
            fingers = [np.mean([(r["closed"][k] > 0.5) == bool(w) for k, w in enumerate(s["closed"]) if w is not None]) for r in found]
            named = bool(s["name"])
            n = max(len(found), 1)
            out.append(dict(hand=s["hand"], show=s["what"], light=s["light"], readings=len(rows), found=round(len(found) / len(rows), 3),
                            right=round(sum(map(right, found)) / n, 3) if named else None, unsure=round(sum(r["name"] == G.UNSURE for r in found) / n, 3),
                            wrong=round(sum(r["name"] not in (s["name"], G.UNSURE) for r in found) / n, 3) if named else None,
                            fingers=round(float(np.mean(fingers)), 3) if fingers else 0.0,
                            touch=round(float(np.mean([min(r["touch"][k - 1] for k in s["touch"]) for r in found])), 3) if s["touch"] and found else None,
                            bright=round(float(np.mean([r["bright"] for r in found])), 1) if found and "bright" in found[0] else None))
        def share(what, key, light="good"):
            v = [r[key] for r in out if r["light"] == light and what(r["show"]) and r[key] is not None]
            return round(float(np.mean(v)), 3) if v else None
        touch = lambda w: w.startswith("touch")
        return dict(steps=out, sums={f"{k}{' in dim light' if l == 'dim' else ''}": dict(right=share(w, "right", l), wrong=share(w, "wrong", l), unsure=share(w, "unsure", l), found=share(w, "found", l))
                                     for l in ("good", "dim") for k, w in (("open", lambda x: x == "open"), ("fist", lambda x: x == "fist"), ("touch", touch), ("one finger", lambda x: x.endswith("alone")))
                                     if any(r["light"] == l and w(r["show"]) for r in out)})

    def references(self, side):
        """What stage.livehands.signs.References.learn takes: the middle of the readings, by step, of one hand in good light. A step with too few is left out."""
        out = {}
        for s, rows in zip(self.steps, self.rows):
            if s["hand"] != side or s["light"] != "good" or not (s["what"] in ("open", "fist") or s["what"].startswith("touch")):
                continue
            got = [r["signs"] for r in rows if r["name"] is not None]
            if len(got) >= 8:
                out[s["what"]] = tuple(np.median([g[k] for g in got], 0) for k in (0, 1))
        return out

    def save(self, path, result):
        """All of it as numbers, for looking at it again (numpy's own file): every reading with its signs and its 21 points, and the result as text."""
        rows = [(i, r) for i, rows in enumerate(self.rows) for r in rows]
        found = [(i, r) for i, r in rows if r["name"] is not None]
        many = lambda k, shape: np.array([r[k] for _, r in found], np.float32).reshape(-1, *shape)
        np.savez_compressed(path, note="Numbers only: where the points of the hands were. No pictures.", result=json.dumps(result), steps=json.dumps(self.steps),
                            missed=np.array([(i, r["side"] == "right") for i, r in rows if r["name"] is None], np.int16).reshape(-1, 2), step=np.array([i for i, _ in found], np.int16),
                            right=np.array([r["side"] == "right" for _, r in found], bool), name=np.array([r["name"] for _, r in found], "U12"), sure=many("sure", ()), bright=many("bright", ()),
                            closed=many("closed", (4,)), touch=many("touch", (4,)), sign_closed=np.array([r["signs"][0] for _, r in found], np.float32).reshape(-1, 4, 4),
                            sign_touch=np.array([r["signs"][1] for _, r in found], np.float32).reshape(-1, 4, 2), points=many("points", (21, 3)),
                            flat=np.array([r["points"][:, :2] if r["flat"] is None else r["flat"] for _, r in found], np.float32).reshape(-1, 21, 2))


def again(d, own=False):
    """The readings of a kept check judged once more, each by itself, with today's rules: [(step, found, right, unsure, wrong), ...] as shares. own: by the reference that the check itself gives."""
    from .signs import References, judge
    steps, refs = json.loads(str(d["steps"])), {}
    for right in (False, True):
        ref = References()
        if own:
            shown = {}
            for i, s in enumerate(steps):
                here = (d["step"] == i) & (d["right"] == right)
                if s["hand"] != "both" and s["light"] == "good" and here.sum() >= 8:
                    shown[s["what"]] = (np.median(d["sign_closed"][here], 0), np.median(d["sign_touch"][here], 0))
            ref.learn(shown)
        refs[right] = ref
    out = []
    for i, s in enumerate(steps):
        here = np.flatnonzero(d["step"] == i)
        names = [G.shape(*judge(d["sign_closed"][k], d["sign_touch"][k], refs[bool(d["right"][k])]))[0] for k in here]
        n, missed = max(len(names), 1), int((d["missed"][:, 0] == i).sum())
        want = s["name"] or None
        out.append((s, len(names) / max(len(names) + missed, 1), sum(x == want for x in names) / n, sum(x == G.UNSURE for x in names) / n, sum(x not in (want, G.UNSURE) for x in names) / n))
    return out


def main(argv=None):
    """python -m stage.livehands.check FILE.npz: the table of a kept check: as it was shown, and every reading by itself, by the built-in hand and by the person's own reference."""
    import sys
    files = sys.argv[1:] if argv is None else argv
    if len(files) != 1:
        print(main.__doc__)
        return 2
    with np.load(files[0], allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    shown = {(r["hand"], r["show"], r["light"]): r for r in json.loads(str(d["result"]))["steps"]}
    pc = lambda v: "   -" if v is None else f"{100 * v:3.0f}%"
    print(f"{'':34s} found | shown: right unsure wrong | one reading: right unsure wrong | with own reference")
    for (s, found, *plain), (_, _, *mine) in zip(again(d), again(d, own=True)):
        r = shown.get((s["hand"], s["what"], s["light"]), {})
        cut = lambda v: "  ".join(pc(x) for x in (v if s["name"] else (None, v[1], None)))
        print(f"{s['hand'] + ' ' + s['what'] + (', dim' if s['light'] == 'dim' else ''):34s} {pc(found)}  | {'  '.join(pc(r.get(k)) for k in ('right', 'unsure', 'wrong'))}          | {cut(plain)}                 | {cut(mine)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
