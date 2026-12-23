"""Live hands: the tracker of Stage (stage.livehands.track, OpenCV) beside the original MediaPipe program, on made-up pictures whose true pose is known.

    python tools/eval/livehands_compare.py MODEL_FILE [--json OUT]        needs mediapipe, only for this comparison

Pictures of a sculpted hand are easier than a webcam's: this shows that both do the same with the same networks, not how good either is with real hands."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests" / "stage")]

import hand_pictures as P  # noqa: E402
from stage.livehands import gesture as G, model as M, retarget as R, signs as S, track as T  # noqa: E402

VIEWS = {"facing": P.turn(), "aside 35": P.turn(0, 35, 0), "aside 65": P.turn(0, 65, 0), "edge on 85": P.turn(0, 85, 0), "leaning at the camera 45": P.turn(45), "back of the hand": P.turn(0, 180, 0), "turned 60": P.turn(0, 0, 60)}
LIGHT = {"good light": (1.0, 2.0), "dim, noisy": (0.3, 6.0), "very dim, noisy": (0.13, 7.0)}


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def main(argv=None):
    import mediapipe as mp
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    v, base = mp.tasks.vision, mp.tasks.BaseOptions
    lm = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(base_options=base(model_asset_path=a.model), num_hands=2))
    ours = T.Tracker(M.read(a.model))
    poses = dict(P.POSES, two=P.pose(.7, .05, .05, 1.15, 1.15, .5, .6), horns=P.pose(.6, .05, 1.15, 1.15, .05, .5, .6), **P.touch_poses())
    truth_shape = {"open": "open", "fist": "fist", "point": "point", "rest": None, "two": "two", "horns": "horns", "thumb on index": "gyan", "thumb on middle": "shuni", "thumb on ring": "prithvi", "thumb on little": "buddhi"}
    rows, n = [], 0
    for lname, (light, noise) in LIGHT.items():
        for vname, view in VIEWS.items():
            for pname, pose in poses.items():
                side, n = ("right", "left")[n % 2], n + 1
                mirror = np.diag([-1.0, 1, 1]) if side == "left" else np.eye(3)
                turn = view @ P.PALM
                at = {"turned 60": (0.62, 0.7)}.get(vname, (0.5, 0.85))
                img = P.picture([(pose, side, mirror @ turn @ mirror if side == "left" else turn, at, 0.6)], light=light, noise=noise, seed=n)
                true = np.diff(R.joints(pose)[0], axis=1)
                true /= np.linalg.norm(true, axis=-1, keepdims=True)
                row = dict(light=lname, view=vname, pose=pname, side=side)
                r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img[:, :, ::-1])))
                theirs = [(h[0].category_name.lower(), np.array([[p.x, -p.y, -p.z] for p in b]) * 100, np.array([[p.x, p.y] for p in c]) * (640, 360), None) for h, b, c in zip(r.handedness, r.hand_world_landmarks, r.hand_landmarks)]
                ours.forget()
                mine = [(h.side, h.points, h.picture * (640, 360), h.flat) for h in ours.see(img, 0.0)]
                for who, got in (("mediapipe", theirs), ("ours", mine)):
                    if not got:
                        row[who] = None
                        continue
                    closed, touch = S.judge(*S.measure(got[0][1], got[0][3]), S.References())
                    f = R.fit(got[0][1], side, closed=closed, touching=touch)
                    j = np.diff(R.joints(f.pose)[0], axis=1)
                    j /= np.linalg.norm(j, axis=-1, keepdims=True)
                    row[who] = dict(side=got[0][0] == side, bones=float(np.degrees(np.arccos(np.clip((j * true).sum(-1), -1, 1))).mean()), palm=angle(f.turn, turn), shape=G.shape(closed, touch)[0])
                if theirs and mine:
                    row["apart_px"] = float(np.linalg.norm(theirs[0][2] - mine[0][2], axis=1).mean())
                row["right_shape"] = truth_shape[pname]
                rows.append(row)

    def table(key):
        print(f"\n{key:26s} pictures | found mp/ours | side right | bones off, degrees | palm off, degrees | shape named right | points apart px")
        for k in dict.fromkeys(r[key] for r in rows):
            rs = [r for r in rows if r[key] == k]
            f = lambda who, what: [r[who][what] for r in rs if r[who]]
            med = lambda x: f"{np.median(x):5.1f}" if len(x) else "    -"
            named = lambda who: sum(r[who] is not None and r[who]["shape"] == r["right_shape"] for r in rs if r["right_shape"])
            wrong = lambda who: sum(r[who] is not None and r[who]["shape"] not in (r["right_shape"], G.UNSURE) for r in rs if r["right_shape"])
            print(f"{k:26s} {len(rs):8d} | {len(f('mediapipe', 'side')):4d} {len(f('ours', 'side')):4d}    | {sum(f('mediapipe', 'side')):4d} {sum(f('ours', 'side')):4d} | {med(f('mediapipe', 'bones'))} {med(f('ours', 'bones'))}"
                  f"        | {med(f('mediapipe', 'palm'))} {med(f('ours', 'palm'))}       | {named('mediapipe'):3d} {named('ours'):3d} (wrong {wrong('mediapipe'):2d} {wrong('ours'):2d}) of {sum(bool(r['right_shape']) for r in rs):3d}    | {med([r['apart_px'] for r in rs if 'apart_px' in r])}")
    for key in ("light", "view", "pose"):
        table(key)
    lm.close()                                                        # left to the garbage collector it waits for itself for ever
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=0), "utf-8")


if __name__ == "__main__":
    main()
