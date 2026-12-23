"""stage.mapping.pose: the projector's 3 x 4 matrix from hand-placed points, without a GPU and without OpenCV.

Everything runs against a synthetic projector: f = 921.6 px (throw ratio 0.72 x 1280), principal point (640, 860)
(below the picture, as a table projector throws upwards), 1280 x 800, and a box 0.30 x 0.20 x 0.15 m at 2 m seen
corner-on, so seven of its corners show. Points are in the model's normalised space (the box's half diagonal is 1)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import pose as P  # noqa: E402

SIZE = (1280, 800)
F, CX, CY = 921.6, 640.0, 860.0
BOX_M = np.array([0.30, 0.20, 0.15])
RADIUS_M = float(np.linalg.norm(BOX_M)) / 2.0
HALF = BOX_M / 2.0 / RADIUS_M                        # the box's half sizes in model space (its corners are at radius 1)
DIST = 2.0 / RADIUS_M                                # 2 m in model radii
K_TRUE = np.array([[F, 0.0, CX], [0.0, F, CY], [0.0, 0.0, 1.0]])


def projector(direction=(0.62, 0.48, 0.66), dist=DIST, centre_px=(700.0, 380.0), k=K_TRUE):
    """(P, R, t): a projector `dist` away from the box's middle in `direction`, turned so the middle lands on
    `centre_px` (pixels, origin top left, y down). Camera axes as OpenCV: x right, y down, z forward."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    c = d * dist
    z = -d
    x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    look = np.array([x, y, z])                       # the box's middle on the optical axis
    want = np.linalg.solve(k, [centre_px[0], centre_px[1], 1.0])
    want /= np.linalg.norm(want)
    axis = np.cross([0.0, 0.0, 1.0], want)
    s, co = np.linalg.norm(axis), want[2]
    if s > 1e-12:
        a = axis / s
        kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        align = np.eye(3) + s * kx + (1 - co) * kx @ kx
    else:
        align = np.eye(3)
    r = align @ look
    t = -r @ c
    return k @ np.hstack([r, t[:, None]]), r, t


def corners():
    return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * HALF


def seen_corners(direction=(0.62, 0.48, 0.66)):
    """The seven corners the projector sees: all but the one facing away."""
    c = corners()
    d = np.asarray(direction, float)
    hidden = int(np.argmin(c @ d))
    return np.delete(c, hidden, axis=0)


def holdout():
    """Twenty points never used in a fit: 6 face centres, 12 edge midpoints, the hidden corner, the middle."""
    pts = []
    for a in range(3):
        for s in (-1, 1):
            p = np.zeros(3)
            p[a] = s * HALF[a]
            pts.append(p)
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        for sb in (-1, 1):
            for sc in (-1, 1):
                p = np.zeros(3)
                p[b], p[c] = sb * HALF[b], sc * HALF[c]
                pts.append(p)
    d = np.array([0.62, 0.48, 0.66])
    c = corners()
    pts.append(c[int(np.argmin(c @ d))])
    pts.append(np.zeros(3))
    return np.array(pts)


def project(p, pts):
    h = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(p, float).reshape(3, 4).T
    return h[:, :2] / h[:, 2:3]


def rows(pts, px):
    return [[*map(float, a), *map(float, b)] for a, b in zip(pts, px)]


def err(p, pts, px):
    return np.linalg.norm(project(p, pts) - px, axis=1)


# ------------------------------------------------------------------ the synthetic projector itself

def test_the_synthetic_box_is_in_the_picture_and_seven_corners_show():
    p, r, t = projector()
    pts = seen_corners()
    px = project(p, pts)
    assert len(pts) == 7
    assert px[:, 0].min() > 0 and px[:, 0].max() < SIZE[0] and px[:, 1].min() > 0 and px[:, 1].max() < SIZE[1]
    assert abs(np.linalg.norm(corners(), axis=1) - 1.0).max() < 1e-12
    assert len(holdout()) == 20


# ------------------------------------------------------------------ free fit (DLT)

@pytest.mark.parametrize("n", [7, 6])
def test_dlt_recovers_the_matrix_from_exact_points(n):
    p, _, _ = projector()
    pts = seen_corners()[:n]
    px = project(p, pts)
    got = P.dlt(pts, px)
    assert got.shape == (3, 4)
    assert err(got, pts, px).max() < 1e-6
    assert err(got, holdout(), project(p, holdout())).max() < 1e-5      # the same matrix, not just the same points


def test_decompose_gives_an_upper_triangular_lens_and_a_proper_rotation():
    p, r, t = projector()
    k, r2, t2 = P.decompose(p * -3.7)                                   # any scale, any sign
    assert abs(k[1, 0]) < 1e-9 and abs(k[2, 0]) < 1e-9 and abs(k[2, 1]) < 1e-9
    assert k[0, 0] > 0 and k[1, 1] > 0 and abs(k[2, 2] - 1.0) < 1e-12
    assert abs(np.linalg.det(r2) - 1.0) < 1e-9 and np.allclose(r2 @ r2.T, np.eye(3), atol=1e-9)
    assert np.allclose(k, K_TRUE, atol=1e-6) and np.allclose(r2, r, atol=1e-9) and np.allclose(t2, t, atol=1e-8)
    again = k @ np.hstack([r2, t2[:, None]])
    assert np.allclose(again, p, atol=1e-6)


def test_decompose_keeps_a_keystoned_matrix_whole():
    p, _, _ = projector()
    h = np.array([[1.0, 0.03, 4.0], [0.01, 0.93, -7.0], [2e-5, -6e-5, 1.0]])      # a digital keystone after the lens
    k, r, t = P.decompose(h @ p)
    assert abs(np.linalg.det(r) - 1.0) < 1e-9
    pts = holdout()
    assert err(k @ np.hstack([r, t[:, None]]), pts, project(h @ p, pts)).max() < 1e-6


# ------------------------------------------------------------------ lens fit and pose fit

def test_refine_lens_recovers_the_lens_from_exact_points():
    p, r, t = projector()
    pts = seen_corners()
    px = project(p, pts)
    fit = P.refine_lens(P.dlt(pts, px), pts, px, SIZE)
    assert abs(fit["f"] - F) / F < 0.005 and abs(fit["cx"] - CX) / CX < 0.005 and abs(fit["cy"] - CY) / CY < 0.005
    assert fit["rms"] < 1e-4


def test_refine_lens_never_ends_worse_than_it_started():
    p, _, _ = projector()
    pts = seen_corners()
    for seed in range(12):
        rng = np.random.default_rng(seed)
        px = project(p, pts) + rng.normal(0.0, 1.5, (7, 2))
        fit = P.refine_lens(P.dlt(pts, px), pts, px, SIZE)
        assert fit["rms"] <= fit["rms_start"] + 1e-9
        assert np.isfinite(fit["rms"]) and fit["f"] > 0


def test_solve_pose_from_four_points_on_one_face():
    p, r, t = projector()
    face = np.array([[HALF[0], sy * HALF[1], sz * HALF[2]] for sy in (-1, 1) for sz in (-1, 1)])
    px = project(p, face)
    r2, t2 = P.solve_pose(K_TRUE, face, px)
    assert np.allclose(r2, r, atol=1e-5) and np.allclose(t2, t, atol=1e-4)


def test_solve_pose_agrees_with_opencv():
    cv2 = pytest.importorskip("cv2")
    p, r, t = projector()
    face = np.array([[HALF[0], sy * HALF[1], sz * HALF[2]] for sy in (-1, 1) for sz in (-1, 1)])
    for pts in (face, seen_corners()):
        rng = np.random.default_rng(5)
        px = project(p, pts) + rng.normal(0.0, 0.3, (len(pts), 2))
        ok, rvec, tvec = cv2.solvePnP(pts.astype(np.float64), px.astype(np.float64), K_TRUE, None,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        assert ok
        r_cv = cv2.Rodrigues(rvec)[0]
        r2, t2 = P.solve_pose(K_TRUE, pts, px)
        mine = K_TRUE @ np.hstack([r2, t2[:, None]])
        theirs = K_TRUE @ np.hstack([r_cv, tvec.reshape(3, 1)])
        assert np.sqrt((err(mine, pts, px) ** 2).mean()) <= np.sqrt((err(theirs, pts, px) ** 2).mean()) + 1e-3
        assert np.allclose(r2, r_cv, atol=2e-3) and np.allclose(t2, tvec.ravel(), atol=2e-2)


# ------------------------------------------------------------------ leave one out

def test_leave_one_out_gives_one_number_a_point_each_made_without_it():
    p, _, _ = projector()
    pts = seen_corners()[:6]
    rng = np.random.default_rng(3)
    px = project(p, pts) + rng.normal(0.0, 0.5, (6, 2))
    loo = P.leave_one_out(pts, px, SIZE, fit="lens")
    assert len(loo) == 6 and all(v is not None and math.isfinite(v) and v >= 0 for v in loo)
    moved = px.copy()
    moved[2] += (30.0, -40.0)                        # only point 2's own number may follow it: by exactly 50 px
    loo2 = P.leave_one_out(pts, moved, SIZE, fit="lens", only=[2])
    sub = P.fit_lens(np.delete(pts, 2, 0), np.delete(px, 2, 0), SIZE)
    pred = project(sub["p"], pts[2:3])[0]
    assert abs(loo[2] - np.linalg.norm(pred - px[2])) < 1e-6
    assert abs(loo2[2] - np.linalg.norm(pred - moved[2])) < 1e-6


def test_leave_one_out_of_exact_points_is_zero_for_every_fit():
    p, _, _ = projector()
    pts = seen_corners()
    px = project(p, pts)
    for fit, lens in (("free", None), ("lens", None), ("pose", dict(f=F, cx=CX, cy=CY))):
        loo = P.leave_one_out(pts, px, SIZE, fit=fit, lens=lens)
        assert len(loo) == 7 and max(loo) < 1e-3, fit


def test_leave_one_out_of_a_free_fit_needs_seven_points():
    p, _, _ = projector()
    pts = seen_corners()[:6]
    assert P.leave_one_out(pts, project(p, pts), SIZE, fit="free") == [None] * 6


# ------------------------------------------------------------------ refusals a VJ can act on

def refused(points, **kw):
    with pytest.raises(P.PoseError) as e:
        P.solve(points, SIZE, **kw)
    assert isinstance(e.value, ValueError)
    return str(e.value)


def test_too_few_points_says_how_many_more():
    p, _, _ = projector()
    pts = seen_corners()
    assert "add 2 more points" in refused(rows(pts[:4], project(p, pts[:4])))
    assert "add 1 more point" in refused(rows(pts[:5], project(p, pts[:5])))
    assert "add 1 more point" in refused(rows(pts[:3], project(p, pts[:3])), lens=dict(f=F, cx=CX, cy=CY))


def test_points_on_one_face_are_refused_without_a_lens_and_fine_with_one():
    p, r, t = projector()
    face = np.array([[HALF[0], a * HALF[1], b * HALF[2]] for a, b in
                     ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0), (0.5, -0.2), (-0.3, 0.7))])
    msg = refused(rows(face, project(p, face)))
    assert "all on one face" in msg and "another face" in msg and "lens" in msg
    out = P.solve(rows(face, project(p, face)), SIZE, lens=dict(f=F, cx=CX, cy=CY))
    assert out["fit"] == "pose" and out["rms"] < 1e-3
    assert err(out["p"], holdout(), project(p, holdout())).max() < 1e-2


def test_two_points_at_one_place_and_points_on_a_line_are_refused():
    p, _, _ = projector()
    pts = seen_corners()
    twice = np.vstack([pts[:6], pts[:1]])
    assert "the same place" in refused(rows(twice, project(p, twice)))
    px = project(p, pts)
    px[4] = px[1] + 0.2                              # two crosshairs on one pixel
    assert "the same place" in refused(rows(pts, px))
    line = np.array([[s * HALF[0], HALF[1], HALF[2]] for s in np.linspace(-1, 1, 7)])
    assert "one line" in refused(rows(line, project(p, line)))
    assert "one line" in refused(rows(line, project(p, line)), lens=dict(f=F, cx=CX, cy=CY))


def test_a_point_behind_the_solved_projector_is_refused():
    p, _, _ = projector(dist=0.9)                    # the projector is inside the box's reach: one corner is behind it
    pts = corners()
    h = np.hstack([pts, np.ones((8, 1))]) @ p.T
    assert (h[:, 2] < 0).any() and (h[:, 2] > 0).sum() >= 6
    assert "behind the projector" in refused(rows(pts, h[:, :2] / h[:, 2:3]), mode="free")


def test_bad_input_is_refused():
    p, _, _ = projector()
    pts = seen_corners()
    good = rows(pts, project(p, pts))
    assert "five numbers" in refused(good[:6] + [[0, 0, 0, 1]])
    assert "finite" in refused(good[:6] + [[0, 0, float("nan"), 1, 2]])
    with pytest.raises(P.PoseError):
        P.solve(good, SIZE, mode="banana")
    with pytest.raises(P.PoseError):
        P.solve(good, SIZE, mode="pose")             # no lens saved
    with pytest.raises(P.PoseError):
        P.solve(good, (0, 800))


# ------------------------------------------------------------------ solve

def test_solve_returns_the_whole_answer():
    p, r, t = projector()
    pts = seen_corners()
    out = P.solve(rows(pts, project(p, pts)), SIZE)
    assert set(out) >= {"p", "fit", "k", "r", "t", "rms", "loo", "residuals", "warnings", "lens", "fits"}
    assert out["fit"] == "lens" and len(out["p"]) == 12 and len(out["residuals"]) == 7
    assert out["rms"] < 1e-3 and out["loo"]["median"] < 1e-3 and out["loo"]["max"] < 1e-3 and len(out["loo"]["each"]) == 7
    assert abs(out["lens"]["f"] - F) / F < 0.005
    assert err(out["p"], holdout(), project(p, holdout())).max() < 1e-2
    assert out["warnings"] == []
    import json
    json.dumps(out)                                  # plain lists and numbers: it goes into mapping.json and the packet


def test_solve_auto_uses_a_saved_lens_when_it_still_fits():
    p, _, _ = projector()
    pts = seen_corners()
    rng = np.random.default_rng(1)
    px = project(p, pts) + rng.normal(0.0, 0.5, (7, 2))
    out = P.solve(rows(pts, px), SIZE, lens=dict(f=F, cx=CX, cy=CY))
    assert out["fit"] == "pose" and out["lens"] == dict(f=F, cx=CX, cy=CY)
    assert out["k"][0][0] == F and not any("lens seems to have changed" in w for w in out["warnings"])


def test_solve_auto_drops_a_saved_lens_that_no_longer_fits():
    p, _, _ = projector()
    pts = seen_corners()
    rng = np.random.default_rng(1)
    px = project(p, pts) + rng.normal(0.0, 0.3, (7, 2))
    out = P.solve(rows(pts, px), SIZE, lens=dict(f=F * 0.5, cx=CX - 200, cy=CY - 450))      # the zoom ring was turned
    assert out["fit"] == "lens"
    assert any("lens seems to have changed" in w for w in out["warnings"])


def test_solve_names_keystone_when_the_free_fit_is_much_better():
    p, _, _ = projector()
    h = np.array([[1.0, 0.10, 0.0], [0.0, 0.80, 60.0], [0.0, -5.5e-4, 1.0]])       # a strong vertical keystone
    pts = np.vstack([seen_corners(), holdout()[:12]])
    out = P.solve(rows(pts, project(h @ p, pts)), SIZE)
    assert any("keystone seems to be on" in w for w in out["warnings"])
    assert out["fit"] == "free" and out["rms"] < 1e-4
    plain = P.solve(rows(pts, project(p, pts)), SIZE)
    assert not any("keystone" in w for w in plain["warnings"]) and plain["fit"] == "lens"


def test_solve_forced_modes():
    p, _, _ = projector()
    pts = seen_corners()
    r = rows(pts, project(p, pts))
    assert P.solve(r, SIZE, mode="free")["fit"] == "free"
    assert P.solve(r, SIZE, mode="lens")["fit"] == "lens"
    assert P.solve(r, SIZE, mode="pose", lens=dict(f=F, cx=CX, cy=CY))["fit"] == "pose"
    assert P.solve(r[:6], SIZE)["fit"] == "lens"     # six points: the lens fit, the free fit cannot check itself


# ------------------------------------------------------------------ pixel noise: gate G1's data
#
# Gate G1 as the plan first wrote it (the 7 corners alone) FAILED, measured 2026-12-14 with this file's projector,
# 1 px of Gaussian noise per axis, 200 seeded trials:
#
#   object                                   fit    leave-one-out median   unused points, 95th percentile
#   7 corners (20 unused points)             lens   2.105 px (limit 2.0)   1.67 px (limit 3.0)
#   7 corners                                free   2.92 px                1.90 px
#   7 corners, noise 0.707 px per axis       lens   1.487 px               1.18 px     (1 px in all: the other reading)
#   7 corners + 3 face centres (100 trials)  lens   1.575 px               1.56 px
#   7 corners + 9 edge midpoints (100)       lens   1.399 px               1.30 px
#
# The solver was at the true least-squares optimum (a search from 12 other starts found nothing lower), so the miss
# is what seven points can carry, not the solver. Decision the same day: the plan's own remedy. The first test object
# is a box with a marked centre on each face: the 7 corners the projector sees and the centres of the 3 faces towards
# it, 10 points. The noise stays 1 px per axis and the limits stay 2.0 and 3.0. The gate below is on that object.

def marked_box(direction=(0.62, 0.48, 0.66)):
    """The first test object's ten landmarks: the seven corners that show and the marked centres of the three faces
    towards the projector."""
    d = np.asarray(direction, float)
    faces = [np.eye(3)[a] * HALF[a] * (1.0 if d[a] > 0 else -1.0) for a in range(3)]
    return np.vstack([seen_corners(direction), faces])


def unused(pts):
    """The hold-out points that are none of `pts`."""
    return np.array([h for h in holdout() if np.abs(pts - h).sum(1).min() > 1e-9])


def noisy_trials(n=200, sigma=1.0):
    """What 200 hand calibrations with 1 px of error (Gaussian, per axis) on each of the box's 10 landmarks give: for
    the lens and the free fit, every leave-one-out error and every error of the 17 points that were never used
    (against where they truly are)."""
    p, _, _ = projector()
    pts = marked_box()
    hold = unused(pts)
    truth, true_hold = project(p, pts), project(p, hold)
    out = {k: dict(loo=[], hold=[], loo_median=[]) for k in ("lens", "free")}
    for seed in range(n):
        rng = np.random.default_rng(1000 + seed)
        px = truth + rng.normal(0.0, sigma, truth.shape)
        for k in ("lens", "free"):
            s = P.solve(rows(pts, px), SIZE, mode=k)
            out[k]["loo"] += s["loo"]["each"]
            out[k]["loo_median"].append(s["loo"]["median"])
            out[k]["hold"] += err(s["p"], hold, true_hold).tolist()
    return out


@pytest.fixture(scope="module")
def trials():
    return noisy_trials()


def summary(t):
    return {k: dict(loo_median=float(np.median(v["loo"])), loo_p95=float(np.percentile(v["loo"], 95)),
                    trial_median=float(np.median(v["loo_median"])),
                    hold_median=float(np.median(v["hold"])), hold_p95=float(np.percentile(v["hold"], 95)),
                    hold_max=float(np.max(v["hold"]))) for k, v in t.items()}


def test_the_marked_box_has_ten_landmarks_in_the_picture():
    pts = marked_box()
    px = project(projector()[0], pts)
    assert len(pts) == 10 and len(unused(pts)) == 17
    assert px[:, 0].min() > 0 and px[:, 0].max() < SIZE[0] and px[:, 1].min() > 0 and px[:, 1].max() < SIZE[1]


def test_noise_trials_are_complete(trials):
    for k in ("lens", "free"):
        assert len(trials[k]["loo"]) == 200 * 10 and len(trials[k]["hold"]) == 200 * 17
        assert np.isfinite(trials[k]["loo"]).all() and np.isfinite(trials[k]["hold"]).all()


def test_gate_g1_lens_fit_with_one_pixel_of_noise(trials):
    """Gate G1 of docs/plans/2026-12-14-mapping-onto-3d-objects.md, on the box with marked face centres (see the note
    above for the 7-corner result it replaced). The limits are the plan's and are not to be tuned."""
    s = summary(trials)
    print("G1", s)
    assert s["lens"]["loo_median"] <= 2.0, s
    assert s["lens"]["hold_p95"] <= 3.0, s


# ------------------------------------------------------------------ review of 2026-12-14

def near_flat(off=0.1):
    face = [[sx, sy, 0.5] for sx in (-0.6, 0.0, 0.6) for sy in (-0.4, 0.4)]
    return np.array(face + [[0.0, 0.0, 0.5 - off]])


def test_a_lens_from_nearly_flat_points_is_marked_unsure():
    p, _, _ = projector()
    rng = np.random.default_rng(11)
    for off in (0.08, 0.1, 0.12):
        pts = near_flat(off)
        out = P.solve(rows(pts, project(p, pts) + rng.normal(0, 0.5, (7, 2))), SIZE, mode="lens")
        assert out["lens_sure"] is False and any("flat" in w for w in out["warnings"]), off
    pts = near_flat(0.35)                            # deep enough by its spread, but one point carries all the depth
    out = P.solve(rows(pts, project(p, pts)), SIZE, mode="lens")
    assert out["lens_sure"] is False and any("do not fix the lens" in w for w in out["warnings"])
    far, _, _ = projector(dist=4.0 * DIST)           # from further away perspective says less: the estimate alone tells
    pts = seen_corners()
    out = P.solve(rows(pts, project(far, pts)), SIZE, mode="lens")
    assert out["lens_sure"] is False and out["lens_sigma"] > P.LENS_SIGMA
    assert any("do not fix the lens" in w for w in out["warnings"])


def nudged(pts, xy, seeds=20, by=1.0e-10):
    """The same crosshairs moved by less than any screen shows: what another numpy, or another processor, does to a sum."""
    for s in range(seeds):
        yield rows(pts, xy + np.random.default_rng(s).normal(0, by, xy.shape))


def test_the_lens_fit_does_not_hang_on_rounding():
    """Six points on a face and one off it leave the free fit two ways open, so its answer, a start of the lens fit, is a
    matter of rounding. The lens fit has to find the one true lens all the same."""
    p, _, _ = projector()
    for off in (0.25, 0.35):
        pts = near_flat(off)
        for q in nudged(pts, project(p, pts), seeds=10):
            out = P.solve(q, SIZE, mode="lens")
            assert out["rms"] < 1.0e-3 and abs(out["lens"]["f"] - F) < 1.0, (off, out["rms"], out["lens"])
            assert 0.0 < out["lens_sigma"] < 1.0


def test_a_free_fit_the_points_leave_open_is_refused():
    """It would fit the points exactly and be wrong everywhere else."""
    p, _, _ = projector()
    pts = near_flat(0.35)
    for noise in (0.0, 1.0, 4.0):
        px = project(p, pts) + np.random.default_rng(15).normal(0, noise, (7, 2))
        with pytest.raises(P.PoseError, match="other faces"):
            P.solve(rows(pts, px), SIZE, mode="free")


@pytest.mark.parametrize("size", [(1.0, 0.7, 0.1), (0.06, 1.0, 0.06)], ids=["slab", "pole"])
def test_a_thin_box_still_has_a_free_fit_with_a_leave_one_out_error(size):
    """Few points off each face, but more than one: what tells a keystone needs that number."""
    p, _, _ = projector()
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * np.array(size) / np.linalg.norm(size)
    c = c[np.argsort(c @ np.array([0.62, 0.48, 0.66]))[1:]]                 # the seven that show
    out = P.solve(rows(c, project(p, c)), SIZE, mode="free")
    assert out["rms"] < 1.0e-6 and out["loo"]["median"] is not None and out["loo"]["median"] < 1.0e-3


def test_a_lens_fit_never_ends_behind_the_projector_or_in_an_overflow():
    p, _, _ = projector()
    rng = np.random.default_rng(14)
    for _ in range(12):
        pts = seen_corners()
        keep = np.arange(7) != rng.integers(7)                    # six points: what leave-one-out fits
        xy = project(p, pts) + rng.normal(0, 2.0, (7, 2))
        for q in nudged(pts[keep], xy[keep], seeds=3):
            a = np.array(q)
            try:
                got = P.fit_lens(a[:, :3], a[:, 3:], SIZE)
            except P.PoseError:
                continue                                          # said, not a crash
            assert np.isfinite(got["p"]).all() and P.depths(got["p"], a[:, :3]).min() > 0
    x = np.array([800.0, 640.0, 400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])   # a trial step's log of a focal length
    with np.errstate(all="ignore"):
        assert not np.isfinite(P._lens_p(x, np.eye(3))).all()
        assert not np.isfinite(P._exp(np.full(3, 1.0e200))).all()


def test_a_lens_from_a_box_is_sure():
    p, _, _ = projector()
    rng = np.random.default_rng(12)
    for pts in (seen_corners(), marked_box()):
        out = P.solve(rows(pts, project(p, pts) + rng.normal(0, 0.5, (len(pts), 2))), SIZE)
        assert out["fit"] == "lens" and out["lens_sure"] is True and out["warnings"] == []
        assert 0.0 < out["lens_sigma"] <= P.LENS_SIGMA
    free = P.solve(rows(pts, project(p, pts)), SIZE, mode="free")
    assert free["lens_sure"] is False and free["lens_sigma"] is None


def test_the_lens_error_estimate_follows_the_real_scatter():
    p, _, _ = projector()
    rng = np.random.default_rng(13)
    pts = seen_corners()
    fs, sig = [], []
    for _ in range(30):
        out = P.solve(rows(pts, project(p, pts) + rng.normal(0, 1.0, (7, 2))), SIZE, mode="lens")
        fs.append(out["lens"]["f"])
        sig.append(out["lens_sigma"])
    scatter = np.std(fs) / F
    assert 0.4 * scatter < np.median(sig) < 2.5 * scatter


def test_the_refinement_is_quiet_when_a_step_overflows():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, cost = P._lm(lambda x: np.array([np.exp(x[0] * 400.0) - 1.0, x[0] - 0.5]), [3.0])
    assert np.isfinite(x).all()


def test_behind_the_projector_names_mirroring_too():
    p, _, _ = projector(dist=0.9)
    pts = corners()
    h = np.hstack([pts, np.ones((8, 1))]) @ p.T
    said = refused(rows(pts, h[:, :2] / h[:, 2:3]), mode="free")
    assert "behind the projector" in said and "mirror" in said and "rear projection" in said


# ------------------------------------------------------------------ a flat face read two ways (second review)

def _face(axis, direction=(0.62, 0.48, 0.66)):
    s = 1.0 if direction[axis] > 0 else -1.0
    return np.array([c for c in corners() if abs(c[axis] - s * HALF[axis]) < 1e-12])


def test_a_flat_face_is_also_tried_mirrored_and_what_stays_open_is_said():
    """Four corners of one face and the true lens, 1 px of noise. Before the mirrored start: 4 of these 300 trials
    landed about 250 px off on the other corners (3 where the solver missed the lower minimum, 1 where the wrong
    reading really fits better) and nothing warned. With it the lower minimum is always found; 3 trials are still off,
    all of them ones where the wrong reading fits the noisy crosshairs better (1.2 to 2.4 times), and all are warned."""
    p, _, _ = projector()
    face, truth = _face(0), project(p, corners())
    rng = np.random.default_rng(7)
    lens = dict(f=F, cx=CX, cy=CY)
    bad, silent, warned = 0, 0, 0
    for _ in range(300):
        out = P.solve(rows(face, project(p, face) + rng.normal(0, 1.0, (4, 2))), SIZE, lens=lens, mode="pose")
        two = any("two ways" in w for w in out["warnings"])
        warned += two
        if np.linalg.norm(project(np.array(out["p"]).reshape(3, 4), corners()) - truth, axis=1).max() > 20.0:
            bad += 1
            silent += not two
    print("flat face, 300 trials: off by more than 20 px", bad, "of them not warned", silent, "warned in all", warned)
    assert silent == 0 and bad <= 3, (bad, silent)   # the lower error is not always the truth: then it must be said
    assert warned <= 60, warned                      # a warning that is always there says nothing


def test_a_clear_face_is_not_called_ambiguous():
    p, _, _ = projector()
    lens = dict(f=F, cx=CX, cy=CY)
    for axis in (0, 1, 2):
        face = _face(axis)
        out = P.solve(rows(face, project(p, face)), SIZE, lens=lens, mode="pose")
        assert out["warnings"] == [], axis
        assert err(np.array(out["p"]).reshape(3, 4), corners(), project(p, corners())).max() < 1e-3, axis
    pts = seen_corners()                             # not flat: no second reading to speak of
    out = P.solve(rows(pts, project(p, pts) + np.random.default_rng(2).normal(0, 1.0, (7, 2))), SIZE, lens=lens, mode="pose")
    assert not any("two ways" in w for w in out["warnings"])


def test_residuals_of_a_point_on_the_projectors_own_plane_make_no_noise():
    import warnings
    p = np.hstack([np.eye(3), np.zeros((3, 1))])     # a projector at the origin looking along z
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = P.residuals(p, [[1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [2.0, 4.0, 2.0]], [[0.0, 0.0], [0.0, 0.0], [1.0, 2.0]])
        P._rms(p, [[1.0, 1.0, 0.0]], [[0.0, 0.0]])
    assert not np.isfinite(got[0]).any() and not np.isfinite(got[1]).any() and np.allclose(got[2], 0.0)
