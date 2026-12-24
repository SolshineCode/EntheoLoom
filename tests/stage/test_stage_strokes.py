"""Lines along the true form (stage.mapping.strokes), on the made-up scene of test_stage_relief."""
import numpy as np
import pytest

pytest.importorskip("cv2")
from stage.mapping import relief as L, strokes as S
from test_stage_relief import COLS, H, ROWS, STEP, W, inner, scene


@pytest.fixture(scope="module")
def made():
    form, truth = scene(0.0008)
    r = L.relief(form, [truth["wall"]])
    return form, truth, r, S.strokes(form, r)


def cells(t):
    x, y = (0.5 * (t[:, 0] + t[:, 2]) / STEP).astype(int), (0.5 * (t[:, 1] + t[:, 3]) / STEP).astype(int)
    return np.clip(y, 0, ROWS - 1), np.clip(x, 0, COLS - 1)


def of(t, kind):
    return t[t[:, 12] == kind]


def test_the_table_is_whole(made):
    form, truth, r, t = made
    assert t.dtype == np.float32 and t.shape[1] == len(S.COLUMNS) and np.isfinite(t).all() and 0 < len(t) <= S.MOST
    assert t[:, [0, 2]].min() >= -6 and t[:, [0, 2]].max() <= W + 6 and t[:, [1, 3]].min() >= -6 and t[:, [1, 3]].max() <= H + 6
    assert (t[:, 9:11] >= 0).all() and (t[:, 9:11] <= 1).all() and (t[:, 7] <= t[:, 8] + 1e-2).all()
    assert set(np.unique(t[:, 12])) == {S.RIM, S.FEATHER, S.HAIR, S.HEIGHT, S.THREAD, S.GREAT}
    assert np.array_equal(t, S.strokes(form, r)), "the same scan gives the same lines"


def test_feathers_lie_on_things_and_follow_them(made):
    form, truth, r, t = made
    for kind in (S.FEATHER, S.HAIR, S.GREAT):
        f = of(t, kind)
        what = truth["what"][cells(f)]
        assert (what > 0).mean() > 0.97, "none on the bare wall"
        d = f[:, 2:4] - f[:, 0:2]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        assert not (what == 2).any() or np.median(np.abs(d[what == 2] @ np.array([0.8, -0.6]))) > 0.95, "along the leaf"
        assert np.median(np.abs(d[what == 3][:, 1])) > 0.95, "down the folds"


def test_no_feather_crosses_from_one_thing_to_another(made):
    form, truth, r, t = made
    f = t[(t[:, 12] == S.FEATHER) | (t[:, 12] == S.HAIR)]
    what = r.part[cells(f)]
    for own in np.unique(f[:, 13]):
        one = what[f[:, 13] == own]
        assert (one == np.bincount(one).argmax()).mean() > 0.9


def test_feathers_keep_their_distance(made):
    form, truth, r, t = made
    f = of(t, S.FEATHER)
    p, own = f[:, 0:2], f[:, 13]
    d = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1))
    d[own[:, None] == own[None]] = 1e9
    assert np.percentile(d.min(1), 5) > 0.3 * 15.0 * W / 1920


def test_rims_are_where_a_thing_stands_before_another(made):
    form, truth, r, t = made
    q = of(t, S.RIM)
    strong = q[q[:, 9] > 0.5]
    assert len(strong) > 60 and (r.edge[cells(strong)] > 0.2).mean() > 0.9


def test_height_lines_are_level(made):
    form, truth, r, t = made
    q = of(t, S.HEIGHT)
    h = r.height[cells(q)]
    for own in np.unique(q[:, 13]):
        one = h[(q[:, 13] == own) & (q[:, 9] > 0.5)]
        assert len(one) < 4 or one.std() < 0.012


def test_threads_go_behind_things_and_come_out_again(made):
    form, truth, r, t = made
    q = of(t, S.THREAD)
    what = truth["what"][cells(q)]
    inner = (what == 0) | (np.abs(r.edge[cells(q)]) > 0.2)
    assert q[~inner][:, 9].max(initial=0) < 0.35 or (q[~inner][:, 9] > 0.3).mean() < 0.02, "nothing of them on the things"
    both = 0
    for own in np.unique(q[:, 13]):
        s = np.sort(q[q[:, 13] == own][:, 6])
        both += (np.diff(s) > 25).any()                                      # it is missing for a while, and goes on with the way it made behind the thing
    assert both >= 3
    n, p = truth["wall"]
    X, Y = truth["X"][cells(q)], truth["Y"][cells(q)]
    true = (n @ p) / (n[0] * X + n[1] * Y + n[2])
    assert np.median(np.abs(q[:, 4] - true)) < 0.01


def test_a_bare_wall_has_only_threads():
    form, truth = scene()
    n, p = truth["wall"]
    z = ((n @ p) / (n[0] * truth["X"] + n[2])).astype(np.float32)
    data = np.stack([z, z, np.ones_like(z), 0 * z], -1).astype(np.float32)
    form = form._replace(data=data)
    t = S.strokes(form, L.relief(form, [truth["wall"]]))
    assert set(np.unique(t[:, 12])) <= {S.THREAD}


def test_nothing_measured_no_lines():
    form, truth = scene()
    data = form.data.copy()
    data[..., 2] = 0
    form = form._replace(data=data)
    assert len(S.strokes(form, L.relief(form))) == 0


def leaf():
    """The outline of the scene's leaf, with a stem from its lower left end down to the picture's rim."""
    import cv2
    form, truth = scene()
    m = (truth["what"] == 2).astype(np.uint8)
    ys, xs = np.nonzero(m)
    i = (xs - ys).argmin()
    cv2.line(m, (int(xs[i]), int(ys[i])), (int(xs[i]) - 12, ROWS - 1), 1, 2)
    ring, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return form, truth, [[(max(ring, key=len)[:, 0] + 0.5) * STEP]], (xs[i] * STEP, ys[i] * STEP)


def test_the_lines_of_a_leaf_run_from_its_stem_to_its_tip_and_meet_there():
    form, truth, things, base = leaf()
    b, = S.blades(form, things, W / 1920)
    assert np.hypot(*(b.middle[0] - base)) < 25, "it begins where the stem comes in"
    way = (b.middle[-1] - b.middle[0]) / np.hypot(*(b.middle[-1] - b.middle[0]))
    assert way @ np.array([0.8, -0.6]) > 0.98 and b.half[0] < 2 and b.half[-1] < 2 and b.half.max() > 25
    lines = [l for l in S.leaves(form, [b], W / 1920) if l.kind == S.GREAT]
    assert len(lines) >= 3
    first, middle = np.array([l.at[0] for l in lines]), np.array([l.at[len(l.at) // 2] for l in lines])
    assert np.ptp(first, axis=0).max() < 4 < 20 < np.hypot(*np.ptp(middle, axis=0))


def test_an_outline_of_the_map_gives_the_rim_and_its_leaf_no_folds():
    form, truth, things, base = leaf()
    r = L.relief(form, [truth["wall"]])
    t = S.strokes(form, r, things)
    on = inner(truth["what"] == 2, 3)
    assert len(of(t, S.GREAT)) and len(of(t, S.DUST)) and not on[cells(of(t, S.FEATHER))].any()
    a = S.tone(form, r, things)
    ys, xs = np.nonzero(on)
    k = (xs - ys).argsort()
    assert a[ys[k[0]], xs[k[0]]] < 0.15 and a[ys[k[-1]], xs[k[-1]]] > 0.85 and (a[truth["what"] == 3] == -1).all()


def test_the_distance_along_a_rim_does_not_jump_to_the_wall_and_back():
    form, truth, things, base = leaf()
    q = of(S.strokes(form, L.relief(form, [truth["wall"]]), things), S.RIM)
    on = truth["what"][cells(q)] == 2
    assert np.percentile(np.abs(q[on, 5] - q[on, 4]), 97) < 0.012 and np.median(q[on, 4]) < 0.9 and (q[on, 4] < 1.0).mean() > 0.95


def test_a_leaf_with_lobes_gets_a_vein_into_every_lobe():
    """As wide as long, five lobes, cut in deep between them, and held in the map as two things that touch."""
    import cv2
    form, truth = scene()
    m = np.zeros((H, W), np.uint8)
    heart, tips = np.array([500.0, 300.0]), []
    for a in np.radians([-100, -50, 0, 50, 100]):
        tip = heart + 130 * np.array([np.cos(a), np.sin(a)])
        tips.append(tip)
        cv2.ellipse(m, tuple(int(v) for v in heart + 0.55 * (tip - heart)), (75, 24), np.degrees(a), 0, 360, 1, -1)
    stem = np.zeros_like(m)
    cv2.line(stem, (495, 300), (330, 330), 1, 5)
    upper, lower = m.copy(), m | stem
    upper[300:], lower[:300] = 0, 0
    lower |= stem
    ring = lambda q: [[r[:, 0] + 0.5 for r in cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if len(r) > 20][0]]
    b, = S.blades(form, [ring(upper), ring(lower)], W / 1920)
    assert b.stem and len(b.veins) > 20
    ends = np.array([q[-1] for q in b.veins])
    assert all(np.hypot(*(ends - t).T).min() < 16 for t in tips)
    assert np.ptp(np.array([q[0] for q in b.veins]), axis=0).max() < 12, "they all come from the stem"
    p = np.concatenate(b.veins)
    x, y = p.round().astype(int).T
    assert cv2.dilate(m | stem, np.ones((9, 9), np.uint8))[y, x].mean() > 0.99, "and none crosses what is cut out"
    great = [l for l in S.leaves(form, [b], W / 1920) if l.kind == S.GREAT]
    assert 5 <= len(great) <= 9 and all(min(np.hypot(*(l.at[-1] - t)) for l in great) < 20 for t in tips)


def test_very_small_leaves_and_specks_do_no_harm():
    form, truth = scene()
    r = L.relief(form, [truth["wall"]])
    tiny = lambda x, y, a, b: [[(x, y), (x + a, y), (x + a, y + b), (x, y + b)]]
    for size in (3, 8, 15, 22, 40):
        t = S.strokes(form, r, [tiny(400, 200, size, 2 * size), tiny(400 + size, 200 + size, 30, 3), tiny(700, 100, 1, 1), [[(5, 5), (6, 6)]], []])
        assert np.isfinite(t).all()
    b = S.Blade(np.array([[10.0, 10.0], [14.0, 12.0]]), np.array([[0.0, 1.0]] * 2), np.array([1.0, 1.0]), None, True, None)
    assert all(len(l.at) == len(l.much) for l in S.leaves(form, [b, b._replace(veins=[np.array([[1.0, 1.0], [4.0, 5.0]])] * 3)], 0.5))
