"""Where a gesture's own light sits, and that it breathes in a loop."""
import numpy as np
import pytest

from stage.bake import casting
from stage.mapping import mudras as M
from stage.mapping.hands import _TB, _TP, bones


def _bodies(name):
    """The hands of a gesture in its own cm."""
    m, out = M.MUDRAS[name], []
    for n in (0, 1):
        if m.shape[n] is None:
            continue
        q = np.zeros((1, 19))
        q[0] = M.shapes()[m.shape[n]]
        q[0, 16:18] = 0.0                                                  # `rel` places the hand itself; the wrist only says where its arm comes from
        out.append((np.asarray(bones(q)).reshape(-1, 4, 4), np.asarray(m.rel[n], float)))
    return out


def _tips(body):
    b, m = body
    return ((b[_TB] @ _TP[:, :, None])[:, :, 0] @ m.T)[:, :3]


@pytest.mark.parametrize("name", list(casting.RINGS))
def test_a_ring_is_lit_where_thumb_and_fingers_meet(name):
    bodies = _bodies(name)
    got = casting.embers(name, bodies)
    assert len(got) == len(bodies)
    for (at, cm, _), body in zip(got, bodies):
        assert cm == pytest.approx(1.0, abs=0.01)
        assert np.linalg.norm(at - _tips(body)[0]) < 1.8


def test_dhyana_is_lit_once_between_the_thumbs():
    bodies = _bodies("dhyana")
    (at, _, _), = casting.embers("dhyana", bodies)
    assert all(np.linalg.norm(at - _tips(b)[0]) < 1.5 for b in bodies)


def test_anjali_is_lit_between_the_palms_and_an_open_hand_before_its_palm():
    bodies = _bodies("anjali")
    (at, _, _), = casting.embers("anjali", bodies)
    assert abs(at[0]) < 1.0
    for name in ("abhaya", "varada", "karana"):
        (at, _, _), = casting.embers(name, _bodies(name))
        b, m = _bodies(name)[0]
        assert at[2] > (m @ b[0] @ np.array([-0.2, 5.6, 0.0, 1.0]))[2] + 1.5      # towards the viewer, whom the palm faces


def test_nothing_is_lit_without_hands_and_the_breath_closes_with_the_loop():
    assert casting.embers("gyan", []) == []
    assert casting.breath(0.0) == pytest.approx(casting.breath(32.0)) == pytest.approx(0.70)
    assert max(casting.breath(0.1 * k) for k in range(320)) == pytest.approx(1.0, abs=0.001)
