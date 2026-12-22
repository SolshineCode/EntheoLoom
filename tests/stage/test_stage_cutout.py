"""stage.mapping.cutout: surfaces cut to free shapes with holes. The drawing test needs a graphics card and is small."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage.mapping import cutout as K, outputs as O, surfaces as S  # noqa: E402

SIZE = (320, 200)
LEAF = dict(rings=[[[60, 40], [260, 40], [260, 160], [60, 160]], [[120, 80], [160, 80], [160, 120], [120, 120]]])


def store(cut=LEAF):
    st = O.MappingStore(None, program_size=SIZE)
    st.attach_output(None, SIZE)
    st.command(dict(cmd="surf", op="replace", surfaces=[dict(S.new_surface(1, SIZE), corners=[[40, 20], [280, 20], [280, 180], [40, 180]], cut=cut)]))
    return st


def first(st):
    return st.output().set.surfaces[0]


@pytest.mark.parametrize("bad, words", [(dict(), "rings"), (dict(rings=[]), "1..48"), (dict(rings=[[[0, 0], [1, 1]]]), "three points"), (dict(rings=[[[0, 0], [1, 1], [2, "x"]]]), "pairs of numbers"),
                                        (dict(rings=[[[0, 0], [1, float("nan")], [2, 2]]]), "pairs of numbers"), (dict(rings=[[[0, 0], [9999, 1], [2, 2]]]), "too far"),
                                        (dict(rings=[[[k % 300, k % 190] for k in range(1501)]]), "at most 1500"), (dict(rings=LEAF["rings"], off=1), "true or false")])
def test_what_is_no_cut_out_is_refused(bad, words):
    with pytest.raises(ValueError, match=words):
        K.clean(bad, SIZE)


def test_the_coverage_is_exact_with_holes_and_at_another_window_size():
    c = K.clean(LEAF, SIZE)
    a = K.raster(c, SIZE, SIZE)[::-1]
    assert a[60, 100] == 255 and a[100, 140] == 0 and a[39, 100] == 0 and a[40, 60] == 255 and abs(a.sum() / 255 - (200 * 120 - 1600)) < 0.5
    b = K.raster(c, SIZE, (640, 400))
    assert abs(b.sum() / 255 - 4 * (200 * 120 - 1600)) < 1
    half = K.raster(K.clean(dict(rings=[[[10, 10], [20.5, 10], [20.5, 20], [10, 20]]]), SIZE), SIZE, SIZE)[::-1]
    assert half[15, 20] == 128 and half[15, 21] == 0
    assert K.raster(K.clean(dict(rings=[[[-50, -50], [-10, -50], [-10, -10]]]), SIZE), SIZE, SIZE).sum() == 0
    assert K.inside(c, 70, 50) and not K.inside(c, 140, 100) and not K.inside(c, 10, 10)


def test_points_are_edited_by_hand_undone_and_kept_in_the_file():
    st = store()
    cmd = lambda **c: st.command(dict(cmd="surf", op="cut", id=1, **c))
    cmd(do="move", r=0, i=0, x=50, y=30)
    assert first(st)["cut"]["rings"][0][0] == [50, 30]
    cmd(do="add", r=0, i=0)
    assert first(st)["cut"]["rings"][0][1] == [155, 35]
    cmd(do="del", r=0, i=1)
    cmd(do="ring_del", r=1)
    assert len(first(st)["cut"]["rings"]) == 1
    assert cmd(do="ring_del", r=0) is False and cmd(do="move", r=5, i=0, x=1, y=1) is False, "the last ring stays"
    st.command(dict(cmd="surf", op="undo"))
    assert len(first(st)["cut"]["rings"]) == 2
    cmd(do="on", on=False)
    assert not K.active(first(st))
    back = S.SurfaceSet.from_dict(json.loads(json.dumps(st.output().set.to_dict())))
    assert back.surfaces[0]["cut"]["off"] and back.surfaces[0]["cut"]["rings"] == first(st)["cut"]["rings"]
    for bad in (dict(do="melt"), dict(do="move", r=0, i=0, x="a", y=1), dict(do="move", r=-1, i=0, x=1, y=1), dict(do="on", on=1)):
        with pytest.raises(ValueError):
            cmd(**bad)


def test_it_moves_with_its_surface_and_is_picked_by_its_shape():
    st = store()
    st.command(dict(cmd="surf", op="shift", id=1, dx=10, dy=5))
    assert first(st)["cut"]["rings"][0][0] == [70, 45] and first(st)["corners"][0] == [50, 25]
    s = st.output().set
    assert s.pick(150, 105) is None and s.pick(100, 60)[0]["id"] == 1 and s.pick(52, 27) is None
    st.command(dict(cmd="surf", op="dup", id=1))
    a, b = s.surfaces[:2]
    assert np.allclose(np.array(b["cut"]["rings"][0]) - a["cut"]["rings"][0], np.array(b["corners"][0]) - a["corners"][0])


def test_a_surface_without_one_carries_nothing_of_it():
    assert "cut" not in S.new_surface(1, SIZE) and "cut" not in S.clean_surface(S.new_surface(1, SIZE), SIZE)
    st = store()
    first(st).pop("cut")
    assert all("cut" not in i for i in st.output().set.render_items(*SIZE)) and st.command(dict(cmd="surf", op="cut", id=1, do="on", on=True)) is False


def test_the_drawing_stops_at_the_shape():
    moderngl = pytest.importorskip("moderngl")
    from stage.mapping.surface_render import SurfaceRenderer
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as ex:                                       # noqa: BLE001
        pytest.skip(f"no graphics: {ex}")
    st, r = store(), SurfaceRenderer(ctx)
    tex, fbo = ctx.texture((4, 4), 3, bytes([200] * 48)), ctx.simple_framebuffer(SIZE)

    def draw():
        r.render(st.output().set, tex, fbo, SIZE)
        return np.frombuffer(fbo.read(components=3), np.uint8).reshape(SIZE[1], SIZE[0], 3)[::-1, :, 0].astype(int)
    a = draw()
    assert a[60, 100] == 200 and a[100, 140] == 0 and a[30, 50] == 0 and abs((a > 100).sum() - (200 * 120 - 1600)) <= 4
    st.command(dict(cmd="surf", op="cut", id=1, do="move", r=0, i=0, x=60, y=90))
    b = draw()
    assert b[50, 70] == 0 and b[60, 250] == 200, "an edit is drawn"
    st.command(dict(cmd="surf", op="set", id=1, content="glow", glow=1.0))
    c = draw()
    assert c[158, 200] > 60 and c[122, 140] > 60 and c[21, 160] == 0, "the outline's light runs along the shape and its hole"
    st.command(dict(cmd="surf", op="set", id=1, content="main", glow=0.0))
    st.command(dict(cmd="surf", op="cut", id=1, do="on", on=False))
    d = draw()
    assert d[100, 140] == 200 and d[30, 50] == 200 and len(r.cuts) == 1
    st.command(dict(cmd="surf", op="clear"))
    draw()
    r.release()
    ctx.release()
