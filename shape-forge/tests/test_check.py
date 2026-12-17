"""What makes a model good for EntheoLoom, above all a fly-through segment that repeats without a seam."""
import pytest

from shape_forge.check import check_model
from shape_forge.scene import Header, HeaderError, parse_header

STREET = """# entheoloom: fly travel=y period=8 corridor=x:-1.5..1.5,z:0.2..2.5
floor = box(6, 8, 0.1) | align(y, min, 0) | align(z, max, 0)
b = box(1.4, 1.6, 3) | align(z, min, 0) | align(y, min, 0.2) | move(-2.25, 0, 0) | array(4, (0, 2, 0))
street = floor | add(b) | add(b | mirror(x))
"""


def hdr(src):
    return parse_header(src)


def test_the_header_says_what_kind_of_model_and_its_fly_geometry():
    h = hdr(STREET)
    assert h.kind == "fly" and h.travel == "y" and h.period == 8.0
    assert h.corridor == {"x": (-1.5, 1.5), "z": (0.2, 2.5)}


def test_a_scene_without_a_header_is_an_object():
    assert hdr("a = box(1,1,1)").kind == "object"


@pytest.mark.parametrize("bad", [
    "# entheoloom: fly travel=q period=8 corridor=x:-1..1,z:0..1",
    "# entheoloom: fly travel=y period=-2 corridor=x:-1..1,z:0..1",
    "# entheoloom: fly travel=y corridor=x:-1..1,z:0..1",
    "# entheoloom: fly travel=y period=8 corridor=y:-1..1,z:0..1",
    "# entheoloom: fly travel=y period=8 corridor=x:1..-1,z:0..1",
    "# entheoloom: spin",
])
def test_a_bad_header_is_refused_with_a_reason(bad):
    with pytest.raises(HeaderError):
        parse_header(bad)


def test_a_tileable_street_passes(sculta):
    r = check_model(sculta(STREET), hdr(STREET))
    assert r.ok, r.problems


def test_a_segment_longer_than_its_period_fails(sculta):
    src = STREET.replace("box(6, 8, 0.1)", "box(6, 9, 0.1)")
    r = check_model(sculta(src), hdr(src))
    assert not r.ok and any("period" in p for p in r.problems)


def test_a_building_in_the_corridor_fails(sculta):
    src = STREET + "street = street | add(box(1, 1, 1) | align(z, min, 0) | move(0, 4, 0))\n"
    r = check_model(sculta(src), hdr(src))
    assert not r.ok and any("corridor" in p for p in r.problems)


def test_a_closed_tube_whose_end_caps_block_the_view_fails(sculta):
    src = ("# entheoloom: fly travel=y period=6 corridor=x:-0.5..0.5,z:-0.5..0.5\n"
           "t = cyl(1.5, 6, axis=y)\n")
    r = check_model(sculta(src), hdr(src))
    assert not r.ok and any("corridor" in p for p in r.problems)


def test_an_open_pipe_tunnel_passes(sculta):
    src = ("# entheoloom: fly travel=y period=6 corridor=x:-0.6..0.6,z:-0.6..0.6\n"
           "t = pipe(1.5, 1.2, 6) | rot(90, 0, 0)\n")
    r = check_model(sculta(src), hdr(src))
    assert r.ok, r.problems


def test_ends_that_do_not_match_fail(sculta):
    # a wall touching only the far end: the next repeat would show a step at the seam
    src = STREET + "street = street | add(box(0.2, 1, 2) | align(z, min, 0) | align(y, max, 8) | move(2.9, 0, 0))\n"
    r = check_model(sculta(src), hdr(src))
    assert not r.ok and any("ends" in p for p in r.problems)


def test_too_many_triangles_fails(sculta):
    src = "# entheoloom: object budget=10\nb = sphere(1)\n"
    r = check_model(sculta(src), hdr(src))
    assert not r.ok and any("triangles" in p for p in r.problems)


def test_an_object_only_needs_triangles_and_a_budget(sculta):
    src = "g = gear(24, m=0.1, h=0.3)\n"
    r = check_model(sculta(src), hdr(src))
    assert r.ok, r.problems


def test_entheoloom_reads_what_passes(sculta):
    meshes = pytest.importorskip("shape_forge.entheoloom").meshes()
    if meshes is None:
        pytest.skip("EntheoLoom not found (set ENTHEOLOOM)")
    m = meshes.load_glb(sculta(STREET))
    assert m.triangles > 0 and len(m.positions) == 3 * m.triangles


def test_the_camera_start_the_centre_of_the_section_must_be_in_the_corridor(sculta):
    # EntheoLoom's fly mode starts the camera at the centre of the model's cross-section (lane 0, 0). A tall tower
    # pulls the centre up out of a low corridor.
    src = STREET + "street = street | add(box(1, 1, 20) | align(z, min, 0) | align(y, min, 0.5) | move(2.5, 0, 0))\n"
    r = check_model(sculta(src), hdr(src))
    assert not r.ok and any("centre" in p for p in r.problems)
