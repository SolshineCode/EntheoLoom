import numpy as np

from shape_forge.glb import read_glb, sculta_to_gltf


def test_sculta_z_up_becomes_gltf_y_up(sculta):
    p = sculta("b = box(2, 4, 6) | align(x, min, 0) | align(y, min, 0) | align(z, min, 0)")
    m = read_glb(p)
    lo, hi = m.positions.min(0), m.positions.max(0)
    # Sculta (x, y, z) -> glTF (x, z, -y): width 2 on x, height 6 on y, depth 4 on -z
    assert np.allclose(lo, [0, 0, -4], atol=1e-5) and np.allclose(hi, [2, 6, 0], atol=1e-5)
    assert np.allclose(sculta_to_gltf(np.array([[1.0, 2.0, 3.0]])), [[1.0, 3.0, -2.0]])


def test_read_glb_gives_triangles_that_index_the_positions(sculta):
    m = read_glb(sculta("b = box(1, 1, 1)"))
    assert m.triangles.shape == (12, 3) and m.triangles.max() < len(m.positions)
