"""Distance fields of 3D models for the morphs (stage/sdf.py): pure numpy, no GL."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from stage import sdf  # noqa: E402

RES = 48


def sphere(radius=0.8, n=24, top_only=False, hole=0):
    """A triangle soup (T * 3, 3) of a UV sphere; `top_only` keeps the upper half (an open bowl); `hole` leaves out
    that many triangles (a leak)."""
    tris = []
    rows = n // 2
    for i in range(rows):
        a0, a1 = np.pi * i / rows, np.pi * (i + 1) / rows
        if top_only and i >= rows // 2:
            continue
        for j in range(n):
            b0, b1 = 2 * np.pi * j / n, 2 * np.pi * (j + 1) / n

            def p(a, b):
                return [radius * np.sin(a) * np.cos(b), radius * np.cos(a), radius * np.sin(a) * np.sin(b)]
            q = [p(a0, b0), p(a1, b0), p(a1, b1), p(a0, b1)]
            tris += [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
    t = np.array(tris, np.float32)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    t = t[area > 1e-9][hole:]
    return t.reshape(-1, 3)


def box(half=(0.6, 0.4, 0.5)):
    from test_stage_meshes import CUBE_T, CUBE_V
    v = (np.array(CUBE_V, np.float32) - 0.5) * 2.0 * np.array(half, np.float32)
    return v[np.array(CUBE_T).reshape(-1)]


def grid_points(f):
    h = 2 * f.ext / f.res
    c = -f.ext + (np.arange(f.res) + 0.5) * h
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    return x, y, z, h


def test_sphere_field_is_right_to_a_voxel():
    f = sdf.build(sphere(0.8), res=RES)
    x, y, z, h = grid_points(f)
    true = np.sqrt(x * x + y * y + z * z) - 0.8
    d = f.dist.astype(np.float32)
    assert f.dist.dtype == np.float16 and f.dist.shape == (RES, RES, RES)
    near = np.abs(true) < 4 * h
    assert np.abs(d - true)[np.abs(true) < 1.5 * h].max() < 0.75 * h
    assert np.abs(d - true)[near].max() < 1.6 * h
    assert (np.abs(d) <= np.abs(true) + 0.5 * h).all()            # far away it is a safe step length: never too long
    assert (np.abs(d) >= 0.5 * np.abs(true) - h).all()            # and not uselessly short
    assert (d[true < -2 * h] < 0).all() and (d[true > 2 * h] > 0).all()
    assert not f.open


def test_box_inside_is_negative_and_array_is_z_y_x():
    f = sdf.build(box((0.6, 0.3, 0.45)), res=RES)
    assert sdf.sample(f, [[0.0, 0.0, 0.0]])[0] < -0.2
    assert sdf.sample(f, [[0.5, 0.0, 0.0]])[0] < 0 < sdf.sample(f, [[0.0, 0.5, 0.0]])[0]      # long along x, short along y
    assert sdf.sample(f, [[0.0, 0.0, 0.4]])[0] < 0 < sdf.sample(f, [[0.0, 0.0, 0.6]])[0]
    assert abs(sdf.sample(f, [[0.9, 0.0, 0.0]])[0] - 0.3) < 0.06


def test_an_open_bowl_is_a_thin_shell_not_a_solid_and_not_nothing():
    f = sdf.build(sphere(0.8, top_only=True), res=RES)
    h = 2 * f.ext / f.res
    assert f.open and any("open" in n for n in f.notes)
    assert sdf.sample(f, [[0.0, 0.8, 0.0]])[0] < 0                # on the surface: inside the shell
    assert sdf.sample(f, [[0.0, 0.4, 0.0]])[0] > 0                # the hollow under it is empty
    assert sdf.sample(f, [[0.0, -0.5, 0.0]])[0] > 0
    on = np.array([[0.8 * np.sin(a) * np.cos(b), 0.8 * np.cos(a), 0.8 * np.sin(a) * np.sin(b)]
                   for a in np.linspace(0.1, 1.3, 9) for b in np.linspace(0, 6.2, 16)])
    assert (sdf.sample(f, on) < 0).all()                          # no holes in the shell, wherever the voxels fall
    assert (sdf.sample(f, on * 1.15) > 0).all() and (sdf.sample(f, on * 0.85) > 0).all()
    assert (sdf.sample(f, on * (1 + 0.4 * h / 0.8)) < 0).all() and (sdf.sample(f, on * (1 - 0.4 * h / 0.8)) < 0).all()
    assert (sdf.sample(f, on * (1 + 2.2 * h / 0.8)) > 0).all()    # about a voxel thick each way, no more


def test_a_small_leak_does_not_empty_the_solid():
    f = sdf.build(sphere(0.8, n=48, hole=3), res=RES)             # three small triangles missing at the pole
    assert not f.open
    assert sdf.sample(f, [[0.0, 0.0, 0.0]])[0] < -0.5


def test_inward_facing_triangles_give_the_same_solid():
    s = sphere(0.7)
    flipped = s.reshape(-1, 3, 3)[:, ::-1].reshape(-1, 3)
    a, b = sdf.build(s, res=RES), sdf.build(flipped, res=RES)
    assert sdf.sample(b, [[0.0, 0.0, 0.0]])[0] < -0.5
    assert np.abs(a.dist.astype(np.float32) - b.dist.astype(np.float32)).max() < 0.6 * 2 * a.ext / RES     # the points fall elsewhere, the solid is the same


def test_colour_volume_carries_the_nearest_surface_colour_everywhere():
    s = sphere(0.8)
    col = np.where(s[:, :1] > 0, np.float32([[1.0, 0.0, 0.0]]), np.float32([[0.0, 0.0, 1.0]])).astype(np.float32)
    col = np.repeat(col.reshape(-1, 3, 3).mean(1).round(), 3, axis=0)       # one colour per triangle
    f = sdf.build(s, colors=col, res=RES)
    assert f.color.dtype == np.uint8 and f.color.shape == (RES, RES, RES, 3)
    c = sdf.sample_color(f, [[0.79, 0.1, 0.1], [-0.79, 0.1, 0.1], [1.05, 0.0, 0.0], [-0.55, 0.0, 0.0]])
    assert c[0][0] > 200 and c[0][2] < 60 and c[1][2] > 200 and c[1][0] < 60
    assert c[2][0] > 150 > c[2][2]                                # away from the surface: still the near side's colour
    assert c[3][2] > 150 > c[3][0]
    grey = sdf.build(s, res=RES)
    assert (grey.color > 150).all()                               # no colours given: a light surface


def test_it_is_deterministic_and_refuses_nonsense():
    a, b = sdf.build(sphere(0.8), res=32), sdf.build(sphere(0.8), res=32)
    assert np.array_equal(a.dist, b.dist) and np.array_equal(a.color, b.color)
    with pytest.raises(ValueError):
        sdf.build(np.zeros((0, 3), np.float32), res=32)
    with pytest.raises(ValueError):
        sdf.build(sphere(0.8), res=40)                            # a multiple of 16, 32 to 128


def test_a_cancelled_build_stops():
    import threading
    ev = threading.Event()
    ev.set()
    with pytest.raises(sdf.Cancelled):
        sdf.build(sphere(0.8), res=32, cancel=ev)


def test_disk_cache_round_trip_and_new_file_makes_a_new_field(tmp_path, monkeypatch):
    from test_stage_meshes import cube_glb
    p = tmp_path / "cube.glb"
    p.write_bytes(cube_glb())
    calls = []
    real = sdf.build
    monkeypatch.setattr(sdf, "build", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    a = sdf.load(p, res=32)
    b = sdf.load(p, res=32)
    assert len(calls) == 1 and np.array_equal(a.dist, b.dist) and np.array_equal(a.color, b.color)
    assert a.open == b.open and tuple(a.notes) == tuple(b.notes)
    cached = list((tmp_path / sdf.CACHE_DIR).glob("cube@*.npz"))
    assert len(cached) == 1
    import os
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    sdf.load(p, res=32)
    assert len(calls) == 2
    assert len(list((tmp_path / sdf.CACHE_DIR).glob("cube@*.npz"))) == 1      # the old one is cleared away
    cached = list((tmp_path / sdf.CACHE_DIR).glob("cube@*.npz"))[0]
    cached.write_bytes(b"not a field")                             # a damaged cache file is built again, not trusted
    c = sdf.load(p, res=32)
    assert len(calls) == 3 and c.dist.shape == (32, 32, 32)


def test_a_cache_folder_that_cannot_be_written_still_gives_the_field(tmp_path, monkeypatch):
    from test_stage_meshes import cube_glb
    p = tmp_path / "cube.glb"
    p.write_bytes(cube_glb())
    monkeypatch.setattr(sdf, "_save", lambda *a, **k: (_ for _ in ()).throw(OSError("read only")))
    assert sdf.load(p, res=32).dist.shape == (32, 32, 32)


def _hostile(tmp_path, monkeypatch, **swap):
    """A cube's cache file rewritten with some of its entries swapped; returns (the field then loaded, builds made)."""
    from test_stage_meshes import cube_glb
    p = tmp_path / "cube.glb"
    p.write_bytes(cube_glb())
    good = sdf.load(p, res=32)
    target = sdf.cache_path(p, 32)
    with np.load(target, allow_pickle=False) as z:
        parts = {k: z[k] for k in z.files}
    parts.update({k: v(parts[k]) if callable(v) else v for k, v in swap.items()})
    with open(target, "wb") as fh:
        np.savez_compressed(fh, **parts)
    calls = []
    real = sdf.build
    monkeypatch.setattr(sdf, "build", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    return sdf.load(p, res=32), good, len(calls)


@pytest.mark.parametrize("swap", [
    dict(ext=np.float64("nan")), dict(ext=np.float64("inf")), dict(ext=np.float64(40.0)), dict(ext=np.float64(-sdf.EXT)),
    dict(ext=np.array([sdf.EXT, sdf.EXT])),
    dict(dist=lambda d: np.where(np.arange(d.size).reshape(d.shape) == 7, np.float16("nan"), d).astype(np.float16)),
    dict(dist=lambda d: np.full_like(d, np.float16("inf"))),
    dict(notes=np.array(["x" * 100_000])), dict(notes=np.array(["n"] * 500)), dict(notes=np.array([1.5, 2.5])),
], ids=["ext nan", "ext inf", "ext far", "ext negative", "ext array", "dist nan", "dist inf", "long note", "many notes", "notes not text"])
def test_a_cache_file_with_bad_contents_is_not_trusted(tmp_path, monkeypatch, swap):
    """The cache folder sits beside the models, where anything can write: a file of the right shape whose values would
    break the drawing (an extent that is not the builder's, distances that are not numbers) or flood the status
    (endless notes) is thrown away and the field built again."""
    f, good, builds = _hostile(tmp_path, monkeypatch, **swap)
    assert builds == 1
    assert f.ext == sdf.EXT and np.isfinite(f.dist.astype(np.float32)).all() and np.array_equal(f.dist, good.dist)
    assert len(f.notes) <= sdf.NOTES_MAX and all(len(n) <= sdf.NOTE_LEN for n in f.notes)


def test_a_good_cache_file_is_still_read(tmp_path, monkeypatch):
    f, good, builds = _hostile(tmp_path, monkeypatch)
    assert builds == 0 and np.array_equal(f.dist, good.dist) and f.ext == sdf.EXT


def test_the_flood_stops_after_its_rounds_and_says_so():
    """A passage that winds through the whole cube would take the flood thousands of rounds: it gives up after
    FLOOD_ROUNDS (far more than any real model needs) and reports that it did, so the build can go on."""
    n = 24
    path = np.zeros((n, n, n), bool)                               # a snake through one layer, open to one face
    for k, y in enumerate(range(1, n - 1, 2)):
        path[n // 2, y, 1:-1] = True
        if y + 2 < n - 1:
            path[n // 2, y + 1, n - 2 if k % 2 == 0 else 1] = True
    path[n // 2, 1, 0] = True
    full, done = sdf._flood(path, rounds=10_000)
    assert done and np.array_equal(full, path)
    short, done = sdf._flood(path, rounds=3)
    assert not done and 0 < short.sum() < full.sum() and not (short & ~path).any()
    assert sdf.FLOOD_ROUNDS >= 64


def test_a_build_whose_flood_gave_up_still_gives_a_field(monkeypatch):
    monkeypatch.setattr(sdf, "FLOOD_ROUNDS", 1)
    f = sdf.build(sphere(0.8), res=32)
    assert f.dist.shape == (32, 32, 32) and np.isfinite(f.dist.astype(np.float32)).all()
    assert any("flood" in n for n in f.notes)
