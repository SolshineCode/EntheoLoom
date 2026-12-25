"""stage.rig.roomout: the room for other 3D programs. The projector's camera is checked by what it sees; Blender itself is not needed."""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from stage import meshes  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.rig import roomfit as F, roomout as O, sim_box as B  # noqa: E402


@pytest.fixture(scope="module")
def model():
    room = B.BoxRoom(csize=(480, 270), cfocal=345.0)
    _, views = B.three_views(room)
    r = F.solve(views, doubt=False)
    r = F.squared(r, F.flats(r))
    A, sure = F.upright(r)
    return room, dict(r, cloud=F.cloud(r, views), axes=A, level=sure, unit=2.0, id="abc")


def blender_sees(m, X):
    """What Blender's camera model does with the numbers the script gives it: room points (y up) -> picture px."""
    t = O.script(m)
    lens = float(re.search(r'"abc", \(1920, 1080\), ([\d.]+)', t).group(1))
    sx, sy = (float(v) for v in re.search(r"\(([-\d.]+), ([-\d.]+)\)      # 36 mm", t).groups())
    R = np.array(eval(re.search(r"TURN = Matrix\((.*)\)  ", t).group(1)))
    q = np.asarray(X, float) @ R                                         # camera axes: x right, y up, looks along -z
    u = q[:, :2] / -q[:, 2:] * lens / 36.0
    return np.stack([(u[:, 0] - sx + 0.5) * 1920, 540 - (u[:, 1] - sy) * 1920], 1)


def test_blenders_camera_sees_what_the_projector_lights(model):
    _, m = model
    X = m["cloud"]["X"][::997]
    got = blender_sees(m, X @ np.asarray(m["axes"]).T * m["unit"])
    assert np.abs(got - m["cloud"]["px"][::997]).max() < 0.5 and np.abs(got - m["projector"].pixel(X)).max() < 0.01


def test_the_viewers_camera_and_stages_mapping_agree(model):
    """A spot of the room: where Blender's camera puts it in the film is where Stage takes it from for that projector pixel."""
    from stage.mapping import blocks as BL
    _, m = model
    seen, c = (0.05, 0.39, -0.1), O.camera_of(m, (0.05, 0.39, -0.1))
    d = dict(projector=dict(focal=m["projector"].focal, centre=list(m["projector"].centre), size=list(m["projector"].size)), axes=m["axes"], parts=m["parts"])
    g = BL.geometry(d)
    cam = BL.film_camera(g, BL.viewer(g, 1.0, *seen))
    px = np.array([[1200.0, 420.0], [1500.0, 700.0], [80.0, 500.0], [900.0, 20.0]])
    X, who = BL.on_walls(g, px)
    first = next(p for p in m["parts"] if "square" in p)
    far = np.linalg.norm(first["at"]) / np.linalg.norm(g.walls[0][1])
    room = X * far @ np.asarray(m["axes"]).T * m["unit"]                      # the spots in the .glb's axes and unit
    q = (room - np.array(c["at"])) @ np.array(c["R"])
    film = np.stack([q[:, 0] / -q[:, 2] * c["lens"] / 36 + 0.5, 0.5 - q[:, 1] / -q[:, 2] * c["lens"] / 36 * 1920 / 1080], 1)
    for p, w, f in zip(px, who, film):
        got = BL.film_matrix(g, cam, int(w)) @ [*p, 1.0]
        assert np.allclose(got[:2] / got[2], f, atol=1e-6)
    t = O.script(m, seen)
    compile(t, "x", "exec")
    assert "@" not in t.replace("@ (UP @ TURN)", "").replace("UP @ Vector", "") and "viewers' place" in t


def test_the_glb_is_whole_and_in_the_rooms_axes(model, tmp_path):
    room, m = model
    f, script = O.export(m, tmp_path / "out")
    data = f.read_bytes()
    assert struct.unpack("<III", data[:12]) == (0x46546C67, 2, len(data)) and script.is_file()
    js = json.loads(data[20:20 + struct.unpack("<I", data[12:16])[0]])
    names = [n["name"] for n in js["nodes"]]
    assert "ceiling" in names and "things" in names and names[-1] == "projector" and sum(n.startswith("wall") for n in names) == 2
    top = js["accessors"][js["meshes"][names.index("ceiling")]["primitives"][0]["attributes"]["POSITION"]]
    assert top["max"][1] - top["min"][1] < 1e-3 * abs(top["max"][1]) and top["min"][1] > 0, "the ceiling is level, above the projector"
    assert js["nodes"][names.index("ceiling")]["extras"]["assumed_square"] is True
    assert meshes.load_glb(f).positions.shape[0] > 1000
    compile(script.read_text("utf-8"), "room_blender.py", "exec")


def test_things_are_a_skin_that_never_spans_a_gap(model):
    room, m = model
    X, col, t = O.things_mesh(m)
    edge = np.linalg.norm(X[t] - X[np.roll(t, 1, 1)], axis=2).max()
    assert len(t) > 500 and edge < 0.06 * np.linalg.norm(X, axis=1).max() and col.min() >= 0 and col.max() <= 1
    k = 3.0 / np.median(m["cloud"]["X"][:, 2][np.abs(m["cloud"]["px"][:, 0] - 960) < 40])      # the back wall is 3 m away
    p = X * k
    near = np.min([np.abs((p - c) @ R).max(1) / 1.0 - 0 for c, h, R, _ in room.boxes], axis=0)
    assert np.median(near) < 0.4, "it is the boxes, not the walls"


def test_a_film_from_the_projectors_place_lands_pixel_for_pixel():
    sset = S.SurfaceSet((1920, 1080))
    s = dict(S.new_surface(1, (1920, 1080)), corners=[[200, 100], [900, 180], [850, 700], [150, 600]], source=dict(mode="place", rect=[0, 0, 1, 1]))
    sset.surfaces = [s]
    for x, y in ((300, 200), (700, 500), (0, 0), (1920, 1080)):
        assert np.allclose(S.apply_h(sset.source_matrix(s), (x, y)), (x / 1920, y / 1080))


def test_the_choice_is_known_to_the_store_and_a_curved_surface():
    from stage.mapping import outputs as OU
    st = OU.MappingStore(None, program_size=(1920, 1080))
    st.attach_output(None, (1920, 1080))
    st.command(dict(cmd="surf", op="add"))
    st.command(dict(cmd="surf", op="set", id=1, src="place"))
    assert st.outputs[0].set.surfaces[0]["source"]["mode"] == "place" and "place" in S.SOURCE_MODES
