"""python -m stage.rig picture: the picture check from the command line, in a simulated room."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from stage.rig import __main__ as M, scan as SC, sim  # noqa: E402
from stage.rig.capture import Shooter  # noqa: E402
from stage.rig.light import Light  # noqa: E402

SIZE = (960, 540)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    f = tmp_path_factory.mktemp("rig") / "first"
    r = sim.Room("uneven", projector=SIZE, camera=(960, 540), marks=0.6)
    cam = Shooter(Light(r.display, r.clock), r.camera, r.clock)
    cam.expose()
    f.mkdir()
    SC.save(SC.scan(cam), f)
    return f


def run(monkeypatch, capsys, *argv, **room):
    r = sim.Room("uneven", projector=SIZE, camera=(960, 540), marks=0.6, **room)
    monkeypatch.setattr(M, "devices", lambda args: (r.display, r.camera, r.clock, None))
    code = M.main(["picture", *map(str, argv)])
    return code, capsys.readouterr(), r


def test_unmoved_is_good_and_a_nudge_is_red(base, monkeypatch, capsys):
    code, said, r = run(monkeypatch, capsys, "--base", base)
    assert code == 0 and "good  Map fits" in said.out and "== against first" in said.out and r.display.closed, said
    code, said, _ = run(monkeypatch, capsys, "--base", base, events=[dict([("kind", "shove"), ("from", 0.0)])], shove=(0.02, 0.0, 0.0))
    assert code == 4 and "stop  Map fits" in said.out and "Altogether: stop" in said.out


def test_photos_are_kept_only_when_asked_and_never_in_a_repository(base, monkeypatch, capsys, tmp_path):
    before = set(tmp_path.rglob("*"))
    run(monkeypatch, capsys, "--base", base)
    assert set(tmp_path.rglob("*")) == before
    code, _, _ = run(monkeypatch, capsys, "--save", tmp_path / "three.npz")
    assert code == 0 and set(np.load(tmp_path / "three.npz").files) == {"dark", "even", "coded"}
    monkeypatch.setattr(M, "devices", lambda args: pytest.fail("kept photos need no camera"))
    assert M.main(["picture", "--photos", str(tmp_path / "three.npz"), "--base", str(base)]) == 0
    assert "good  Map fits" in capsys.readouterr().out
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    assert M.main(["picture", "--save", str(tmp_path / "repo" / "x.npz")]) == 1 and "stay out of it" in capsys.readouterr().err
