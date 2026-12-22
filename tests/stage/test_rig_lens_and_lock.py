"""The rig commands correct the webcam's lens, and nothing scans behind a lock screen or with the screens off."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("cv2")
from stage import awake  # noqa: E402
from stage.mapping import automap as AM  # noqa: E402
from stage.rig import fit, lens as LN, night as N, scan as SC, session as SE  # noqa: E402
from stage.rig.room import Stop  # noqa: E402
from test_rig import rig  # noqa: E402


def flattened(tmp_path, k1, **params):
    """One `flatten` of a flat wall seen by a webcam with that bend: (numbers, how far the grid is from the one right answer)."""
    from stage.rig.sim import draw_flat_card
    r, cam = rig("flat", k1=k1)
    cam.measure_delay()
    s = SE.Session.new(tmp_path / f"s{k1}{len(params)}")
    folder = s.begin(s.add("scan"), dict(kind="scan"), "")
    SC.save(SC.scan(cam), folder)
    s.finish(folder, dict(trusted=1.0))
    out = tmp_path / f"o{k1}{len(params)}"
    out.mkdir()

    class Kit:
        light, shooter, picture = cam.light, cam, None
        draw = staticmethod(draw_flat_card)
    m = N.do_flatten(Kit, s, dict(params, cols=8, rows=8), out)
    surf = SE.read_json(out / "warp.json")["surface"]
    # on a flat wall the straight picture is a plain perspective of the projector's: how far is the grid from the best one?
    import cv2
    t = np.linspace(0, 1, 15)
    st = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
    p = fit.places(surf, st)
    H, _ = cv2.findHomography(st, p, 0)
    return m, float(np.linalg.norm(cv2.perspectiveTransform(st[:, None], H)[:, 0] - p, axis=1).max())


def test_a_bent_lens_no_longer_bends_the_picture_on_the_wall(tmp_path, capsys):
    good, near = flattened(tmp_path, -0.15)
    plain, off = flattened(tmp_path, -0.15, lens=False)
    with capsys.disabled():
        print(f"\n  a flat wall seen through a lens that moves the corner {good['lens']['corner_px']} px: the grid bends the picture by {off:.2f} projector px without the correction, {near:.2f} with it; dots {good['placed']} px off")
    assert off > 3.0 and near < 0.6 and good["placed"] < 0.4 and good["straight"] < 0.3 and good["edge"] < 1.0


def test_a_straight_lens_is_left_alone(tmp_path):
    m, near = flattened(tmp_path, 0.0)
    assert near < 0.5 and m["lens"]["corner_px"] < 1.5 and m["placed"] < 0.4


def test_a_photo_is_straightened():
    lens = LN.Lens(-0.12, (320, 200))
    yy, xx = np.mgrid[0:200, 0:320] + 0.5
    u = lens.undo(np.stack([xx, yy], -1))
    photo = np.sin(u[..., 0] / 9.0).astype(np.float32) * 100          # stripes that are upright in the straight view
    got = fit.straightened(photo, lens)[20:-20, 20:-20]
    assert np.abs(got - got.mean(0)).max() < 6.0 and np.abs(photo - photo.mean(0)).max() > 50


# ------------------------------------------------------------------ locked, or the screens off

def test_a_locked_or_dark_computer_is_said_in_plain_words():
    no, yes = (lambda: False), (lambda: True)
    assert awake.screen_trouble(no, no) == ""
    assert "locked" in awake.screen_trouble(yes, no) and "switched the screens off" in awake.screen_trouble(no, yes)

    def broken():
        raise OSError("x")
    assert awake.screen_trouble(broken, no) == ""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows")
def test_asking_windows_works_and_gives_yes_or_no():
    assert awake._session_locked() in (True, False) and awake._display_off() in (True, False)


def test_automatic_mapping_does_not_open_the_webcam_behind_a_lock_screen(monkeypatch):
    from stage.rig import devices as D
    opened = []
    monkeypatch.setattr(awake, "screen_trouble", lambda: "Windows is locked")
    monkeypatch.setattr(D, "WebCamera", lambda *a, **k: opened.append(a))
    with pytest.raises(Stop, match="locked"):
        AM.real_devices(None, (640, 400), None, 0)
    assert not opened


def test_the_projector_window_does_not_open_behind_a_lock_screen():
    glfw = pytest.importorskip("glfw")
    from stage.rig.devices import ProjectorWindow
    with pytest.raises(Stop, match="locked"):
        ProjectorWindow(glfw=glfw, visible=False, trouble=lambda: "Windows is locked")
