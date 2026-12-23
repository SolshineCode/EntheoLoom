"""A photo of the wall through Stage's real server: who may send one, how large, and what comes back."""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image  # noqa: E402

from stage import server as ss  # noqa: E402
from stage.rig import markers as MK  # noqa: E402
from test_stage_server import req, rig  # noqa: E402,F401

VIEW = "/api/automap/view"


def jpeg(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=92)
    return b.getvalue()


def test_only_with_the_token_and_only_as_large_as_a_photo(rig, monkeypatch):  # noqa: F811
    data = jpeg(np.zeros((600, 800, 3), np.uint8))
    assert req(rig, VIEW, "POST", data, token=False)[0] == 403 and req(rig, VIEW, "POST", data, token="wrong")[0] == 403
    assert req(rig, VIEW, "POST", data, headers={"Origin": "http://evil.example"})[0] == 403
    assert req(rig, VIEW)[0] == 405
    monkeypatch.setattr(ss, "PHOTO_MAX", 1000)
    s, _, d = req(rig, VIEW, "POST", data)
    assert s == 413 and "larger" in d["error"]


def test_a_file_that_is_no_photo_is_refused_in_words(rig):  # noqa: F811
    s, _, d = req(rig, VIEW, "POST", b"\0\0\0\x18ftypheic" + b"\0" * 400)
    assert s == 422 and "HEIC" in d["error"]
    assert req(rig, VIEW, "POST", b"nothing" * 90)[0] == 422 and req(rig, "/api/automap")[2]["photos"] == []


def test_a_photo_of_the_pattern_arrives_and_is_read(rig):  # noqa: F811
    store = rig.eng.mapping
    store.attach_output(None, (1280, 800))
    p = MK.pattern((1280, 800))
    assert req(rig, VIEW, "POST", jpeg(np.repeat(p[..., None], 3, 2)))[0] == 200
    end = time.time() + 60
    while time.time() < end:
        d = req(rig, "/api/automap")[2]
        if not d["running"]:
            break
        time.sleep(0.1)
    assert len(d["photos"]) == 1 and d["photos"][0]["markers"] > 200, d["photo_words"]
    s, h, body = req(rig, "/api/automap/photo.jpg?i=1", raw=True)
    assert s == 200 and h["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8" and req(rig, "/api/automap/photo.jpg?i=7")[0] == 404
