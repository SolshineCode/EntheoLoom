"""stage.speedcheck: does the owner's own map hold 60 pictures a second? The judging and the order of the parts; a pretend Stage, no window."""
import json

import pytest

from stage import speedcheck as SP


class Pretend:
    """Answers as Stage's panel server would."""
    def __init__(self, fps):
        self.fps, self.sent, self.closed, self.values = fps, [], False, {}

    def ask(self, path, data=None):
        if data is not None:
            for c in data:
                self.sent.append(c)
                if c["cmd"] == "set":
                    self.values[c["path"]] = c["value"]
            return [dict(ok=True)] * len(data)
        now = "layers" if any(c["cmd"] == "slot_from_generator" for c in self.sent) else "hands" if self.values.get("comp/room_on") else "fairies" if self.values.get("comp/fairy_on") else "map"
        f = self.fps[now]
        return dict(health=dict(fps=f, frame_ms_p95=1300.0 / f, late_frames=0), mapping=dict(surfaces=3))

    def close(self):
        self.closed = True


def test_every_part_is_measured_alone_and_judged_in_words():
    s = Pretend(dict(map=60.0, fairies=59.5, hands=52.0, layers=31.0))
    waits, said = [], []
    d = SP.measure(s, seconds=20, wait=waits.append, say=said.append)
    assert [p["name"] for p in d["parts"]] == ["map", "fairies", "hands", "layers"]
    assert [p["state"] for p in d["parts"]] == ["good", "good", "look", "stop"] and d["state"] == "stop"
    assert "31" in d["words"] and "layers" in d["words"] and sum(waits) >= 80 and len(said) == 4
    assert s.values["comp/fairy_on"] == 0 and s.values["comp/room_on"] == 0, "each part alone: what came before is off again"


def test_a_stage_that_gives_no_numbers_is_no_pass():
    s = Pretend(dict(map=0.001, fairies=60, hands=60, layers=60))
    assert SP.measure(s, seconds=20, wait=lambda s: None)["state"] == "stop"


def test_only_the_map_and_the_room_are_copied_and_the_owners_files_are_not_touched(tmp_path):
    a, b = tmp_path / "state", tmp_path / "copy"
    a.mkdir()
    (a / "mapping.json").write_text(json.dumps(dict(x=1)))
    (a / "room.npz").write_bytes(b"r")
    (a / "settings.json").write_text("{}")
    (a / "autosave.json").write_text("{}")
    SP.copied(a, b)
    assert sorted(p.name for p in b.iterdir()) == ["mapping.json", "room.npz"]


def test_stage_is_closed_whatever_happens():
    s = Pretend({})
    with pytest.raises(KeyError):
        SP.run(None, seconds=20, start=lambda state: s, wait=lambda s: None)
    assert s.closed
