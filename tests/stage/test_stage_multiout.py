"""Several output windows (two or three projectors), the pure part: the `outputs` setting, the output_* commands and
what they say, the span helper's geometry, display finding and per-window parking with a fake display list, and the
flash limiter's weights across outputs. No GL, no window."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage import settings as ss  # noqa: E402
from stage.mapping import coverage as C  # noqa: E402
from stage.mapping import multiout as M  # noqa: E402
from stage.mapping import outputs as O  # noqa: E402
from stage.mapping import surfaces as S  # noqa: E402
from stage.render import flashlimit as fl  # noqa: E402

LAPTOP = ("Built-in", 1920, 1200, 0, 0)
PA = ("BenQ MW632ST", 1280, 800, 1920, 0)
PB = ("Epson EB-U05", 1280, 800, 3200, 0)


# ------------------------------------------------------------------ the setting

def test_default_is_one_output_as_today():
    assert M.clean_outputs(None) is None
    assert M.config(None) == [dict(name="main", display=None, mode="windowed", size=None)]


def test_clean_outputs_accepts_up_to_three_and_refuses_junk():
    v = M.clean_outputs([dict(name="main"), dict(name="right", display=2, mode="fullscreen"),
                         dict(name="w", display="Epson EB-U05", mode="windowed", size=[800, 600])])
    assert [o["name"] for o in v] == ["main", "right", "w"]
    assert v[1] == dict(name="right", display=2, mode="fullscreen", size=None)
    assert v[2]["size"] == [800, 600] and v[2]["display"] == "Epson EB-U05"
    for bad in ([], [dict()] * 4, "x", [dict(mode="huge")], [dict(size=[10, 10])], [dict(display=-1)], [dict(display=True)],
                [dict(name="")], [dict(name="x" * 41)], [dict(display="")], [5]):
        with pytest.raises(ValueError):
            M.clean_outputs(bad)
    assert M.clean_outputs([dict(name="a", junk=1)]) == [dict(name="a", display=None, mode="windowed", size=None)]


def test_settings_know_outputs_program_size_and_osc(tmp_path):
    st = ss.Settings(tmp_path / "settings.json", log=lambda m: None)
    assert st.get("outputs") is None and st.get("program_size") is None
    st.update(outputs=[dict(name="main"), dict(name="b", display=1, mode="fullscreen")], program_size=[2560, 720],
              osc=dict(in_enabled=True, in_port=9100))
    back = ss.Settings(tmp_path / "settings.json", log=lambda m: None)
    assert len(back.get("outputs")) == 2 and back.get("program_size") == [2560, 720]
    assert back.get("osc")["in_port"] == 9100 and back.get("osc")["out_enabled"] is False
    with pytest.raises(ValueError):
        st.update(program_size=[10, 10])
    (tmp_path / "settings.json").write_text(json.dumps(dict(outputs="bad", program_size="x", osc=3)))
    odd = ss.Settings(tmp_path / "settings.json", log=lambda m: None)
    assert odd.get("outputs") is None and odd.get("program_size") is None


# ------------------------------------------------------------------ commands

class FakeSettings:
    def __init__(self, data=None):
        self.data = dict(data or {})
        self.writes = 0

    def get(self, k, default=None):
        v = self.data.get(k)
        return default if v is None else json.loads(json.dumps(v))

    def update(self, **kw):
        for k, v in kw.items():
            if k == "outputs":
                v = M.clean_outputs(v)
            self.data[k] = v
        self.writes += 1
        return True


def control(data=None, live=True, program=(1280, 720)):
    store = O.MappingStore(None, program_size=program)
    oc = M.OutputsControl(FakeSettings(data), store, program_size=program)
    oc.live = live
    return oc


def test_output_add_remove_set_persist_and_say_when_they_take_effect():
    oc = control()
    rev = oc.rev
    n = oc.command(dict(cmd="output_add", name="right", display=1, mode="fullscreen"))
    assert n["effect"] == "live" and oc.rev > rev
    assert oc.settings.data["outputs"][1] == dict(name="right", display=1, mode="fullscreen", size=None)
    assert oc.settings.data["outputs"][0]["name"] == "main", "the first output is written out as it was"
    n = oc.command(dict(cmd="output_set", index=1, size=[1024, 768], mode="windowed"))
    assert n["effect"] == "live" and oc.config()[1]["size"] == [1024, 768]
    n = oc.command(dict(cmd="output_set", index=0, mode="fullscreen", display=1))
    assert n["effect"] == "next_start" and "next start" in n["msg"]
    n = oc.command(dict(cmd="output_set", index=0, name="left"))
    assert n["effect"] == "live"
    oc.command(dict(cmd="output_add"))
    assert oc.config()[2]["name"] == "output 3"
    with pytest.raises(ValueError):
        oc.command(dict(cmd="output_add"))                                    # at most three
    n = oc.command(dict(cmd="output_remove", index=2))
    assert n["effect"] == "live" and len(oc.config()) == 2
    for bad in (dict(cmd="output_remove", index=0), dict(cmd="output_remove", index=5), dict(cmd="output_set", index=1),
                dict(cmd="output_set", index=1, mode="big"), dict(cmd="output_set", index="1", name="x"),
                dict(cmd="output_add", nope=1), dict(cmd="output_set", index=1, size=[1, 1])):
        before = json.dumps(oc.settings.data)
        with pytest.raises(ValueError):
            oc.command(bad)
        assert json.dumps(oc.settings.data) == before, bad


def test_without_a_live_app_every_change_waits_for_the_next_start():
    oc = control(live=False)
    n = oc.command(dict(cmd="output_add", name="b"))
    assert n["effect"] == "next_start"


def test_packet_is_small_and_reports_config_windows_program_and_the_last_notice():
    oc = control()
    oc.command(dict(cmd="output_add", name="b", display=1, mode="fullscreen"))
    oc.windows = [dict(index=0, name="main", open=True, parked=False, size=[1280, 720], display=None, mode="windowed", path="mapped"),
                  dict(index=1, name="b", open=True, parked=True, size=[0, 0], display="BenQ", mode="fullscreen", path="skip")]
    p = oc.packet()
    assert [o["name"] for o in p["config"]] == ["main", "b"] and len(p["windows"]) == 2
    assert p["program"] == dict(current=[1280, 720], saved=None, restart=False)
    assert p["notice"]["effect"] == "live" and p["max"] == 3
    assert len(json.dumps(p)) < 2000


# ------------------------------------------------------------------ the span helper

def test_span_geometry_two_projectors_with_an_overlap_in_pixels():
    lay = M.span_layout([(1280, 800), (1280, 800)], 128, "px")
    assert lay["wall"] == (2432, 800) and lay["overlap"] == [128.0, 128.0]
    a, b = lay["outputs"]
    assert a["rect"] == pytest.approx([0.0, 0.0, 1280 / 2432, 1.0])
    assert b["rect"] == pytest.approx([1152 / 2432, 0.0, 1280 / 2432, 1.0])
    assert a["blend"] == dict(left=0.0, right=128.0) and b["blend"] == dict(left=128.0, right=0.0)
    # the shared strip shows the same part of the picture on both projectors
    a_right = a["rect"][0] + a["rect"][2] * (1280 - 128) / 1280
    assert a_right == pytest.approx(b["rect"][0])
    assert a["rect"][0] + a["rect"][2] == pytest.approx(b["rect"][0] + b["rect"][2] * 128 / 1280)


def test_span_geometry_percent_three_projectors_and_no_overlap():
    lay = M.span_layout([(1280, 720)] * 3, 10, "pct")
    assert lay["overlap"] == [128.0, 128.0, 128.0] and lay["wall"] == (3 * 1280 - 2 * 128, 720)
    mid = lay["outputs"][1]
    assert mid["blend"] == dict(left=128.0, right=128.0)
    flat = M.span_layout([(1280, 720)] * 2, 0, "px")
    assert flat["wall"] == (2560, 720) and flat["outputs"][1]["rect"] == pytest.approx([0.5, 0.0, 0.5, 1.0])
    for bad in ((-1, "px"), (700, "px"), (60, "pct"), (10, "furlongs"), (float("nan"), "px")):
        with pytest.raises(ValueError):
            M.span_layout([(1280, 720)] * 2, *bad)
    with pytest.raises(ValueError):
        M.span_layout([(1280, 720)], 0, "px")


def test_auto_program_size_keeps_the_walls_aspect_at_720_lines():
    assert M.auto_program_size((2560, 720)) == (2560, 720)
    assert M.auto_program_size((2432, 800)) == (2188, 720)
    assert M.auto_program_size((3 * 1920, 1080)) == (3840, 720)


def test_the_span_command_makes_one_cropped_surface_per_output_with_the_edge_blend():
    oc = control()
    n = oc.command(dict(cmd="output_span", overlap=10, unit="pct"))
    assert len(oc.config()) == 2 and oc.config()[1]["mode"] == "fullscreen"
    st = oc.store
    for i, want in ((0, dict(left=0.0, right=128.0)), (1, dict(left=128.0, right=0.0))):
        o = st.output(i)
        assert len(o.set.surfaces) == 1
        s = o.set.surfaces[0]
        assert s["source"]["mode"] == "rect" and s["corners"] == S.full_quad(o.size)
        assert {e: o.blend[e]["width"] for e in ("left", "right")} == want
        assert o.blend["top"]["width"] == 0.0 and o.blend["left"]["gamma"] == pytest.approx(2.2)
    assert oc.settings.data["program_size"] == [2188, 720]
    assert n["effect"] == "next_start" and "2188x720" in n["msg"]
    st.command(dict(cmd="surf", op="undo", output=1))
    assert st.output(1).set.surfaces == [], "one undo step per output"
    n2 = control(program=(2188, 720)).command(dict(cmd="output_span", overlap=128))
    assert n2["effect"] == "live"


def test_the_span_command_keeps_a_given_program_size_and_refuses_bad_input():
    oc = control()
    oc.command(dict(cmd="output_span", overlap=0, program_size=[2560, 720]))
    assert oc.settings.data["program_size"] == [2560, 720]
    oc2 = control()
    oc2.command(dict(cmd="output_span", overlap=0, program_size=None))
    assert "program_size" not in oc2.settings.data
    for bad in (dict(overlap=-3), dict(overlap="x"), dict(overlap=10, unit="cm"), dict(overlap=10, outputs=4),
                dict(overlap=10, program_size=[1, 1]), dict()):
        with pytest.raises(ValueError):
            control().command(dict(bad, cmd="output_span"))


# ------------------------------------------------------------------ the store's windows

def test_attach_window_creates_missing_outputs_and_adopts_each_windows_size():
    st = O.MappingStore(None, program_size=(1280, 720))
    st.attach_window(0, (1280, 800), name="main")
    st.attach_window(1, (1024, 768), name="right")
    assert [o.name for o in st.outputs] == ["main", "right"] and st.output(1).size == (1024, 768)
    p = st.packet()
    assert p["windows"] == [dict(window=0, output=0, size=[1280, 800]), dict(window=1, output=1, size=[1024, 768])]
    r = st.revision
    st.attach_window(1, (1024, 768))
    assert st.revision == r, "nothing changed: no new revision"
    st.detach_window(1)
    assert [w["window"] for w in st.packet()["windows"]] == [0]
    assert len(st.outputs) == 2, "the venue's output stays in mapping.json"


# ------------------------------------------------------------------ displays and parking (fake display list)

def test_find_display_by_index_or_name():
    infos = [LAPTOP, PA, PB]
    assert M.find_display(infos, 2) == 2 and M.find_display(infos, 3) is None
    assert M.find_display(infos, "Epson EB-U05") == 2 and M.find_display(infos, "epson eb-u05") == 2
    assert M.find_display(infos, "nope") is None and M.find_display(infos, None) is None


def test_plan_extras_fullscreen_on_its_display_or_parked_until_it_comes():
    spec = lambda **k: dict(dict(name="b", display=None, mode="fullscreen", size=None), **k)   # noqa: E731
    p, = M.plan_extras([spec(display="Epson EB-U05")], [LAPTOP, PA, PB])
    assert p == dict(fullscreen=True, size=(1280, 800), pos=(3200, 0), parked=False, remembered=PB)
    q = M.plan_extras([spec(), spec()], [LAPTOP, PA, PB])
    assert [x["pos"] for x in q] == [(1920, 0), (3200, 0)], "no display named: output 2 on display 1, output 3 on display 2"
    gone, = M.plan_extras([spec(display="Epson EB-U05")], [LAPTOP])
    assert gone["parked"] and gone["remembered"] is None and gone["size"] == (1280, 720)
    w, = M.plan_extras([dict(name="w", display=1, mode="windowed", size=[800, 600])], [LAPTOP, PA])
    assert w == dict(fullscreen=False, size=(800, 600), pos=(1920 + 60, 60), parked=False, remembered=None)
    hid, = M.plan_extras([spec(display=1)], [LAPTOP, PA], hidden=True)
    assert hid["fullscreen"] is False and hid["parked"] is False and hid["pos"] is None


TWIN_A = ("BenQ MW632ST", 1280, 800, 1920, 0)
TWIN_B = ("BenQ MW632ST", 1280, 800, 3200, 0)


def test_two_projectors_of_the_same_model_get_one_window_each():
    plans = M.plan_extras([dict(name="a", display="BenQ MW632ST", mode="fullscreen", size=None),
                           dict(name="b", display="BenQ MW632ST", mode="fullscreen", size=None)], [LAPTOP, TWIN_A, TWIN_B])
    assert [p["pos"] for p in plans] == [(1920, 0), (3200, 0)]
    assert M.assign_displays([LAPTOP, TWIN_A], [(None, 1)], reserved=(1,)) == [None], "never the main window's display"


def test_each_window_parks_on_its_own():
    """Two extra windows on two projectors of the same model: unplugging B parks only B (it does not jump onto A);
    plugging it back restores only B, on its own place."""
    a, b = M.Parking(TWIN_A, None), M.Parking(TWIN_B, None)
    both, only_a = [LAPTOP, TWIN_A, TWIN_B], [LAPTOP, TWIN_A]
    assert M.parking_actions(both, only_a, [a, b]) == [("none", None), ("park", None)]
    assert b.parked and not a.parked
    assert M.parking_actions(only_a, both, [a, b]) == [("none", None), ("restore", TWIN_B)]
    assert not b.parked
    renumbered = [TWIN_B, LAPTOP, TWIN_A]                                 # Windows reorders: found by name, size and place
    assert M.parking_actions(both, renumbered, [a, b]) == [("none", None), ("none", None)]


def test_a_window_whose_display_was_absent_at_start_comes_up_when_it_is_plugged_in():
    p = M.Parking(None, "Epson EB-U05", parked=True)
    assert M.parking_actions([LAPTOP], [LAPTOP], [p]) == [("none", None)] and p.parked
    assert M.parking_actions([LAPTOP], [LAPTOP, PB], [p]) == [("restore", PB)]
    assert p.remembered == PB and not p.parked
    moved = ("Epson EB-U05", 1280, 800, -1280, 0)
    assert M.parking_actions([LAPTOP, PB], [moved, LAPTOP], [p]) == [("move", moved)]
    assert p.remembered == moved


# ------------------------------------------------------------------ the flash limiter across outputs

def full(size=(1280, 800)):
    return S.SurfaceSet(size, [S.new_surface(1, size)])


def cropped(x, w, size=(1280, 800)):
    st = full(size)
    st.apply(S.validate_cmd(dict(cmd="surf", op="set", id=1, src="rect", rect=[x, 0.0, w, 1.0])))
    return st


def test_output_weights_are_one_row_per_output():
    rows = C.output_weights([cropped(0.0, 0.5), cropped(0.5, 0.5)], (1280, 720))
    assert rows.shape == (2, fl.CELLS)
    g = rows.reshape(2, fl.GRID[1], fl.GRID[0])
    assert g[0, :, :16].sum() == pytest.approx(1.0, abs=0.01) and g[0, :, 16:].sum() == 0.0
    assert g[1, :, 16:].sum() == pytest.approx(1.0, abs=0.01) and g[1, :, :16].sum() == 0.0


def _flashing(rows, cols):
    lg = fl.LimiterLogic()
    lg.weights = rows
    cells = np.zeros((fl.GRID[1], fl.GRID[0]), bool)
    cells[:, cols] = True
    cells = cells.ravel()
    for i in range(120):
        t = i / 60
        on = math.floor(t * 20) % 2 == 0
        lg.push(t, np.where(cells, 1.0 if on else 0.0, 0.0), np.zeros(fl.CELLS))
        lg.step(1 / 60)
    return bool(lg.engaged)


def test_a_flash_on_one_projector_of_a_span_engages_the_limiter():
    """Flashing on 5 of 32 program columns (about 16 %, under the 25 % rule): spanned over two projectors it covers
    about 31 % of the left projector, so the limiter must engage; a single unmapped picture would not."""
    rows = C.output_weights([cropped(0.0, 0.5), cropped(0.5, 0.5)], (1280, 720))
    assert _flashing(None, slice(0, 5)) is False
    assert _flashing(rows, slice(0, 5)) is True
    assert _flashing(rows[1:], slice(0, 5)) is False, "the right projector alone does not show it"
    one_row = rows.sum(0) / 2.0                                        # the whole wall as one region
    assert _flashing(one_row, slice(0, 5)) is False, "why rows: the combined wall would have missed it"


def test_rows_never_make_the_limiter_engage_later_than_no_weights():
    rows = C.output_weights([full(), full()], (1280, 720))
    assert _flashing(rows, slice(0, 9)) is True and _flashing(None, slice(0, 9)) is True
    assert _flashing(rows, slice(0, 2)) is False


# ------------------------------------------------------------------ through the engine

def engine(tmp_path):
    from stage.engine import Engine
    lib = tmp_path / "lib"
    (lib / "clips").mkdir(parents=True, exist_ok=True)
    clock = [10.0]
    eng = Engine(lib, tmp_path / "state", now=lambda: clock[0])
    eng.tick = lambda: (clock.__setitem__(0, clock[0] + 0.016), eng.frame(0.016))
    return eng


def test_engine_output_commands_are_saved_and_reported_in_the_live_packet(tmp_path):
    eng = engine(tmp_path)
    try:
        live = eng.live()["outputs"]
        assert live["config"] == [dict(name="main", display=None, mode="windowed", size=None)] and live["notice"] is None
        eng.submit(dict(cmd="output_add", name="right", display=1, mode="fullscreen"))
        eng.submit(dict(cmd="output_remove", index=0))
        eng.tick()
        live = eng.live()
        assert [o["name"] for o in live["outputs"]["config"]] == ["main", "right"]
        assert live["outputs"]["notice"]["effect"] == "next_start", "no app opens windows here"
        assert any(e["cmd"] == "output_remove" and "cannot be removed" in e["error"] for e in live["errors"])
        eng.submit(dict(cmd="output_span", overlap=10, unit="pct"))
        eng.tick()
        assert eng.live()["mapping"]["outputs"][1]["blend"] is True
        eng.flush()
        eng.settings.flush()
        saved = json.loads((tmp_path / "state" / "settings.json").read_text())
        assert saved["outputs"][1]["name"] == "right" and saved["program_size"] == [2188, 720]
    finally:
        eng.close()


def test_the_assistant_may_not_change_outputs_or_osc():
    from stage import assistant as sa
    for name in ("output_add", "output_remove", "output_set", "output_span", "osc_settings"):
        assert name in sa.handlers() and sa.COMMANDS[name]["allow"] is False and name not in sa.allowed_commands()
