"""stage.model: the composition (decks, layers, columns, clip slots, effects with selections). Pure Python."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stage import effects as fx  # noqa: E402
from stage import model as md  # noqa: E402

CLIP = dict(id="11111111-2222-4333-8444-555555555555", name="Tunnel gates", beats=4.0, frames=48, fps=24.0)
SIG = dict(low=1.0, kick=0.0, beat=0.0, bpm=120.0, clip_pos=0.0)


def comp():
    return md.Composition.new(layers=4, columns=8)


def do(c, **cmd):
    return c.apply(cmd)


# ---------------------------------------------------------------- registries

def test_every_effect_and_selection_is_well_formed():
    assert "kaleidoscope" in fx.EFFECTS and "glow" in fx.EFFECTS and "hue" in fx.EFFECTS
    assert set(fx.SELECTIONS) >= {"all", "luma", "hue", "radial", "band", "matte"}
    for table in (fx.EFFECTS, fx.SELECTIONS):
        for name, spec in table.items():
            assert spec["label"] and isinstance(spec["params"], tuple), name
            names = [p.name for p in spec["params"]]
            assert len(names) == len(set(names)), name
    assert fx.EFFECTS["glow"]["params"][0].name == "amount"
    assert "add" in fx.BLENDS and fx.BLENDS[0] == "add"            # light on light is the default on a projector
    json.dumps(fx.meta())


# ---------------------------------------------------------------- shape

def test_a_new_composition_has_layers_a_deck_and_empty_slots():
    c = comp()
    s = c.state()
    assert [l["name"] for l in s["layers"]] == ["Layer 1", "Layer 2", "Layer 3", "Layer 4"]
    assert len(s["decks"]) == 1 and s["decks"][0]["columns"] == 8 and s["decks"][0]["slots"] == {}
    assert s["layers"][0]["blend"] == "add" and s["layers"][0]["params"]["opacity"]["base"] == 1.0
    json.dumps(s)


def test_only_empty_never_replaces_a_clip_that_came_in_meanwhile():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP, only_empty=True)
    uid = c.slot(0, 1, 2).uid
    do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP, only_empty=True)                    # the same clip again: nothing to do
    with pytest.raises(ValueError, match="filled a moment ago"):
        do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=dict(CLIP, id="other"), only_empty=True)
    assert c.slot(0, 1, 2).clip_id == CLIP["id"] and c.slot(0, 1, 2).uid == uid
    do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=dict(CLIP, id="other"))                    # without it, as before
    assert c.slot(0, 1, 2).clip_id == "other"


def test_put_a_clip_in_a_slot_and_clear_it():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP)
    slot = c.slot(0, 1, 2)
    assert slot.clip_id == CLIP["id"] and slot.name == "Tunnel gates" and slot.beats == 4.0
    assert c.state()["decks"][0]["slots"]["1:2"]["name"] == "Tunnel gates"
    do(c, cmd="slot_clear", deck=0, layer=1, column=2)
    assert c.slot(0, 1, 2) is None


@pytest.mark.parametrize("cmd", [
    dict(cmd="slot_set", deck=0, layer=9, column=0, clip=CLIP), dict(cmd="slot_set", deck=0, layer=0, column=99, clip=CLIP),
    dict(cmd="slot_set", deck=5, layer=0, column=0, clip=CLIP), dict(cmd="slot_set", deck=0, layer=0, column=0, clip={}),
    dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(CLIP, beats=0)), dict(cmd="slot_set", deck=0, layer=True, column=0, clip=CLIP),
    dict(cmd="nope"), dict(), "x", None, dict(cmd="set", path="layer/0/bogus", value=1), dict(cmd="set", path="layer/77/opacity", value=1),
    dict(cmd="set", path="", value=1), dict(cmd="set", path="clip/0/0/0/speed", value=1),   # an empty slot has no controls
    dict(cmd="layer_set", layer=0, blend="plaid"), dict(cmd="fx_add", target="layer/0", type="sparkle"),
    dict(cmd="set", path="comp/master", value=10 ** 400), dict(cmd="set", path="layer/0/opacity", value=float("nan")),
    dict(cmd="layer_set", layer=0, bypass="false"), dict(cmd="layer_set", layer=0, solo=[0]),
    dict(cmd="fx_set", target="layer/0", index=0, enabled=1),
    dict(cmd="set", path="layer/0_0/opacity", value=1), dict(cmd="set", path="layer/ 0/opacity", value=1),
    dict(cmd="set", path="layer/\u0661/opacity", value=1), dict(cmd="set", path="layer/-1/opacity", value=1),
    dict(cmd="set", path="layer/0/opacity/extra", value=1), dict(cmd="fx_add", target="layer/" + "0" * 200, type="glow"),
    dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="lfo", shape=7)),
    dict(cmd="slot_set", deck=0, layer=0, column=0, clip=dict(CLIP, beats=10 ** 400)),
])
def test_bad_commands_raise_and_change_nothing(cmd):
    c = comp()
    c.apply(dict(cmd="fx_add", target="layer/0", type="glow"))
    c.apply(dict(cmd="driver_add", path="layer/0/opacity", spec=dict(kind="trigger", source="kick", mode="range")))
    c.layers[0].bank.values(1 / 60, dict(kick=1.0, bpm=120.0))          # the trigger envelope is up
    layer0, before, rev = c.layers[0], json.dumps(c.to_json(), sort_keys=True), c.revision
    with pytest.raises(ValueError):
        c.apply(cmd)
    assert json.dumps(c.to_json(), sort_keys=True) == before and c.revision == rev
    assert c.layers[0] is layer0                                         # nothing was rebuilt
    assert c.layers[0].bank.values(1 / 60, dict(kick=1.0, bpm=120.0))["opacity"] > 0.8   # and nothing playing was reset


def test_layers_and_columns_can_be_added_removed_and_moved_with_their_clips():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=dict(CLIP, name="bottom"))
    do(c, cmd="slot_set", deck=0, layer=3, column=7, clip=dict(CLIP, name="top"))
    do(c, cmd="layer_add")
    assert len(c.layers) == 5 and c.slot(0, 3, 7).name == "top"
    do(c, cmd="layer_move", layer=0, to=2)
    assert c.slot(0, 2, 0).name == "bottom" and c.slot(0, 3, 7).name == "top"      # layers 1 and 2 moved down one
    assert [l.name for l in c.layers[:3]] == ["Layer 2", "Layer 3", "Layer 1"]
    do(c, cmd="layer_remove", layer=2)
    assert len(c.layers) == 4 and c.slot(0, 2, 7).name == "top" and c.slot(0, 2, 0) is None
    do(c, cmd="column_add", deck=0)
    assert c.state()["decks"][0]["columns"] == 9
    do(c, cmd="column_remove", deck=0, column=0)
    assert c.state()["decks"][0]["columns"] == 8 and c.slot(0, 2, 6).name == "top"
    for _ in range(3):
        do(c, cmd="layer_remove", layer=0)
    with pytest.raises(ValueError):
        do(c, cmd="layer_remove", layer=0)                                         # the last layer stays


def test_decks_are_pages_of_the_same_layers():
    c = comp()
    do(c, cmd="deck_add", name="Peak")
    do(c, cmd="slot_set", deck=1, layer=0, column=0, clip=CLIP)
    assert c.slot(1, 0, 0) is not None and c.slot(0, 0, 0) is None
    do(c, cmd="deck_select", deck=1)
    assert c.state()["deck"] == 1 and c.state()["decks"][1]["name"] == "Peak"
    do(c, cmd="deck_rename", deck=1, name="  Comedown  ")
    assert c.state()["decks"][1]["name"] == "Comedown"


# ---------------------------------------------------------------- controls and drivers by path

def test_set_a_control_and_attach_sound_to_it():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP)
    do(c, cmd="set", path="layer/1/opacity", value=0.5)
    do(c, cmd="set", path="clip/0/1/2/speed", value=2.0)
    i = do(c, cmd="driver_add", path="clip/0/1/2/scale", spec=dict(kind="audio", source="low", mode="add", amount=0.5,
                                                                release_ms=0))
    assert i == 0
    v = c.slot(0, 1, 2).bank.values(1 / 60, SIG)
    assert v["speed"] == 2.0 and v["scale"] > 1.5
    assert c.layers[1].bank.values(1 / 60, SIG)["opacity"] == 0.5
    do(c, cmd="driver_update", path="clip/0/1/2/scale", index=0, spec=dict(kind="lfo"))
    do(c, cmd="driver_remove", path="clip/0/1/2/scale", index=0)
    assert c.slot(0, 1, 2).bank.drivers("scale") == []
    do(c, cmd="set", path="comp/master", value=0.25)
    assert c.bank.values(1 / 60, SIG)["master"] == 0.25


def test_layer_switches():
    c = comp()
    do(c, cmd="layer_set", layer=2, blend="screen", bypass=True, solo=True, side="b", name="  Accents ")
    l = c.state()["layers"][2]
    assert (l["blend"], l["bypass"], l["solo"], l["side"], l["name"]) == ("screen", True, True, "b", "Accents")
    do(c, cmd="layer_set", layer=2, transition=dict(kind="fade", beats=8))
    tr = c.state()["layers"][2]["transition"]
    assert tr["kind"] == "fade" and tr["beats"] == 8.0
    do(c, cmd="layer_set", layer=2, transition=dict(kind="iris", beats=2, x=0.2, y=-0.1))
    tr = c.state()["layers"][2]["transition"]
    assert (tr["kind"], tr["x"], tr["y"]) == ("iris", 0.2, -0.1) and tr["soft"] < 0.2      # a clean edge by default
    do(c, cmd="layer_set", layer=2, transition=dict(kind="aperture", beats=4))
    assert c.state()["layers"][2]["transition"]["soft"] > 0.2                              # soft by default
    assert len({l["uid"] for l in c.state()["layers"]}) == 4
    with pytest.raises(ValueError):
        do(c, cmd="layer_set", layer=2, transition=dict(kind="wobble", beats=1))


def test_clip_sync_and_actions():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    do(c, cmd="slot_opts", deck=0, layer=0, column=0, sync="half", direction="bounce",
       actions=[dict(on="kick", do="jump", beats=1.0), dict(on="snare", do="reverse")])
    s = c.state()["decks"][0]["slots"]["0:0"]
    assert s["sync"] == "half" and s["direction"] == "bounce" and len(s["actions"]) == 2
    for bad in (dict(sync="warp"), dict(actions=[dict(on="low", do="jump")]), dict(actions=[dict(on="kick", do="explode")]),
                dict(actions=[dict(on="kick", do="jump")] * 9)):
        with pytest.raises(ValueError):
            do(c, cmd="slot_opts", deck=0, layer=0, column=0, **bad)


# ---------------------------------------------------------------- effects with selections

def test_effects_on_a_layer_and_on_a_clip_with_a_selection_and_a_driver():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    assert do(c, cmd="fx_add", target="layer/0", type="kaleidoscope") == 0
    assert do(c, cmd="fx_add", target="clip/0/0/0", type="glow") == 0
    do(c, cmd="fx_select", target="clip/0/0/0", index=0, kind="luma")
    do(c, cmd="set", path="clip/0/0/0/fx/0/sel/lo", value=0.6)
    do(c, cmd="set", path="clip/0/0/0/fx/0/amount", value=0.0)
    do(c, cmd="driver_add", path="clip/0/0/0/fx/0/amount", spec=dict(kind="trigger", source="kick", mode="range"))
    e = c.slot(0, 0, 0).effects[0]
    assert e.type == "glow" and e.selection.kind == "luma"
    assert e.selection.bank.values(1 / 60, SIG)["lo"] == pytest.approx(0.6)
    assert e.bank.values(1 / 60, dict(SIG, kick=1.0))["amount"] == pytest.approx(1.0)   # only the bright parts glow on the kick
    do(c, cmd="driver_add", path="clip/0/0/0/fx/0/sel/lo", spec=dict(kind="lfo"))      # the selection itself can move
    do(c, cmd="fx_set", target="clip/0/0/0", index=0, enabled=False)
    assert c.slot(0, 0, 0).effects[0].enabled is False
    do(c, cmd="fx_add", target="clip/0/0/0", type="hue")
    do(c, cmd="fx_move", target="clip/0/0/0", index=1, to=0)
    assert [x.type for x in c.slot(0, 0, 0).effects] == ["hue", "glow"]
    do(c, cmd="fx_remove", target="clip/0/0/0", index=0)
    assert [x.type for x in c.slot(0, 0, 0).effects] == ["glow"]
    for _ in range(md.MAX_EFFECTS - 1):
        do(c, cmd="fx_add", target="clip/0/0/0", type="hue")
    with pytest.raises(ValueError):
        do(c, cmd="fx_add", target="clip/0/0/0", type="hue")


def test_changing_the_selection_kind_keeps_nothing_stale():
    c = comp()
    do(c, cmd="fx_add", target="layer/0", type="glow")
    do(c, cmd="fx_select", target="layer/0", index=0, kind="radial")
    assert "radius" in c.layers[0].effects[0].selection.bank.params
    do(c, cmd="fx_select", target="layer/0", index=0, kind="all")
    assert c.layers[0].effects[0].selection.bank.params == {}
    with pytest.raises(ValueError):
        do(c, cmd="fx_select", target="layer/0", index=0, kind="vibes")


def test_a_layer_selection_is_its_key():
    c = comp()
    do(c, cmd="layer_select", layer=1, kind="luma")
    do(c, cmd="set", path="layer/1/sel/lo", value=0.1)
    assert c.layers[1].selection.kind == "luma" and c.layers[1].selection.bank.base("lo") == pytest.approx(0.1)


# ---------------------------------------------------------------- files, undo

def test_the_whole_composition_round_trips_through_json():
    c = comp()
    do(c, cmd="deck_add", name="Peak")
    do(c, cmd="slot_set", deck=1, layer=2, column=3, clip=CLIP)
    do(c, cmd="fx_add", target="clip/1/2/3", type="glow")
    do(c, cmd="fx_select", target="clip/1/2/3", index=0, kind="hue")
    do(c, cmd="driver_add", path="clip/1/2/3/fx/0/amount", spec=dict(kind="audio", source="high"))
    do(c, cmd="layer_set", layer=2, blend="screen", side="a")
    do(c, cmd="set", path="comp/crossfade", value=0.3)
    data = json.loads(json.dumps(c.to_json()))
    d = md.Composition.from_json(data)
    assert d.to_json() == c.to_json()
    assert d.slot(1, 2, 3).effects[0].selection.kind == "hue"


def test_loading_broken_files_never_raises_and_keeps_what_it_can():
    good = comp()
    do(good, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    data = good.to_json()
    data["layers"][1] = "garbage"
    data["decks"][0]["slots"]["9:9"] = dict(clip=CLIP)                 # outside the grid
    data["decks"][0]["slots"]["0:1"] = dict(clip="nope")
    data["decks"].append(None)
    data["mystery"] = 1
    c = md.Composition.from_json(data)
    assert c.slot(0, 0, 0).name == "Tunnel gates" and len(c.layers) == 4 and len(c.decks) == 1
    for junk in (None, [], "x", {}, dict(layers=[], decks=[]), dict(layers=7, decks="y")):
        e = md.Composition.from_json(junk)
        assert len(e.layers) >= 1 and len(e.decks) >= 1
    with pytest.raises(ValueError):
        md.Composition.from_json(dict(format="stage-comp", version=md.VERSION + 1))


def test_undo_and_redo_step_through_edits():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    do(c, cmd="set", path="layer/0/opacity", value=0.2)
    assert c.undo() is True and c.layers[0].bank.base("opacity") == 1.0
    assert c.undo() is True and c.slot(0, 0, 0) is None
    assert c.undo() is False
    assert c.redo() is True and c.slot(0, 0, 0) is not None
    do(c, cmd="layer_set", layer=0, blend="screen")                    # a new edit drops the redo branch
    assert c.redo() is False


def test_fader_moves_in_one_gesture_merge_into_one_undo_step():
    c = comp()
    for v in (0.9, 0.8, 0.7, 0.6):
        do(c, cmd="set", path="layer/0/opacity", value=v, g=1)
    do(c, cmd="set", path="layer/0/opacity", value=0.3, g=2)          # the same fader, grabbed again later
    assert c.undo() is True and c.layers[0].bank.base("opacity") == pytest.approx(0.6)
    assert c.undo() is True and c.layers[0].bank.base("opacity") == 1.0
    assert c.undo() is False


def test_undo_keeps_the_rest_of_the_show_running():
    c = comp()
    do(c, cmd="driver_add", path="layer/1/opacity", spec=dict(kind="trigger", source="kick", mode="range", decay_ms=5000))
    c.layers[1].bank.values(1 / 60, dict(kick=1.0))
    layer1 = c.layers[1]
    do(c, cmd="set", path="layer/0/opacity", value=0.2)
    do(c, cmd="slot_set", deck=0, layer=2, column=0, clip=CLIP)
    do(c, cmd="layer_set", layer=3, blend="screen")
    assert c.undo() and c.undo() and c.undo()
    assert c.layers[1] is layer1 and c.layers[1].bank.values(1 / 60, dict(kick=1.0))["opacity"] > 0.9
    assert c.layers[0].bank.base("opacity") == 1.0 and c.slot(0, 2, 0) is None and c.layers[3].blend == "add"
    assert c.redo() and c.redo() and c.redo() and c.layers[3].blend == "screen" and c.slot(0, 2, 0) is not None


def test_performance_moves_are_not_undo_steps():
    c = comp()
    do(c, cmd="set", path="layer/0/opacity", value=0.5)
    do(c, cmd="set", path="comp/crossfade", value=0.9)
    do(c, cmd="set", path="comp/master", value=0.4)
    do(c, cmd="deck_select", deck=0)
    assert c.undo() is True and c.layers[0].bank.base("opacity") == 1.0
    assert c.bank.base("crossfade") == pytest.approx(0.9) and c.bank.base("master") == pytest.approx(0.4)


def test_the_revision_counts_changes_and_state_carries_it():
    c = comp()
    r0 = c.revision
    do(c, cmd="set", path="layer/0/opacity", value=0.5)
    assert c.revision == r0 + 1 and c.state()["revision"] == c.revision
    c.undo()
    assert c.revision == r0 + 2


def test_a_library_record_drops_straight_into_a_slot():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0,
       clip=dict(id="u-1", slug="geometric-tunnel-4b", beats=4, frames=48, fps=[24, 1]))
    s = c.slot(0, 0, 0)
    assert s.name == "geometric-tunnel-4b" and s.fps == 24.0
    do(c, cmd="slot_set", deck=0, layer=0, column=1, clip=dict(id="u-2", name="X", beats=8, frames=240, fps=dict(num=30000, den=1001)))
    assert c.slot(0, 0, 1).fps == pytest.approx(29.97, abs=0.001)


def test_edits_stay_fast_in_a_very_large_show():
    import time
    c = md.Composition.new(layers=16, columns=64)
    for _ in range(3):
        do(c, cmd="deck_add")
    for d in range(4):
        for l in range(16):
            for col in range(64):
                do(c, cmd="slot_set", deck=d, layer=l, column=col, clip=CLIP)
    do(c, cmd="fx_add", target="clip/3/15/63", type="glow")
    t0 = time.perf_counter()
    for i in range(200):
        do(c, cmd="set", path="clip/3/15/63/fx/0/amount", value=i / 200, g=7)
        do(c, cmd="set", path="layer/5/opacity", value=i / 200, g=8)
    per = (time.perf_counter() - t0) / 400
    assert per < 0.005, f"{per * 1000:.2f} ms per fader command"        # it was about 470 ms
    t0 = time.perf_counter()
    for _ in range(50):
        with pytest.raises(ValueError):
            do(c, cmd="set", path="layer/99/opacity", value=1)
    assert (time.perf_counter() - t0) / 50 < 0.005


# ================================================================ review 2026-12-06 (second reviewer)

def uids(c):
    return [s.uid for d in c.decks for s in d.slots.values()]


def test_slots_have_unique_stable_uids_that_survive_moves_and_files():
    c = comp()
    for l, k in ((0, 0), (1, 0), (0, 1), (2, 3)):
        do(c, cmd="slot_set", deck=0, layer=l, column=k, clip=CLIP)
    ids = uids(c)
    assert all(isinstance(u, int) and u > 0 for u in ids) and len(set(ids)) == len(ids)
    s = c.slot(0, 0, 1)
    u = s.uid
    do(c, cmd="column_remove", deck=0, column=0)
    assert c.slot(0, 0, 0) is s and s.uid == u                         # moved, same identity
    do(c, cmd="layer_move", layer=0, to=2)
    assert s.uid == u
    again = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert sorted(uids(again)) == sorted(uids(c))
    assert c.state()["decks"][0]["slots"]["2:0"]["uid"] == u


def test_replacing_an_occupied_slot_keeps_its_uid_and_a_new_slot_gets_a_fresh_one():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    u = c.slot(0, 0, 0).uid
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=dict(CLIP, id="other"))
    assert c.slot(0, 0, 0).uid == u
    do(c, cmd="slot_clear", deck=0, layer=0, column=0)
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    assert c.slot(0, 0, 0).uid != u                                    # a cleared uid is never handed out again


def test_missing_or_duplicate_slot_uids_are_repaired_on_load():
    c = comp()
    for k in range(3):
        do(c, cmd="slot_set", deck=0, layer=0, column=k, clip=CLIP)
    j = json.loads(json.dumps(c.to_json()))
    slots = j["decks"][0]["slots"]
    slots["0:0"].pop("uid")
    slots["0:1"]["uid"] = slots["0:2"]["uid"]
    loaded = md.Composition.from_json(j)
    ids = uids(loaded)
    assert len(ids) == 3 and len(set(ids)) == 3 and all(u > 0 for u in ids)
    do(loaded, cmd="slot_set", deck=0, layer=1, column=0, clip=CLIP)
    assert len(set(uids(loaded))) == 4


def test_undo_of_a_slot_edit_and_of_clear_restores_the_same_uid():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=CLIP)
    u = c.slot(0, 0, 0).uid
    do(c, cmd="slot_clear", deck=0, layer=0, column=0)
    c.undo()
    assert c.slot(0, 0, 0).uid == u
    do(c, cmd="column_remove", deck=0, column=5)
    c.undo()
    assert c.slot(0, 0, 0).uid == u


# ---- H4: undo never touches performance values

def perf(c):
    return {n: c.bank.base(n) for n in ("master", "crossfade", "macro0", "macro7")}


def test_h4_undoing_a_structural_edit_keeps_master_crossfade_macros_and_deck():
    c = comp()
    do(c, cmd="deck_add")
    do(c, cmd="layer_add")
    do(c, cmd="set", path="comp/master", value=0.2)
    do(c, cmd="set", path="comp/crossfade", value=1.0)
    do(c, cmd="set", path="comp/macro0", value=0.7)
    do(c, cmd="set", path="comp/macro7", value=0.4)
    do(c, cmd="deck_select", deck=1)
    want = perf(c)
    assert c.undo()
    assert perf(c) == want and c.deck == 1
    assert c.redo()
    assert perf(c) == want and c.deck == 1
    do(c, cmd="deck_rename", deck=0, name="x")
    c.undo()
    assert perf(c) == want


def test_h4_the_selected_deck_is_clamped_when_undo_removes_decks():
    c = comp()
    do(c, cmd="deck_add")
    do(c, cmd="deck_select", deck=1)
    assert c.undo()                                       # the deck_add goes away
    assert len(c.decks) == 1 and c.deck == 0


def test_h4_undoing_a_driver_add_on_master_keeps_the_live_master_value():
    c = comp()
    do(c, cmd="driver_add", path="comp/master", spec=dict(kind="lfo", mode="add"))
    do(c, cmd="set", path="comp/master", value=0.2)
    assert c.undo()
    assert c.bank.drivers("master") == [] and c.bank.base("master") == 0.2
    assert c.redo()
    assert len(c.bank.drivers("master")) == 1 and c.bank.base("master") == 0.2


def test_h4_a_whole_undo_keeps_the_comp_driver_runtimes_when_comp_drivers_did_not_change():
    c = comp()
    do(c, cmd="driver_add", path="comp/master", spec=dict(kind="lfo", mode="add"))
    bank = c.bank
    do(c, cmd="layer_add")
    c.undo()
    assert c.bank is bank


# ---------------------------------------------------------------- motions (floaters)

def with_slot(c=None):
    c = c or comp()
    do(c, cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP)
    return c


def test_every_motion_is_well_formed_and_in_the_meta():
    assert list(fx.MOTIONS) == ["none", "pass", "approach", "recede", "orbit", "drift"]
    assert fx.MOTIONS["none"]["params"] == ()
    for name, spec in fx.MOTIONS.items():
        assert spec["label"] and isinstance(spec["params"], tuple), name
        names = [p.name for p in spec["params"]]
        assert len(names) == len(set(names)), name
        if name != "none":
            assert {"speed", "count", "seed", "size"} <= set(names), name
    p = {q.name: q for q in fx.MOTIONS["pass"]["params"]}
    assert p["count"].kind == "int" and (p["count"].lo, p["count"].hi) == (1, 32)
    assert p["speed"].lo < 0 < p["speed"].hi
    assert p["seed"].kind == "int"
    assert {q.name for q in fx.MOTIONS["approach"]["params"]} >= {"x", "y", "spread", "far_fade", "near_fade", "spin"}
    assert [q.name for q in fx.MOTIONS["approach"]["params"]] == [q.name for q in fx.MOTIONS["recede"]["params"]]
    assert {q.name for q in fx.MOTIONS["orbit"]["params"]} >= {"radius", "tilt", "x", "y"}
    assert "range" in {q.name for q in fx.MOTIONS["drift"]["params"]}
    m = fx.meta()["motions"]
    assert set(m) == set(fx.MOTIONS) and m["pass"]["params"][0]["name"] == "angle"
    json.dumps(m)


def test_a_slot_starts_with_no_motion_and_slot_motion_changes_its_kind():
    c = with_slot()
    s = c.slot(0, 1, 2)
    assert s.motion.kind == "none"
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="approach")
    assert s.motion.kind == "approach" and "far_fade" in s.motion.bank.params
    for bad in (dict(kind="warp"), dict(kind=3), dict(kind="pass", layer=9), dict(kind="pass", column=7)):
        with pytest.raises(ValueError):
            do(c, **dict(dict(cmd="slot_motion", deck=0, layer=1, column=2), **bad))
    assert s.motion.kind == "approach"
    with pytest.raises(ValueError):
        do(c, cmd="slot_motion", deck=0, layer=0, column=0, kind="pass")        # an empty cell


def test_changing_the_motion_kind_resets_its_controls():
    c = with_slot()
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="pass")
    do(c, cmd="set", path="clip/0/1/2/motion/speed", value=3.0)
    do(c, cmd="driver_add", path="clip/0/1/2/motion/size", spec=dict(kind="audio", source="low", mode="scale"))
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="orbit")
    b = c.slot(0, 1, 2).motion.bank
    assert b.base("speed") == {q.name: q for q in fx.MOTIONS["orbit"]["params"]}["speed"].default
    assert b.drivers("size") == []
    with pytest.raises(ValueError):
        do(c, cmd="set", path="clip/0/1/2/motion/angle", value=0.5)             # pass-only control is gone


def test_motion_controls_are_addressed_set_driven_and_undone_by_path():
    c = with_slot()
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="pass")
    path = "clip/0/1/2/motion/speed"
    do(c, cmd="set", path=path, value=-2.5)
    assert c.slot(0, 1, 2).motion.bank.base("speed") == -2.5
    do(c, cmd="set", path="clip/0/1/2/motion/count", value=99)
    assert c.slot(0, 1, 2).motion.bank.base("count") == 32                       # clamped int
    do(c, cmd="driver_add", path=path, spec=dict(kind="audio", source="low", mode="add", amount=0.5, release_ms=0))
    vals = c.slot(0, 1, 2).motion.bank.values(0.016, SIG)
    assert vals["speed"] != -2.5
    do(c, cmd="driver_update", path=path, index=0, spec=dict(kind="audio", source="low", mode="scale", depth=1.0))
    do(c, cmd="driver_remove", path=path, index=0)
    assert c.slot(0, 1, 2).motion.bank.drivers("speed") == []
    c.undo()
    assert len(c.slot(0, 1, 2).motion.bank.drivers("speed")) == 1
    for bad in ("clip/0/1/2/motion", "clip/0/1/2/motion/nope", "clip/0/1/2/motion/speed/x", "layer/1/motion/speed",
                "clip/0/1/2/fx/0/motion/speed"):
        with pytest.raises(ValueError):
            do(c, cmd="set", path=bad, value=1)


def test_undo_scope_of_a_motion_kind_change_is_the_slot():
    c = with_slot()
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="pass")
    do(c, cmd="set", path="clip/0/1/2/motion/speed", value=2.0)
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="drift")
    assert c._undo[-1][0] == ("slot", 0, 1, 2)
    c.undo()
    s = c.slot(0, 1, 2)
    assert s.motion.kind == "pass" and s.motion.bank.base("speed") == 2.0
    c.redo()
    assert c.slot(0, 1, 2).motion.kind == "drift"


def test_motion_is_saved_loaded_and_tolerant_of_damage():
    c = with_slot()
    do(c, cmd="slot_motion", deck=0, layer=1, column=2, kind="approach")
    do(c, cmd="set", path="clip/0/1/2/motion/far_fade", value=0.7)
    do(c, cmd="driver_add", path="clip/0/1/2/motion/speed", spec=dict(kind="audio", source="low", mode="add", amount=0.3))
    data = json.loads(json.dumps(c.to_json()))
    assert data["decks"][0]["slots"]["1:2"]["motion"]["kind"] == "approach"
    d = md.Composition.from_json(data)
    m = d.slot(0, 1, 2).motion
    assert m.kind == "approach" and m.bank.base("far_fade") == 0.7 and len(m.bank.drivers("speed")) == 1
    assert d.state()["decks"][0]["slots"]["1:2"]["motion"]["kind"] == "approach"
    for broken in (None, 5, "x", [], dict(kind="warp"), dict(kind="pass", params=5), dict(kind=["pass"])):
        raw = json.loads(json.dumps(data))
        raw["decks"][0]["slots"]["1:2"]["motion"] = broken
        s = md.Composition.from_json(raw).slot(0, 1, 2)
        assert s.motion.kind in ("none", "pass")
    raw = json.loads(json.dumps(data))
    del raw["decks"][0]["slots"]["1:2"]["motion"]                              # a file from before motions
    assert md.Composition.from_json(raw).slot(0, 1, 2).motion.kind == "none"


# ---------------------------------------------------------------- effect layers (fx_layer)

def test_a_layer_is_not_an_effect_layer_by_default_and_the_flag_is_in_state_and_the_file():
    c = comp()
    assert all(l["fx_layer"] is False for l in c.state()["layers"])
    do(c, cmd="layer_set", layer=1, fx_layer=True)
    assert [l["fx_layer"] for l in c.state()["layers"]] == [False, True, False, False]
    back = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert [l.fx_layer for l in back.layers] == [False, True, False, False]
    do(c, cmd="layer_set", layer=1, fx_layer=False)
    assert c.layers[1].fx_layer is False


def test_a_file_without_the_flag_or_with_a_broken_one_loads_as_false():
    raw = comp().to_json()
    del raw["layers"][0]["fx_layer"]
    raw["layers"][1]["fx_layer"] = "yes"
    back = md.Composition.from_json(raw)
    assert [l.fx_layer for l in back.layers] == [False] * 4


@pytest.mark.parametrize("bad", ["true", 1, 0, None, [True]])
def test_fx_layer_must_be_a_real_boolean(bad):
    c = comp()
    with pytest.raises(ValueError, match="fx_layer"):
        do(c, cmd="layer_set", layer=0, fx_layer=bad)
    with pytest.raises(ValueError, match="fx_layer"):
        do(c, cmd="layer_add", fx_layer=bad)
    assert c.layers[0].fx_layer is False and len(c.layers) == 4


def test_layer_add_can_set_the_flag_and_defaults_to_false():
    c = comp()
    assert do(c, cmd="layer_add", fx_layer=True) == 4 and c.layers[4].fx_layer is True
    assert do(c, cmd="layer_add") == 5 and c.layers[5].fx_layer is False
    c.undo()
    assert len(c.layers) == 5 and c.layers[4].fx_layer is True


def test_slot_set_on_an_effect_layer_is_refused_with_a_clear_message():
    c = comp()
    do(c, cmd="layer_set", layer=2, fx_layer=True)
    rev = c.revision
    with pytest.raises(ValueError, match="effect layer"):
        do(c, cmd="slot_set", deck=0, layer=2, column=0, clip=CLIP)
    assert c.slot(0, 2, 0) is None and c.revision == rev
    do(c, cmd="slot_set", deck=0, layer=1, column=0, clip=CLIP)           # other layers are unaffected


def test_fx_layer_is_live_only_and_is_refused_on_the_next_target():
    c = comp()
    with pytest.raises(ValueError, match="LIVE"):
        do(c, cmd="layer_set", layer=0, fx_layer=True, adjust="next")
    with pytest.raises(ValueError, match="LIVE"):
        do(c, cmd="layer_add", fx_layer=True, adjust="next")
    assert c.layers[0].fx_layer is False and c.pending_count() == 0 and len(c.layers) == 4


def test_the_flag_is_one_undo_step():
    c = comp()
    do(c, cmd="layer_set", layer=0, fx_layer=True)
    c.undo()
    assert c.layers[0].fx_layer is False


# ---------------------------------------------------------------- 2026-12-06: the composition effect chain
def test_comp_is_an_effect_target_with_paths_like_the_others():
    c = comp()
    assert do(c, cmd="fx_add", target="comp", type="invert") == 0
    assert do(c, cmd="fx_add", target="comp", type="glow") == 1
    do(c, cmd="set", path="comp/fx/1/amount", value=0.8)
    do(c, cmd="fx_select", target="comp", index=1, kind="luma")
    do(c, cmd="set", path="comp/fx/1/sel/lo", value=0.6)
    do(c, cmd="driver_add", path="comp/fx/0/amount", spec=dict(kind="audio", source="low"))
    assert c.effects[1].bank.base("amount") == 0.8 and c.effects[1].selection.kind == "luma"
    do(c, cmd="fx_move", target="comp", index=1, to=0)
    do(c, cmd="fx_set", target="comp", index=0, enabled=False)
    assert [e.type for e in c.effects] == ["glow", "invert"] and c.effects[0].enabled is False
    do(c, cmd="fx_remove", target="comp", index=1)
    assert [e.type for e in c.effects] == ["glow"]
    for bad in ("comp/fx/5/amount", "comp/fx/0/nope", "comp/sel/lo", "comp/fx/0"):
        with pytest.raises(ValueError):
            do(c, cmd="set", path=bad, value=1.0)
    for _ in range(md.MAX_EFFECTS - 1):
        do(c, cmd="fx_add", target="comp", type="hue")
    with pytest.raises(ValueError, match="at most"):
        do(c, cmd="fx_add", target="comp", type="hue")


def test_comp_effects_round_trip_undo_and_ignore_the_next_target():
    c = comp()
    do(c, cmd="fx_add", target="comp", type="kaleidoscope")
    do(c, cmd="set", path="comp/fx/0/folds", value=9, g="drag")
    c2 = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert [e.type for e in c2.effects] == ["kaleidoscope"] and c2.effects[0].bank.base("folds") == 9
    assert md.Composition.from_json(dict(c.to_json(), effects="junk")).effects == []
    c.undo()                                                       # the control edit is an undo step
    assert c.effects[0].bank.base("folds") == 6
    c.undo()                                                       # and so is the add
    assert c.effects == []
    c.redo()
    assert [e.type for e in c.effects] == ["kaleidoscope"]
    do(c, cmd="fx_add", target="comp", type="hue", adjust="next")    # comp is always live: NEXT does not stage it
    assert [e.type for e in c.effects] == ["kaleidoscope", "hue"] and c.pending_count() == 0
    do(c, cmd="layer_add")
    c.undo()                                                       # a whole-composition undo keeps the comp chain
    assert [e.type for e in c.effects] == ["kaleidoscope", "hue"]


# ---------------------------------------------------------------- 2026-12-06: luma key controls, generators
def test_layers_have_luma_key_controls():
    c = comp()
    do(c, cmd="layer_set", layer=0, blend="luma_key")
    do(c, cmd="set", path="layer/0/key_threshold", value=0.4)
    do(c, cmd="set", path="layer/0/key_soft", value=0.2)
    assert c.layers[0].bank.base("key_threshold") == 0.4 and c.layers[0].blend == "luma_key"


def test_a_generator_slot_has_its_own_drivable_controls():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=fx.gen_clip("noise"))
    s = c.slot(0, 0, 0)
    assert s.clip_id == "gen:noise" and s.gen is not None and s.gen.base("octaves") == 4
    do(c, cmd="set", path="clip/0/0/0/gen/scale", value=8.0)
    do(c, cmd="driver_add", path="clip/0/0/0/gen/speed", spec=dict(kind="audio", source="low"))
    assert s.gen.base("scale") == 8.0
    v = s.gen_values(1 / 60, SIG)
    assert set(v) == {p.name for p in fx.GENERATORS["noise"]["params"]} and s.gen_peek()["scale"] == 8.0
    c2 = md.Composition.from_json(json.loads(json.dumps(c.to_json())))
    assert c2.slot(0, 0, 0).gen.base("scale") == 8.0
    do(c, cmd="slot_set", deck=0, layer=0, column=1, clip=CLIP)
    assert c.slot(0, 0, 1).gen is None and c.slot(0, 0, 1).gen_values(0.0, SIG) == {}
    with pytest.raises(ValueError):
        do(c, cmd="set", path="clip/0/0/1/gen/scale", value=1.0)
    with pytest.raises(ValueError):
        do(c, cmd="slot_set", deck=0, layer=0, column=2, clip=dict(fx.gen_clip("noise"), id="gen:nope"))


def test_a_next_edit_of_a_playing_generator_commits_its_controls():
    c = comp()
    do(c, cmd="slot_set", deck=0, layer=0, column=0, clip=fx.gen_clip("rings"))
    uid = c.slot(0, 0, 0).uid
    c.live_probe = lambda: {uid}
    do(c, cmd="set", path="clip/0/0/0/gen/count", value=20, adjust="next")
    assert c.slot(0, 0, 0).gen.base("count") == 10 and c.pending_slot(uid).gen.base("count") == 20
    c.adjust_commit()
    assert c.slot(0, 0, 0).gen.base("count") == 20


def test_a_still_image_clip_with_less_than_one_frame_a_second_is_accepted():
    """A still image in the library is one frame held for the whole loop (1 frame over 4 beats at 120 bpm is half a
    frame a second). It must go into a cell like any clip; the playhead follows the beat clock, not the frame rate."""
    from stage import model as md
    c = md.clean_clip(dict(id="still-1", name="Eagles", beats=4, frames=1, fps=dict(num=1, den=2)))
    assert c["fps"] == 0.5 and c["frames"] == 1
    assert md.clean_clip(dict(id="still-2", name="Slow", beats=64, frames=1, fps=[1, 128]))["fps"] == 1 / 128
    for bad in (0, -1, [1, 0], float("nan"), 5000):
        with pytest.raises(ValueError):
            md.clean_clip(dict(id="x", name="X", beats=4, frames=1, fps=bad))


# ---------------------------------------------------------------- undo after a NEXT commit (review 2026-12-10, finding 2)
def _three_fx(c):
    for kind in ("glow", "hue", "levels"):
        do(c, cmd="fx_add", target="layer/0", type=kind)
    return [e.type for e in c.layers[0].effects]


def test_undo_after_a_next_commit_follows_its_effect_and_never_changes_another():
    c = comp()
    assert _three_fx(c) == ["glow", "hue", "levels"]
    levels0 = c.layers[0].effects[2].bank.base("mix")
    hue0 = c.layers[0].effects[1].bank.base("mix")
    do(c, cmd="set", path="layer/0/fx/2/mix", value=0.5)
    do(c, cmd="set", path="layer/0/fx/1/mix", value=0.2)
    do(c, cmd="fx_remove", target="layer/0", index=0, adjust="next")
    assert c.adjust_commit() is True
    assert [e.type for e in c.layers[0].effects] == ["hue", "levels"]
    mix = lambda i: c.layers[0].effects[i].bank.base("mix")  # noqa: E731
    assert (mix(0), mix(1)) == (0.2, 0.5)
    assert c.undo() is True                               # takes back the hue edit, wherever hue is now
    assert (mix(0), mix(1)) == (hue0, 0.5)
    assert c.undo() is True                               # and then the levels edit
    assert (mix(0), mix(1)) == (hue0, levels0)
    assert c.redo() is True and (mix(0), mix(1)) == (hue0, 0.5)
    assert c.redo() is True and (mix(0), mix(1)) == (0.2, 0.5)


def test_an_undo_step_whose_effect_a_next_commit_removed_is_dropped():
    c = comp()
    _three_fx(c)
    do(c, cmd="set", path="layer/0/fx/2/mix", value=0.5)   # levels
    do(c, cmd="set", path="layer/0/fx/0/mix", value=0.3)   # glow: removed by the commit below
    do(c, cmd="fx_remove", target="layer/0", index=0, adjust="next")
    n = len(c._undo)
    c.adjust_commit()
    before = [e.bank.base("mix") for e in c.layers[0].effects]
    assert c.undo() is True                               # the glow step is gone: this is the levels step
    after = [e.bank.base("mix") for e in c.layers[0].effects]
    assert after[0] == before[0] and after[1] != 0.5 and len(c._undo) == n - 2


def test_undo_follows_an_effect_a_next_commit_moved():
    c = comp()
    _three_fx(c)
    hue0 = c.layers[0].effects[1].bank.base("mix")
    do(c, cmd="set", path="layer/0/fx/1/mix", value=0.2)   # hue
    do(c, cmd="fx_move", target="layer/0", index=1, to=2, adjust="next")
    c.adjust_commit()
    assert [e.type for e in c.layers[0].effects] == ["glow", "levels", "hue"]
    levels = c.layers[0].effects[1].bank.base("mix")
    c.undo()
    assert c.layers[0].effects[2].bank.base("mix") == hue0 and c.layers[0].effects[1].bank.base("mix") == levels


def test_an_undo_step_whose_target_is_gone_is_skipped_not_lost_with_an_error():
    c = comp()
    do(c, cmd="set", path="layer/0/opacity", value=0.4)
    c._undo.append((("control", "layer/0/fx/7/mix"), dict(base=0.1, drivers=[])))   # a step that points at nothing
    assert c.undo() is True                               # dropped, and the step under it is the one taken back
    assert c.layers[0].bank.base("opacity") == 1.0 and c._undo == []
