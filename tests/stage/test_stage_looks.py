"""stage.looks: saved looks and one-tap sound presets. Pure Python (the model's compound `batch` command is tested here too)."""
import copy
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from stage import drivers as dr  # noqa: E402
from stage import effects as fx  # noqa: E402
from stage import looks as lk  # noqa: E402
from stage import model as md  # noqa: E402

CLIP = dict(id="11111111-2222-4333-8444-555555555555", name="Tunnel gates", beats=4.0, frames=48, fps=24.0)
CLIP2 = dict(id="99999999-2222-4333-8444-555555555555", name="Other loop", beats=8.0, frames=96, fps=24.0)
CELL = "clip/0/1/2"


def comp(clip=CLIP):
    c = md.Composition.new(layers=4, columns=8)
    if clip is not None:
        c.apply(dict(cmd="slot_set", deck=0, layer=1, column=2, clip=clip))
    return c


def run(c, cmds, adjust=None):
    for x in cmds:
        c.apply(dict(x))


def slot_core(c, cell=(0, 1, 2)):
    """The part of a slot a clip look captures (everything except the clip itself)."""
    j = c.slot(*cell).to_json()
    return {k: j[k] for k in ("params", "effects", "sync", "direction", "actions", "motion")}


def layer_core(c, i=1):
    j = c.layers[i].to_json()
    return {k: j[k] for k in ("blend", "transition", "selection", "effects", "params")}


def kick_driver(**kw):
    return dict(kind="trigger", source="kick", decay_beats=0.5, mode="add", amount=0.1, **kw)


def rich_slot(c):
    """A slot with drivers on a control, a motion control, an effect with a selection and a driver on the selection."""
    run(c, [
        dict(cmd="set", path=f"{CELL}/scale", value=1.4),
        dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver()),
        dict(cmd="driver_add", path=f"{CELL}/rotate", spec=dict(kind="lfo", shape="sine", rate_beats=4, amount=0.05)),
        dict(cmd="slot_motion", deck=0, layer=1, column=2, kind="pass"),
        dict(cmd="set", path=f"{CELL}/motion/count", value=3),
        dict(cmd="driver_add", path=f"{CELL}/motion/speed", spec=dict(kind="audio", source="low", amount=0.2)),
        dict(cmd="slot_opts", deck=0, layer=1, column=2, sync="half", direction="bounce",
             actions=[dict(on="kick", do="jump", beats=2, chance=0.5)]),
        dict(cmd="fx_add", target=CELL, type="glow"),
        dict(cmd="fx_select", target=CELL, index=0, kind="luma"),
        dict(cmd="set", path=f"{CELL}/fx/0/threshold", value=0.7),
        dict(cmd="set", path=f"{CELL}/fx/0/sel/lo", value=0.6),
        dict(cmd="driver_add", path=f"{CELL}/fx/0/amount", spec=dict(kind="audio", source="high", amount=0.4)),
        dict(cmd="driver_add", path=f"{CELL}/fx/0/sel/lo", spec=dict(kind="lfo", rate_beats=16, shape="saw", mode="range")),
        dict(cmd="fx_add", target=CELL, type="hue"),
        dict(cmd="fx_set", target=CELL, index=1, enabled=False),
    ])


# ================================================================ the model's compound step (`batch`)

def test_batch_applies_every_command_and_is_one_undo_step():
    c = comp()
    before = c.slot(0, 1, 2).to_json()
    cmds = [dict(cmd="set", path=f"{CELL}/scale", value=2.0),
            dict(cmd="fx_add", target=CELL, type="glow"),
            dict(cmd="driver_add", path=f"{CELL}/fx/0/amount", spec=kick_driver())]
    c.apply(dict(cmd="batch", owner=CELL, cmds=cmds))
    assert c.slot(0, 1, 2).bank.base("scale") == 2.0 and len(c.slot(0, 1, 2).effects) == 1
    assert c.undo() is True
    assert c.slot(0, 1, 2).to_json() == before
    c2 = comp()
    n = len(c2._undo)
    c2.apply(dict(cmd="batch", owner=CELL, cmds=cmds))
    assert len(c2._undo) == n + 1
    c2.undo()
    assert c2.redo() is True and len(c2.slot(0, 1, 2).effects) == 1


def test_batch_on_a_layer_is_one_undo_step():
    c = comp()
    before = c.layers[1].to_json()
    c.apply(dict(cmd="batch", owner="layer/1", cmds=[
        dict(cmd="layer_set", layer=1, blend="screen"), dict(cmd="fx_add", target="layer/1", type="hue"),
        dict(cmd="set", path="layer/1/opacity", value=0.5)]))
    assert c.layers[1].blend == "screen" and len(c.layers[1].effects) == 1
    c.undo()
    assert c.layers[1].to_json() == before


def test_a_failing_batch_changes_nothing_and_leaves_no_undo_step():
    c = comp()
    before, n = c.to_json(), len(c._undo)
    bad = [dict(cmd="set", path=f"{CELL}/scale", value=2.0), dict(cmd="fx_add", target=CELL, type="nonesuch")]
    with pytest.raises(ValueError):
        c.apply(dict(cmd="batch", owner=CELL, cmds=bad))
    assert c.to_json() == before and len(c._undo) == n


def test_batch_refuses_commands_that_reach_outside_its_owner_and_nesting():
    c = comp()
    for cmd in (dict(cmd="set", path="layer/2/opacity", value=0.1), dict(cmd="fx_add", target="layer/2", type="hue"),
                dict(cmd="slot_clear", deck=0, layer=1, column=2), dict(cmd="set", path="comp/master", value=0.1),
                dict(cmd="batch", owner=CELL, cmds=[]), dict(cmd="layer_set", layer=0, blend="add")):
        with pytest.raises(ValueError):
            c.apply(dict(cmd="batch", owner=CELL, cmds=[cmd]))
    for owner in ("nope", "clip/0/1", "layer/99", "clip/0/1/5", None, 5):
        with pytest.raises(ValueError):
            c.apply(dict(cmd="batch", owner=owner, cmds=[dict(cmd="set", path=f"{CELL}/scale", value=1)]))
    for cmds in (None, "x", [1], [dict(cmd="set")] * 300):
        with pytest.raises(ValueError):
            c.apply(dict(cmd="batch", owner=CELL, cmds=cmds))


def test_batch_to_next_leaves_the_live_slot_alone_until_commit():
    c = comp()
    uid = c.slot(0, 1, 2).uid
    c.live_probe = lambda: {uid}                       # the slot is on the output
    live_before = c.slot(0, 1, 2).to_json()
    c.apply(dict(cmd="batch", owner=CELL, adjust="next", cmds=[
        dict(cmd="set", path=f"{CELL}/scale", value=2.0), dict(cmd="fx_add", target=CELL, type="glow", adjust="next")]))
    assert c.slot(0, 1, 2).to_json() == live_before
    assert c.pending_slot(uid).bank.base("scale") == 2.0 and len(c.pending_slot(uid).effects) == 1
    assert c.adjust_commit() is True
    assert c.slot(0, 1, 2).bank.base("scale") == 2.0 and len(c.slot(0, 1, 2).effects) == 1


def test_a_failing_batch_on_next_drops_the_copies_it_made():
    c = comp()
    uid = c.slot(0, 1, 2).uid
    c.live_probe = lambda: {uid}
    with pytest.raises(ValueError):
        c.apply(dict(cmd="batch", owner=CELL, adjust="next", cmds=[
            dict(cmd="set", path=f"{CELL}/scale", value=2.0), dict(cmd="fx_add", target=CELL, type="nonesuch")]))
    assert c.pending_slot(uid) is None and c.pending_count() == 0


def test_a_failing_batch_on_next_restores_an_existing_copy():
    c = comp()
    uid = c.slot(0, 1, 2).uid
    c.live_probe = lambda: {uid}
    c.apply(dict(cmd="set", path=f"{CELL}/scale", value=1.5, adjust="next"))
    snap = c.pending_slot(uid).to_json()
    with pytest.raises(ValueError):
        c.apply(dict(cmd="batch", owner=CELL, adjust="next", cmds=[
            dict(cmd="set", path=f"{CELL}/scale", value=2.5), dict(cmd="fx_add", target=CELL, type="nonesuch")]))
    assert c.pending_slot(uid).to_json() == snap


# ================================================================ helpers for looks

def owner_of(path):
    return lk.parse_owner(path)["owner"]


def apply_look(c, look, to, mode="replace", adjust="live"):
    cmds, notes = lk.plan_look(look, c, to, mode, adjust)
    if cmds:
        c.apply(dict(cmd="batch", owner=owner_of(to), cmds=cmds, adjust=adjust))
    return cmds, notes


def apply_preset(c, preset, to, mode="add", adjust="live"):
    cmds, notes = lk.plan_preset(preset, c, to, mode, adjust)
    if cmds:
        c.apply(dict(cmd="batch", owner=owner_of(to), cmds=cmds, adjust=adjust))
    return cmds, notes


def driver_count(c, path):
    bank, name = c._control(path)
    return len(bank.drivers(name))


# ================================================================ capture and apply: round trips

def test_a_clip_look_reproduces_the_slot_on_an_empty_one():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, CELL, "Rich")
    assert look["kind"] == "clip" and look["role"] == "look" and look["name"] == "Rich"
    dst = comp(CLIP2)
    cmds, _ = apply_look(dst, look, CELL)
    assert cmds and all(x.get("adjust") == "live" for x in cmds)
    assert slot_core(dst) == slot_core(src)
    assert dst.slot(0, 1, 2).clip_id == CLIP2["id"] and dst.slot(0, 1, 2).name == "Other loop"      # not the clip itself


def test_a_clip_look_does_not_carry_the_clip():
    src = comp()
    rich_slot(src)
    text = json.dumps(lk.capture(src, CELL, "Rich"))
    assert CLIP["id"] not in text and "Tunnel gates" not in text


def test_a_layer_look_reproduces_the_layer_on_another():
    src = comp()
    run(src, [
        dict(cmd="layer_set", layer=1, blend="screen", transition=dict(kind="iris", beats=2.0, soft=0.2, x=0.1, y=-0.1)),
        dict(cmd="set", path="layer/1/opacity", value=0.6),
        dict(cmd="driver_add", path="layer/1/opacity", spec=dict(kind="audio", source="low", mode="scale", depth=0.3)),
        dict(cmd="layer_select", layer=1, kind="luma"), dict(cmd="set", path="layer/1/sel/lo", value=0.7),
        dict(cmd="driver_add", path="layer/1/sel/hi", spec=dict(kind="lfo", rate_beats=8, mode="range")),
        dict(cmd="fx_add", target="layer/1", type="glow"), dict(cmd="fx_add", target="layer/1", type="hue"),
        dict(cmd="driver_add", path="layer/1/fx/1/amount", spec=dict(kind="step", steps=[0, 1, 0.5, 0.25])),
        dict(cmd="layer_set", layer=1, name="My name", bypass=True, solo=True, side="a", fx_layer=True)])
    look = lk.capture(src, "layer/1", "Layer look")
    dst = comp()
    apply_look(dst, look, "layer/3")
    assert layer_core(dst, 3) == layer_core(src, 1)
    d = dst.layers[3]
    assert d.name == "Layer 4" and not d.bypass and not d.solo and d.side == "both" and not d.fx_layer   # identity stays


def test_an_effect_look_adds_the_effect_with_everything_on_it():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, f"{CELL}/fx/0", "Bright glow")
    assert look["kind"] == "effect"
    dst = comp()
    apply_look(dst, look, "layer/2")
    assert dst.layers[2].to_json()["effects"] == [src.slot(0, 1, 2).to_json()["effects"][0]]
    apply_look(dst, look, "layer/2", "add")
    assert len(dst.layers[2].effects) == 2                      # an effect look is appended in both modes


def test_an_effect_look_on_an_effect_of_the_same_type_sets_its_controls():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, f"{CELL}/fx/0", "Bright glow")
    dst = comp()
    run(dst, [dict(cmd="fx_add", target="layer/0", type="glow")])
    apply_look(dst, look, "layer/0/fx/0")
    assert dst.layers[0].to_json()["effects"] == [src.slot(0, 1, 2).to_json()["effects"][0]]
    with pytest.raises(lk.LookError):
        run(dst, [dict(cmd="fx_add", target="layer/0", type="hue")])
        lk.plan_look(look, dst, "layer/0/fx/1")


def test_a_look_of_the_wrong_kind_is_refused_with_words():
    src = comp()
    look = lk.capture(src, CELL, "x")
    with pytest.raises(lk.LookError, match="clip look"):
        lk.plan_look(look, src, "layer/1")
    with pytest.raises(lk.LookError, match="empty"):
        lk.plan_look(look, src, "clip/0/0/0")
    lay = lk.capture(src, "layer/0", "l")
    with pytest.raises(lk.LookError):
        lk.plan_look(lay, src, CELL)
    for bad in ("", "layer", "layer/x", "layer/99", "clip/0/1", "comp/master", None, 5, "layer/1/fx/9"):
        with pytest.raises(lk.LookError):
            lk.plan_look(look, src, bad)


def test_capturing_the_wrong_kind_or_an_empty_cell_is_refused():
    c = comp()
    with pytest.raises(lk.LookError):
        lk.capture(c, CELL, "x", kind="layer")
    with pytest.raises(lk.LookError):
        lk.capture(c, "clip/0/0/0", "x")
    with pytest.raises(ValueError):
        lk.capture(c, CELL, "   ")


def test_a_look_with_drivers_on_selection_and_motion_controls_round_trips():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, CELL, "Rich")
    d = look["data"]
    assert d["effects"][0]["selection"]["params"]["lo"]["drivers"][0]["kind"] == "lfo"
    assert d["motion"]["params"]["speed"]["drivers"][0]["source"] == "low"
    assert d["motion"]["kind"] == "pass" and d["motion"]["params"]["count"]["base"] == 3
    dst = comp()
    apply_look(dst, look, CELL)
    assert driver_count(dst, f"{CELL}/fx/0/sel/lo") == 1 and driver_count(dst, f"{CELL}/motion/speed") == 1
    assert dst.slot(0, 1, 2).effects[0].selection.kind == "luma"


def test_applying_the_same_look_again_in_replace_mode_changes_nothing():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, CELL, "Rich")
    cmds, _ = lk.plan_look(look, src, CELL, "replace")
    assert cmds == []
    cmds, _ = lk.plan_look(look, src, CELL, "add")
    own = [x for x in cmds if "/fx/" not in x.get("path", "/fx/") and x["cmd"] in ("driver_add", "driver_remove", "set")]
    assert own == [] and cmds[0]["cmd"] == "fx_add"                      # the clip's own controls already agree: effects are appended


# ================================================================ replace versus add

def test_replace_removes_what_the_look_does_not_have_and_add_keeps_it():
    look_src = comp()
    run(look_src, [dict(cmd="fx_add", target=CELL, type="glow"),
                   dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver())])
    look = lk.capture(look_src, CELL, "L")

    def target():
        c = comp()
        run(c, [dict(cmd="fx_add", target=CELL, type="hue"), dict(cmd="fx_add", target=CELL, type="levels"),
                dict(cmd="driver_add", path=f"{CELL}/opacity", spec=dict(kind="audio", source="mid")),
                dict(cmd="driver_add", path=f"{CELL}/scale", spec=dict(kind="audio", source="low", amount=0.3)),
                dict(cmd="set", path=f"{CELL}/x", value=0.5)])
        return c

    rep = target()
    apply_look(rep, look, CELL, "replace")
    assert slot_core(rep) == slot_core(look_src)                          # hue and levels gone, other drivers gone, x back to 0

    add = target()
    apply_look(add, look, CELL, "add")
    j = add.slot(0, 1, 2).to_json()
    assert [e["type"] for e in j["effects"]] == ["hue", "levels", "glow"]       # appended
    assert j["params"]["opacity"]["drivers"][0]["source"] == "mid"              # untouched: the look has no driver there
    assert j["params"]["x"]["base"] == 0.5
    assert [d["source"] for d in j["params"]["scale"]["drivers"]] == ["kick"]   # replaced where it had one (look has one)


def test_add_puts_drivers_on_controls_that_have_none_and_keeps_unrelated_ones():
    src = comp()
    run(src, [dict(cmd="driver_add", path=f"{CELL}/rotate", spec=dict(kind="lfo", rate_beats=4))])
    look = lk.capture(src, CELL, "L")
    dst = comp()
    run(dst, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver())])
    apply_look(dst, look, CELL, "add")
    assert driver_count(dst, f"{CELL}/rotate") == 1 and driver_count(dst, f"{CELL}/scale") == 1


def test_add_extends_drivers_when_the_target_already_starts_with_the_looks_drivers():
    src = comp()
    run(src, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver()),
              dict(cmd="driver_add", path=f"{CELL}/scale", spec=dict(kind="audio", source="low"))])
    look = lk.capture(src, CELL, "L")
    dst = comp()
    run(dst, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver())])
    cmds, _ = lk.plan_look(look, dst, CELL, "add")
    assert [x["cmd"] for x in cmds] == ["driver_add"]                    # the first driver is kept running, one is added


def test_add_does_not_overflow_the_effect_limit():
    src = comp()
    run(src, [dict(cmd="fx_add", target=CELL, type="glow") for _ in range(3)])
    look = lk.capture(src, CELL, "L")
    dst = comp()
    run(dst, [dict(cmd="fx_add", target=CELL, type="hue") for _ in range(7)])
    cmds, notes = apply_look(dst, look, CELL, "add")
    assert len(dst.slot(0, 1, 2).effects) == md.MAX_EFFECTS and any("room" in n for n in notes)


def test_a_clip_look_in_add_mode_keeps_the_clips_own_motion_and_adds_one_when_there_is_none():
    src = comp()
    run(src, [dict(cmd="slot_motion", deck=0, layer=1, column=2, kind="orbit")])
    look = lk.capture(src, CELL, "L")
    keep = comp()
    run(keep, [dict(cmd="slot_motion", deck=0, layer=1, column=2, kind="pass")])
    _, notes = apply_look(keep, look, CELL, "add")
    assert keep.slot(0, 1, 2).motion.kind == "pass" and notes
    none = comp()
    apply_look(none, look, CELL, "add")
    assert none.slot(0, 1, 2).motion.kind == "orbit"


def test_a_clip_look_in_add_mode_appends_onset_actions_up_to_the_limit():
    src = comp()
    run(src, [dict(cmd="slot_opts", deck=0, layer=1, column=2, actions=[dict(on="kick", do="jump", beats=1, chance=1.0)])])
    look = lk.capture(src, CELL, "L")
    dst = comp()
    run(dst, [dict(cmd="slot_opts", deck=0, layer=1, column=2, actions=[dict(on="snare", do="reverse", beats=1, chance=1.0)])])
    apply_look(dst, look, CELL, "add")
    assert [a["on"] for a in dst.slot(0, 1, 2).actions] == ["snare", "kick"]
    apply_look(dst, look, CELL, "add")
    assert len(dst.slot(0, 1, 2).actions) == 2                           # not twice


def test_replace_keeps_matching_effects_running_in_place():
    src = comp()
    run(src, [dict(cmd="fx_add", target=CELL, type="glow"), dict(cmd="driver_add", path=f"{CELL}/fx/0/amount", spec=dict(kind="audio", source="high"))])
    look = lk.capture(src, CELL, "L")
    dst = comp()
    run(dst, [dict(cmd="fx_add", target=CELL, type="glow"), dict(cmd="set", path=f"{CELL}/fx/0/radius", value=0.9)])
    cmds, _ = lk.plan_look(look, dst, CELL, "replace")
    assert "fx_add" not in [x["cmd"] for x in cmds] and "fx_remove" not in [x["cmd"] for x in cmds]
    run(dst, cmds)
    assert slot_core(dst) == slot_core(src)


# ================================================================ undo, NEXT, the batch

def test_applying_a_look_is_one_undo_step():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, CELL, "Rich")
    dst = comp(CLIP2)
    before = dst.slot(0, 1, 2).to_json()
    n = len(dst._undo)
    apply_look(dst, look, CELL)
    assert len(dst._undo) == n + 1
    dst.undo()
    assert dst.slot(0, 1, 2).to_json() == before


def test_applying_a_layer_look_is_one_undo_step():
    src = comp()
    run(src, [dict(cmd="layer_set", layer=1, blend="multiply"), dict(cmd="fx_add", target="layer/1", type="glow")])
    look = lk.capture(src, "layer/1", "L")
    dst = comp()
    before = dst.layers[3].to_json()
    apply_look(dst, look, "layer/3")
    assert dst.layers[3].blend == "multiply"
    dst.undo()
    assert dst.layers[3].to_json() == before


def test_applying_to_next_leaves_live_untouched_until_commit():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, CELL, "Rich")
    dst = comp(CLIP2)
    uid = dst.slot(0, 1, 2).uid
    dst.live_probe = lambda: {uid}
    live = dst.to_json()
    cmds, _ = apply_look(dst, look, CELL, "replace", "next")
    assert all(x["adjust"] == "next" for x in cmds)
    assert dst.to_json() == live
    assert dst.pending_count() == 1 and slot_core(dst)["effects"] == []
    assert dst.pending_slot(uid).to_json()["effects"] == src.slot(0, 1, 2).to_json()["effects"]
    assert dst.adjust_commit()
    assert slot_core(dst) == slot_core(src)


def test_planning_against_next_reads_the_pending_copy():
    dst = comp()
    uid = dst.slot(0, 1, 2).uid
    dst.live_probe = lambda: {uid}
    run(dst, [dict(cmd="fx_add", target=CELL, type="hue", adjust="next")])
    assert len(dst.slot(0, 1, 2).effects) == 0
    src = comp()
    run(src, [dict(cmd="fx_add", target=CELL, type="glow")])
    look = lk.capture(src, CELL, "L")
    cmds, _ = lk.plan_look(look, dst, CELL, "add", "next")
    assert [x["index"] for x in cmds if x["cmd"] == "fx_select"] == [] and cmds[0] == dict(cmd="fx_add", target=CELL, type="glow", adjust="next")
    run(dst, [dict(x) for x in cmds])
    assert [e.type for e in dst.pending_slot(uid).effects] == ["hue", "glow"]


def test_a_layer_look_applies_to_next_without_touching_live():
    src = comp()
    run(src, [dict(cmd="layer_set", layer=1, blend="screen"), dict(cmd="fx_add", target="layer/1", type="glow"),
              dict(cmd="set", path="layer/1/opacity", value=0.4)])
    look = lk.capture(src, "layer/1", "L")
    dst = comp()
    live = dst.to_json()
    apply_look(dst, look, "layer/2", "replace", "next")
    assert dst.to_json() == live
    assert dst.pending_layer(dst.layers[2].uid).blend == "screen"
    dst.adjust_commit()
    assert layer_core(dst, 2) == layer_core(src, 1)


# ================================================================ sound presets

def preset(pid):
    return lk.BUILTIN[pid]


def targets_for(p):
    """(owner path, extra setup commands) for each kind a starter preset says it applies to."""
    out = []
    for kind in p["applies_to"]:
        if kind == "clip":
            out.append((CELL, []))
        elif kind == "layer":
            out.append(("layer/1", []))
        else:
            for t in (["fly_tunnel"] if p["id"] == "tunnel_bass" else p["effects"] or ["glow"]):
                out.append((f"{CELL}/fx/0", [dict(cmd="fx_add", target=CELL, type=t)]))
    return out


def test_the_starter_set_is_the_ten_the_owner_asked_for():
    assert [p["id"] for p in lk.STARTER_PRESETS] == [
        "pulse_kick", "breathe_bass", "shimmer_highs", "sway_bar", "snare_accent", "ride_beat", "zoom_drop",
        "tunnel_bass", "hue_steps", "open_phrase"]
    for p in lk.STARTER_PRESETS:
        assert p["label"] and len(p["description"]) > 20 and p["applies_to"] and p["steps"], p["id"]
        assert set(p["applies_to"]) <= set(lk.KINDS)
        assert not any(ch in p["description"] + p["label"] for ch in chr(0x2014) + ";"), p["id"]     # no em dash, no prose semicolons
        for s in p["steps"]:
            for spec in s["drivers"]:
                assert dr.validate(spec) == spec                                          # already clean


@pytest.mark.parametrize("pid", [p["id"] for p in lk.STARTER_PRESETS])
def test_every_starter_preset_gives_commands_the_composition_accepts(pid):
    p = preset(pid)
    done = 0
    for to, setup in targets_for(p):
        c = comp()
        run(c, setup)
        if pid == "tunnel_bass" and not to.endswith("/fx/0"):
            run(c, [dict(cmd="fx_add", target=to, type="fly_tunnel")])
        if pid == "open_phrase" and to == CELL:
            run(c, [dict(cmd="fx_add", target=CELL, type="glow"), dict(cmd="fx_select", target=CELL, index=0, kind="radial")])
        if pid == "open_phrase" and to == "layer/1":
            run(c, [dict(cmd="layer_select", layer=1, kind="luma")])
        if pid == "open_phrase" and to.endswith("/fx/0"):
            run(c, [dict(cmd="fx_select", target=CELL, index=0, kind="radial")])
        n = len(c._undo)
        cmds, notes = apply_preset(c, p, to)
        assert cmds, (pid, to, notes)
        assert all(x["cmd"] in md.BATCH_CMDS for x in cmds) and all(isinstance(x.get("adjust"), str) for x in cmds)
        assert len(c._undo) == n + 1                                              # one undo step
        done += 1
    assert done == len(p["applies_to"])


def test_pulse_on_the_kick_is_a_small_additive_trigger_on_scale():
    c = comp()
    cmds, _ = apply_preset(c, preset("pulse_kick"), CELL)
    assert [x["cmd"] for x in cmds] == ["driver_add"] and cmds[0]["path"] == f"{CELL}/scale"
    spec = c.slot(0, 1, 2).bank.drivers("scale")[0]
    assert spec["kind"] == "trigger" and spec["source"] == "kick" and spec["mode"] == "add" and spec["decay_beats"] == 0.5
    assert 0 < spec["amount"] <= 0.08


def test_presets_that_need_a_layer_or_clip_say_so_for_the_wrong_target():
    c = comp()
    with pytest.raises(lk.LookError, match="clip"):
        lk.plan_preset(preset("pulse_kick"), c, "layer/1")
    with pytest.raises(lk.LookError, match="clip"):
        run(c, [dict(cmd="fx_add", target=CELL, type="glow")])
        lk.plan_preset(preset("pulse_kick"), c, f"{CELL}/fx/0")


def test_breathe_with_the_bass_works_on_a_layer_and_a_clip():
    for to in (CELL, "layer/1"):
        c = comp()
        cmds, _ = apply_preset(c, preset("breathe_bass"), to)
        bank, name = c._control(f"{to}/opacity")
        spec = bank.drivers(name)[0]
        assert spec["kind"] == "audio" and spec["source"] == "low" and spec["mode"] == "scale" and spec["release_ms"] >= 500


def test_a_missing_effect_is_added_or_skipped_as_the_recipe_says():
    c = comp()
    cmds, notes = apply_preset(c, preset("shimmer_highs"), CELL)                  # ensure: adds a Glow
    assert [x["cmd"] for x in cmds][:2] == ["fx_add", "set"] and cmds[0]["type"] == "glow"
    j = c.slot(0, 1, 2).to_json()["effects"][0]
    assert j["type"] == "glow" and j["params"]["amount"]["drivers"][0]["source"] == "high" and j["params"]["amount"]["base"] == 0.15
    assert any("Glow" in n for n in notes)
    with pytest.raises(lk.LookError, match="Fly: tunnel"):                          # tunnel: skip with a message
        lk.plan_preset(preset("tunnel_bass"), comp(), CELL)
    c2 = comp()
    run(c2, [dict(cmd="fx_add", target=CELL, type="fly_tunnel")])
    apply_preset(c2, preset("tunnel_bass"), CELL)
    assert driver_count(c2, f"{CELL}/fx/0/travel") == 1


def test_an_existing_effect_is_used_not_duplicated():
    c = comp()
    run(c, [dict(cmd="fx_add", target=CELL, type="hue"), dict(cmd="fx_add", target=CELL, type="glow")])
    cmds, _ = apply_preset(c, preset("shimmer_highs"), CELL)
    assert [x["cmd"] for x in cmds] == ["driver_add"] and cmds[0]["path"] == f"{CELL}/fx/1/amount"
    assert len(c.slot(0, 1, 2).effects) == 2


def test_a_full_effect_list_skips_instead_of_adding():
    c = comp()
    run(c, [dict(cmd="fx_add", target=CELL, type="hue") for _ in range(md.MAX_EFFECTS)])
    with pytest.raises(lk.LookError):
        lk.plan_preset(preset("shimmer_highs"), c, CELL)


def test_a_preset_never_overwrites_an_existing_driver_unless_replace():
    c = comp()
    mine = dict(kind="audio", source="mid", mode="add", amount=0.2)
    run(c, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=mine)])
    apply_preset(c, preset("pulse_kick"), CELL, "add")
    d = c.slot(0, 1, 2).bank.drivers("scale")
    assert len(d) == 2 and d[0] == dr.validate(mine) and d[1]["source"] == "kick"
    apply_preset(c, preset("pulse_kick"), CELL, "replace")
    d = c.slot(0, 1, 2).bank.drivers("scale")
    assert len(d) == 1 and d[0]["source"] == "kick"


def test_applying_a_preset_twice_does_not_stack_it():
    c = comp()
    apply_preset(c, preset("pulse_kick"), CELL)
    cmds, notes = lk.plan_preset(preset("pulse_kick"), c, CELL)
    assert cmds == [] and notes and "already" in notes[0]
    assert driver_count(c, f"{CELL}/scale") == 1


def test_a_control_with_four_drivers_is_skipped_with_a_note():
    c = comp()
    run(c, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=dict(kind="lfo", rate_beats=i + 1)) for i in range(4)])
    cmds, notes = lk.plan_preset(preset("pulse_kick"), c, CELL)
    assert cmds == [] and any("4 drivers" in n for n in notes)


def test_a_preset_on_next_leaves_live_alone():
    c = comp()
    uid = c.slot(0, 1, 2).uid
    c.live_probe = lambda: {uid}
    live = c.to_json()
    apply_preset(c, preset("shimmer_highs"), CELL, "add", "next")
    assert c.to_json() == live and len(c.pending_slot(uid).effects) == 1
    c.adjust_commit()
    assert c.slot(0, 1, 2).effects[0].type == "glow"


def test_two_steps_that_need_the_same_effect_add_it_once():
    p = dict(applies_to=["clip"], effects=["glow"], steps=[
        lk._clean_step(dict(find=[dict(on="effect", type="glow", control="amount", ensure=True)], drivers=[kick_driver()])),
        lk._clean_step(dict(find=[dict(on="effect", type="glow", control="radius", ensure=True)], drivers=[dict(kind="lfo")]))])
    c = comp()
    cmds, _ = apply_preset(c, dict(name="x", data=p), CELL)
    assert [x["cmd"] for x in cmds].count("fx_add") == 1 and len(c.slot(0, 1, 2).effects) == 1
    assert driver_count(c, f"{CELL}/fx/0/radius") == 1


def test_open_with_the_phrase_picks_a_ring_then_a_brightness_threshold():
    c = comp()
    run(c, [dict(cmd="fx_add", target=CELL, type="glow"), dict(cmd="fx_select", target=CELL, index=0, kind="luma")])
    cmds, _ = apply_preset(c, preset("open_phrase"), CELL)
    assert cmds[0]["path"] == f"{CELL}/fx/0/sel/lo"
    s = c.slot(0, 1, 2).effects[0].selection.bank.drivers("lo")[0]
    assert s["rate_beats"] == 16.0 and s["shape"] == "saw" and s["lo"] > s["hi"]          # a threshold that falls
    c2 = comp()
    run(c2, [dict(cmd="fx_add", target=CELL, type="glow"), dict(cmd="fx_select", target=CELL, index=0, kind="radial"),
             dict(cmd="fx_add", target=CELL, type="hue"), dict(cmd="fx_select", target=CELL, index=1, kind="luma")])
    cmds, _ = apply_preset(c2, preset("open_phrase"), CELL)
    assert cmds[0]["path"] == f"{CELL}/fx/0/sel/radius"                                  # a ring wins over a threshold
    with pytest.raises(lk.LookError, match="ring or brightness selection"):
        lk.plan_preset(preset("open_phrase"), comp(), CELL)


def test_open_with_the_phrase_uses_a_layers_own_selection():
    c = comp()
    run(c, [dict(cmd="layer_select", layer=1, kind="radial")])
    cmds, _ = apply_preset(c, preset("open_phrase"), "layer/1")
    assert cmds[0]["path"] == "layer/1/sel/radius"


def test_the_brightness_preset_is_modest_and_decays_at_least_a_quarter_beat():
    """Photosensitive safety: no starter preset drives brightness, contrast, strobe or invert fast or hard."""
    spec = preset("snare_accent")["steps"][0]["drivers"][0]
    assert spec["kind"] == "trigger" and spec["source"] == "snare" and spec["decay_beats"] >= lk.MIN_TRIGGER_DECAY_BEATS
    assert 0 < spec["amount"] <= 0.25
    for p in lk.STARTER_PRESETS:
        for s in p["steps"]:
            for cand in s["find"]:
                assert cand.get("type") not in ("strobe", "invert"), p["id"]
            for d in s["drivers"]:
                if d["kind"] == "trigger":
                    assert d["decay_beats"] >= lk.MIN_TRIGGER_DECAY_BEATS, p["id"]
                if d["kind"] == "lfo" and d["sync"] == "beat":
                    assert d["rate_beats"] >= 1.0, p["id"]                                # nothing faster than once a beat


def test_ride_the_beat_and_the_other_recipes_have_the_asked_shapes():
    def only(pid):
        return preset(pid)["steps"][0]["drivers"][0]
    r = only("ride_beat")
    assert (r["kind"], r["shape"], r["rate_beats"], r["mode"]) == ("lfo", "saw", 1.0, "range")
    assert only("sway_bar")["rate_beats"] == 4.0 and only("sway_bar")["shape"] == "sine"
    z = only("zoom_drop")
    assert z["kind"] == "macro" and z["index"] == 0
    h = only("hue_steps")
    assert h["kind"] == "step" and len(h["steps"]) == 8
    assert only("shimmer_highs")["source"] == "high" and only("tunnel_bass")["source"] == "low"


def test_a_preset_applied_to_an_effect_directly_uses_that_effect():
    c = comp()
    run(c, [dict(cmd="fx_add", target="layer/1", type="glow")])
    apply_preset(c, preset("shimmer_highs"), "layer/1/fx/0")
    assert driver_count(c, "layer/1/fx/0/amount") == 1
    with pytest.raises(lk.LookError):
        lk.plan_preset(preset("zoom_drop"), c, "layer/1/fx/0")                      # a glow is not a zoom effect


# ================================================================ user presets and summaries

def test_a_look_saved_as_a_preset_keeps_only_drivers_and_the_effects_they_need():
    src = comp()
    rich_slot(src)
    p = lk.capture(src, CELL, "My rig", role="preset")
    assert p["role"] == "preset" and p["data"]["applies_to"] == ["clip"]
    text = json.dumps(p)
    assert '"base"' not in text and "1.4" not in text                           # no values, only drivers
    dst = comp(CLIP2)
    cmds, notes = apply_preset(dst, p, CELL)                                         # additive by default
    j = dst.slot(0, 1, 2).to_json()
    assert [e["type"] for e in j["effects"]] == ["glow"]                          # the hue (no drivers) is not needed
    assert j["params"]["scale"]["base"] == 1.0 and j["params"]["scale"]["drivers"][0]["source"] == "kick"
    assert j["effects"][0]["selection"]["kind"] == "luma"
    assert j["effects"][0]["selection"]["params"]["lo"]["drivers"][0]["kind"] == "lfo"
    assert j["motion"]["kind"] == "none"                                           # no motion is created by a preset
    assert any("motion" in n.lower() for n in notes)                               # ... and it says the motion step was skipped


def test_a_preset_look_applies_through_plan_look_additively():
    src = comp()
    run(src, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver())])
    p = lk.capture(src, CELL, "kicker", role="preset")
    dst = comp()
    run(dst, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=dict(kind="audio", source="mid"))])
    cmds, _ = lk.plan_look(p, dst, CELL, "add")
    assert [x["cmd"] for x in cmds] == ["driver_add"]


def test_a_preset_from_a_control_free_owner_is_refused():
    with pytest.raises(lk.LookError, match="follows the sound"):
        lk.capture(comp(), CELL, "nothing", role="preset")


def test_summary_and_summary_lines_are_plain_words():
    src = comp()
    rich_slot(src)
    look = lk.capture(src, CELL, "Rich")
    assert look["summary"] == "2 effects, 5 sound drivers, motion"
    lines = lk.summary_lines(look)
    assert "Adds Glow on bright parts" in lines and "Scale follows the kick" in lines
    assert "Glow amount follows the highs" in lines and "Moves as: Pass across" in lines
    assert "Motion speed follows the bass" in lines
    assert "Rotate moves in a sine wave every 4 beats" in lines
    assert "Adds Hue shift (switched off)" in lines
    pl = lk.summary_lines(lk.builtin_look("pulse_kick"))
    assert pl == ["Scale follows the kick"]
    assert "Glow amount follows the highs (adds Glow if missing)" in lk.summary_lines(lk.builtin_look("shimmer_highs"))
    assert all(chr(0x2014) not in x for x in lk.summary_lines(lk.builtin_look("open_phrase")))


def test_summary_lines_cover_a_layer_look():
    src = comp()
    run(src, [dict(cmd="layer_set", layer=1, blend="screen"), dict(cmd="layer_select", layer=1, kind="radial"),
              dict(cmd="driver_add", path="layer/1/opacity", spec=dict(kind="macro", index=2))])
    lines = lk.summary_lines(lk.capture(src, "layer/1", "L"))
    assert "Blend: screen" in lines and "Opacity follows macro 3" in lines and "Layer shows only ring or disc" in lines


# ================================================================ the store

def test_slug_rules():
    assert lk.slugify("My Big  Look!") == "my-big-look"
    assert lk.slugify("  Café night ") == "caf-night"
    assert lk.slugify("a" * 100) == "a" * 40
    assert lk.slugify("index") == "index-look" and lk.slugify("CON") == "con-look"
    assert "_" not in lk.slugify("a_b")
    for bad in ("", "  ", "!!!", None, 5):
        with pytest.raises(ValueError):
            lk.slugify(bad)


def make_store(tmp_path, t=1000.0):
    return lk.LookStore(tmp_path, now=lambda: t)


def test_save_load_index_rename_delete(tmp_path):
    st = make_store(tmp_path)
    src = comp()
    rich_slot(src)
    saved = st.save(lk.capture(src, CELL, "Rich look", tags=["Big", "neon", "big"]))
    assert saved["id"] == "rich-look" and saved["tags"] == ["big", "neon"] and saved["created"] == 1000.0
    again = st.save(lk.capture(src, CELL, "Rich look"))
    assert again["id"] == "rich-look-2"
    idx = st.list_looks()
    assert {e["id"] for e in idx} == {"rich-look", "rich-look-2"}
    e = next(x for x in idx if x["id"] == "rich-look")
    assert set(e) == {"id", "name", "kind", "role", "tags", "created", "summary"} and e["summary"] == "2 effects, 5 sound drivers, motion"
    assert st.load("rich-look")["data"] == saved["data"] and st.get("nope") is None
    assert json.loads((tmp_path / "looks" / "rich-look.json").read_text())["version"] == 1
    st.rename("rich-look", "Renamed")
    assert st.load("rich-look")["name"] == "Renamed" and next(x for x in st.list_looks() if x["id"] == "rich-look")["name"] == "Renamed"
    st.delete("rich-look-2")
    assert [x["id"] for x in st.list_looks()] == ["rich-look"] and not (tmp_path / "looks" / "rich-look-2.json").exists()
    with pytest.raises(lk.LookError):
        st.delete("rich-look-2")
    assert not [p for p in (tmp_path / "looks").iterdir() if p.suffix == ".tmp"]


def test_the_index_is_rebuilt_when_missing_damaged_or_out_of_step(tmp_path):
    st = make_store(tmp_path)
    src = comp()
    st.save(lk.capture(src, CELL, "One"))
    d = tmp_path / "looks"
    (d / "index.json").write_text("{ not json")
    assert [e["id"] for e in st.list_looks()] == ["one"]
    (d / "index.json").unlink()
    assert [e["id"] for e in st.list_looks()] == ["one"]
    shutil_copy = (d / "one.json").read_text()
    (d / "two.json").write_text(shutil_copy.replace('"One"', '"Two"'))                # a file dropped in by hand
    assert {e["id"] for e in st.list_looks()} == {"one", "two"}
    (d / "one.json").unlink()
    assert [e["id"] for e in st.list_looks()] == ["two"]


def test_a_missing_or_unwritable_folder_is_not_a_crash(tmp_path):
    st = make_store(tmp_path / "nothing" / "here")
    assert st.list_looks() == [] and len(st.list_presets()) == 10
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where the folder should be")
    st2 = make_store(blocker)
    assert st2.list_looks() == []
    with pytest.raises(lk.LookError):
        st2.save(lk.capture(comp(), CELL, "x"))


def test_starter_presets_cannot_be_deleted_or_renamed_and_never_collide(tmp_path):
    st = make_store(tmp_path)
    for fn in (lambda: st.delete("pulse_kick"), lambda: st.rename("pulse_kick", "x")):
        with pytest.raises(lk.LookError, match="starter"):
            fn()
    saved = st.save(lk.capture(comp(), CELL, "pulse kick"))
    assert saved["id"] == "pulse-kick"
    assert st.load("pulse_kick")["builtin"] is True


def test_presets_listing_has_starter_and_user_presets(tmp_path):
    st = make_store(tmp_path)
    src = comp()
    run(src, [dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver())])
    st.save(lk.capture(src, CELL, "Kicker", role="preset"))
    st.save(lk.capture(src, CELL, "A look"))
    pres = st.list_presets()
    assert [p["id"] for p in pres[:10]] == [p["id"] for p in lk.STARTER_PRESETS]
    assert all(set(p) == {"id", "label", "description", "applies_to", "builtin"} for p in pres)
    assert [p["builtin"] for p in pres].count(True) == 10 and pres[-1] == dict(id="kicker", label="Kicker", description="1 sound driver",
                                                                              applies_to=["clip"], builtin=False)
    assert [e["id"] for e in st.list_looks()] == ["a-look"]                     # looks and presets are listed apart


def test_look_json_has_summary_lines(tmp_path):
    st = make_store(tmp_path)
    j = lk.look_json(st.load("pulse_kick"))
    assert j["summary_lines"] == ["Scale follows the kick"] and j["role"] == "preset" and json.dumps(j)


# ================================================================ hostile files

def good_file(tmp_path):
    st = make_store(tmp_path)
    src = comp()
    rich_slot(src)
    st.save(lk.capture(src, CELL, "Good"))
    return st, tmp_path / "looks" / "good.json"


@pytest.mark.parametrize("junk", [
    "", "null", "[]", "42", '"text"', "{", '{"format": "other"}', '{"format": "stage-look", "version": 99, "kind": "clip"}',
    '{"format": "stage-look", "version": 1, "kind": "banana"}', '{"format": "stage-look", "kind": "clip", "data": 5}',
    '{"format": "stage-look", "kind": "clip", "role": "preset", "data": {"steps": [{"find": 3}]}}',
    '{"format": "stage-look", "kind": "effect", "data": {"effect": {"type": "nonesuch"}}}',
    "\x00\x01\x02", "[" * 5000, "\ud800",
])
def test_hostile_look_files_are_refused_without_a_crash(tmp_path, junk):
    st = make_store(tmp_path)
    d = tmp_path / "looks"
    d.mkdir()
    (d / "bad.json").write_bytes(junk.encode("utf-8", "surrogatepass"))
    assert st.get("bad") is None
    with pytest.raises(lk.LookError):
        st.load("bad")
    assert st.list_looks() == [] and len(st.list_presets()) == 10


def test_a_huge_look_file_is_refused(tmp_path):
    st = make_store(tmp_path)
    d = tmp_path / "looks"
    d.mkdir()
    (d / "big.json").write_bytes(b" " * (lk.MAX_FILE_BYTES + 1))
    with pytest.raises(lk.LookError, match="too large"):
        st.load("big")


def test_a_look_with_garbage_values_inside_is_cleaned_not_trusted(tmp_path):
    st, path = good_file(tmp_path)
    raw = json.loads(path.read_text())
    raw["data"]["params"]["scale"] = dict(base=1e400 if False else "x", drivers=[dict(kind="trigger", source="kick", amount=99), "junk", None, dict(kind="nope")])
    raw["data"]["params"]["bogus"] = dict(base=1, drivers=[])
    raw["data"]["effects"] = [dict(type="glow", params=5, selection=dict(kind="bogus")), 7, None] + [dict(type="hue")] * 20
    raw["data"]["motion"] = dict(kind="warp", params=[])
    raw["data"]["actions"] = [dict(on="x")]
    raw["data"]["sync"] = "sideways"
    raw["tags"] = ["ok", 5, None, "x" * 99, "A B"] + ["t"] * 50
    raw["name"] = "n" * 500 + "\x00"
    path.write_text(json.dumps(raw))
    look = st.load("good")
    d = look["data"]
    assert d["params"]["scale"]["base"] == 1.0
    assert [x["amount"] for x in d["params"]["scale"]["drivers"]] == [1.0] and "bogus" not in d["params"]
    assert len(d["effects"]) <= md.MAX_EFFECTS and d["effects"][0]["selection"]["kind"] == "all"
    assert d["motion"]["kind"] == "none" and d["actions"] == [] and d["sync"] == "tempo"
    assert len(look["name"]) <= lk.NAME_MAX and "\x00" not in look["name"] and len(look["tags"]) <= lk.TAGS_MAX
    assert all(len(t) <= lk.TAG_MAX for t in look["tags"])
    c = comp()
    apply_look(c, look, CELL)                                                    # and it still applies


def test_a_hostile_preset_file_cannot_make_commands_outside_the_owner(tmp_path):
    st = make_store(tmp_path)
    d = tmp_path / "looks"
    d.mkdir()
    raw = dict(format="stage-look", version=1, kind="clip", role="preset", name="evil", data=dict(
        applies_to=["clip"], steps=[
            dict(find=[dict(on="owner", control="../../comp/master")], drivers=[kick_driver()]),
            dict(find=[dict(on="effect", type="glow", control="amount; DROP", ensure=True)], drivers=[kick_driver()]),
            dict(find=[dict(on="owner", control="scale")], drivers=[kick_driver()])]))
    (d / "evil.json").write_text(json.dumps(raw))
    p = st.load("evil")
    assert len(p["data"]["steps"]) == 1
    cmds, _ = lk.plan_preset(p, comp(), CELL)
    assert [x["path"] for x in cmds] == [f"{CELL}/scale"]


def test_ids_that_are_not_slugs_never_touch_the_disk(tmp_path):
    st = make_store(tmp_path)
    for bad in ("../x", "a/b", "a\\b", "", "A", "x" * 80, None, 5, "con", "index"):
        assert st.get(bad) is None
        with pytest.raises(lk.LookError):
            st.load(bad)
        with pytest.raises(lk.LookError):
            st.delete(bad)


# ================================================================ the engine commands

from stage import engine as se  # noqa: E402
from stage.clock import Clock  # noqa: E402

FEATURES = ["level", "low", "mid", "high", "flux", "silence", "stale", "kick", "snare", "hat", "onset",
            "kick_n", "snare_n", "hat_n", "onset_n"] + [f"band{i}" for i in range(8)]


class _Analyzer:
    def features(self):
        return {k: 0.0 for k in FEATURES}


class Rig:
    pass


@pytest.fixture
def rig(tmp_path):
    r = Rig()
    r.t = [1000.0]
    r.eng = se.Engine(tmp_path / "lib", tmp_path / "state", analyzer=_Analyzer(), clock=Clock(now=lambda: r.t[0]), now=lambda: r.t[0])
    r.tmp = tmp_path
    yield r
    r.eng.close()


def pump(r, n=6):
    """Frames, with the worker allowed to finish between them (a look is read on the worker, applied on the next frame)."""
    for _ in range(n):
        r.t[0] += 0.12
        r.eng.frame(0.12)
        r.eng.flush()


def send(r, *cmds):
    ids = [r.eng.submit(c) for c in cmds]
    pump(r)
    return ids


def errors(r):
    return r.eng.live()["errors"]


def slot_json(r):
    return r.eng.comp.slot(0, 1, 2).to_json()


def seed(r):
    send(r, dict(cmd="slot_set", deck=0, layer=1, column=2, clip=CLIP),
         dict(cmd="slot_set", deck=0, layer=2, column=3, clip=CLIP2),
         dict(cmd="set", path=f"{CELL}/scale", value=1.4),
         dict(cmd="driver_add", path=f"{CELL}/scale", spec=kick_driver()),
         dict(cmd="fx_add", target=CELL, type="glow"),
         dict(cmd="driver_add", path=f"{CELL}/fx/0/amount", spec=dict(kind="audio", source="high", amount=0.3)))


def test_look_save_writes_a_file_and_reports_the_new_id(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="My first", kind="clip", **{"from": CELL}, tags=["a"]))
    assert errors(rig) == []
    f = rig.tmp / "state" / "looks" / "my-first.json"
    assert f.exists() and json.loads(f.read_text())["kind"] == "clip"
    n = rig.eng.live()["looks"]["notice"]
    assert n["what"] == "saved" and n["id"] == "my-first" and n["level"] == "info"
    assert [e["id"] for e in rig.eng.looks.list_looks()] == ["my-first"]


def test_look_save_errors_go_to_the_error_list(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="x", kind="layer", **{"from": CELL}),
         dict(cmd="look_save", name="x", kind="clip", **{"from": "clip/0/0/0"}),
         dict(cmd="look_save", name="  ", kind="clip", **{"from": CELL}),
         dict(cmd="look_save", name="x", kind="banana", **{"from": CELL}),
         dict(cmd="look_save", name="x", kind="clip", **{"from": CELL}, tags="no"),
         dict(cmd="look_save", name="x", kind="clip"))
    assert len(errors(rig)) >= 6 and all(e["cmd"] == "look_save" for e in errors(rig))
    assert not (rig.tmp / "state" / "looks").exists() or not list((rig.tmp / "state" / "looks").glob("*.json"))


def test_look_apply_replace_is_one_undo_step_through_the_engine(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    send(rig, dict(cmd="slot_clear", deck=0, layer=3, column=0), dict(cmd="slot_set", deck=0, layer=3, column=0, clip=CLIP2))
    before = rig.eng.comp.slot(0, 3, 0).to_json()
    rev = rig.eng.comp.revision
    send(rig, dict(cmd="look_apply", id="l", to="clip/0/3/0", mode="replace"))
    assert errors(rig) == []
    j = rig.eng.comp.slot(0, 3, 0).to_json()
    assert j["effects"] and j["params"]["scale"]["base"] == 1.4 and j["clip"]["id"] == CLIP2["id"]
    n = rig.eng.live()["looks"]["notice"]
    assert n["what"] == "applied" and n["id"] == "l"
    send(rig, dict(cmd="undo"))
    assert rig.eng.comp.slot(0, 3, 0).to_json() == before
    assert rig.eng.comp.revision > rev


def test_a_look_request_counts_as_one_operator_command(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    n = rig.eng.live()["operator_commands"]
    send(rig, dict(cmd="look_apply", id="l", to="clip/0/3/0"))
    send(rig, dict(cmd="slot_set", deck=0, layer=3, column=0, clip=CLIP2))
    send(rig, dict(cmd="look_apply", id="l", to="clip/0/3/0"))
    assert rig.eng.live()["operator_commands"] - n == 3


def test_an_assistant_look_request_is_not_counted_as_the_operator(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    send(rig, dict(cmd="slot_set", deck=0, layer=3, column=0, clip=CLIP2))
    n = rig.eng.live()["operator_commands"]
    rig.eng.submit(dict(cmd="look_apply", id="l", to="clip/0/3/0"), source="assistant")
    pump(rig)
    assert rig.eng.live()["operator_commands"] == n and errors(rig) == [] and rig.eng.comp.slot(0, 3, 0).effects


def test_look_apply_to_next_leaves_live_alone(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}),
         dict(cmd="slot_set", deck=0, layer=3, column=0, clip=CLIP2))
    uid = rig.eng.comp.slot(0, 3, 0).uid
    rig.eng.comp.live_probe = lambda: {uid}
    live = rig.eng.comp.to_json()
    send(rig, dict(cmd="look_apply", id="l", to="clip/0/3/0", mode="replace", adjust="next"))
    assert errors(rig) == [] and rig.eng.comp.to_json() == live
    assert rig.eng.live()["adjust"]["pending"] == 1
    assert rig.eng.live()["looks"]["notice"]["notes"][0].endswith("(NEXT).")


def test_preset_apply_uses_a_starter_preset_without_a_file(rig):
    seed(rig)
    send(rig, dict(cmd="preset_apply", id="sway_bar", to=CELL))
    assert errors(rig) == []
    assert rig.eng.comp.slot(0, 1, 2).bank.drivers("rotate")[0]["rate_beats"] == 4.0
    n = rig.eng.live()["looks"]["notice"]
    assert n["what"] == "applied" and n["name"] == "Sway on the bar"
    send(rig, dict(cmd="preset_apply", id="sway_bar", to=CELL))                       # again: nothing added, said so
    assert len(rig.eng.comp.slot(0, 1, 2).bank.drivers("rotate")) == 1 and rig.eng.live()["looks"]["notice"]["what"] == "nothing"
    send(rig, dict(cmd="undo"))
    assert rig.eng.comp.slot(0, 1, 2).bank.drivers("rotate") == []                     # the first apply was exactly one undo step


def test_a_preset_that_adds_an_effect_undoes_in_one_step(rig):
    seed(rig)
    before = slot_json(rig)
    send(rig, dict(cmd="preset_apply", id="zoom_drop", to=CELL), dict(cmd="undo"))
    assert errors(rig) == [] and slot_json(rig) == before


def test_preset_apply_skips_with_a_message_when_the_effect_is_missing(rig):
    seed(rig)
    send(rig, dict(cmd="preset_apply", id="tunnel_bass", to=CELL))
    assert errors(rig)[-1]["cmd"] == "preset_apply" and "Fly: tunnel" in errors(rig)[-1]["error"]


def test_preset_apply_replace_and_user_presets(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="Mine", kind="clip", **{"from": CELL}, **{"as": "preset"}))
    assert errors(rig) == [] and rig.eng.looks.get("mine")["role"] == "preset"
    send(rig, dict(cmd="slot_set", deck=0, layer=3, column=0, clip=CLIP2),
         dict(cmd="preset_apply", id="mine", to="clip/0/3/0"))
    j = rig.eng.comp.slot(0, 3, 0).to_json()
    assert errors(rig) == [] and j["params"]["scale"]["drivers"][0]["source"] == "kick" and j["params"]["scale"]["base"] == 1.0
    assert [e["type"] for e in j["effects"]] == ["glow"]
    send(rig, dict(cmd="look_apply", id="mine", to="clip/0/3/0", mode="add"))      # a preset through look_apply is additive too
    assert errors(rig) == []


def test_a_look_is_not_a_preset(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    send(rig, dict(cmd="preset_apply", id="l", to=CELL))
    assert "not a sound preset" in errors(rig)[-1]["error"]


def test_bad_requests_are_errors_not_crashes(rig):
    seed(rig)
    send(rig, dict(cmd="look_apply", id="nope", to=CELL), dict(cmd="look_apply", id="../x", to=CELL),
         dict(cmd="look_apply", id="pulse_kick", to="clip/0/0/0"), dict(cmd="look_apply", id=5, to=CELL),
         dict(cmd="look_apply", id="pulse_kick", to="comp/master"), dict(cmd="look_apply", id="pulse_kick", to=CELL, mode="x"),
         dict(cmd="look_apply", id="pulse_kick", to=CELL, adjust="sideways"), dict(cmd="preset_apply", to=CELL),
         dict(cmd="look_delete", id="pulse_kick"), dict(cmd="look_rename", id="pulse_kick", name="z"),
         dict(cmd="look_delete", id="nothing-here"), dict(cmd="look_delete"))
    assert len(errors(rig)) == 8                       # the error list keeps the last 8
    assert rig.eng.comp.slot(0, 1, 2).bank.drivers("rotate") == []


def test_look_ready_cannot_be_sent_by_a_client(rig):
    seed(rig)
    look = lk.builtin_look("sway_bar")
    send(rig, dict(cmd="look_ready", _as="look_apply", look=look, to=CELL, mode="add", adjust="live", _token="x"),
         dict(cmd="look_ready"))
    assert rig.eng.comp.slot(0, 1, 2).bank.drivers("rotate") == [] and len(errors(rig)) == 2


def test_delete_and_rename_through_the_engine(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="Old", kind="clip", **{"from": CELL}))
    send(rig, dict(cmd="look_rename", id="old", name="New name"))
    assert rig.eng.looks.load("old")["name"] == "New name" and rig.eng.live()["looks"]["notice"]["what"] == "renamed"
    send(rig, dict(cmd="look_delete", id="old"))
    assert rig.eng.looks.list_looks() == [] and rig.eng.live()["looks"]["notice"]["what"] == "deleted"


def test_a_look_that_vanishes_before_it_is_read_is_an_error(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    (rig.tmp / "state" / "looks" / "l.json").write_text("{ broken")
    send(rig, dict(cmd="look_apply", id="l", to=CELL))
    assert errors(rig)[-1]["cmd"] == "look_apply" and "damaged" in errors(rig)[-1]["error"]


def test_the_live_packet_stays_small_and_json_safe_with_a_notice(rig):
    seed(rig)
    send(rig, dict(cmd="preset_apply", id="shimmer_highs", to=CELL))
    pkt = rig.eng.live()
    assert set(pkt["looks"]) == {"notice"} and len(json.dumps(pkt["looks"])) < 1500
    json.dumps(pkt, allow_nan=False)


# ================================================================ the assistant

from stage import assistant as sa  # noqa: E402
from stage import assistant_backends as sb  # noqa: E402


def test_the_assistant_may_apply_looks_and_presets_but_never_change_look_files():
    allowed = sa.allowed_commands()
    assert {"look_apply", "preset_apply"} <= allowed
    for name in ("look_save", "look_delete", "look_rename", "look_ready"):
        assert name not in allowed and name in sa.handlers()
        with pytest.raises(sa._Bad):
            sa.check_command(dict(cmd=name, id="x", name="x", kind="clip", **{"from": CELL}))
    assert "pulse_kick" in sa.build_manual() and len(sa.build_manual().encode("utf-8")) < 36_000     # the budget test_stage_assistant uses (34 KB since 2026-12-13)


def test_the_assistant_checks_the_fields_of_look_commands():
    ok = sa.check_command(dict(cmd="preset_apply", id="pulse_kick", to=CELL, mode="add", adjust="live", g=3))
    assert ok == dict(cmd="preset_apply", id="pulse_kick", to=CELL, mode="add")
    assert sa.check_command(dict(cmd="look_apply", id="my-look", to="layer/2/fx/0")) == dict(cmd="look_apply", id="my-look", to="layer/2/fx/0")
    for bad in (dict(id="../x", to=CELL), dict(id="pulse_kick", to="comp/master"), dict(id="pulse_kick", to="layer/99"),
                dict(id="pulse_kick", to="clip/99/0/0"), dict(id="pulse_kick", to="clip/0/0/999"), dict(id="pulse_kick", to=CELL, mode="x"),
                dict(id="pulse_kick", to=CELL, extra=1), dict(id="pulse_kick"), dict(to=CELL), dict(id=5, to=CELL),
                dict(id="a" * 100, to=CELL), dict(id="my-flash-look", to=CELL), dict(id="pulse_kick", to="layer/1/fx/99"),
                dict(id="pulse_kick", to="layer/1/blackout")):
        with pytest.raises(sa._Bad):
            sa.check_command(dict(cmd="look_apply", **bad))


def test_every_starter_preset_command_passes_the_assistants_own_validator():
    c = comp()
    run(c, [dict(cmd="fx_add", target=CELL, type="fly_tunnel"), dict(cmd="fx_add", target=CELL, type="glow"),
            dict(cmd="fx_select", target=CELL, index=1, kind="radial")])
    for p in lk.STARTER_PRESETS:
        for to in (CELL, "layer/1"):
            if to not in [t for t, _ in targets_for(p)] and to != CELL:
                continue
            try:
                cmds, _ = lk.plan_preset(p, c, to, "add")
            except lk.LookError:
                continue
            for x in cmds:
                sa.check_command(x)                                                 # raises _Bad if the assistant would refuse it


def assistant_rig(rig):
    class Lib:
        def get(self, cid):
            return None

        def search(self, **kw):
            return []
    b = sb.FakeBackend([])
    a = sa.Assistant(rig.eng, Lib(), b, now=lambda: rig.t[0], poll=False)
    a.set_settings(enabled=True, backend=b.name)
    return a, b


def wait(a, i, secs=5.0):
    end = time.time() + secs
    while time.time() < end:
        e = next((x for x in a.state()["conversation"] if x["id"] == i), None)
        if e and e["status"] in ("ready", "failed"):
            return e
        time.sleep(0.01)
    raise AssertionError(a.state()["conversation"])


import time  # noqa: E402


def test_the_assistant_screens_applies_to_next_and_the_engine_accepts(rig):
    seed(rig)
    a, b = assistant_rig(rig)
    b.answers = [json.dumps(dict(mode="suggest", say="ok", steps=[], highlight=[], commands=[
        dict(cmd="preset_apply", id="sway_bar", to=CELL), dict(cmd="preset_apply", id="tunnel_bass", to=CELL),
        dict(cmd="preset_apply", id="pulse_kick", to="layer/1"), dict(cmd="look_apply", id="nonesuch", to=CELL)]))]
    e = wait(a, a.ask("sway please", mode="suggest", target="next"))
    st = [(c["cmd"]["id"], c["status"]) for c in e["commands"]]
    assert st == [("sway_bar", "pending"), ("tunnel_bass", "rejected"), ("pulse_kick", "rejected"), ("nonesuch", "rejected")]
    assert "Fly: tunnel" in e["commands"][1]["reason"] and "clip" in e["commands"][2]["reason"]
    uid = rig.eng.comp.slot(0, 1, 2).uid
    rig.eng.comp.live_probe = lambda: {uid}
    live = rig.eng.comp.to_json()
    n = rig.eng.live()["operator_commands"]
    assert a.apply(e["id"])["applied"] == 1
    pump(rig)
    assert errors(rig) == [] and rig.eng.comp.to_json() == live                       # NEXT: live untouched
    assert rig.eng.comp.pending_slot(uid).bank.drivers("rotate")[0]["rate_beats"] == 4.0
    assert rig.eng.live()["operator_commands"] == n                                    # the assistant is not the operator


def test_a_preset_that_is_a_look_is_rejected_for_the_assistant(rig):
    seed(rig)
    send(rig, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    a, b = assistant_rig(rig)
    b.answers = [json.dumps(dict(mode="suggest", say="ok", steps=[], highlight=[], commands=[
        dict(cmd="preset_apply", id="l", to=CELL), dict(cmd="look_apply", id="l", to="clip/0/3/0")]))]
    e = wait(a, a.ask("x", mode="suggest"))
    assert [c["status"] for c in e["commands"]] == ["rejected", "rejected"]            # the second: that cell is empty


# ================================================================ the routes

import urllib.error  # noqa: E402
import urllib.request  # noqa: E402

from stage import library as sl  # noqa: E402
from stage import server as ss  # noqa: E402

TOKEN = "looks-token"


@pytest.fixture
def web(rig):
    panel = rig.tmp / "panel"
    panel.mkdir()
    (panel / "index.html").write_text("<html>__STAGE_TOKEN__</html>", "utf-8")
    (rig.tmp / "lib").mkdir(exist_ok=True)
    lib = sl.Library(rig.tmp / "lib")
    srv = ss.StageServer(rig.eng, lib, panel, port=0, token=TOKEN)
    srv.start()
    rig.srv, rig.base = srv, f"http://127.0.0.1:{srv.port}"
    yield rig
    srv.stop()
    lib.close()


def get(r, path, token=True):
    rq = urllib.request.Request(r.base + path, headers={"X-Token": TOKEN} if token else {})
    try:
        with urllib.request.urlopen(rq, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_get_looks_lists_looks_and_presets(web):
    seed(web)
    send(web, dict(cmd="look_save", name="Rich", kind="clip", **{"from": CELL}),
         dict(cmd="look_save", name="Kicker", kind="clip", **{"from": CELL}, **{"as": "preset"}))
    code, d = get(web, "/api/looks")
    assert code == 200 and set(d) == {"looks", "presets"}
    assert [e["id"] for e in d["looks"]] == ["rich"]
    assert set(d["looks"][0]) == {"id", "name", "kind", "role", "tags", "created", "summary"}
    assert [p["id"] for p in d["presets"]][:10] == [p["id"] for p in lk.STARTER_PRESETS] and d["presets"][-1]["id"] == "kicker"
    assert d["presets"][0] == dict(id="pulse_kick", label="Pulse on the kick", description=lk.BUILTIN["pulse_kick"]["description"],
                                   applies_to=["clip"], builtin=True)


def test_get_one_look_returns_it_with_summary_lines(web):
    seed(web)
    send(web, dict(cmd="look_save", name="Rich", kind="clip", **{"from": CELL}))
    code, d = get(web, "/api/looks/rich")
    assert code == 200 and d["id"] == "rich" and d["kind"] == "clip" and d["data"]["params"]["scale"]["base"] == 1.4
    assert "Scale follows the kick" in d["summary_lines"] and "Adds Glow" in d["summary_lines"]
    code, d = get(web, "/api/looks/pulse_kick")
    assert code == 200 and d["summary_lines"] == ["Scale follows the kick"] and d["builtin"] is True and d["role"] == "preset"


def test_look_routes_need_the_token_and_refuse_bad_ids(web):
    assert get(web, "/api/looks", token=False)[0] == 403 and get(web, "/api/looks/pulse_kick", token=False)[0] == 403
    for bad in ("nope", "..%2Fx", "a%2Fb", "%00", "A", "x" * 200, "index", ""):
        code, d = get(web, f"/api/looks/{bad}")
        assert code == 404 and "error" in d, bad
    rq = urllib.request.Request(web.base + "/api/looks", data=b"{}", method="POST", headers={"X-Token": TOKEN})
    with pytest.raises(urllib.error.HTTPError) as ex:
        urllib.request.urlopen(rq, timeout=10)
    assert ex.value.code == 405


def test_a_damaged_look_is_a_404_with_words_not_a_500(web):
    seed(web)
    send(web, dict(cmd="look_save", name="L", kind="clip", **{"from": CELL}))
    (web.tmp / "state" / "looks" / "l.json").write_text("junk")
    code, d = get(web, "/api/looks/l")
    assert code == 404 and "damaged" in d["error"]
    assert get(web, "/api/looks")[0] == 200
