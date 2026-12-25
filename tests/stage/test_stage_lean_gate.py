"""Tests for stage.lean.gate: cost classes, feature degradation (ON/DEGRADED/OFF), and baked alternatives."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import effects as fx  # noqa: E402
from stage import model as md  # noqa: E402
from stage.lean import gate as lg  # noqa: E402
from stage.lean import profile as lp  # noqa: E402


def test_every_effect_generator_transition_blend_selection_motion_gets_cost_class():
    g = lg.CapabilityGate(lp.get_preset("venue11"))
    valid_costs = {lg.LIVE_OK, lg.BAKED_ONLY, lg.UNAVAILABLE}
    valid_states = {lg.ON, lg.DEGRADED, lg.OFF}

    for name in fx.EFFECTS:
        e = g.classify_effect(name)
        assert e.cost in valid_costs and e.state in valid_states, name
        if e.cost != lg.LIVE_OK or e.state != lg.ON:
            assert e.reason and "\n" not in e.reason, name

    for name in fx.GENERATORS:
        e = g.classify_generator(name)
        assert e.cost in valid_costs and e.state in valid_states, name
        if e.cost == lg.BAKED_ONLY:
            assert e.reason and e.baked_alternative, name

    for name in md.TRANSITIONS:
        e = g.classify_transition(name)
        assert e.cost in valid_costs and e.state in valid_states, name

    for name in fx.BLENDS:
        e = g.classify_blend(name)
        assert e.cost in valid_costs and e.state in valid_states, name

    for name in fx.SELECTIONS:
        e = g.classify_selection(name)
        assert e.cost in valid_costs and e.state in valid_states, name

    for name in fx.MOTIONS:
        e = g.classify_motion(name)
        assert e.cost in valid_costs and e.state in valid_states, name


def test_venue11_degrades_expensive_features_and_keeps_safety_untouched():
    g = lg.CapabilityGate(lp.get_preset("venue11"))
    feats = g.features()

    # Required degradations and OFF states
    assert feats["sdf_morph"]["state"] == lg.DEGRADED
    assert feats["sdf_morph"]["degraded_to"] == "fade"
    assert feats["smoke_particles"]["state"] == lg.OFF
    assert feats["smoke_particles"]["baked_alternative"]
    assert feats["relief_skins"]["state"] == lg.OFF
    assert feats["preview"]["state"] == lg.OFF
    assert feats["monitor_thumbs"]["state"] == lg.OFF
    assert feats["msaa"]["state"] == lg.OFF
    assert feats["model_shading"]["state"] == lg.DEGRADED
    assert feats["midi"]["state"] == lg.OFF
    assert feats["local_llm"]["state"] == lg.OFF
    assert feats["camera"]["state"] == lg.OFF and feats["camera"]["cost"] == lg.UNAVAILABLE
    assert feats["microphone"]["state"] == lg.OFF and feats["microphone"]["cost"] == lg.UNAVAILABLE

    # Output safety limits untouched!
    assert feats["flash_limit"]["state"] == lg.ON
    assert feats["flash_limit"]["cost"] == lg.LIVE_OK

    # Specific transition degradations: morph / soup -> fade
    assert g.classify_transition("morph").state == lg.DEGRADED
    assert g.classify_transition("morph").degraded_to == "fade"
    assert g.classify_transition("soup").degraded_to == "fade"
    assert g.classify_transition("fade").state == lg.ON

    # Heavy procedural scenes -> baked-only; cheap 2D generators -> live-ok
    assert g.classify_generator("ascend_portal").cost == lg.BAKED_ONLY
    assert g.classify_generator("fractal_temple").cost == lg.BAKED_ONLY
    assert g.classify_generator("solid").cost == lg.LIVE_OK
    assert g.classify_generator("rings").cost == lg.LIVE_OK

    # Heavy post-FX -> baked-only/OFF; cheap color/levels -> live-ok
    assert g.classify_effect("glow").cost == lg.BAKED_ONLY
    assert g.classify_effect("blur_radial").cost == lg.BAKED_ONLY
    assert g.classify_effect("hue").cost == lg.LIVE_OK
    assert g.classify_effect("levels").cost == lg.LIVE_OK


def test_measured_costs_demote_slow_effects_and_generators():
    # Even a normally cheap effect is demoted if measured cost exceeds budget
    g = lg.CapabilityGate(lp.get_preset("venue11"), measured_ms={"fx:wave": 11.5, "gen:noise": 9.8})
    ew = g.classify_effect("wave")
    assert ew.cost == lg.BAKED_ONLY
    assert "11.5" in ew.reason
    gn = g.classify_generator("noise")
    assert gn.cost == lg.BAKED_ONLY
    assert "9.8" in gn.reason


def test_library_clips_models_and_sources_classify_and_link_baked_alternatives():
    baked_clip = dict(
        id="baked-ascend-1", slug="ascend-portal-480p-baked", width=854, height=480,
        frames=120, codec="hap", tags=["baked", "ascend", "portal"],
    )
    heavy_4k_clip = dict(
        id="huge-4k-1", slug="ascend-portal-4k", width=3840, height=2160,
        frames=300, codec="hap_q", tags=["ascend", "portal"],
    )
    ok_clip = dict(
        id="ok-480p", slug="neon-tunnel-480p", width=854, height=480,
        frames=120, codec="hap", tags=["tunnel"],
    )
    lib = [baked_clip, heavy_4k_clip, ok_clip]
    g = lg.CapabilityGate(lp.get_preset("venue11"))

    # Generator points to matching baked loop in library!
    gen_res = g.classify_generator("ascend_portal", library_clips=lib)
    assert gen_res.cost == lg.BAKED_ONLY
    assert "baked-ascend-1" in gen_res.baked_alternative

    # Huge 4K clip exceeds 224 MB cache budget -> baked-only with pointer to smaller baked clip
    c_heavy = g.classify_clip(heavy_4k_clip, library_clips=lib)
    assert c_heavy.cost == lg.BAKED_ONLY
    assert "baked-ascend-1" in c_heavy.baked_alternative

    # Normal 480p Hap loop -> live-ok
    c_ok = g.classify_clip(ok_clip, library_clips=lib)
    assert c_ok.cost == lg.LIVE_OK and c_ok.state == lg.ON

    # Models: under 50k -> ON; 120k with decimate=True -> DEGRADED; camera source -> UNAVAILABLE
    m_small = g.classify_model(dict(id="model:cube", name="cube", size=120_000, triangles=1000))
    assert m_small.cost == lg.LIVE_OK and m_small.state == lg.ON
    m_mid = g.classify_model(dict(id="model:city", name="city", size=8_000_000, triangles=120_000))
    assert m_mid.cost == lg.LIVE_OK and m_mid.state == lg.DEGRADED
    assert "50,000" in m_mid.reason
    m_huge = g.classify_model(dict(id="model:giant", name="giant", size=90_000_000, triangles=1_500_000), library_clips=lib)
    assert m_huge.cost == lg.BAKED_ONLY and m_huge.baked_alternative

    # Camera is NEVER runnable in Lean Mode
    cam = g.classify_source(dict(id="live:camera:0", name="USB Webcam", kind="camera", ok=True))
    assert cam.cost == lg.UNAVAILABLE and cam.state == lg.OFF


def test_off_profile_keeps_standard_features_on_and_runnable():
    g = lg.CapabilityGate(lp.get_preset("off"))
    feats = g.features()
    assert feats["preview"]["state"] == lg.ON
    assert feats["sdf_morph"]["state"] == lg.ON
    assert feats["model_shading"]["state"] == lg.ON
    assert g.classify_effect("glow").cost == lg.LIVE_OK
    assert g.classify_generator("ascend_portal").cost == lg.LIVE_OK
    assert g.classify_transition("morph").state == lg.ON


def test_packet_catalog_and_agent_text_are_compact_and_only_offer_runnable_items():
    g = lg.CapabilityGate(lp.get_preset("venue11"))
    pkt = g.packet()
    assert pkt["active"] is True and pkt["preset"] == "venue11"
    assert len(json.dumps(pkt)) < 3500
    assert pkt["features"]["sdf_morph"] == lg.DEGRADED
    assert pkt["features"]["smoke_particles"] == lg.OFF
    assert pkt["features"]["flash_limit"] == lg.ON

    cat = g.catalog(clips=[dict(id="c1", slug="ok-loop", width=854, height=480, frames=96, codec="hap", tags=["baked"])],
                    models=[dict(id="model:cube", name="cube", size=100_000, triangles=500)],
                    sources=[dict(id="live:camera:0", name="Cam", kind="camera", ok=True)])
    assert "glow" not in cat["runnable"]["effects"]
    assert "hue" in cat["runnable"]["effects"]
    assert "ascend_portal" not in cat["runnable"]["generators"]
    assert "solid" in cat["runnable"]["generators"]
    assert "live:camera:0" not in cat["runnable"]["sources"]

    txt = g.agent_text()
    assert "LEAN" in txt and "venue11" in txt
    assert "DEGRADED" in txt and "OFF" in txt
    assert len(txt) < 2500


def test_classify_clip_uses_shared_max_clip_vram_mb_budget():
    from stage.lean import budgets as lb

    prof = lp.get_preset("venue11")
    g = lg.CapabilityGate(prof)
    cap_mb = lb.max_clip_vram_mb(prof)  # 45% of 224 = 100.8 MB
    assert 99.0 < cap_mb < 102.0
    # 854x480 Hap (0.196 MB/frame) * 600 frames ~= 117 MB: over 45% cap, under 60%
    clip_117mb = dict(id="mid-117mb", slug="long-480p", width=854, height=480, frames=600, codec="hap")
    est = lb.estimate_clip_vram_mb(854, 480, 600, "hap")
    assert cap_mb < est < prof.vram_budget_mb * 0.60
    res = g.classify_clip(clip_117mb)
    assert res.cost == lg.BAKED_ONLY and res.state == lg.OFF


def test_capability_gate_reflects_opt_in_audio_input_while_keeping_camera_blocked():
    g_default = lg.CapabilityGate(lp.select_profile(mode="on", preset="venue11").profile)
    f_default = g_default.features()
    assert f_default["microphone"]["state"] == lg.OFF
    assert f_default["camera"]["state"] == lg.OFF

    g_opt = lg.CapabilityGate(lp.select_profile(mode="on", preset="venue11", allow_audio_input=True).profile)
    f_opt = g_opt.features()
    assert f_opt["microphone"]["state"] == lg.ON
    assert f_opt["microphone"]["cost"] == lg.LIVE_OK
    assert f_opt["camera"]["state"] == lg.OFF


def test_live_fluids_run_in_lean_mode_with_a_budget_and_a_step_down_order():
    for preset in ("venue11", "lean-generic"):
        g = lg.CapabilityGate(lp.get_preset(preset))
        for e in [g.classify_generator(n) for n in ("liquid", "smoke")] + [g.classify_effect(n) for n in ("ripples", "apart")]:
            assert (e.cost, e.state, e.degraded_to) == (lg.LIVE_OK, lg.DEGRADED, "flow-lean") and "steps down" in e.reason
    assert lg.LEAN_FLOW_ORDER == ("lean", "lean-light", "lean-least")
    slow = lg.CapabilityGate(lp.get_preset("venue11"), measured_ms={"gen:liquid": 7.5, "gen:smoke": 9.0})
    assert slow.classify_generator("liquid").cost == lg.LIVE_OK          # its budget is 8 ms, not a single pass's 5.5
    assert slow.classify_generator("smoke").cost == lg.BAKED_ONLY
    assert lg.CapabilityGate(lp.get_preset("off")).classify_generator("liquid").state == lg.ON
