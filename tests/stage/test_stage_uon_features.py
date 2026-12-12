"""Tests for the 4 procedural scenes (Ascend Portal, Glass Torus, Hilbert Torus, Twirl Tunnel),
factory presets, scene randomization, EQ-band and Sidechain drivers, and bipolar LFO direction."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from stage import audio, drivers, effects, engine, looks, params, settings  # noqa: E402
from stage.render import shaders  # noqa: E402


NEW_SCENES = ("ascend_portal", "glass_torus", "hilbert_torus", "twirl_tunnel", "sacred_lotus", "hyper_cube", "plasma_nebula", "fractal_temple")


def _sine(freq_hz, sr=48000, n=4096, amp=0.8):
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def test_analyzer_eq_bands_tracks_low_vs_high_frequencies():
    t = [0.0]
    an = audio.Analyzer(sample_rate=48000, now=lambda: t[0])
    for _ in range(6):
        t[0] += 0.02
        an.feed(_sine(120.0))
    lo_lvl, lo_flux = an.eq_bands()
    assert len(lo_lvl) == audio.EQ_BINS == 64
    assert len(lo_flux) == audio.EQ_BINS == 64
    lo_peak_bin = max(range(len(lo_lvl)), key=lambda i: lo_lvl[i])
    lo_i0, lo_i1 = drivers.eq_bin_range(80.0, 180.0)
    assert lo_i0 <= lo_peak_bin < lo_i1 and lo_lvl[lo_peak_bin] > 0.1

    an2 = audio.Analyzer(sample_rate=48000, now=lambda: t[0])
    for _ in range(6):
        t[0] += 0.02
        an2.feed(_sine(4000.0))
    hi_lvl, _ = an2.eq_bands()
    hi_peak_bin = max(range(len(hi_lvl)), key=lambda i: hi_lvl[i])
    hi_i0, hi_i1 = drivers.eq_bin_range(2800.0, 5600.0)
    assert hi_i0 <= hi_peak_bin < hi_i1 and hi_lvl[hi_peak_bin] > 0.1
    assert hi_peak_bin > lo_peak_bin


def test_eq_band_driver_validation_and_runtime():
    spec = drivers.default_spec("eq_band")
    assert drivers.validate(drivers.validate(spec)) == drivers.validate(spec)
    preset_ids = {k for k, _, _ in drivers.EQ_PRESETS}
    assert preset_ids >= {"sub", "kick", "snare", "vocal", "hats"}

    swapped = drivers.validate(dict(kind="eq_band", lo_hz=3000, hi_hz=200, moves_with="hit"))
    assert swapped["lo_hz"] < swapped["hi_hz"]
    assert swapped["moves_with"] == "hit"

    eq_lvl = [0.0] * 64
    eq_flx = [0.0] * 64
    i0, i1 = drivers.eq_bin_range(120.0, 260.0)
    for i in range(i0, i1):
        eq_lvl[i] = 0.85
        eq_flx[i] = 0.90
    sig = dict(eq_spectrum=eq_lvl, eq_flux=eq_flx)

    s_lvl = drivers.validate(dict(kind="eq_band", lo_hz=120.0, hi_hz=260.0, moves_with="level", gain=1.0, attack_ms=0, release_ms=100))
    s_hit = drivers.validate(dict(kind="eq_band", lo_hz=120.0, hi_hz=260.0, moves_with="hit", gain=1.0, attack_ms=0, release_ms=100))
    s_other = drivers.validate(dict(kind="eq_band", lo_hz=5000.0, hi_hz=12000.0, moves_with="level", gain=1.0, attack_ms=0, release_ms=100))

    v_lvl = drivers.DriverRuntime(s_lvl).step(0.016, sig)
    v_hit = drivers.DriverRuntime(s_hit).step(0.016, sig)
    v_other = drivers.DriverRuntime(s_other).step(0.016, sig)
    assert v_lvl > 0.7 and v_hit > 0.7 and v_other < 0.05


def test_sidechain_driver_responds_independently_of_main_audio():
    spec_lvl = drivers.validate(dict(kind="sidechain", moves_with="level", gain=1.0, attack_ms=0, release_ms=100))
    spec_hit = drivers.validate(dict(kind="sidechain", moves_with="hit", gain=1.0, attack_ms=0, release_ms=100))
    assert drivers.validate(spec_lvl) == spec_lvl

    sig = {"level": 0.0, "flux": 0.0, "sidechain.level": 0.9, "sidechain.flux": 0.8}
    v_lvl = drivers.DriverRuntime(spec_lvl).step(0.016, sig)
    v_hit = drivers.DriverRuntime(spec_hit).step(0.016, sig)
    assert v_lvl > 0.7 and v_hit > 0.6

    # Without sidechain input, reads 0
    assert drivers.DriverRuntime(spec_lvl).step(0.016, {"level": 1.0, "flux": 1.0}) == 0.0


def test_lfo_bipolar_direction_swings_above_and_below_base():
    p = effects.Param("zoom", 0.0, 1.0, 0.5)
    spec_bi = drivers.validate(dict(kind="lfo", shape="sine", sync="beat", rate_beats=4.0,
                                    direction="both", mode="add", amount=0.4))
    spec_uni = drivers.validate(dict(kind="lfo", shape="sine", sync="beat", rate_beats=4.0,
                                     direction="one_way", mode="add", amount=0.4))
    rt_bi = drivers.DriverRuntime(spec_bi)
    rt_uni = drivers.DriverRuntime(spec_uni)
    # Sine LFO: beat=1.0 -> phase 0.25 -> 1.0; beat=3.0 -> phase 0.75 -> 0.0
    v_hi = params.evaluate(p, 0.5, [(spec_bi, rt_bi.step(0.016, dict(beat=1.0)))])
    v_lo = params.evaluate(p, 0.5, [(spec_bi, rt_bi.step(0.016, dict(beat=3.0)))])
    assert math.isclose(v_hi, 0.9, abs_tol=1e-3)
    assert math.isclose(v_lo, 0.1, abs_tol=1e-3)

    u_hi = params.evaluate(p, 0.5, [(spec_uni, rt_uni.step(0.016, dict(beat=1.0)))])
    u_lo = params.evaluate(p, 0.5, [(spec_uni, rt_uni.step(0.016, dict(beat=3.0)))])
    assert math.isclose(u_hi, 0.9, abs_tol=1e-3)
    assert math.isclose(u_lo, 0.5, abs_tol=1e-3)


def test_engine_presets_randomize_undo_and_sidechain_settings(tmp_path):
    t = [0.0]
    eng = engine.Engine(tmp_path / "lib", tmp_path / "state", now=lambda: t[0])

    def run(*cmds):
        for c in cmds:
            eng.submit(c)
        t[0] += 0.016
        eng.frame(0.016)
        return eng.live()["errors"]

    for scene in NEW_SCENES:
        assert run(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator=scene)) == []
        presets = effects.GEN_PRESETS[scene]
        assert len(presets) >= 4
        if scene == "hilbert_torus":
            names = [pr["label"] for pr in presets]
            assert names == ["Hilbert 1", "Diving In", "Bit Crunch", "Simply Lost", "Chaotic Sym"]
        for pr in presets:
            assert run(dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset=pr["label"])) == []
            gen_bank = eng.comp.decks[0].slots[(0, 0)].gen
            for k, val in pr["values"].items():
                assert math.isclose(gen_bank.base(k), float(val), abs_tol=1e-4)

    # Randomize + undo restores exact previous values
    before = {k: eng.comp.decks[0].slots[(0, 0)].gen.base(k) for k in eng.comp.decks[0].slots[(0, 0)].gen.params}
    assert run(dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=42)) == []
    after = {k: eng.comp.decks[0].slots[(0, 0)].gen.base(k) for k in eng.comp.decks[0].slots[(0, 0)].gen.params}
    assert after != before
    assert run(dict(cmd="undo")) == []
    assert {k: eng.comp.decks[0].slots[(0, 0)].gen.base(k) for k in eng.comp.decks[0].slots[(0, 0)].gen.params} == before

    # sidechain_input persists cleanly in settings
    eng.sidechain_input_command = lambda c: dict(name=c["device"], kind=c.get("kind") or "input")
    assert run(dict(cmd="sidechain_input", device="DAW Bus 1", kind="input")) == []
    assert eng.settings.get("sidechain_input") == dict(name="DAW Bus 1", kind="input")


def test_looks_capture_and_apply_preserves_generator_params(tmp_path):
    t = [0.0]
    eng = engine.Engine(tmp_path / "lib", tmp_path / "state", now=lambda: t[0])
    eng.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="hilbert_torus"))
    eng.submit(dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="Chaotic Sym"))
    t[0] += 0.016
    eng.frame(0.016)
    assert eng.live()["errors"] == []

    data = looks.capture(eng.comp, "clip/0/0/0", "My Preset")["data"]
    assert data["gen_type"] == "hilbert_torus"
    assert "gen" in data and "kaleido" in data["gen"]
    cleaned = looks.clean_data("clip", data)
    assert cleaned["gen_type"] == "hilbert_torus" and cleaned["gen"]["kaleido"]["base"] == data["gen"]["kaleido"]["base"]

    # Apply saved look onto a second Hilbert Torus slot
    eng.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=1, generator="hilbert_torus"))
    t[0] += 0.016
    eng.frame(0.016)
    plan, _ = looks.plan_look(dict(role="look", kind="clip", data=cleaned), eng.comp, "clip/0/0/1")
    for c in plan:
        eng.submit(c)
    t[0] += 0.016
    eng.frame(0.016)
    assert eng.live()["errors"] == []
    src_gen = eng.comp.decks[0].slots[(0, 0)].gen
    dst_gen = eng.comp.decks[0].slots[(0, 1)].gen
    assert math.isclose(dst_gen.base("kaleido"), src_gen.base("kaleido"), abs_tol=1e-4)
    assert math.isclose(dst_gen.base("detail"), src_gen.base("detail"), abs_tol=1e-4)


def test_meta_exposes_new_scenes_presets_and_driver_metadata():
    m = effects.meta()
    for scene in NEW_SCENES:
        assert scene in m["generators"]
        g = m["generators"][scene]
        assert len(g["params"]) == 13
        assert len(g["presets"]) >= 4


def test_opengl_compiles_and_renders_all_four_new_scenes():
    moderngl = pytest.importorskip("moderngl")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    try:
        ctx = moderngl.create_standalone_context(backend="egl")
    except Exception:
        try:
            ctx = moderngl.create_standalone_context()
        except Exception as ex:
            pytest.skip(f"No headless GL context available: {ex}")
    try:
        fbo = ctx.simple_framebuffer((128, 128), components=4)
        for scene in NEW_SCENES:
            prog = ctx.program(vertex_shader=shaders.VERTEX, fragment_shader="#version 330\n" + shaders.COMMON + shaders.GEN_HEAD + shaders.GENERATORS[scene] + shaders.GEN_MAIN)
            vao = ctx.vertex_array(prog, [])
            fbo.use()
            fbo.clear(0.0, 0.0, 0.0, 1.0)
            for name, val in [
                ("aspect", 1.0), ("phase", 0.35), ("level", 0.6),
                ("scale", 1.0), ("turn", 0.0), ("tr", (0.0, 0.0)), ("zc", (0.0, 0.0)), ("zf", 1.0),
                ("bright", 1.0), ("luma_alpha", 0),
            ]:
                if name in prog:
                    prog[name].value = val
            if "bands" in prog:
                prog["bands"].value = (0.5,) * 8
            for p in effects.GENERATORS[scene]["params"]:
                uname = "u_" + p.name
                if uname in prog:
                    prog[uname].value = int(round(p.default)) if p.kind in ("int", "bool") else float(p.default)
            vao.render(moderngl.TRIANGLES, vertices=3)
            raw = np.frombuffer(fbo.read(components=4), dtype=np.uint8).reshape((128, 128, 4))
            assert raw[:, :, :3].mean() > 15.0, f"{scene} rendered too dark"
            assert raw[:, :, :3].std() > 12.0, f"{scene} rendered flat/uniform"
            vao.release()
            prog.release()
        fbo.release()
    finally:
        ctx.release()


def test_a_scene_look_is_not_applied_to_another_generators_controls(tmp_path):
    """The scenes share control names; a Hilbert Torus preset must not rewrite a Glass Torus (the rest of the look,
    opacity and effects, still applies, and a note says why the scene controls were left)."""
    t = [0.0]
    eng = engine.Engine(tmp_path / "lib", tmp_path / "state", now=lambda: t[0])
    eng.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator="hilbert_torus"))
    eng.submit(dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset="Chaotic Sym"))
    eng.submit(dict(cmd="slot_from_generator", deck=0, layer=0, column=1, generator="glass_torus"))
    t[0] += 0.016
    eng.frame(0.016)
    data = looks.clean_data("clip", looks.capture(eng.comp, "clip/0/0/0", "x")["data"])
    plan, notes = looks.plan_look(dict(role="look", kind="clip", data=data), eng.comp, "clip/0/0/1")
    assert not any("/gen/" in str(c.get("path", "")) for c in plan), plan
    assert any("Hilbert Torus" in n or "hilbert" in n.lower() for n in notes), notes


def _engine(tmp_path):
    t = [0.0]
    eng = engine.Engine(tmp_path / "lib", tmp_path / "state", now=lambda: t[0])

    def run(*cmds, frames=1):
        for c in cmds:
            eng.submit(c)
        for _ in range(frames):
            t[0] += 0.02
            eng.frame(0.02)
        return eng.live()["errors"]
    return eng, run


def _playing_scene(tmp_path, scene="ascend_portal"):
    eng, run = _engine(tmp_path)
    assert run(dict(cmd="slot_from_generator", deck=0, layer=0, column=0, generator=scene),
               dict(cmd="cue_cell", deck=0, layer=0, column=0), dict(cmd="go", unit="now", transition=dict(kind="cut")),
               frames=5) == []
    assert eng.live()["transport"]["playing"]["0"]["cell"] == [0, 0]
    return eng, run


def _zoom(eng):
    return eng.comp.slot(0, 0, 0).gen.to_json()["zoom"]["base"]


@pytest.mark.parametrize("how", ["adjust", "target"])
@pytest.mark.parametrize("c", [dict(cmd="slot_gen_preset", preset="solar_mandala"), dict(cmd="slot_randomize_gen", seed=7)])
def test_preset_and_randomize_in_next_leave_the_live_output_alone(tmp_path, c, how):
    eng, run = _playing_scene(tmp_path)
    if c["cmd"] == "slot_gen_preset":
        c = dict(c, preset=effects.GEN_PRESETS["ascend_portal"][-1]["id"])
    before = _zoom(eng)
    assert run(dict(c, deck=0, layer=0, column=0, **{how: "next"})) == []
    assert _zoom(eng) == before, "a NEXT edit must not reach the output before GO"
    assert eng.live()["adjust"]["pending"] >= 1


def test_a_preset_on_a_playing_scene_takes_over_a_timeline_lane(tmp_path):
    eng, run = _playing_scene(tmp_path)
    seen = []
    eng._tl_after_set = lambda c, *a, **kw: seen.append(c.get("path"))
    pid = effects.GEN_PRESETS["ascend_portal"][-1]["id"]
    assert run(dict(cmd="slot_gen_preset", deck=0, layer=0, column=0, preset=pid)) == []
    assert "clip/0/0/0/gen/zoom" in seen, seen
    seen.clear()
    assert run(dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=3)) == []
    assert any(p.startswith("clip/0/0/0/gen/") for p in seen), seen


def test_a_bad_seed_is_a_clear_error(tmp_path):
    eng, run = _playing_scene(tmp_path)
    errs = run(dict(cmd="slot_randomize_gen", deck=0, layer=0, column=0, seed=[1, 2]))
    assert errs and "seed" in str(errs[-1]), errs


def test_every_scene_passes_kaleido_and_mirror_in_the_order_scene_warp_takes_them():
    import re
    sig = re.search(r"scene_warp\(([^)]*)\)", shaders.GEN_HEAD + shaders.COMMON + "".join(shaders.GENERATORS.values()))
    for scene in NEW_SCENES:
        for call in re.findall(r"scene_warp\(([^;]*)\);", shaders.GENERATORS[scene]):
            args = [a.strip() for a in call.split(",")]
            if "u_kaleido" in args and "u_mirror" in args:
                assert args.index("u_kaleido") < args.index("u_mirror"), (scene, call)
