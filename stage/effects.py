"""The effect, selection and blend registries: names and controls only. Pure Python.

The shader for each entry lives in stage/render (matched by name). Keeping the definitions here lets the model,
the show files and the browser panel know every control without a GL context.

A selection limits an effect (or keys a layer) to part of the picture: a 0..1 mask computed per pixel.
"""
import re

from .params import Param

BLENDS = ("add", "screen", "alpha", "multiply", "lighten", "difference",      # add first: light on light
          # added 2026-12-06: the W3C compositing separable modes, subtract, linear burn, and the luma keys. luma_key: the
          # upper layer's dark parts become transparent (threshold and softness are the layer controls key_threshold and
          # key_soft); luma_key_inv: its bright parts do.
          "darken", "subtract", "overlay", "soft_light", "hard_light", "color_dodge", "color_burn", "exclusion",
          "linear_burn", "luma_key", "luma_key_inv")
KEY_BLENDS = ("luma_key", "luma_key_inv")       # blends that read the layer's key_threshold / key_soft controls


def _p(name, lo, hi, default, **kw):
    return Param(name, lo, hi, default, **kw)


_HIT = lambda: (_p("hit", 0, 1, 0.0), _p("strength", 0, 1, 0.7), _p("where", 0, 1, 0.5), _p("x", -1, 1, 0.0),            # noqa: E731
                _p("y", -1, 1, 0.0), _p("stream", 0, 1, 0.0))


EFFECTS = {
    "glow": dict(label="Glow", params=(_p("amount", 0, 1, 0.5), _p("radius", 0, 1, 0.3), _p("threshold", 0, 1, 0.4))),
    "hue": dict(label="Hue shift", params=(_p("amount", 0, 1, 0.0, wrap=True), _p("saturation", 0, 2, 1.0))),
    "levels": dict(label="Brightness and contrast", params=(_p("brightness", 0, 2, 1.0), _p("contrast", 0, 2, 1.0),
                                                           _p("gamma", 0.2, 3, 1.0))),
    "kaleidoscope": dict(label="Kaleidoscope", params=(_p("folds", 2, 24, 6, kind="int"), _p("angle", 0, 1, 0.0, wrap=True),
                                                       _p("zoom", 0.25, 4, 1.0), _p("mix", 0, 1, 1.0))),
    "mirror": dict(label="Mirror", params=(_p("mode", 0, 3, 0, kind="int"), _p("offset", -1, 1, 0.0))),
    "displace": dict(label="Displace", params=(_p("amount", 0, 1, 0.2), _p("scale", 0.5, 32, 4.0), _p("speed", 0, 4, 0.5),
                                              _p("angle", 0, 1, 0.0, wrap=True))),
    "zoom": dict(label="Zoom pulse", params=(_p("amount", -1, 1, 0.0), _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0))),
    # camera: zoom (log2, as the zoom pulse), roll (turns), and a shift; edges mirror instead of going black. The reactive
    # preset (stage.reactivity) drives it: scale punch, a slow-in every beat, a slow roll every bar.
    "camera": dict(label="Camera", params=(_p("amount", -1, 1, 0.0), _p("rotate", -0.5, 0.5, 0.0), _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0))),
    "trails": dict(label="Trails", params=(_p("amount", 0, 0.98, 0.7), _p("zoom", -0.1, 0.1, 0.0), _p("rotate", -0.1, 0.1, 0.0),
                                          _p("hue_drift", 0, 1, 0.0))),
    "rgb_split": dict(label="RGB split", params=(_p("amount", 0, 1, 0.1), _p("angle", 0, 1, 0.0, wrap=True))),
    "edges": dict(label="Edges", params=(_p("amount", 0, 1, 1.0), _p("width", 0.5, 8, 1.5))),
    "pixelate": dict(label="Pixelate", params=(_p("size", 1, 128, 8, kind="int"), _p("peak", 0, 1, 0.5))),
    "strobe": dict(label="Strobe", params=(_p("amount", 0, 1, 1.0), _p("rate_beats", 0.0625, 4, 0.25), _p("duty", 0.05, 0.95, 0.5))),
    "invert": dict(label="Invert", params=(_p("amount", 0, 1, 1.0),)),
    # Flight: ways to move through a picture instead of just showing it. Every number is a control, so a hand on
    # a knob or stick can steer, and sound can push.
    "fly_tunnel": dict(label="Fly: tunnel", params=(_p("travel", -4, 4, 0.5), _p("twist", -1, 1, 0.0), _p("turn_x", -1, 1, 0.0),
                                                   _p("turn_y", -1, 1, 0.0), _p("radius", 0.2, 4, 1.0), _p("repeat", 1, 16, 4, kind="int"),
                                                   _p("fog", 0, 1, 0.4), _p("mirror", 0, 1, 1, kind="bool"),
                                                   _p("mix", 0, 1, 1.0))),
    "fly_plane": dict(label="Fly: over a plane", params=(_p("travel", -4, 4, 0.5), _p("heading", 0, 1, 0.0, wrap=True),
                                                        _p("tilt", 0.05, 1, 0.45), _p("height", 0.1, 4, 1.0), _p("roll", -0.5, 0.5, 0.0),
                                                        _p("ceiling", 0, 1, 0, kind="bool"), _p("fog", 0, 1, 0.4),
                                                        _p("mirror", 0, 1, 1, kind="bool"), _p("mix", 0, 1, 1.0))),
    "fly_sphere": dict(label="Fly: look around inside", params=(_p("yaw", 0, 1, 0.0, wrap=True), _p("pitch", -0.5, 0.5, 0.0),
                                                               _p("roll", -0.5, 0.5, 0.0), _p("fov", 0.2, 2.5, 1.2), _p("mix", 0, 1, 1.0))),
    "fly_into": dict(label="Fly: into the picture, forever", params=(_p("travel", -4, 4, 0.5), _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0),
                                                                     _p("spin", -1, 1, 0.0), _p("ratio", 1.5, 16, 4.0),
                                                                     _p("edge", 0, 1, 0.25), _p("mix", 0, 1, 1.0))),
    # inside a ring-shaped tube (a torus) lined with the picture, flying round the ring: the tube curves away to one
    # side, so the far end is never in the middle of the frame. Tiles are whole numbers round both circles (even when
    # mirrored), so a lap or a roll comes back to the same picture.
    "fly_torus": dict(label="Fly: inside a torus", params=(_p("travel", -4, 4, 0.5), _p("drift", -1, 1, 0.0),
                                                           _p("girth", 0.1, 0.9, 0.4), _p("offset", -1, 1, 0.3),
                                                           _p("turn_x", -1, 1, 0.0), _p("turn_y", -1, 1, 0.0),
                                                           _p("fov", 0.3, 2.5, 1.4), _p("repeat_u", 1, 64, 16, kind="int"),
                                                           _p("repeat_v", 1, 16, 4, kind="int"), _p("relief", 0, 1, 0.3),
                                                           _p("shade", 0, 1, 0.5), _p("fog", 0, 1, 0.5),
                                                           _p("mirror", 0, 1, 1, kind="bool"), _p("mix", 0, 1, 1.0))),
    "tint": dict(label="Recolour", params=(_p("amount", 0, 1, 1.0), _p("hue_a", 0, 1, 0.55, wrap=True), _p("hue_b", 0, 1, 0.9, wrap=True),
                                          _p("contrast", 0, 2, 1.0))),
    # Added 2026-12-06 (the standard set of a VJ program; ranges after the Resolume study in research/). Shaders are
    # written from textbook maths (separable gaussian, sine displacement, Rec. 709 luma and so on).
    "blur": dict(label="Blur", params=(_p("radius", 0, 1, 0.2),)),
    "blur_dir": dict(label="Directional blur", params=(_p("amount", 0, 1, 0.3), _p("angle", 0, 1, 0.0, wrap=True))),
    "blur_radial": dict(label="Zoom blur", params=(_p("amount", 0, 1, 0.3), _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0))),
    "posterize": dict(label="Posterize", params=(_p("levels", 2, 32, 5, kind="int"),)),
    "threshold": dict(label="Threshold", params=(_p("level", 0, 1, 0.5), _p("soft", 0, 0.5, 0.02))),
    "solarize": dict(label="Solarize", params=(_p("level", 0, 1, 0.5),)),
    "color": dict(label="Colour", params=(_p("hue", 0, 1, 0.0, wrap=True), _p("saturation", 0, 2, 1.0), _p("brightness", -1, 1, 0.0),
                                         _p("contrast", 0, 2, 1.0))),
    "wave": dict(label="Wave warp", params=(_p("amp_x", 0, 1, 0.2), _p("amp_y", 0, 1, 0.0), _p("freq_x", 0.5, 32, 4.0),
                                           _p("freq_y", 0.5, 32, 4.0), _p("phase", 0, 1, 0.0, wrap=True))),
    "tile": dict(label="Tile", params=(_p("count_x", 1, 16, 2, kind="int"), _p("count_y", 1, 16, 2, kind="int"),
                                      _p("mirror", 0, 1, 1, kind="bool"))),
    "infinite_zoom": dict(label="Infinite zoom", params=(_p("amount", 0, 0.98, 0.8), _p("zoom", -0.2, 0.2, 0.05), _p("rotate", -1, 1, 0.0),
                                                        _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0))),
    "kaleido_polar": dict(label="Polar kaleidoscope", params=(_p("rings", 1, 16, 1, kind="int"), _p("parts", 1, 16, 2, kind="int"),
                                                             _p("angle", 0, 1, 0.0, wrap=True))),
    "vignette": dict(label="Vignette", params=(_p("amount", 0, 1, 0.6), _p("size", 0, 1, 0.5), _p("soft", 0, 1, 0.5),
                                              _p("roundness", 0, 1, 1.0))),
    "duotone": dict(label="Duotone", params=(_p("dark_r", 0, 1, 0.1), _p("dark_g", 0, 1, 0.0), _p("dark_b", 0, 1, 0.35),
                                            _p("light_r", 0, 1, 1.0), _p("light_g", 0, 1, 0.75), _p("light_b", 0, 1, 0.3),
                                            _p("contrast", 0, 2, 1.0))),
    "chroma_key": dict(label="Chroma key", params=(_p("hue", 0, 1, 0.33, wrap=True), _p("width", 0.01, 0.5, 0.08),
                                                  _p("soft", 0, 0.5, 0.06), _p("min_saturation", 0, 1, 0.25),
                                                  _p("spill", 0, 1, 0.5))),
    "palette": dict(label="Colour palette", params=(_p("count", 2, 5, 5, kind="int"), _p("shift", 0, 1, 0.0, wrap=True))
                    + tuple(_p(f"{ch}{i}", 0, 1, v) for i, rgb in enumerate(((0.05, 0.0, 0.2), (0.5, 0.0, 0.6), (1.0, 0.2, 0.4),
                                                                              (1.0, 0.7, 0.1), (0.6, 1.0, 1.0)), 1)
                            for ch, v in zip("rgb", rgb))),
    # Live water and pieces (stage.flow, docs/FLOW_SCENES.md): a rise of `hit` is a hit, and at rest the picture passes untouched.
    "ripples": dict(label="Ripples", params=_HIT() + (_p("stir", 0, 1, 0.0), _p("thickness", 0, 1, 0.6), _p("shine", 0, 1, 0.5),
                                                      _p("settle", 0, 1, 0.35))),
    "apart": dict(label="Apart and together", params=_HIT() + (_p("stir", 0, 1, 0.0), _p("pieces", 0, 80, 24, kind="int"),
                                                               _p("thickness", 0, 1, 0.6), _p("color", 0, 1, 0.5, wrap=True),
                                                               _p("settle", 0, 1, 0.35))),
}

# Every effect has `mix` (wet / dry, 0..1, default 1, drivable): its result is mixed into its input by mix times its
# selection. Effects that had their own `mix` keep it in place; the rest get it last.
for _v in EFFECTS.values():
    if not any(p.name == "mix" for p in _v["params"]):
        _v["params"] = tuple(_v["params"]) + (_p("mix", 0, 1, 1.0),)
del _v

SELECTIONS = {
    "all": dict(label="Whole picture", params=()),
    "luma": dict(label="Brightness band", params=(_p("lo", 0, 1, 0.5), _p("hi", 0, 1, 1.0), _p("soft", 0, 0.5, 0.1),
                                                 _p("invert", 0, 1, 0, kind="bool"))),
    "hue": dict(label="Colour band", params=(_p("center", 0, 1, 0.8, wrap=True), _p("width", 0.01, 0.5, 0.1), _p("soft", 0, 0.5, 0.05),
                                            _p("min_saturation", 0, 1, 0.2), _p("invert", 0, 1, 0, kind="bool"))),
    "radial": dict(label="Ring or disc", params=(_p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0), _p("radius", 0, 2, 0.5),
                                                _p("width", 0, 2, 2.0), _p("soft", 0, 1, 0.1), _p("invert", 0, 1, 0, kind="bool"))),
    "band": dict(label="Stripe", params=(_p("position", -1, 1, 0.0), _p("width", 0, 2, 0.5), _p("angle", 0, 1, 0.0, wrap=True),
                                        _p("soft", 0, 1, 0.1), _p("invert", 0, 1, 0, kind="bool"))),
    "matte": dict(label="Matte from a clip or layer", params=(_p("source_layer", -1, 63, -1, kind="int"), _p("gain", 0, 8, 1.0),
                                                             _p("invert", 0, 1, 0, kind="bool"))),
    # the clip's depth map (sidecar control_maps.depth): 1 = near, 0 = far. Selects depths between far and near.
    "depth": dict(label="Depth slice", params=(_p("near", 0, 1, 1.0), _p("far", 0, 1, 0.5), _p("soft", 0, 0.5, 0.05),
                                              _p("invert", 0, 1, 0, kind="bool"))),
}

# Generators: pictures made on the GPU with no file, played from a grid cell like a clip. A slot holds one with the
# clip id "gen:<name>"; its controls are clip/<d>/<l>/<c>/gen/<control>. `speed` is cycles per 4 beats (negative runs
# the other way); colours are r, g, b in 0..1. `spectrum` draws the sound analyser's eight bands and level.
GEN_PREFIX = "gen:"
_RGB = lambda r, g, b: (_p("r", 0, 1, r), _p("g", 0, 1, g), _p("b", 0, 1, b))            # noqa: E731
_RGB2 = lambda a, b: (tuple(_p(f"{c}1", 0, 1, v) for c, v in zip("rgb", a))               # noqa: E731
                      + tuple(_p(f"{c}2", 0, 1, v) for c, v in zip("rgb", b)))
_SPEED = _p("speed", -8, 8, 1.0)

_SCENE_PARAMS = lambda zoom=1.0, tilt=0.0, spin=0.0, twist=0.35, speed=0.6, detail=0.6, layers=5, color=0.0, kaleido=0, mirror=0, echo=0.25, shockwave=0.0, prism=0.2: (
    _p("zoom", 0.2, 4.0, zoom),
    _p("tilt", -1.0, 1.0, tilt),
    _p("spin", -1.0, 1.0, spin),
    _p("twist", -2.0, 2.0, twist),
    _p("speed", -8.0, 8.0, speed),
    _p("detail", 0.0, 1.0, detail),
    _p("layers", 1, 8, layers, kind="int"),
    _p("color", 0.0, 1.0, color, wrap=True),
    _p("kaleido", 0, 12, kaleido, kind="int"),
    _p("mirror", 0, 3, mirror, kind="int"),
    _p("echo", 0.0, 1.0, echo),
    _p("shockwave", 0.0, 1.0, shockwave),
    _p("prism", 0.0, 1.0, prism),
)
# Text (stage.text, stage.render.textlayer): letters from the slot option `text`; it draws nothing until something is
# typed. `size` is the letters' height as a share of the frame height, `align` 0 left 1 centre 2 right (the lines within the
# block, which sits centred on x, y), `spacing` between letters and `line` between lines in em, `fill` 0 leaves only the
# outline. `anim` 0 none, 1 ticker, 2 scroll up, 3 typewriter, 4 words on the beat, 5 one word at a time, 6 fade in (and out
# with `repeat`); `speed` is the animation's: at 1 the ticker crosses the frame in 16 beats and a word comes on every beat.
_TEXT = (_p("size", 0.02, 1, 0.16), _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0), _p("align", 0, 2, 1, kind="int"),
         _p("spacing", -0.15, 1.5, 0.0), _p("line", 0.6, 3, 1.15), _p("opacity", 0, 1, 1.0)) + _RGB(1.0, 1.0, 1.0) + (
    _p("fill", 0, 1, 1.0), _p("outline", 0, 1, 0.0), _p("outline_r", 0, 1, 0.0), _p("outline_g", 0, 1, 0.0), _p("outline_b", 0, 1, 0.0),
    _p("glow", 0, 1, 0.0), _p("glow_size", 0, 1, 0.5), _p("glow_r", 0, 1, 0.2), _p("glow_g", 0, 1, 0.6), _p("glow_b", 0, 1, 1.0),
    _p("shadow", 0, 1, 0.0), _p("shadow_soft", 0, 1, 0.4), _p("shadow_x", -1, 1, 0.3), _p("shadow_y", -1, 1, -0.4),
    _p("anim", 0, 6, 0, kind="int"), _p("speed", -8, 8, 1.0), _p("repeat", 0, 1, 0, kind="bool"))
def _room_looks():
    """The Room look's kinds as sources (stage.mapping.room_layers): drawn over the mapped picture by the output pass, not by the compositor."""
    from .mapping import room_layers as _over
    from .mapping.room import CONTROLS
    return {"room_" + k: dict(label=_over.LABELS[k], params=tuple(_p(n, lo, hi, d, **(dict(kind="int") if whole else {})) for n, lo, hi, d, whole in _over.controls(k, CONTROLS))) for k in _over.DRAWN}


_FLOW = lambda thickness, stir, settle: _HIT() + (_p("stir", 0, 1, stir), _p("thickness", 0, 1, thickness),                  # noqa: E731
                                                  _p("color", 0, 1, 0.0, wrap=True), _p("settle", 0, 1, settle),
                                                  _p("symmetry", 1, 12, 1, kind="int"))
GENERATORS = {
    "solid": dict(label="Solid colour", params=_RGB(1.0, 0.25, 0.55)),
    "gradient": dict(label="Linear gradient", params=(_p("angle", 0, 1, 0.0, wrap=True), _p("offset", -1, 1, 0.0),
                                                     _p("speed", -8, 8, 0.0)) + _RGB2((0.1, 0.0, 0.4), (1.0, 0.5, 0.1))),
    "radial": dict(label="Radial gradient", params=(_p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0), _p("radius", 0.05, 4, 1.0))
                   + _RGB2((1.0, 0.85, 0.5), (0.05, 0.0, 0.25))),
    "noise": dict(label="Noise", params=(_p("scale", 0.5, 32, 4.0), _p("speed", -8, 8, 0.5), _p("octaves", 1, 6, 4, kind="int"),
                                        _p("kind", 0, 1, 1, kind="int"), _p("contrast", 0, 4, 1.0),
                                        _p("hue", 0, 1, 0.6, wrap=True), _p("saturation", 0, 1, 0.5))),
    "tunnel_lines": dict(label="Tunnel lines", params=(_p("count", 1, 64, 12, kind="int"), _p("width", 0, 1, 0.15), _SPEED,
                                                      _p("twist", -1, 1, 0.0), _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0))
                         + _RGB(0.2, 0.9, 1.0)),
    "rings": dict(label="Rings", params=(_p("count", 1, 64, 10, kind="int"), _p("width", 0, 1, 0.3), _SPEED, _p("x", -1, 1, 0.0),
                                        _p("y", -1, 1, 0.0)) + _RGB(1.0, 0.3, 0.8)),
    # five rings on dark water, each with its own age (0 just started, 1 gone), strength and place from left to right: made to be driven by
    # a player (stage.player play.age1.. play.power1.. play.place1..). `calm` is the slow swell, `lift` the brightness of all of it.
    "ripples": dict(label="Ripples", params=(_p("speed", -8, 8, 0.25), _p("calm", 0, 1, 0.5), _p("width", 0, 1, 0.35), _p("hue", 0, 1, 0.55, wrap=True),
                                            _p("spread", 0, 1, 0.6), _p("lift", 0, 1, 0.0))
                    + tuple(_p(f"{n}{i}", 0, 1, v) for i in range(1, 6) for n, v in (("age", 1.0), ("power", 0.0), ("place", 0.5)))),
    "grid": dict(label="Grid", params=(_p("cells_x", 1, 64, 16, kind="int"), _p("cells_y", 1, 64, 9, kind="int"), _p("width", 0, 1, 0.08),
                                      _p("speed", -8, 8, 0.0)) + _RGB(0.3, 1.0, 0.5)),
    "stripes": dict(label="Stripes and checker", params=(_p("count", 1, 64, 8, kind="int"), _p("angle", 0, 1, 0.0, wrap=True),
                                                        _p("duty", 0.05, 0.95, 0.5), _p("checker", 0, 1, 0, kind="bool"),
                                                        _p("speed", -8, 8, 0.5), _p("soft", 0, 1, 0.05))
                    + _RGB2((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))),
    "starfield": dict(label="Starfield", params=(_p("density", 0, 1, 0.5), _SPEED, _p("size", 0, 1, 0.3), _p("twinkle", 0, 1, 0.3),
                                                _p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0)) + _RGB(1.0, 1.0, 1.0)),
    "spectrum": dict(label="Spectrum and level", params=(_p("mode", 0, 1, 0, kind="int"), _p("gain", 0, 4, 1.0), _p("width", 0, 1, 0.8),
                                                        _p("mirror", 0, 1, 1, kind="bool"), _p("hue_spread", 0, 1, 0.6))
                     + _RGB(0.2, 0.8, 1.0)),
    "ascend_portal": dict(label="Ascend Portal", params=_SCENE_PARAMS(zoom=1.05, tilt=0.0, spin=0.0, twist=0.28, speed=0.55, detail=0.65, layers=6, color=0.08, kaleido=3, mirror=0, echo=0.28, shockwave=0.0, prism=0.22)),
    "glass_torus": dict(label="Glass Torus", params=_SCENE_PARAMS(zoom=1.0, tilt=0.05, spin=0.0, twist=0.45, speed=0.5, detail=0.6, layers=5, color=0.22, kaleido=0, mirror=1, echo=0.18, shockwave=0.0, prism=0.25)),
    "hilbert_torus": dict(label="Hilbert Torus", params=_SCENE_PARAMS(zoom=1.0, tilt=0.1, spin=0.0, twist=0.55, speed=0.45, detail=0.7, layers=5, color=0.35, kaleido=0, mirror=0, echo=0.2, shockwave=0.0, prism=0.2)),
    "twirl_tunnel": dict(label="Twirl Tunnel", params=_SCENE_PARAMS(zoom=1.1, tilt=0.0, spin=0.0, twist=0.85, speed=0.65, detail=0.65, layers=6, color=0.48, kaleido=0, mirror=0, echo=0.3, shockwave=0.0, prism=0.25)),
    "sacred_lotus": dict(label="Sacred Lotus", params=_SCENE_PARAMS(zoom=1.0, tilt=0.0, spin=0.0, twist=0.35, speed=0.4, detail=0.72, layers=6, color=0.14, kaleido=6, mirror=0, echo=0.24, shockwave=0.0, prism=0.2)),
    "hyper_cube": dict(label="Hyper Cube", params=_SCENE_PARAMS(zoom=1.05, tilt=0.2, spin=0.12, twist=0.45, speed=0.5, detail=0.68, layers=5, color=0.56, kaleido=0, mirror=0, echo=0.22, shockwave=0.0, prism=0.28)),
    "plasma_nebula": dict(label="Plasma Nebula", params=_SCENE_PARAMS(zoom=1.0, tilt=0.0, spin=0.05, twist=0.6, speed=0.35, detail=0.75, layers=6, color=0.72, kaleido=0, mirror=0, echo=0.28, shockwave=0.0, prism=0.18)),
    "fractal_temple": dict(label="Fractal Temple", params=_SCENE_PARAMS(zoom=1.1, tilt=0.12, spin=0.0, twist=0.22, speed=0.45, detail=0.7, layers=6, color=0.04, kaleido=0, mirror=1, echo=0.2, shockwave=0.0, prism=0.24)),
    "text": dict(label="Text", params=_TEXT),
    # figures that play with the mapped room (stage.play): the scene itself is the cell's option `figures`
    "room_scene": dict(label="Figures in the room", params=(_p("size", 0.3, 3, 1.0), _p("light", 0, 1, 1.0))),
    **_room_looks(),
    # Live fluids (stage.flow says what each control does; docs/FLOW_SCENES.md has the table). A rise of `hit` is a hit.
    "liquid": dict(label="Liquid", params=_FLOW(thickness=0.6, stir=0.1, settle=0.35)),
    "smoke": dict(label="Smoke", params=_FLOW(thickness=0.6, stir=0.1, settle=0.35)),
}

# Curated factory presets for procedural scenes (name -> list of {id, label, values}). "model" holds the 3D scene looks
# (values of the scene controls and a few looks; they only move models when the cell has a scene).
def _text_preset(id_, label, **values):
    """A text style sets every look and animation control, so one style leaves nothing of the last; the size, the place and the
    alignment stay the operator's."""
    base = {p.name: p.default for p in _TEXT if p.name not in ("size", "x", "y", "align")}
    return dict(id=id_, label=label, values=dict(base, **values))


def _flow_preset(id_, label, **values):
    base = dict(strength=0.7, x=0.0, y=0.0, stir=0.1, thickness=0.6, color=0.0, settle=0.35, symmetry=1)
    return dict(id=id_, label=label, values=dict(base, **values))


GEN_PRESETS = {
    "text": [
        _text_preset("text_title", "Title", shadow=0.7, shadow_soft=0.6, shadow_x=0.0, shadow_y=-0.2),
        _text_preset("text_outline", "Outline", outline=0.35, shadow=0.5, shadow_soft=0.5),
        _text_preset("text_hollow", "Hollow", fill=0.0, outline=0.22, outline_r=1.0, outline_g=1.0, outline_b=1.0),
        _text_preset("text_glow", "Glow", glow=0.85, glow_size=0.7, glow_r=0.15, glow_g=0.55, glow_b=1.0),
        _text_preset("text_ticker", "Ticker", anim=1, outline=0.25),
        _text_preset("text_credits", "Credits", anim=2, line=1.4, shadow=0.6),
        _text_preset("text_typewriter", "Typewriter", anim=3, shadow=0.6),
        _text_preset("text_words", "Words on the beat", anim=4, repeat=1, shadow=0.7, shadow_soft=0.6),
        _text_preset("text_one_word", "One word a beat", anim=5, outline=0.3),
        _text_preset("text_fade", "Fade in", anim=6, shadow=0.6),
    ],
    "model": [
        dict(id="scene_drift_through", label="Drift through", values=dict(scene_bounce=0.0, scene_drift=0.3, scene_kick=0.4,
                                                                          scene_phase=0.0, scene_glow=0.0)),
        dict(id="scene_phase_in_turn", label="Phase in turn", values=dict(scene_bounce=0.0, scene_drift=0.25, scene_kick=0.3,
                                                                          scene_phase=1.0, scene_glow=0.0)),
        dict(id="scene_crossing_light", label="Crossing light", values=dict(scene_bounce=0.0, scene_drift=0.35, scene_kick=0.4,
                                                                            scene_phase=0.0, scene_glow=0.7, glow=0.4)),
        dict(id="scene_ghosts", label="Ghosts", values=dict(scene_bounce=0.0, scene_drift=0.3, scene_kick=0.3, scene_phase=0.6,
                                                            scene_glow=0.5, xray=0.4)),
        dict(id="scene_kick_scatter", label="Kick scatter", values=dict(scene_bounce=0.0, scene_drift=0.15, scene_kick=1.0,
                                                                        scene_phase=0.0)),
        dict(id="scene_sometimes_bump", label="Sometimes bump", values=dict(scene_bounce=0.3, scene_drift=0.4, scene_kick=0.5,
                                                                            scene_phase=0.0)),
        dict(id="scene_bumper_cars", label="Bumper cars", values=dict(scene_bounce=1.0, scene_drift=0.5, scene_kick=0.6,
                                                                      scene_phase=0.0)),
        # one-tap close flights (a single model, object mode): the camera glides to each (`glide`), so tapping from one
        # to another is a smooth move; "Fly back out" is the way home
        dict(id="flight_low_pass", label="Fly low over it", values=dict(fly=0, close=0.92, graze=0.6, cruise=0.5, aim_x=0.0,
                                                                        aim_y=0.0, orbit=0.0, glide=0.6, speed=0.0, wobble=0.0)),
        dict(id="flight_orbit", label="Orbit close", values=dict(fly=0, close=0.75, graze=0.3, cruise=0.0, aim_x=0.0, aim_y=0.0,
                                                                 orbit=0.0, glide=0.6, speed=0.25, wobble=0.0)),
        dict(id="flight_skim_round", label="Skim round and over", values=dict(fly=0, close=0.95, graze=0.75, cruise=0.3, aim_x=0.0,
                                                                              aim_y=0.0, orbit=0.0, glide=0.6, speed=0.12, wobble=0.0)),
        # one-tap moves inside a fly-through: each glides (`fly_glide`) and leaves the speed and the axis alone
        dict(id="fly_wall_left", label="Fly: along the left wall", values=dict(fly=1, fly_glide=0.7, reach=1.0, lane_x=-1.0, lane_y=0.0,
                                                                              look_x=0.25, look_y=0.0, roll=0.0)),
        dict(id="fly_wall_right", label="Fly: along the right wall", values=dict(fly=1, fly_glide=0.7, reach=1.0, lane_x=1.0, lane_y=0.0,
                                                                                look_x=-0.25, look_y=0.0, roll=0.0)),
        dict(id="fly_floor", label="Fly: low over the floor", values=dict(fly=1, fly_glide=0.7, reach=1.0, lane_x=0.0, lane_y=-1.0,
                                                                         look_x=0.0, look_y=-0.2, roll=0.0)),
        dict(id="fly_side_left", label="Fly: into the left side", values=dict(fly=1, fly_glide=0.8, reach=2.5, lane_x=-1.0, lane_y=0.0,
                                                                             look_x=-0.6, look_y=0.0, roll=0.0)),
        dict(id="fly_side_right", label="Fly: into the right side", values=dict(fly=1, fly_glide=0.8, reach=2.5, lane_x=1.0, lane_y=0.0,
                                                                               look_x=0.6, look_y=0.0, roll=0.0)),
        dict(id="fly_middle", label="Fly: back to the middle", values=dict(fly=1, fly_glide=0.7, reach=1.0, lane_x=0.0, lane_y=0.0,
                                                                          look_x=0.0, look_y=0.0, roll=0.0)),
        dict(id="flight_home", label="Fly back out", values=dict(fly=0, close=0.0, graze=0.0, cruise=0.0, aim_x=0.0, aim_y=0.0,
                                                                 orbit=0.0, glide=0.6, speed=0.25)),
        # 3D morphs (they move a model only when the cell has a morph chain, the Morph row): each travels round the chain
        # by itself; "Morph: hold" stops on the form it is nearest
        dict(id="morph_reform", label="Morph: re-form", values=dict(morph_mode=0, morph_speed=1.0, morph_snap=0.7, morph_flow=0.5,
                                                                    morph_lines=0.6, morph_color=0.4, morph_dive=0.3)),
        dict(id="morph_melt", label="Morph: melt", values=dict(morph_mode=1, morph_speed=0.5, morph_snap=0.4, morph_flow=0.9,
                                                               morph_lines=0.3, morph_color=0.5, morph_dive=0.2)),
        dict(id="morph_unfold", label="Morph: unfold", values=dict(morph_mode=2, morph_speed=1.0, morph_snap=0.6, morph_flow=0.6,
                                                                   morph_lines=0.8, morph_color=0.4, morph_dive=0.3)),
        dict(id="morph_evert", label="Morph: evert", values=dict(morph_mode=3, morph_speed=1.0, morph_snap=0.5, morph_flow=0.6,
                                                                 morph_lines=0.5, morph_color=0.6, morph_dive=0.6)),
        dict(id="morph_hold", label="Morph: hold", values=dict(morph_speed=0.0, morph_snap=1.0)),
        # the perception family (DESIGN.md "Perception morphs"; appended): slower, so each trick can be read
        dict(id="morph_hollow", label="Morph: hollow flip", values=dict(morph_mode=4, morph_speed=0.5, morph_snap=0.7, morph_flow=0.8,
                                                                        morph_lines=0.3, morph_color=0.2, morph_dive=0.2)),
        dict(id="morph_flat", label="Morph: flatten", values=dict(morph_mode=5, morph_speed=0.5, morph_snap=0.6, morph_flow=0.4,
                                                                  morph_lines=1.0, morph_color=0.3, morph_dive=0.0)),
        dict(id="morph_pivot", label="Morph: pivot", values=dict(morph_mode=6, morph_speed=0.5, morph_snap=0.7, morph_flow=0.3,
                                                                 morph_lines=0.4, morph_color=0.2, morph_dive=0.0)),
        dict(id="morph_mercury", label="Morph: mercury", values=dict(morph_mode=9, morph_speed=0.5, morph_snap=0.8, morph_flow=0.6,
                                                                    morph_fluid=0.7, morph_chrome=0.85, morph_lines=0.0, morph_color=0.1)),
        dict(id="morph_smoke", label="Morph: smoke", values=dict(morph_mode=8, morph_speed=0.5, morph_snap=0.5, morph_fluid=0.7,
                                                                morph_lines=0.0, morph_color=0.2)),
        dict(id="morph_nest", label="Morph: nested", values=dict(morph_mode=7, morph_speed=0.5, morph_snap=0.6, morph_flow=0.5,
                                                                 morph_lines=0.0, morph_color=0.2, morph_dive=0.0)),
    ],
    # Every one sets the whole look and leaves the playing controls (hit, where, stream) to whoever plays.
    "liquid": [
        _flow_preset("liquid_marble", "Marbled ink"),
        _flow_preset("liquid_mandala", "Liquid mandala", symmetry=6, strength=0.6),
        _flow_preset("liquid_lotus", "Twelve-petal lotus", symmetry=12, strength=0.55, thickness=0.75, color=0.86),
        _flow_preset("liquid_chrome", "Heavy chrome", thickness=1.0, stir=0.08, settle=0.5, color=0.55),
        _flow_preset("liquid_storm", "Oil in a storm", stir=0.7, settle=0.15, strength=0.9, thickness=0.45),
    ],
    "smoke": [
        _flow_preset("smoke_neon", "Neon smoke"),
        _flow_preset("smoke_incense", "Incense", thickness=0.4, stir=0.1, settle=0.2, strength=0.45),
        _flow_preset("smoke_mandala", "Smoke mandala", symmetry=8, strength=0.45),
        _flow_preset("smoke_nebula", "Nebula", thickness=0.9, stir=0.45, settle=0.15, color=0.12),
        _flow_preset("smoke_ember", "Embers", color=0.62, strength=0.8, thickness=0.7),
    ],
    "ascend_portal": [
        dict(id="ascend_default", label="Ascend Portal", values=dict(zoom=1.05, tilt=0.0, spin=0.0, twist=0.28, speed=0.55, detail=0.65, layers=6, color=0.08, kaleido=3, mirror=0, echo=0.28, shockwave=0.0, prism=0.22)),
        dict(id="crystal_spire", label="Crystal Spire", values=dict(zoom=1.45, tilt=0.22, spin=0.15, twist=0.65, speed=0.75, detail=0.85, layers=7, color=0.52, kaleido=6, mirror=0, echo=0.4, shockwave=0.12, prism=0.35)),
        dict(id="solar_mandala", label="Solar Mandala", values=dict(zoom=0.85, tilt=-0.1, spin=-0.2, twist=0.15, speed=0.4, detail=0.75, layers=8, color=0.02, kaleido=8, mirror=3, echo=0.32, shockwave=0.05, prism=0.18)),
        dict(id="deep_vortex", label="Deep Vortex", values=dict(zoom=1.8, tilt=0.35, spin=0.3, twist=1.25, speed=1.1, detail=0.55, layers=5, color=0.78, kaleido=5, mirror=0, echo=0.5, shockwave=0.2, prism=0.42)),
    ],
    "glass_torus": [
        dict(id="glass_default", label="Glass Torus", values=dict(zoom=1.0, tilt=0.05, spin=0.0, twist=0.45, speed=0.5, detail=0.6, layers=5, color=0.22, kaleido=0, mirror=1, echo=0.18, shockwave=0.0, prism=0.25)),
        dict(id="prismatic_lattice", label="Prismatic Lattice", values=dict(zoom=1.25, tilt=-0.18, spin=0.2, twist=0.9, speed=0.65, detail=0.82, layers=6, color=0.62, kaleido=0, mirror=3, echo=0.28, shockwave=0.08, prism=0.55)),
        dict(id="bioluminescent", label="Bioluminescent", values=dict(zoom=0.9, tilt=0.25, spin=-0.15, twist=0.3, speed=0.35, detail=0.5, layers=5, color=0.36, kaleido=4, mirror=1, echo=0.35, shockwave=0.0, prism=0.15)),
        dict(id="twin_vortex", label="Twin Vortex", values=dict(zoom=1.4, tilt=0.0, spin=0.0, twist=1.35, speed=0.9, detail=0.72, layers=7, color=0.88, kaleido=0, mirror=1, echo=0.22, shockwave=0.15, prism=0.4)),
    ],
    "hilbert_torus": [
        dict(id="hilbert_1", label="Hilbert 1", values=dict(zoom=1.0, tilt=0.1, spin=0.0, twist=0.55, speed=0.45, detail=0.7, layers=5, color=0.35, kaleido=0, mirror=0, echo=0.2, shockwave=0.0, prism=0.2)),
        dict(id="diving_in", label="Diving In", values=dict(zoom=1.55, tilt=0.3, spin=0.18, twist=1.1, speed=0.95, detail=0.78, layers=6, color=0.18, kaleido=0, mirror=0, echo=0.35, shockwave=0.1, prism=0.32)),
        dict(id="bit_crunch", label="Bit Crunch", values=dict(zoom=1.15, tilt=-0.22, spin=-0.12, twist=0.25, speed=0.6, detail=0.95, layers=4, color=0.58, kaleido=4, mirror=1, echo=0.12, shockwave=0.18, prism=0.45)),
        dict(id="simply_lost", label="Simply Lost", values=dict(zoom=0.82, tilt=0.42, spin=0.35, twist=0.75, speed=0.3, detail=0.55, layers=6, color=0.74, kaleido=0, mirror=2, echo=0.42, shockwave=0.0, prism=0.22)),
        dict(id="chaotic_sym", label="Chaotic Sym", values=dict(zoom=1.3, tilt=-0.15, spin=0.5, twist=1.45, speed=0.85, detail=0.88, layers=7, color=0.06, kaleido=6, mirror=3, echo=0.38, shockwave=0.22, prism=0.48)),
    ],
    "twirl_tunnel": [
        dict(id="twirl_default", label="Twirl Tunnel", values=dict(zoom=1.1, tilt=0.0, spin=0.0, twist=0.85, speed=0.65, detail=0.65, layers=6, color=0.48, kaleido=0, mirror=0, echo=0.3, shockwave=0.0, prism=0.25)),
        dict(id="neon_vortex", label="Neon Vortex", values=dict(zoom=1.4, tilt=0.2, spin=0.25, twist=1.4, speed=1.0, detail=0.82, layers=7, color=0.15, kaleido=0, mirror=0, echo=0.42, shockwave=0.14, prism=0.45)),
        dict(id="warp_drive", label="Warp Drive", values=dict(zoom=1.85, tilt=-0.15, spin=-0.3, twist=0.45, speed=1.6, detail=0.7, layers=8, color=0.62, kaleido=3, mirror=0, echo=0.55, shockwave=0.25, prism=0.5)),
        dict(id="hypnotic_spiral", label="Hypnotic Spiral", values=dict(zoom=0.9, tilt=0.08, spin=0.1, twist=1.75, speed=0.4, detail=0.9, layers=5, color=0.82, kaleido=4, mirror=1, echo=0.25, shockwave=0.0, prism=0.2)),
    ],
    "sacred_lotus": [
        dict(id="lotus_bloom", label="Lotus Bloom", values=dict(zoom=1.0, tilt=0.0, spin=0.0, twist=0.35, speed=0.4, detail=0.72, layers=6, color=0.14, kaleido=6, mirror=0, echo=0.24, shockwave=0.0, prism=0.2)),
        dict(id="golden_mandala", label="Golden Mandala", values=dict(zoom=1.25, tilt=0.0, spin=0.12, twist=0.15, speed=0.3, detail=0.88, layers=8, color=0.02, kaleido=8, mirror=3, echo=0.2, shockwave=0.06, prism=0.16)),
        dict(id="indigo_chakra", label="Indigo Chakra", values=dict(zoom=0.92, tilt=0.18, spin=-0.18, twist=0.85, speed=0.55, detail=0.65, layers=6, color=0.64, kaleido=5, mirror=0, echo=0.38, shockwave=0.12, prism=0.35)),
        dict(id="astral_blossom", label="Astral Blossom", values=dict(zoom=1.5, tilt=-0.12, spin=0.24, twist=1.1, speed=0.75, detail=0.92, layers=7, color=0.86, kaleido=12, mirror=0, echo=0.32, shockwave=0.15, prism=0.42)),
    ],
    "hyper_cube": [
        dict(id="tesseract", label="Tesseract", values=dict(zoom=1.05, tilt=0.2, spin=0.12, twist=0.45, speed=0.5, detail=0.68, layers=5, color=0.56, kaleido=0, mirror=0, echo=0.22, shockwave=0.0, prism=0.28)),
        dict(id="cyber_vault", label="Cyber Vault", values=dict(zoom=1.45, tilt=-0.25, spin=0.35, twist=0.95, speed=0.85, detail=0.85, layers=7, color=0.38, kaleido=4, mirror=1, echo=0.35, shockwave=0.14, prism=0.46)),
        dict(id="quantum_cage", label="Quantum Cage", values=dict(zoom=0.85, tilt=0.4, spin=-0.2, twist=0.2, speed=0.35, detail=0.92, layers=6, color=0.08, kaleido=0, mirror=3, echo=0.18, shockwave=0.08, prism=0.2)),
        dict(id="singularity", label="Singularity", values=dict(zoom=1.8, tilt=0.0, spin=0.5, twist=1.55, speed=1.1, detail=0.6, layers=8, color=0.82, kaleido=6, mirror=0, echo=0.48, shockwave=0.22, prism=0.55)),
    ],
    "plasma_nebula": [
        dict(id="cosmic_veil", label="Cosmic Veil", values=dict(zoom=1.0, tilt=0.0, spin=0.05, twist=0.6, speed=0.35, detail=0.75, layers=6, color=0.72, kaleido=0, mirror=0, echo=0.28, shockwave=0.0, prism=0.18)),
        dict(id="aurora_drift", label="Aurora Drift", values=dict(zoom=1.3, tilt=0.15, spin=-0.1, twist=0.35, speed=0.45, detail=0.85, layers=7, color=0.32, kaleido=0, mirror=1, echo=0.34, shockwave=0.05, prism=0.25)),
        dict(id="solar_flare", label="Solar Flare", values=dict(zoom=0.9, tilt=-0.2, spin=0.18, twist=1.15, speed=0.75, detail=0.68, layers=6, color=0.04, kaleido=3, mirror=0, echo=0.4, shockwave=0.18, prism=0.38)),
        dict(id="deep_abyss", label="Deep Abyss", values=dict(zoom=1.6, tilt=0.25, spin=0.08, twist=0.9, speed=0.28, detail=0.92, layers=8, color=0.55, kaleido=4, mirror=2, echo=0.45, shockwave=0.0, prism=0.3)),
    ],
    "fractal_temple": [
        dict(id="sacred_hall", label="Sacred Hall", values=dict(zoom=1.1, tilt=0.12, spin=0.0, twist=0.22, speed=0.45, detail=0.7, layers=6, color=0.04, kaleido=0, mirror=1, echo=0.2, shockwave=0.0, prism=0.24)),
        dict(id="emerald_sanctum", label="Emerald Sanctum", values=dict(zoom=1.45, tilt=-0.15, spin=0.1, twist=0.55, speed=0.6, detail=0.86, layers=7, color=0.36, kaleido=0, mirror=3, echo=0.3, shockwave=0.1, prism=0.32)),
        dict(id="obsidian_arch", label="Obsidian Arch", values=dict(zoom=0.95, tilt=0.32, spin=-0.08, twist=0.12, speed=0.35, detail=0.78, layers=8, color=0.76, kaleido=4, mirror=1, echo=0.26, shockwave=0.06, prism=0.4)),
        dict(id="astral_cathedral", label="Astral Cathedral", values=dict(zoom=1.65, tilt=0.0, spin=0.2, twist=0.95, speed=0.85, detail=0.92, layers=8, color=0.16, kaleido=6, mirror=1, echo=0.38, shockwave=0.16, prism=0.48)),
    ],
}


# A 3D model clip (clip id "model:<name>", a .glb in the library's models folder: stage/meshes.py) has a bank of
# controls like a generator's, at the same paths (clip/<d>/<l>/<c>/gen/<control>), under the bank name "model".
# `speed` is turns per 4 beats about the model's upright axis; `tilt` leans it towards you (1 is a quarter turn);
# `wobble` rocks it with the beat; `size` 1 fits the model's bounding sphere to the frame height. The picture is the
# lit surface (`fill`), its outline and creases (`edges`, `width` in pixels) and a glow on its rim (`rim`), coloured
# by `hue` and `saturation`, or by the direction each face looks (`rainbow`), or by its own materials (`own_colors`, which also shows an embedded photo texture such as a museum scan's).
# Everything around the model is transparent.
MODEL_PREFIX = "model:"
MODEL_BANK = "model"
MODEL = dict(label="3D model", params=(
    _p("speed", -8, 8, 0.25), _p("tilt", -1, 1, 0.15), _p("wobble", 0, 1, 0.0), _p("size", 0.1, 3, 0.85),
    _p("fill", 0, 1, 0.8), _p("edges", 0, 1, 0.7), _p("width", 0.5, 6, 1.5), _p("rim", 0, 1, 0.5),
    _p("hue", 0, 1, 0.55, wrap=True), _p("saturation", 0, 1, 0.6), _p("rainbow", 0, 1, 0.0),
    _p("own_colors", 0, 1, 0, kind="bool"),
    # Looks only the 3D pass can make (all off by default). Shape: `explode` throws the faces apart, tumbling (drive it
    # with the bass and they fall back as it decays); `shrink` pulls each face towards its middle, leaving gaps;
    # `twist` turns the top against the bottom (1 is half a turn each way); `ripple` sends a bulge up the model, one
    # wave every two beats; `copies` stands that many of the model round its upright axis, `spread` their distance from
    # it (0: turned into each other, a star). Light: `xray` draws the model see-through, brightest where a surface
    # turns away; `echo` sends see-through shells of it outwards, one a beat; `glow` is a bloom of the lines, rim,
    # shells and bands (not of the whole picture, like the glow effect); `iridescence` colours the surface by the
    # angle it is seen at, like oil on water; `scan` draws bands of equal distance that travel towards the viewer.
    _p("explode", 0, 1, 0.0), _p("shrink", 0, 1, 0.0), _p("twist", -1, 1, 0.0), _p("ripple", 0, 1, 0.0),
    _p("copies", 1, 12, 1, kind="int"), _p("spread", 0, 2, 0.0), _p("xray", 0, 1, 0.0), _p("echo", 0, 1, 0.0),
    _p("glow", 0, 1, 0.0), _p("iridescence", 0, 1, 0.0), _p("scan", 0, 1, 0.0),
    # Skins: a library clip wrapped onto the surface (the draw's `skin`, see DESIGN.md). `skin` is how much it
    # replaces the hue colour; `mapping` 0 box (three flat projections, blended), 1 sphere, 2 cylinder about the upright
    # axis, 3 the file's own texture coordinates (box when it has none), 4 face by face (stage.faces: what the Mapping view's
    # Object card says each face shows); `skin_scale` repeats it; `skin_scroll` slides
    # it along the mapping, cycles per 4 beats.
    _p("skin", 0, 1, 1.0), _p("mapping", 0, 4, 0, kind="int"), _p("skin_scale", 0.25, 8, 1.0),
    _p("skin_scroll", -4, 4, 0.0),
    # Fly-through (DESIGN.md "Fly-through"): with `fly` on the camera is inside the model and flies along it, the model
    # repeated end to end without end. `fly_speed` is model lengths per 4 beats (negative flies backwards); `axis` is
    # the way it flies in the model's own space (0 Z, 1 X, 2 Y: up a shaft); `lane_x` / `lane_y` put the camera across
    # the section (a fraction of its half width); `look_x` / `look_y` steer (60 degrees at 1); `roll` banks (180 degrees
    # at 1); `speed` does nothing (the barrel roll is `roll`), `wobble` sways the lane with the beat; `fov` 35 to 110 degrees; `fog` fades
    # the far repeats into the layer below (0 sees far, 1 only close by); `gap` is space between repeats, as a fraction
    # of the segment. `tilt`, `size`, `rim`, `turn` and the shells (`xray`, `echo`) do nothing in fly mode.
    _p("fly", 0, 1, 0, kind="bool"), _p("fly_speed", -8, 8, 1.0), _p("axis", 0, 2, 0, kind="int"),
    _p("lane_x", -1, 1, 0.0), _p("lane_y", -1, 1, 0.0), _p("look_x", -1, 1, 0.0), _p("look_y", -1, 1, 0.0),
    _p("roll", -1, 1, 0.0), _p("fov", 0, 1, 0.5), _p("fog", 0, 1, 0.5), _p("gap", 0, 1, 0.0),
    # Facing the object by hand (object mode only; the bank is append-only, so `turn` comes last): `turn` is the
    # heading about the upright axis, -1..1 = -180..180 degrees (wraps), added to the spin (with `speed` 0 it holds the
    # object at that heading); `roll` (above) banks the object about the view axis, 180 degrees at 1, clockwise. The
    # order is heading, then `tilt`, then `roll`, so tilt and roll are screen-relative. In fly mode `turn` does nothing.
    _p("turn", -1, 1, 0.0, wrap=True),
    # 3D scenes (DESIGN.md "3D scenes", 2026-12-13): with the slot option `scene` (up to three more models) the models
    # share one 3D space, as spheres that drift (`scene_drift`, up to a frame half height per beat), bounce off the frame's
    # walls, pass through each other or bounce off each other (`scene_bounce`: the share of meetings that bounce, chosen
    # per meeting from the seed; 0, the default, always passes through) and are pushed by each kick (`scene_kick`). They
    # do nothing without a scene. Appended after `turn` (the bank is append-only).
    _p("scene_bounce", 0, 1, 0.0), _p("scene_kick", 0, 1, 0.5), _p("scene_drift", 0, 1, 0.3),
    # `scene_glow` (off by default): a line of light where two members' surfaces cross (each member's depth drawn again
    # at half size; costs about 1.5 ms of GPU at four museum scans, nothing when off).
    _p("scene_glow", 0, 1, 0.0),
    # `scene_phase` (off by default): the members dissolve and come back in turn, one every 8 beats / members (a function
    # of the beat, so it loops in 8 beats); how far each goes. Drive it (sound, LFO, MIDI) to phase them with the music.
    _p("scene_phase", 0, 1, 0.0),
    # Close flight (object mode; appended last, the bank is append-only): `aim_x` / `aim_y` put a spot of the model in the middle
    # (its radius at 1) and `close` brings the camera from its usual place down to just above the surface under it.
    # `graze` lays the view over about that spot, so the camera looks up the picture along the surface (a low flight
    # when `aim_y` rises or the model turns under it). `glide` is the time those four and `orbit` take to follow their controls
    # (0 at once, 1 three seconds to cover 90 %), eased in and out, so a knob, a step or a preset is a smooth move; the
    # camera also banks into a sideways move. `cruise` flies on by itself: the model pitches under the camera, once
    # round in 32 beats at 1 (negative backwards); back at 0 the model glides upright again.
    _p("close", 0, 1, 0.0), _p("aim_x", -1, 1, 0.0), _p("aim_y", -1, 1, 0.0), _p("graze", 0, 1, 0.0),
    # `orbit` carries the camera round the aimed spot (-1..1 = -180..180 degrees, wraps): the model turns about the
    # upright line through that spot, not through its own middle (`turn` and `speed` do that), so the spot stays put.
    _p("glide", 0, 1, 0.4), _p("cruise", -4, 4, 0.0), _p("orbit", -1, 1, 0.0, wrap=True),
    # `projector` (appended after `orbit`, the bank is append-only): the camera stands where the real projector does, from the
    # pose calibrated for this model on the output (Mapping view, Object; stage.mapping.objects), so the picture lands
    # on the real object. The camera's own controls and the clip's placement then do nothing. Without a saved pose
    # the model is drawn as usual.
    _p("projector", 0, 1, 0, kind="bool"),
    # Exploring inside a fly-through (appended after `projector`; all three change nothing at their
    # defaults). `fly_glide` is the time the camera takes to follow `lane_x`, `lane_y`, `look_x`, `look_y`, `roll`, `fov`,
    # `along`, `reach` and `fly_speed` (0 at once, as before; 1 three seconds to cover 90 %), eased in and out; it also
    # banks into a sideways move. `reach` is how far lane +-1 goes, in corridor half widths: 1 stays in the clear
    # corridor, more takes the camera out of it, into a side chamber or close along a far wall; it stops a little
    # short of any surface in the way (meshes.occupancy), and gives way to one that comes up as it flies. `along` moves the camera that fraction of a segment further on, on
    # top of the distance flown: with `fly_speed` 0 it is the place in the segment, to stop at a detail (it wraps).
    _p("fly_glide", 0, 1, 0.0), _p("reach", 1, 4, 1.0), _p("along", 0, 1, 0.0, wrap=True),
    # `skin_gain` (appended last; 1 changes nothing): the skin's brightness before it is lit. A dark loop on the walls of
    # a fly-through leaves them near black; turn this up (and `edges`, `glow`) rather than choosing another loop.
    _p("skin_gain", 0, 4, 1.0),
    # `skin_floor` (0 changes nothing): the surface is never darker than this share of the model's own colour, so the
    # black parts of a loop leave the shapes in their colours instead of holes. It only lifts: a bright skin is as it was.
    _p("skin_floor", 0, 1, 0.0),
    # 3D morphs (DESIGN.md "3D morphs", stage/morph.py; appended last, the bank is append-only). They do nothing unless
    # the cell has a morph chain (the slot option `morph`, up to four more models) or a morph transition is running.
    # `morph` is where along the chain the form is: 0 the cell's own model, then each model in turn, and at 1 back to
    # its own (it wraps, so a saw LFO goes round for ever); `morph_speed` travels by itself, forms per 4 beats.
    # `morph_mode` 0 reform (every contour bends across), 1 melt (it sags and flows from the top down, then sets),
    # 2 unfold (the change sweeps round the upright axis), 3 evert (the middle opens and the next form grows inside);
    # 4 to 7 are the perception family (stage.morph.percept_plan): 4 hollow (the relief turns inside out), 5 flat (it sinks
    # into a sheet of contour lines and rises as the next), 6 pivot (one solid, two outlines, a quarter turn), 7 nest (it
    # is made of small copies of the next; the view goes into one).
    # `morph_snap` is the timing: 0 even, 1 holds each form, rushes through the change, runs a little past and locks.
    # `morph_flow` how liquid it is on the way; `morph_lines` the glowing lines that run where the form is changing;
    # `morph_color` how far the colour drifts during a change; `morph_dive` how far the view moves in during a change;
    # `morph_wave` slow large waves from the bass; `morph_shiver` a fine tremble of the surface from the highs.
    _p("morph", 0, 1, 0.0, wrap=True), _p("morph_speed", -4, 4, 0.0), _p("morph_mode", 0, 9, 0, kind="int"),
    _p("morph_snap", 0, 1, 0.6), _p("morph_flow", 0, 1, 0.5), _p("morph_lines", 0, 1, 0.6), _p("morph_color", 0, 1, 0.4),
    _p("morph_dive", 0, 1, 0.3), _p("morph_wave", 0, 1, 0.5), _p("morph_shiver", 0, 1, 0.3),
    # the fluid styles (appended 2026-12-14; morph_mode 8 smoke, 9 mercury): `morph_fluid` how fluid (smoke: how far the
    # air currents carry the wisps; mercury: how wide the liquid joins, how big the drops); `morph_chrome` a bright
    # mirror finish over the colour or the skin, in any field mode (0: none, as before)
    _p("morph_fluid", 0, 1, 0.6), _p("morph_chrome", 0, 1, 0),
    # anchors (appended 2026-12-15; stage.anchors): 1 lines the next model's three anchors (two eyes and a mouth) up with
    # this one's during a change, when both models have them; 0 never (each model in its own pose, as before)
    _p("morph_anchor", 0, 1, 1, kind="int"),
    # a model on its real object (appended 2026-12-22, all off by default; DESIGN.md "3D shapes and their faces"): `unlit` takes the
    # drawn light and shade away (the real object has its own); `even_light` dims what faces the projector straight on, so that
    # slanted and further faces look as bright. Lights that know the shape: `edge_glow` a soft light along the edges, inside the
    # faces, swelling over two beats; `sweep` a band of light that crosses the model in eight beats; `face_beat` one face at a time
    # comes up, a new one every two beats, while the others stand back a little.
    _p("unlit", 0, 1, 0.0), _p("even_light", 0, 1, 0.0), _p("edge_glow", 0, 1, 0.0), _p("sweep", 0, 1, 0.0), _p("face_beat", 0, 1, 0.0),
    # `inset` (only with `projector` and a calibrated pose; else it does nothing): the picture ends this many projector pixels inside
    # the object's outline, fading in over two more, so that a calibration a pixel off does not draw a line on the wall behind. Only the
    # outline against nothing: edges between faces, and one part of the object in front of another, are left whole.
    _p("inset", 0, 8, 2.0)))
GEN_SPECS = {**GENERATORS, MODEL_BANK: MODEL}       # every bank a slot's gen/ controls can come from

# ISF shaders (stage.isf) from the library's isf folder join the two registries under names that start with "isf_". The
# dicts are replaced whole, never changed in place: other threads iterate over them.
ISF_PREFIX = "isf_"
_BUILT_IN = (EFFECTS, GENERATORS)
_ISF_NAME = re.compile(r"isf_[a-z0-9_]{1,60}\Z")


def is_isf(name):
    """An ISF shader's name, whether or not its file is here now (a show may use one that has been taken away)."""
    return isinstance(name, str) and _ISF_NAME.match(name) is not None


def is_isf_clip(clip_id):
    return isinstance(clip_id, str) and clip_id.startswith(GEN_PREFIX) and is_isf(clip_id[len(GEN_PREFIX):])


def set_isf(effects, generators):
    """Offer these ISF entries ({name: entry}) besides the built-in ones, in place of the ones offered before."""
    global EFFECTS, GENERATORS, GEN_SPECS
    EFFECTS = {**_BUILT_IN[0], **effects}
    GENERATORS = {**_BUILT_IN[1], **generators}
    GEN_SPECS = {**GENERATORS, MODEL_BANK: MODEL}


def gen_name(clip_id):
    """"gen:noise" -> "noise", "model:<name>" -> "model" (its bank in GEN_SPECS); None for anything else."""
    if isinstance(clip_id, str) and clip_id.startswith(GEN_PREFIX) and clip_id[len(GEN_PREFIX):] in GENERATORS:
        return clip_id[len(GEN_PREFIX):]
    if isinstance(clip_id, str) and clip_id.startswith(MODEL_PREFIX):
        from .meshes import model_name
        return MODEL_BANK if model_name(clip_id) is not None else None
    return None


def gen_clip(name):
    """The clip dict a slot holds for a generator (what slot_from_generator puts into slot_set)."""
    if name not in GENERATORS:
        raise ValueError(f"unknown generator {name!r}")
    return dict(id=GEN_PREFIX + name, name=GENERATORS[name]["label"], beats=4, frames=1, fps=60)


# Motions: how a clip travels through the picture (see DESIGN.md, "Floaters"). Names and controls only; the
# compositor draws `count` instances of the clip from the plan's motion {kind, values, phase}. `speed` is cycles per
# 4 beats at 1 and may be negative to run the other way. Every number is a control, so any of them can be driven.
def _motion(label, *params):
    return dict(label=label, params=params)


_COMMON = (_p("speed", -8, 8, 1.0),)
_TAIL = (_p("size", 0.05, 2, 0.4), _p("spin", -2, 2, 0.0), _p("seed", 0, 9999, 0, kind="int"))
_VANISH = (_p("x", -1, 1, 0.0), _p("y", -1, 1, 0.0), _p("spread", 0, 2, 0.5))
_FADES = (_p("far_fade", 0, 1, 0.3), _p("near_fade", 0, 1, 0.3))

MOTIONS = {
    "none": _motion("Fills the frame"),
    "pass": _motion("Pass across", _p("angle", 0, 1, 0.0, wrap=True), *_COMMON, _p("count", 1, 32, 1, kind="int"),
                    _p("spread", 0, 1, 0.3), *_TAIL[:1], _p("bob", 0, 1, 0.0), *_TAIL[1:]),
    "approach": _motion("Approach the viewer", *_COMMON, _p("count", 1, 32, 6, kind="int"), *_VANISH, *_TAIL[:2],
                        *_FADES, *_TAIL[2:]),
    "recede": _motion("Recede into the distance", *_COMMON, _p("count", 1, 32, 6, kind="int"), *_VANISH, *_TAIL[:2],
                      *_FADES, *_TAIL[2:]),
    "orbit": _motion("Orbit a centre", *_COMMON, _p("count", 1, 32, 3, kind="int"), _p("x", -1, 1, 0.0),
                     _p("y", -1, 1, 0.0), _p("radius", 0, 2, 0.5), _p("tilt", -1, 1, 0.3), *_TAIL),
    "drift": _motion("Drift", *_COMMON, _p("count", 1, 32, 3, kind="int"), _p("range", 0, 2, 0.5), *_TAIL),
}


def meta():
    """Everything the panel needs to build its controls: JSON-safe."""
    def plist(params):
        return [dict(name=p.name, lo=p.lo, hi=p.hi, default=p.default, kind=p.kind, wrap=p.wrap) for p in params]

    def isf(v):                                   # an ISF shader says so, and whose it is
        return dict(isf=True, credit=v["credit"], what=v["what"]) if v.get("isf") else {}
    return dict(blends=list(BLENDS), key_blends=list(KEY_BLENDS),
                effects={k: dict(label=v["label"], params=plist(v["params"]), **isf(v)) for k, v in EFFECTS.items()},
                selections={k: dict(label=v["label"], params=plist(v["params"])) for k, v in SELECTIONS.items()},
                motions={k: dict(label=v["label"], params=plist(v["params"])) for k, v in MOTIONS.items()},
                generators={k: dict(label=v["label"], id=GEN_PREFIX + k, params=plist(v["params"]),
                                    presets=list(GEN_PRESETS.get(k, ())), **isf(v))
                            for k, v in GENERATORS.items()},
                model=dict(label=MODEL["label"], prefix=MODEL_PREFIX, params=plist(MODEL["params"]),
                           presets=list(GEN_PRESETS.get(MODEL_BANK, ()))),
                effect_targets=["comp", "layer/<i>", "clip/<deck>/<layer>/<column>"])
