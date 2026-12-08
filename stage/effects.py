"""The effect, selection and blend registries: names and controls only. Pure Python.

The shader for each entry lives in stage/render (matched by name). Keeping the definitions here lets the model,
the show files and the browser panel know every control without a GL context.

A selection limits an effect (or keys a layer) to part of the picture: a 0..1 mask computed per pixel.
"""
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
}


def gen_name(clip_id):
    """"gen:noise" -> "noise"; None for anything that is not a known generator id."""
    if isinstance(clip_id, str) and clip_id.startswith(GEN_PREFIX) and clip_id[len(GEN_PREFIX):] in GENERATORS:
        return clip_id[len(GEN_PREFIX):]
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
    return dict(blends=list(BLENDS), key_blends=list(KEY_BLENDS),
                effects={k: dict(label=v["label"], params=plist(v["params"])) for k, v in EFFECTS.items()},
                selections={k: dict(label=v["label"], params=plist(v["params"])) for k, v in SELECTIONS.items()},
                motions={k: dict(label=v["label"], params=plist(v["params"])) for k, v in MOTIONS.items()},
                generators={k: dict(label=v["label"], id=GEN_PREFIX + k, params=plist(v["params"]))
                            for k, v in GENERATORS.items()},
                effect_targets=["comp", "layer/<i>", "clip/<deck>/<layer>/<column>"])
