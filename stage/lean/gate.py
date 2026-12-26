"""Capability Gate: cost classes (live-ok / baked-only / unavailable) and feature states (ON / DEGRADED / OFF).

Pure Python, no GL, no regex classification of text. Driven by the active LeanProfile plus optional measured
per-shader costs (ms) and the library catalog (to link matching pre-baked loops when an item is blocked).
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .. import effects as _fx
from .. import flow as _flow
from .. import model as _md
from .bench import HardwareProbe
from .budgets import (MIN_STREAM_SECONDS, estimate_clip_vram_mb, max_clip_vram_mb, stream_ring_mb, stream_seconds,
                      subsystem_policy)
from .profile import LeanProfile, Selection

# Cost classes
LIVE_OK = "live-ok"
BAKED_ONLY = "baked-only"
UNAVAILABLE = "unavailable"

CAMERA_WORDS = "The camera is never opened in Lean Mode, unless you allow it for mapping (stage.lean.cammap)"

# Feature / control states
ON = "ON"
DEGRADED = "DEGRADED"
OFF = "OFF"

# Static shader complexity classes (informed by stage/render/bench_fx.py measurements and pass counts).
# Effects that allocate pyramids, feedback history FBOs, many taps, or ray-marched / mipmapped warps:
HEAVY_EFFECTS = frozenset((
    "glow",             # 4-level bright + separable blur pyramid (12 extra passes)
    "blur_radial",      # up to 64 taps + mipmaps
    "blur_dir",         # up to 64 taps + mipmaps
    "blur",             # multi-pass separable gaussian + pyramid downsampling
    "fly_torus",        # ray-marched torus with relief shading + mipmaps + anisotropy
    "infinite_zoom",    # feedback FBO pool + copy_framebuffer
    "trails",           # feedback FBO pool + copy_framebuffer
    "kaleido_polar",    # mipmaps + anisotropy + polar warp
))

MODERATE_EFFECTS = frozenset((
    "fly_tunnel",
    "fly_plane",
    "fly_sphere",
    "fly_into",
    "tile",
    "wave",
    "displace",
    "kaleidoscope",
    "edges",
    "pixelate",
))

# Heavy procedural raymarched / multi-layer shader scenes in stage.effects.GENERATORS:
HEAVY_GENERATORS = frozenset((
    "ascend_portal",
    "glass_torus",
    "hilbert_torus",
    "twirl_tunnel",
    "sacred_lotus",
    "hyper_cube",
    "plasma_nebula",
    "fractal_temple",
))

# Live fluids (stage.flow): cheap enough because their fields are small. In Lean Mode they start on the "lean" size and step down by
# themselves (LEAN_FLOW_ORDER) when the pictures keep coming late.
FLOW_GENERATORS = frozenset(("liquid", "smoke"))
FLOW_EFFECTS = frozenset(("ripples", "apart"))
LEAN_FLOW_ORDER = tuple(t.name for t in _flow.TIERS[_flow.first_tier(True, 480):])
FLOW_BUDGET_MS = 8.0                    # what one of them may take of a frame on the Lean presets (30 fps: 33 ms)

# Transitions that degrade to crossfade (`fade`) in Lean Mode:
DEGRADED_TRANSITIONS = frozenset(("morph", "soup", "dive", "blocks"))

# Max triangle count above which decimation is refused even if model_decimate_on_load is True (avoids RAM spike on 4 GB):
MAX_DECIMATE_SOURCE_TRIANGLES = 400_000

_DEFAULT_BAKED_HINT = "Use a pre-baked 480p Hap loop from the library (tag: baked)"


def _tokens(text: str) -> Set[str]:
    """Plain delimiter split into lowercase words (no regexes)."""
    if not text:
        return set()
    cleaned = str(text).lower().replace("-", " ").replace("_", " ").replace(":", " ").replace("/", " ")
    return {w for w in cleaned.split() if len(w) >= 3}


def _estimate_clip_vram_mb(clip: Dict[str, Any]) -> float:
    """Estimate Hap DXT VRAM footprint in MB from clip metadata (delegates to stage.lean.budgets)."""
    return estimate_clip_vram_mb(
        clip.get("width") or 0,
        clip.get("height") or 0,
        clip.get("frames") or 1,
        str(clip.get("codec") or "hap"),
    )


def _is_baked_clip(clip: Dict[str, Any], max_dim: int = 856, max_mb: float = 96.0) -> bool:
    """True when a library clip is suitable as a Lean / baked alternative (metadata & exact tags only)."""
    tags = {str(t).lower() for t in (clip.get("tags") or ()) if isinstance(t, str)}
    w = int(clip.get("width") or 0)
    h = int(clip.get("height") or 0)
    mb = _estimate_clip_vram_mb(clip)
    fits = (w <= 0 or max(w, h) <= max(max_dim, 856)) and (mb <= max_mb)
    if "baked" in tags or "lean" in tags:
        return fits
    return False


def _find_baked_alternative(
    target_name: str,
    target_tags: Iterable[str],
    library_clips: Sequence[Dict[str, Any]],
    exclude_id: Optional[str] = None,
    max_dim: int = 856,
    max_mb: float = 96.0,
) -> Optional[str]:
    """Find the best matching baked clip in `library_clips` using token/tag overlap (no regex)."""
    want = _tokens(target_name) | {str(t).lower() for t in target_tags if isinstance(t, str)}
    best_score, best_clip = 0, None
    fallback_clip = None
    for c in library_clips:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if exclude_id and cid == exclude_id:
            continue
        if not _is_baked_clip(c, max_dim=max_dim, max_mb=max_mb):
            continue
        if fallback_clip is None:
            fallback_clip = c
        ctoks = _tokens(str(c.get("slug") or c.get("name") or ""))
        ctags = {str(t).lower() for t in (c.get("tags") or ()) if isinstance(t, str)}
        score = len(want & (ctoks | ctags))
        if score > best_score:
            best_score, best_clip = score, c
    chosen = best_clip or fallback_clip
    if chosen is not None and chosen.get("id"):
        slug = chosen.get("slug") or chosen.get("name") or chosen["id"]
        return f"clip:{chosen['id']} ({slug})"
    return _DEFAULT_BAKED_HINT


@dataclass(frozen=True)
class CapabilityEntry:
    id: str
    kind: str
    cost: str                               # live-ok | baked-only | unavailable
    state: str                              # ON | DEGRADED | OFF
    reason: str = ""
    degraded_to: Optional[str] = None
    baked_alternative: Optional[str] = None
    measured_ms: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = dict(id=self.id, kind=self.kind, cost=self.cost, state=self.state)
        if self.reason:
            d["reason"] = self.reason
        if self.degraded_to:
            d["degraded_to"] = self.degraded_to
        if self.baked_alternative:
            d["baked_alternative"] = self.baked_alternative
        if self.measured_ms is not None:
            d["measured_ms"] = round(self.measured_ms, 2)
        return d


class CapabilityGate:
    """Computes cost classes and ON/DEGRADED/OFF states for every Stage item and control."""

    def __init__(
        self,
        profile: LeanProfile,
        measured_ms: Optional[Dict[str, float]] = None,
        probe: Optional[HardwareProbe] = None,
    ):
        self.profile = profile
        self.probe = probe
        self.measured_ms: Dict[str, float] = {}
        if isinstance(measured_ms, dict):
            for k, v in measured_ms.items():
                try:
                    f = float(v)
                    if f >= 0.0:
                        self.measured_ms[str(k)] = f
                except (TypeError, ValueError):
                    pass
        # Single-pass GPU budget in ms derived from fps cap (leaves headroom for decode, compositing & flash limiter)
        if not profile.active:
            self.max_pass_ms = 25.0
        elif profile.name == "venue11":
            self.max_pass_ms = 5.5
        else:
            self.max_pass_ms = 7.5

    def _limit_ms(self, name: str) -> float:
        """The frame time one item may take: a live fluid is the scene of its layer, not one pass among several."""
        return max(self.max_pass_ms, FLOW_BUDGET_MS) if name in FLOW_GENERATORS or name in FLOW_EFFECTS else self.max_pass_ms

    def _flow_entry(self, name: str, kind: str, ms: Optional[float]) -> CapabilityEntry:
        return CapabilityEntry(name, kind, LIVE_OK, DEGRADED, "Runs live with small fields; steps down by itself when the pictures come late ("
                               + ", ".join(LEAN_FLOW_ORDER) + ")", degraded_to="flow-" + LEAN_FLOW_ORDER[0], measured_ms=ms)

    def _measured(self, *keys: str) -> Optional[float]:
        for k in keys:
            if k in self.measured_ms:
                return self.measured_ms[k]
        return None

    # ------------------------------------------------------------------ feature states (ON / DEGRADED / OFF)

    def features(self) -> Dict[str, Dict[str, Any]]:
        """Feature-level capability table showing ON / DEGRADED / OFF, cost class, and degradation targets."""
        p = self.profile
        pol = subsystem_policy(p)
        out: Dict[str, Dict[str, Any]] = {}

        def put(name: str, state: str, cost: str, reason: str = "", degraded_to: Optional[str] = None,
                baked_alternative: Optional[str] = None):
            entry = CapabilityEntry(
                id=name, kind="feature", cost=cost, state=state,
                reason=reason, degraded_to=degraded_to, baked_alternative=baked_alternative,
            )
            out[name] = entry.as_dict()

        if not p.active:
            put("output_resolution", ON, LIVE_OK)
            put("frame_rate", ON, LIVE_OK)
            put("preview", ON, LIVE_OK)
            put("monitor_thumbs", ON, LIVE_OK)
            put("msaa", OFF, LIVE_OK, "Stage renders without MSAA by default")
            put("post_fx", ON, LIVE_OK)
            put("room_look", ON, LIVE_OK)
            put("fairies", ON, LIVE_OK)
            put("model_shading", ON, LIVE_OK)
            put("model_budget", ON, LIVE_OK)
            put("sdf_morph", ON, LIVE_OK)
            put("smoke_particles", ON, LIVE_OK)
            put("relief_skins", ON, LIVE_OK)
            put("midi", ON, LIVE_OK)
            put("ableton_link", ON, LIVE_OK)
            put("local_llm", ON, LIVE_OK)
            put("senses", ON, LIVE_OK)
            put("camera", ON, LIVE_OK)
            put("microphone", ON, LIVE_OK)
            put("recording", ON, LIVE_OK)
            put("extra_outputs", ON, LIVE_OK)
            put("spout_output", ON, LIVE_OK)
            put("flash_limit", ON, LIVE_OK, "Output flash limiter left untouched (the performer's opt-in switch; Lean never turns it on)")
            return out

        w, h = p.output_size or (854, 480)
        put("output_resolution", DEGRADED, LIVE_OK, f"Capped to {w}x{h} (scale {p.render_scale:.2f}) in {p.name}")
        put("frame_rate", DEGRADED, LIVE_OK, f"Hard frame-rate cap at {p.fps_cap} fps in {p.name}")
        put("preview", ON if pol["preview"] else OFF, LIVE_OK if pol["preview"] else UNAVAILABLE,
            "" if pol["preview"] else "Local preview render disabled to save GPU fillrate and VRAM")
        put("monitor_thumbs", ON if pol["monitor"] else OFF, LIVE_OK if pol["monitor"] else UNAVAILABLE,
            "" if pol["monitor"] else "Monitor thumbnail readbacks disabled in Lean Mode")
        put("msaa", OFF, UNAVAILABLE, "MSAA disabled in Lean Mode to save iGPU bandwidth")
        put("post_fx", DEGRADED if p.post_fx_mode == "cheap-only" else (OFF if p.post_fx_mode == "off" else ON),
            LIVE_OK if p.post_fx_mode != "off" else BAKED_ONLY,
            "Expensive multi-pass post-FX blocked; cheap single-pass color effects remain available"
            if p.post_fx_mode == "cheap-only" else "Post-FX disabled in Lean Mode",
            degraded_to="cheap-only" if p.post_fx_mode == "cheap-only" else None,
            baked_alternative=_DEFAULT_BAKED_HINT)
        put("room_look", OFF if p.post_fx_mode == "off" else DEGRADED if p.post_fx_mode == "cheap-only" else ON,
            LIVE_OK if p.post_fx_mode != "off" else BAKED_ONLY,
            "The room look is off in Lean Mode; the surfaces show the film" if p.post_fx_mode == "off"
            else "The room look without waves and fine lines" if p.post_fx_mode == "cheap-only" else "",
            degraded_to="simple" if p.post_fx_mode == "cheap-only" else None)
        put("fairies", OFF, BAKED_ONLY, "No live fairies in Lean Mode; bake a loop of them with tools/bake_fairies.py")
        put("model_shading", DEGRADED if p.single_pass_shading else ON, LIVE_OK,
            "Single-pass 3D shading only (model bloom and aura shells disabled)" if p.single_pass_shading else "",
            degraded_to="single-pass" if p.single_pass_shading else None)
        put("model_budget", DEGRADED, LIVE_OK,
            f"3D models capped at {p.model_max_triangles:,} triangles and {p.model_max_texture_px} px textures")
        put("sdf_morph", DEGRADED if p.degrade_transitions else ON, LIVE_OK,
            "Morph/soup transitions degrade to crossfade (fade) in Lean Mode" if p.degrade_transitions else "",
            degraded_to="fade" if p.degrade_transitions else None)
        put("smoke_particles", ON if p.smoke_particles_enabled else OFF,
            LIVE_OK if p.smoke_particles_enabled else BAKED_ONLY,
            "" if p.smoke_particles_enabled else "Live smoke/particle effects disabled in Lean Mode (the small live scenes liquid and smoke do run)",
            baked_alternative=None if p.smoke_particles_enabled else "Use a pre-baked particle/smoke Hap loop (tag: baked)")
        put("relief_skins", ON if p.relief_skins_enabled else OFF,
            LIVE_OK if p.relief_skins_enabled else UNAVAILABLE,
            "" if p.relief_skins_enabled else "Relief/bump shading on skins disabled in Lean Mode (flat single-pass)",
            degraded_to=None if p.relief_skins_enabled else "flat-skin")
        put("midi", ON if pol["midi"] else OFF, LIVE_OK if pol["midi"] else UNAVAILABLE,
            "" if pol["midi"] else "MIDI does not run in Lean Mode until an instrument is chosen on the Play along card")
        put("ableton_link", ON, LIVE_OK, "Works in Lean Mode; nothing is loaded or opened until it is switched on")
        put("local_llm", ON if pol["assistant"] else OFF, LIVE_OK if pol["assistant"] else UNAVAILABLE,
            "" if pol["assistant"] else "Local LLM / assistant disabled by default in Lean Mode")
        put("senses", ON if pol["senses"] else OFF, LIVE_OK if pol["senses"] else UNAVAILABLE,
            "" if pol["senses"] else "Voice, lyrics, and room senses disabled in Lean Mode")
        put("camera", OFF, UNAVAILABLE, CAMERA_WORDS)
        if p.microphone_allowed:
            put("microphone", ON, LIVE_OK, "Audio input / line-in explicitly enabled via --allow-audio-input")
        else:
            put("microphone", OFF, UNAVAILABLE, "Microphones are never opened in Lean Mode, unless you allow one for Play along (pass --allow-audio-input for external mixer line-in)")
        put("recording", ON if pol["recorder"] else OFF, LIVE_OK if pol["recorder"] else UNAVAILABLE,
            "" if pol["recorder"] else "Local video recording disabled by default in Lean Mode")
        put("extra_outputs", ON if pol["extra_outputs"] else OFF, LIVE_OK if pol["extra_outputs"] else UNAVAILABLE,
            "" if pol["extra_outputs"] else "Extra projector windows disabled in Lean Mode (single HDMI output)")
        put("spout_output", ON if pol["extra_outputs"] else OFF, LIVE_OK if pol["extra_outputs"] else UNAVAILABLE,
            "" if pol["extra_outputs"] else "Spout output is off in Lean Mode (it draws and copies the picture once more every frame)")
        # Safety invariant: always preserved untouched
        put("flash_limit", ON, LIVE_OK, "Output flash limiter left untouched (the performer's opt-in switch; Lean never turns it on)")
        return out

    # ------------------------------------------------------------------ per-item classifiers

    def classify_effect(self, name: str, library_clips: Sequence[Dict[str, Any]] = ()) -> CapabilityEntry:
        ms = self._measured(f"fx:{name}", name)
        if name not in _fx.EFFECTS:
            return CapabilityEntry(name, "effect", UNAVAILABLE, OFF, f"Unknown effect {name!r}")
        if not self.profile.active:
            return CapabilityEntry(name, "effect", LIVE_OK, ON, measured_ms=ms)
        if self.profile.post_fx_mode == "off":
            return CapabilityEntry(
                name, "effect", BAKED_ONLY, OFF,
                f"Post-FX disabled in {self.profile.name}; bake the look into a loop",
                baked_alternative=_find_baked_alternative(name, (name,), library_clips),
                measured_ms=ms,
            )
        if ms is not None and ms > self._limit_ms(name):
            return CapabilityEntry(
                name, "effect", BAKED_ONLY, OFF,
                f"Measured {ms:.1f} ms/frame exceeds {self.profile.name} pass budget ({self._limit_ms(name):.1f} ms)",
                baked_alternative=_find_baked_alternative(name, (name,), library_clips),
                measured_ms=ms,
            )
        if _fx.is_isf(name) and ms is None:
            return CapabilityEntry(name, "effect", BAKED_ONLY, OFF, "An ISF shader's cost on this machine is not known",
                                   baked_alternative=_find_baked_alternative(name, (name,), library_clips))
        if name in FLOW_EFFECTS:
            return self._flow_entry(name, "effect", ms)
        if name in HEAVY_EFFECTS:
            why = (
                "Relief-shaded torus raymarch exceeds iGPU budget" if name == "fly_torus"
                else "Multi-pass or feedback effect exceeds Lean GPU/VRAM budget"
            )
            return CapabilityEntry(
                name, "effect", BAKED_ONLY, OFF, why,
                baked_alternative=_find_baked_alternative(name, (name,), library_clips),
                measured_ms=ms,
            )
        if name in MODERATE_EFFECTS and self.profile.name == "venue11":
            if name in ("fly_tunnel", "fly_plane", "fly_sphere", "fly_into"):
                return CapabilityEntry(
                    name, "effect", LIVE_OK, DEGRADED,
                    "Runs without mipmaps/anisotropy in venue11",
                    degraded_to="no-mipmaps", measured_ms=ms,
                )
            return CapabilityEntry(name, "effect", LIVE_OK, ON, measured_ms=ms)
        return CapabilityEntry(name, "effect", LIVE_OK, ON, measured_ms=ms)

    def classify_generator(self, name: str, library_clips: Sequence[Dict[str, Any]] = ()) -> CapabilityEntry:
        ms = self._measured(f"gen:{name}", name)
        if name not in _fx.GENERATORS:
            return CapabilityEntry(name, "generator", UNAVAILABLE, OFF, f"Unknown generator {name!r}")
        if not self.profile.active:
            return CapabilityEntry(name, "generator", LIVE_OK, ON, measured_ms=ms)
        if ms is not None and ms > self._limit_ms(name):
            return CapabilityEntry(
                name, "generator", BAKED_ONLY, OFF,
                f"Measured {ms:.1f} ms/frame exceeds {self.profile.name} pass budget ({self._limit_ms(name):.1f} ms)",
                baked_alternative=_find_baked_alternative(name, (name,), library_clips),
                measured_ms=ms,
            )
        if _fx.is_isf(name) and ms is None:
            return CapabilityEntry(name, "generator", BAKED_ONLY, OFF, "An ISF shader's cost on this machine is not known",
                                   baked_alternative=_find_baked_alternative(name, (name,), library_clips))
        if name in FLOW_GENERATORS:
            return self._flow_entry(name, "generator", ms)
        if name in HEAVY_GENERATORS:
            return CapabilityEntry(
                name, "generator", BAKED_ONLY, OFF,
                f"Procedural 3D scene '{name}' is too heavy to render live in {self.profile.name}",
                baked_alternative=_find_baked_alternative(name, (name,), library_clips),
                measured_ms=ms,
            )
        if name in ("room_neon", "room_blocks", "room_hands", "room_shadows", "room_sanctuary", "room_lamps"):
            return CapabilityEntry(name, "generator", UNAVAILABLE, OFF, "A look on the real room is not drawn in Lean Mode", measured_ms=ms)
        if name == "room_scene":
            return CapabilityEntry(name, "generator", LIVE_OK, DEGRADED, "Figures are drawn without smoothed edges and without the light round them", degraded_to="plain", measured_ms=ms)
        if name == "noise":
            return CapabilityEntry(
                name, "generator", LIVE_OK, DEGRADED,
                "Runs live at Lean resolution (keep octaves low)",
                degraded_to="low-octaves", measured_ms=ms,
            )
        return CapabilityEntry(name, "generator", LIVE_OK, ON, measured_ms=ms)

    def classify_transition(self, name: str) -> CapabilityEntry:
        if name not in _md.TRANSITIONS:
            return CapabilityEntry(name, "transition", UNAVAILABLE, OFF, f"Unknown transition {name!r}")
        if self.profile.active and self.profile.degrade_transitions and name in DEGRADED_TRANSITIONS:
            return CapabilityEntry(
                name, "transition", LIVE_OK, DEGRADED,
                f"Transition '{name}' degrades to crossfade (fade) in {self.profile.name}",
                degraded_to="fade",
            )
        return CapabilityEntry(name, "transition", LIVE_OK, ON)

    def classify_blend(self, name: str) -> CapabilityEntry:
        if name not in _fx.BLENDS:
            return CapabilityEntry(name, "blend", UNAVAILABLE, OFF, f"Unknown blend {name!r}")
        return CapabilityEntry(name, "blend", LIVE_OK, ON)

    def classify_selection(self, name: str) -> CapabilityEntry:
        if name not in _fx.SELECTIONS:
            return CapabilityEntry(name, "selection", UNAVAILABLE, OFF, f"Unknown selection {name!r}")
        if name == "matte":
            return CapabilityEntry(name, "selection", UNAVAILABLE, OFF, "Matte selections are not implemented in Stage", degraded_to="all")
        if self.profile.active and name == "depth":
            return CapabilityEntry(
                name, "selection", UNAVAILABLE, OFF,
                f"Depth-map selections disabled in {self.profile.name} to save texture cache VRAM",
                degraded_to="all",
            )
        return CapabilityEntry(name, "selection", LIVE_OK, ON)

    def classify_motion(self, name: str) -> CapabilityEntry:
        if name not in _fx.MOTIONS:
            return CapabilityEntry(name, "motion", UNAVAILABLE, OFF, f"Unknown motion {name!r}")
        if self.profile.active and name != "none":
            return CapabilityEntry(
                name, "motion", LIVE_OK, DEGRADED,
                f"Capped to {self.profile.max_motion_instances} instances without mipmaps in {self.profile.name}",
                degraded_to=f"max-{self.profile.max_motion_instances}-instances",
            )
        return CapabilityEntry(name, "motion", LIVE_OK, ON)

    def classify_clip(self, clip: Dict[str, Any], library_clips: Sequence[Dict[str, Any]] = ()) -> CapabilityEntry:
        cid = str(clip.get("id") or "")
        slug = str(clip.get("slug") or clip.get("name") or cid)
        if clip.get("missing"):
            return CapabilityEntry(cid, "clip", UNAVAILABLE, OFF, "Clip video file is missing on disk")
        if not self.profile.active:
            return CapabilityEntry(cid, "clip", LIVE_OK, ON)
        w, h = int(clip.get("width") or 0), int(clip.get("height") or 0)
        est_mb = _estimate_clip_vram_mb(clip)
        # Enforce the shared single-clip VRAM ceiling (matches budgets.max_clip_vram_mb / BakeQueue)
        single_cap_mb = max_clip_vram_mb(self.profile)
        tags = [str(t) for t in (clip.get("tags") or ()) if isinstance(t, str)]
        if clip.get("kind") == "long":
            return self._classify_long(clip, cid, slug, tags, w, h, single_cap_mb, library_clips)
        if est_mb > single_cap_mb:
            return CapabilityEntry(
                cid, "clip", BAKED_ONLY, OFF,
                f"Estimated {est_mb:.0f} MB VRAM ({w}x{h}) exceeds {self.profile.name} single-clip limit ({single_cap_mb:.0f} MB)",
                baked_alternative=_find_baked_alternative(slug, tags, library_clips, exclude_id=cid),
            )
        if max(w, h) > max(self.profile.model_max_texture_px, 1280):
            return CapabilityEntry(
                cid, "clip", BAKED_ONLY, OFF,
                f"Resolution {w}x{h} exceeds {self.profile.name} live playback limit (re-encode at 480p Hap)",
                baked_alternative=_find_baked_alternative(slug, tags, library_clips, exclude_id=cid),
            )
        return CapabilityEntry(cid, "clip", LIVE_OK, ON)

    def _classify_long(self, clip, cid, slug, tags, w, h, single_cap_mb, library_clips) -> CapabilityEntry:
        """A long clip streams from disk (stage.decode.cache): it is judged on its streaming window, not its whole
        length. Live when a ring of at least MIN_STREAM_SECONDS fits the single-clip limit at its size, else baked-only."""
        fps = clip.get("fps")
        if isinstance(fps, (list, tuple)) and len(fps) == 2 and fps[1]:
            fps = float(fps[0]) / float(fps[1])
        elif isinstance(fps, dict) and fps.get("den"):
            fps = float(fps.get("num") or 0) / float(fps["den"])
        fps = float(fps) if isinstance(fps, (int, float)) and not isinstance(fps, bool) else 0.0
        ring_mb = min(stream_ring_mb(self.profile.vram_budget_mb), single_cap_mb)
        secs = stream_seconds(w, h, fps, str(clip.get("codec") or "hap"), ring_mb)
        alt = None
        if max(w, h) > max(self.profile.model_max_texture_px, 1280):
            reason = f"Long clip {w}x{h} exceeds the {self.profile.name} live playback limit (re-encode at 480p Hap)"
        elif secs < MIN_STREAM_SECONDS:
            reason = (f"Long clip: streaming needs {MIN_STREAM_SECONDS:g} s of read-ahead but {ring_mb:.0f} MB holds only "
                      f"{secs:.1f} s at {w}x{h} on {self.profile.name} (re-encode it smaller)")
        else:
            return CapabilityEntry(cid, "clip", LIVE_OK, ON, f"Long clip: streams from disk ({secs:.0f} s read-ahead)")
        alt = _find_baked_alternative(slug, tags, library_clips, exclude_id=cid)
        return CapabilityEntry(cid, "clip", BAKED_ONLY, OFF, reason, baked_alternative=alt)

    def classify_model(self, model_info: Dict[str, Any], library_clips: Sequence[Dict[str, Any]] = ()) -> CapabilityEntry:
        mid = str(model_info.get("id") or "")
        name = str(model_info.get("name") or mid)
        if not self.profile.active:
            return CapabilityEntry(mid, "model", LIVE_OK, ON)
        tris = model_info.get("triangles")
        size_b = int(model_info.get("size") or 0)
        # Estimate triangles conservatively when only file size is known (~48 bytes/triangle in uncompressed GLB)
        est_tris = int(tris) if isinstance(tris, int) and tris > 0 else (size_b // 48 if size_b > 0 else 0)
        budget = self.profile.model_max_triangles
        if est_tris <= budget:
            return CapabilityEntry(
                mid, "model", LIVE_OK, ON,
                "Single-pass shading (bloom and aura shells off)" if self.profile.single_pass_shading else "",
            )
        if self.profile.model_decimate_on_load and est_tris <= MAX_DECIMATE_SOURCE_TRIANGLES:
            return CapabilityEntry(
                mid, "model", LIVE_OK, DEGRADED,
                f"Model ({est_tris:,} triangles) will be decimated to {budget:,} triangles on load",
                degraded_to=f"decimated-{budget}",
            )
        return CapabilityEntry(
            mid, "model", BAKED_ONLY, OFF,
            f"Model ({est_tris:,} triangles) exceeds {self.profile.name} budget of {budget:,} triangles",
            baked_alternative=_find_baked_alternative(name, ("3d", "model", name), library_clips),
        )

    def classify_source(self, source_info: Dict[str, Any]) -> CapabilityEntry:
        sid = str(source_info.get("id") or "")
        kind = str(source_info.get("kind") or "")
        if not self.profile.active:
            if source_info.get("ok") is False:
                return CapabilityEntry(sid, "source", UNAVAILABLE, OFF, str(source_info.get("reason") or "Source unavailable"))
            return CapabilityEntry(sid, "source", LIVE_OK, ON)
        if kind == "camera" or sid.startswith("live:camera:"):
            return CapabilityEntry(sid, "source", UNAVAILABLE, OFF, CAMERA_WORDS)
        if self.probe is not None and self.probe.software_gl:
            return CapabilityEntry(sid, "source", UNAVAILABLE, OFF, "Live GPU texture sharing unavailable on software OpenGL")
        if self.profile.name == "venue11" and (kind == "spout" or sid.startswith("live:spout:")):
            return CapabilityEntry(sid, "source", UNAVAILABLE, OFF, "Live Spout inputs disabled in venue11 preset")
        if source_info.get("ok") is False:
            return CapabilityEntry(sid, "source", UNAVAILABLE, OFF, str(source_info.get("reason") or "Source unavailable"))
        return CapabilityEntry(sid, "source", LIVE_OK, ON)

    # ------------------------------------------------------------------ blocked / runnable helpers

    def blocked_effects(self) -> Set[str]:
        return {k for k in _fx.EFFECTS if self.classify_effect(k).cost != LIVE_OK}

    def blocked_generators(self) -> Set[str]:
        return {k for k in _fx.GENERATORS if self.classify_generator(k).cost != LIVE_OK}

    def degraded_transitions(self) -> Dict[str, str]:
        out = {}
        for k in _md.TRANSITIONS:
            e = self.classify_transition(k)
            if e.degraded_to:
                out[k] = e.degraded_to
        return out

    # ------------------------------------------------------------------ structured views for live packet, panel, & agents

    def packet(self, selection: Optional[Selection] = None, memory: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Compact JSON dict for engine.live()['lean'] (kept small for fast panel polling)."""
        feats = self.features()
        p = self.profile
        return dict(
            active=p.active,
            preset=p.name,
            mode=selection.mode if selection is not None else ("on" if p.active else "off"),
            tier=selection.tier if selection is not None else (p.name if p.active else "standard"),
            auto_triggered=selection.auto_triggered if selection is not None else False,
            reason=selection.reason if selection is not None else p.label,
            budgets=dict(
                output_size=list(p.output_size) if p.output_size else None,
                render_scale=p.render_scale,
                fps_cap=p.fps_cap,
                vram_budget_mb=p.vram_budget_mb,
                max_layers=p.max_layers,
                max_effects=p.max_effects_per_owner,
                model_max_triangles=p.model_max_triangles,
                model_max_texture_px=p.model_max_texture_px,
                process_memory_mb=p.process_memory_mb,
            ),
            features={k: v["state"] for k, v in feats.items()},
            degraded_transitions=self.degraded_transitions(),
            blocked_effects=sorted(self.blocked_effects()),
            blocked_generators=sorted(self.blocked_generators()),
            memory=memory,
        )

    def catalog(
        self,
        clips: Sequence[Dict[str, Any]] = (),
        models: Sequence[Dict[str, Any]] = (),
        sources: Sequence[Dict[str, Any]] = (),
        selection: Optional[Selection] = None,
        memory: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Full capability gate catalog for GET /api/lean and Lean UI/agent filtering."""
        eff = {k: self.classify_effect(k, clips).as_dict() for k in _fx.EFFECTS}
        gen = {k: self.classify_generator(k, clips).as_dict() for k in _fx.GENERATORS}
        trn = {k: self.classify_transition(k).as_dict() for k in _md.TRANSITIONS}
        bld = {k: self.classify_blend(k).as_dict() for k in _fx.BLENDS}
        sel = {k: self.classify_selection(k).as_dict() for k in _fx.SELECTIONS}
        mot = {k: self.classify_motion(k).as_dict() for k in _fx.MOTIONS}
        clp = [self.classify_clip(c, clips).as_dict() for c in clips if isinstance(c, dict)]
        mdl = [self.classify_model(m, clips).as_dict() for m in models if isinstance(m, dict)]
        src = [self.classify_source(s).as_dict() for s in sources if isinstance(s, dict)]

        runnable = dict(
            effects=[k for k, v in eff.items() if v["cost"] == LIVE_OK],
            generators=[k for k, v in gen.items() if v["cost"] == LIVE_OK],
            transitions=[k for k, v in trn.items() if v["cost"] == LIVE_OK],
            blends=[k for k, v in bld.items() if v["cost"] == LIVE_OK],
            selections=[k for k, v in sel.items() if v["cost"] == LIVE_OK],
            motions=[k for k, v in mot.items() if v["cost"] == LIVE_OK],
            clips=[c["id"] for c in clp if c["cost"] == LIVE_OK],
            models=[m["id"] for m in mdl if m["cost"] == LIVE_OK],
            sources=[s["id"] for s in src if s["cost"] == LIVE_OK],
        )

        return dict(
            summary=self.packet(selection=selection, memory=memory),
            features=self.features(),
            items=dict(
                effects=eff, generators=gen, transitions=trn, blends=bld,
                selections=sel, motions=mot, clips=clp, models=mdl, sources=src,
            ),
            runnable=runnable,
        )

    def agent_text(
        self,
        clips: Sequence[Dict[str, Any]] = (),
        models: Sequence[Dict[str, Any]] = (),
        selection: Optional[Selection] = None,
    ) -> str:
        """Compact plain-text summary for AI agents (stage_state and assistant.summarise)."""
        p = self.profile
        if not p.active:
            return "LEAN off (standard mode; all live features available)"
        feats = self.features()
        on_list = sorted(k for k, v in feats.items() if v["state"] == ON)
        deg_list = [f"{k}->{v['degraded_to']}" if v.get("degraded_to") else k
                    for k, v in sorted(feats.items()) if v["state"] == DEGRADED]
        off_list = sorted(k for k, v in feats.items() if v["state"] == OFF)
        run_fx = sorted(k for k in _fx.EFFECTS if self.classify_effect(k).cost == LIVE_OK)
        blk_fx = sorted(self.blocked_effects())
        run_gen = sorted(k for k in _fx.GENERATORS if self.classify_generator(k).cost == LIVE_OK)
        blk_gen = sorted(self.blocked_generators())
        w, h = p.output_size or (854, 480)
        tier = selection.tier if selection is not None else p.name
        lines = [
            f"LEAN ON preset={p.name} tier={tier} {w}x{h}@{p.fps_cap}fps vram<={p.vram_budget_mb}MB "
            f"ram<={p.process_memory_mb}MB layers<={p.max_layers} tris<={p.model_max_triangles}",
            "LEAN features ON: " + ", ".join(on_list),
            "LEAN features DEGRADED: " + ", ".join(deg_list),
            "LEAN features OFF: " + ", ".join(off_list),
            "LEAN runnable effects: " + ", ".join(run_fx),
            "LEAN baked-only effects (do not add live; use baked loops): " + ", ".join(blk_fx),
            "LEAN runnable generators: " + ", ".join(run_gen),
            "LEAN baked-only scenes (use baked loops instead): " + ", ".join(blk_gen),
        ]
        # Note any blocked models or clips concisely
        blocked_models = [self.classify_model(m, clips) for m in models if isinstance(m, dict)]
        blocked_models = [e for e in blocked_models if e.cost != LIVE_OK][:5]
        if blocked_models:
            lines.append("LEAN blocked models: " + "; ".join(
                f"{e.id} ({e.cost}: {e.reason}; alt: {e.baked_alternative})" for e in blocked_models
            ))
        return "\n".join(lines)
