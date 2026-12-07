"""Live video inputs for Stage: Spout senders and cameras that sit in a grid cell like a clip.

    from stage.sources import SourceCache, list_sources, clip_dict
    cache = SourceCache(ClipCache(ctx, loader), ctx)        # give THIS to the Compositor

See `cache.py` for how ids are routed and `registry.py` for the id format (`live:spout:<name>`, `live:camera:<n>`).
"""
from .cache import FORMAT_ID, SAMPLE_GLSL, SourceCache
from .camera import CameraSource, list_cameras
from .listing import list_sources
from .registry import SourceIdError, clip_dict, is_live_id, make_id, parse, validate
from .spout import SpoutSource

__all__ = ["SourceCache", "SpoutSource", "CameraSource", "list_sources", "list_cameras", "clip_dict", "is_live_id",
           "make_id", "parse", "validate", "SourceIdError", "SAMPLE_GLSL", "FORMAT_ID"]
