"""Stage rendering: the GL compositor (layers, blends, effects, transitions) and its monitor thumbnails.

It draws what the transport's plan says, sampling clips from the clip cache in stage.decode. It does not decode,
schedule or open windows.
"""
from .compositor import Compositor  # noqa: F401
