"""ISF shaders in the running program: hands the renderer its checker and the sound, and the panel the renderer's news."""
from . import effects as _fx


def attach(engine, pipeline, analyzer, say=print):
    """After the renderer is made. Does nothing for a stand-in pipeline (tests) or in Lean Mode, where ISF is off."""
    comp = getattr(pipeline, "comp", None)
    isf = getattr(comp, "isf", None)
    if isf is None or getattr(getattr(comp, "_lean_profile", None), "active", False):
        return
    from .isf_check import Checker
    isf.checker = Checker()
    isf.audio = getattr(analyzer, "isf_sound", None)
    isf.log = lambda text: say("[stage] " + text)
    engine.isf_status_fn = isf.status


def watch(probe, pipeline):
    """The safety net's clip probe: a grid cell whose ISF generator is left out says why, like a clip that cannot play."""
    isf = getattr(getattr(pipeline, "comp", None), "isf", None)
    if probe is not None and isf is not None:
        probe.gen_reason = lambda cid: isf.issues.get(cid[len(_fx.GEN_PREFIX):])
