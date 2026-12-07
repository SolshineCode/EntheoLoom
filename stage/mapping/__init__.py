"""Projection mapping for Stage: surfaces (corner-pinned quads with polygon masks), edge blending and calibration aids.

  surfaces.py        the per-output surface model (copied from the root program's surfaces.py, adapted)
  outputs.py         outputs, edge-blend settings, calibration-aid switches and fades, the venue file mapping.json
  coverage.py        what share of the projector each cell of the flash limiter's grid covers (limiter weights)
  surface_render.py  the GL surface pass (copied from the root program's surface_render.py, adapted)
  output_pass.py     the GL output stage: program target, surfaces, blend, aids

Everything but the two GL modules is pure Python (coverage uses numpy) and has no GL import.
"""
