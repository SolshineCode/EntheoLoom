# shape-forge

3D models for EntheoLoom live visuals, made with [Sculta](https://github.com/wrong-nebula/sculta) (GPL-3.0, a
separate program pinned in `package.json`). EntheoLoom only plays the models; they are made here.

- `scenes/*.sculta`: one model per file. A header line says whether it is an object or a fly-through segment
  (see `skills/entheoloom-shapes/SKILL.md`, which is also the agent skill for Claude Code and Hermes).
- `python -m shape_forge.build [names] [--install LIBRARY]`: build, preview, check, install.
- `python tools/make_worlds.py [names]`: writes the worlds to explore (`psy_cavern`, `glow_burrow`, `stair_city`,
  `stair_well`: caves with grottoes, a street and a stairwell where every side is ground) from their designs; their
  shapes need more worked-out numbers than a Sculta script may compute. Original designs.
- `pytest -q`: the checks, every scene, the agent skill, and the Sculta MCP server.
- `python -m shape_forge.smithsonian search|fetch|install`: CC0 3D scans from the Smithsonian's Open Access
  collection, to play as they are or to `load()` into a Sculta scene (`scenes/lincoln_mandala.sculta`). Fetched
  scans go to `scans/` (not committed), each with a note of the record it came from. Searching wants a free
  api.data.gov key in `SI_API_KEY`.

Setup: `npm ci` (Sculta), then `python -m venv .venv` and `.venv\Scripts\pip install numpy pytest pillow`.
