"""Any 3D model of the library as a figure: a jaguar, a mask, a statue. Which way it looks comes from its own record (stage.mapping.facing)."""
from . import Figure, add

add(Figure("model", "3D model", "any 3D model of the library", ("solid", "neon", "glow"), 0.08, 0.20, None, model=True, cost=4.0))
