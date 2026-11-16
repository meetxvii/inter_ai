"""inter_ai Python tooling.

Importing this package applies the ManimML compatibility shim, so scenes must
``import inter_ai`` before importing ``manim_ml``.
"""

from inter_ai import manim_compat as _manim_compat  # noqa: F401  (side effect: patches Manim)
