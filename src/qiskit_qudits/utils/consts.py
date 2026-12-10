"""Utility constants for the repository."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

import numpy as np

IntLike: TypeAlias = int | np.integer[Any]
FloatLike: TypeAlias = IntLike | float | np.floating[Any]
VectorLike: TypeAlias = Sequence[Any] | np.typing.NDArray[Any]

# A qudit must have dimension at least 2; a single-level qudit is
# trivial (it carries no quantum information).
MIN_QUDIT_DIM = 2

# Largest supported dimension. Gate matrices are built densely as
# (2^n x 2^n) arrays and non-power-of-two gates fall back to generic
# unitary synthesis, both of which stop scaling beyond this point.
# Circuits, registers, directives and gates all share this bound.
MAX_QUDIT_DIM = 16
