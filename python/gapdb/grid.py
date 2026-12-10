# SPDX-License-Identifier: MIT
"""Detecting the coordinate grid a structure was deposited on.

"Exact" compression is exact with respect to a declared grid, so that grid has
to match what the file actually carries. It is not a constant: a PDB file
writes 3 decimals, but mmCIF files in the wild carry 4 or 5. Declaring a grid
coarser than the data makes every coordinate sitting exactly halfway between
two grid points a rounding tie, where different rounding conventions disagree
by one unit -- which looks like corruption but is not.
"""

from __future__ import annotations

import numpy as np

__all__ = ["infer_grid"]

#: Grids to consider, coarsest first.
_CANDIDATES = (1e-3, 1e-4, 1e-5, 1e-6)


def infer_grid(xyz: np.ndarray, tol: float = 1e-9) -> float:
    """Coarsest grid on which every coordinate lands exactly.

    Falls back to the finest candidate if none fits, which makes `exact` mode
    pay for precision rather than silently lose it.
    """
    a = np.asarray(xyz, dtype=np.float64).ravel()
    if a.size == 0:
        return _CANDIDATES[0]
    scale = max(1.0, float(np.abs(a).max()))
    for g in _CANDIDATES:
        r = a / g
        if np.abs(r - np.rint(r)).max() <= tol * scale / g:
            return g
    return _CANDIDATES[-1]
