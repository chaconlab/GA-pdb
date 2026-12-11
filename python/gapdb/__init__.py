# SPDX-License-Identifier: MIT
"""Geometric algebra tools for protein structures.

Two independent parts:

1. Chain manipulation (with backbone compression as a test case)
    ``to_cartesian``, ``to_internal``, ``to_cartesian_batch`` and
    ``reverse_ic`` wrap the C++ spinor kernel (Chys & Chacon 2012). Internal
    coordinates are three parallel arrays in which slot 0 is unused:
    ``bond[i]`` joins atom ``i-1`` to atom ``i``, ``val[i]`` is pi minus the
    valence angle at atom ``i-1``, and ``dih[i]`` is the torsion about bond
    ``i-1``. Built on top of this engine, ``compress`` / ``decompress`` (plus
    side-chain and B-factor codecs) provide lossy and exact grid-reproducing
    structure compression with hybrid anchoring.

2. Cost maps
    ``cost_map`` and friends, plus ``gapdb.plot`` for rendering
    (Pepe, Lasenby & Chacon 2022). Pure Python; no compiled module needed.
"""

from gapdb.grid import infer_grid  # noqa: F401
from gapdb.structure import (  # noqa: F401
    MAX_SIDE_ATOMS,
    Structure,
    read_structure,
)
from gapdb.costmap import (  # noqa: F401
    Backbone,
    backbone_dihedrals,
    contact_map,
    cost_map,
    distance_map,
    plane_normals,
    read_backbone,
    secondary_structure,
    torsion_cost_maps,
)

__all__ = [
    "Backbone",
    "infer_grid",
    "read_backbone",
    "read_structure",
    "Structure",
    "MAX_SIDE_ATOMS",
    "plane_normals",
    "backbone_dihedrals",
    "torsion_cost_maps",
    "secondary_structure",
    "cost_map",
    "distance_map",
    "contact_map",
]

try:
    from gapdb._core import (  # noqa: F401
        compress,
        compress_ca,
        compress_bfactors,
        compress_sidechains,
        decompress,
        decompress_bfactors,
        decompress_sidechains,
        is_ca_blob,
        sidechain_table,
        reverse_ic,
        to_cartesian,
        to_cartesian_batch,
        to_internal,
    )
except ImportError as exc:  # pragma: no cover
    # Rebind at module scope: Python deletes the `as` target when the except
    # block exits, so a closure over it would raise NameError at call time.
    _IMPORT_ERROR = exc
    _MSG = (
        "gapdb._core is not built; the backbone kernel is unavailable. "
        "Install the package (pip install .) rather than importing from the "
        "source tree. Cost maps work without it."
    )

    def _missing(*_a, **_k):
        raise ImportError(_MSG) from _IMPORT_ERROR

    to_cartesian = to_cartesian_batch = to_internal = reverse_ic = _missing
    compress = decompress = compress_ca = is_ca_blob = _missing
    compress_sidechains = decompress_sidechains = sidechain_table = _missing
    compress_bfactors = decompress_bfactors = _missing
else:
    __all__ += ["to_cartesian", "to_cartesian_batch", "to_internal",
                "reverse_ic", "compress", "decompress", "compress_ca",
                "is_ca_blob",
                "compress_sidechains", "decompress_sidechains",
                "sidechain_table", "compress_bfactors", "decompress_bfactors"]
