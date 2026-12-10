# SPDX-License-Identifier: MIT
"""Reading full structures, backbone plus side chains.

Atom ordering comes from ``gapdb.sidechain_table()``, which the C++ side owns,
so there is no second copy of the table here to drift out of step with the
codec.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

__all__ = ["Structure", "read_structure", "MAX_SIDE_ATOMS"]

#: Longest side chain in the table (TRP). Mirrors kMaxSideAtoms.
MAX_SIDE_ATOMS = 10


@dataclasses.dataclass
class Structure:
    backbone: np.ndarray        # (3 * n_res, 3) -- N, CA, C per residue
    types: np.ndarray           # (n_res,) int32, index into the table, -1 unknown
    sc_xyz: np.ndarray          # (n_res, MAX_SIDE_ATOMS, 3)
    sc_present: np.ndarray      # (n_res, MAX_SIDE_ATOMS) uint8
    res_names: list             # (n_res,) three-letter codes
    res_ids: np.ndarray         # (n_res,) author numbering
    b_backbone: np.ndarray = None   # (3 * n_res,) B-factor or pLDDT per atom
    chain: str = ""

    def __len__(self) -> int:
        return len(self.types)

    @property
    def n_side_atoms(self) -> int:
        return int(self.sc_present.sum())


def read_structure(path: str, chain: Optional[str] = None) -> Structure:
    """Read a PDB or mmCIF file, keeping residues with a complete N/CA/C."""
    import gemmi

    from gapdb import sidechain_table

    table = sidechain_table()
    index = {name: i for i, (name, _) in enumerate(table)}
    atom_order = {name: {a: k for k, a in enumerate(atoms)}
                  for name, atoms in table}

    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    if not len(st):
        raise ValueError(f"{path}: no models")

    target = None
    for ch in st[0]:
        if chain is None or ch.name == chain:
            target = ch
            break
    if target is None:
        raise ValueError(f"{path}: no chain {chain!r}")

    bb, types, names, ids, bfac = [], [], [], [], []
    sc_xyz, sc_present = [], []
    for res in target:
        got = {}
        for aname in ("N", "CA", "C"):
            a = res.find_atom(aname, "*")
            if a is not None:
                got[aname] = [a.pos.x, a.pos.y, a.pos.z]
        if len(got) != 3:
            continue
        bb += [got["N"], got["CA"], got["C"]]
        bfac += [res.find_atom(a, "*").b_iso for a in ("N", "CA", "C")]
        names.append(res.name)
        ids.append(res.seqid.num)
        types.append(index.get(res.name, -1))

        xyz = np.zeros((MAX_SIDE_ATOMS, 3))
        pres = np.zeros(MAX_SIDE_ATOMS, dtype=np.uint8)
        order = atom_order.get(res.name)
        if order:
            for a in res:
                k = order.get(a.name)
                if k is not None:
                    xyz[k] = (a.pos.x, a.pos.y, a.pos.z)
                    pres[k] = 1
        sc_xyz.append(xyz)
        sc_present.append(pres)

    if not bb:
        raise ValueError(f"{path}: chain {target.name} has no complete residues")

    return Structure(
        backbone=np.asarray(bb, dtype=np.float64),
        types=np.asarray(types, dtype=np.int32),
        sc_xyz=np.asarray(sc_xyz, dtype=np.float64),
        sc_present=np.asarray(sc_present, dtype=np.uint8),
        res_names=names,
        res_ids=np.asarray(ids, dtype=np.int32),
        b_backbone=np.asarray(bfac, dtype=np.float64),
        chain=target.name,
    )
