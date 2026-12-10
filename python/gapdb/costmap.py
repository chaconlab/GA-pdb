# SPDX-License-Identifier: MIT
"""CGA orientational cost maps.

Reference: A. Pepe, J. Lasenby & P. Chacon, "Geometric algebra models of
proteins for three-dimensional structure prediction", EasyChair preprint 8688
(2022).

The published cost (lambda_1 = 0, purely orientational) has a closed form. For
unit plane normals ``n_i`` of the ``{N, CA, C}`` triplets,

    C_ij = 2 - 2 * cos(phi/2),      cos(phi) = n_i . n_j

exactly -- see the long note in ``include/gapdb/costmap.hpp``. So the whole map
is the Gram matrix of the normals put through an elementwise transform, which is
one BLAS call rather than an O(N^2) loop over 7-component geometric products.
``tests/test_costmap.cpp`` checks this against the general rotor path.

Two consequences worth knowing when interpreting these maps: the metric has a
single degree of freedom, so it cannot see relative rotation about the shared
normal, and because cosine is even it is blind to chirality.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np

__all__ = [
    "Backbone",
    "read_backbone",
    "plane_normals",
    "backbone_dihedrals",
    "torsion_cost_maps",
    "secondary_structure",
    "cost_map",
    "distance_map",
    "contact_map",
]

#: Default CA-CA masking distance, in angstrom (preprint Eq. 9).
DEFAULT_CUTOFF = 15.0


@dataclasses.dataclass
class Backbone:
    """Backbone atoms of the residues that have a complete ``N, CA, C``."""

    n: np.ndarray  # (R, 3)
    ca: np.ndarray  # (R, 3)
    c: np.ndarray  # (R, 3)
    res_ids: np.ndarray  # (R,) author sequence numbers
    chain: str = ""

    def __len__(self) -> int:
        return len(self.ca)


def read_backbone(path: str, chain: Optional[str] = None) -> Backbone:
    """Read a PDB or mmCIF file with gemmi and extract the backbone.

    Residues missing any of ``N``, ``CA`` or ``C`` are skipped, since they
    define no plane. If ``chain`` is None the first polymer chain is used.
    """
    import gemmi

    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()

    if not len(st):
        raise ValueError(f"{path}: no models")
    model = st[0]

    target = None
    for ch in model:
        if chain is None or ch.name == chain:
            target = ch
            break
    if target is None:
        names = ", ".join(c.name for c in model)
        raise ValueError(f"{path}: no chain {chain!r} (have: {names})")

    nn, caa, cc, ids = [], [], [], []
    for res in target:
        got = {}
        for aname in ("N", "CA", "C"):
            atom = res.find_atom(aname, "*")
            if atom is not None:
                got[aname] = [atom.pos.x, atom.pos.y, atom.pos.z]
        if len(got) == 3:
            nn.append(got["N"])
            caa.append(got["CA"])
            cc.append(got["C"])
            ids.append(res.seqid.num)

    if not caa:
        raise ValueError(f"{path}: chain {target.name} has no complete residues")

    return Backbone(
        n=np.asarray(nn, dtype=np.float64),
        ca=np.asarray(caa, dtype=np.float64),
        c=np.asarray(cc, dtype=np.float64),
        res_ids=np.asarray(ids, dtype=np.int32),
        chain=target.name,
    )


def plane_normals(bb: Backbone) -> np.ndarray:
    """Unit normals of the ``{N, CA, C}`` planes, shape ``(R, 3)``."""
    v = np.cross(bb.n - bb.ca, bb.c - bb.ca)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("degenerate N-CA-C triplet (collinear atoms)")
    return v / norms


def cost_map(
    bb: Backbone,
    cutoff: Optional[float] = DEFAULT_CUTOFF,
    lambda_r: float = 0.0,
) -> np.ndarray:
    """Orientational cost map, shape ``(R, R)``, values in ``[0, 2]``.

    ``cutoff`` zeroes pairs whose CA atoms are at least that far apart; pass
    None to leave the map dense. ``lambda_r`` must be 0 -- the translational
    term is only available in the C++ general path, which is what the
    alternative metrics in the original ``cost_maps_cay.py`` explored.
    """
    if lambda_r != 0.0:
        raise NotImplementedError(
            "lambda_r != 0 needs the full rotor; use the C++ cost_general()"
        )

    nrm = plane_normals(bb)
    gram = nrm @ nrm.T  # the SYRK
    np.clip(gram, -1.0, 1.0, out=gram)
    m = 2.0 - 2.0 * np.sqrt((1.0 + gram) * 0.5)
    np.fill_diagonal(m, 0.0)

    if cutoff is not None and cutoff > 0:
        m[distance_map(bb) >= cutoff] = 0.0
    return m


def distance_map(bb: Backbone) -> np.ndarray:
    """CA-CA Euclidean distance map, shape ``(R, R)``."""
    d = bb.ca[:, None, :] - bb.ca[None, :, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", d, d))


def contact_map(bb: Backbone, cutoff: float = DEFAULT_CUTOFF) -> np.ndarray:
    """Binary CA-CA contact map at ``cutoff`` angstrom (preprint Eq. 7).

    Note the preprint states 15 A for the contact map, which is unusually
    permissive -- 8 A is the common convention. The default here follows the
    preprint; pass ``cutoff=8.0`` for the conventional map.
    """
    m = (distance_map(bb) < cutoff).astype(np.float64)
    np.fill_diagonal(m, 0.0)
    return m


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray,
              p3: np.ndarray) -> np.ndarray:
    """Signed dihedral angle in ``[-pi, pi]`` for batches of 4 points ``(..., 3)``."""
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1_u = b1 / np.maximum(b1_norm, 1e-12)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_u, v) * w, axis=-1)
    return np.arctan2(y, x)


def backbone_dihedrals(bb: Backbone) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-residue ``(phi, psi, omega)`` backbone torsions in radians, shape ``(R,)``.

    Termini and residues adjacent to a peptide chain break (C-N distance
    outside ``[1.0, 1.6] A``) are set to ``NaN``.
    """
    r = len(bb)
    phi = np.full(r, np.nan, dtype=np.float64)
    psi = np.full(r, np.nan, dtype=np.float64)
    omega = np.full(r, np.nan, dtype=np.float64)
    if r < 2:
        return phi, psi, omega

    cn = np.linalg.norm(bb.n[1:] - bb.c[:-1], axis=1)
    bonded = (cn >= 1.0) & (cn <= 1.6)
    idx = np.nonzero(bonded)[0]
    if len(idx):
        # phi[i+1] = C[i] - N[i+1] - CA[i+1] - C[i+1]
        phi[idx + 1] = _dihedral(bb.c[idx], bb.n[idx + 1], bb.ca[idx + 1], bb.c[idx + 1])
        # psi[i] = N[i] - CA[i] - C[i] - N[i+1]
        psi[idx] = _dihedral(bb.n[idx], bb.ca[idx], bb.c[idx], bb.n[idx + 1])
        # omega[i+1] = CA[i] - C[i] - N[i+1] - CA[i+1]
        omega[idx + 1] = _dihedral(bb.ca[idx], bb.c[idx], bb.n[idx + 1], bb.ca[idx + 1])
    return phi, psi, omega


def torsion_cost_maps(
    bb: Backbone,
    cutoff: Optional[float] = DEFAULT_CUTOFF,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairwise rotor cost maps ``(C_phi, C_psi, C_omega)``, each ``(R, R)`` in ``[0, 2]``.

    Uses the same cyclic rotor cost as ``cost_map``:
    ``C_ij = 2 - 2 * cos(delta_ij / 2)`` where ``delta_ij`` is the shortest
    angular difference ``wrap(theta_i - theta_j)`` in ``[-pi, pi]``.
    Pairs with undefined terminal/break angles or CA-CA >= ``cutoff`` are zeroed.
    """
    phi, psi, omega = backbone_dihedrals(bb)
    mask = distance_map(bb) >= cutoff if (cutoff is not None and cutoff > 0) else None

    maps = []
    for ang in (phi, psi, omega):
        valid = np.isfinite(ang)
        a = np.where(valid, ang, 0.0)
        diff = (a[:, None] - a[None, :] + np.pi) % (2.0 * np.pi) - np.pi
        m = 2.0 - 2.0 * np.cos(0.5 * diff)
        m[~(valid[:, None] & valid[None, :])] = 0.0
        np.fill_diagonal(m, 0.0)
        if mask is not None:
            m[mask] = 0.0
        maps.append(m)
    return maps[0], maps[1], maps[2]


def secondary_structure(bb: Backbone) -> np.ndarray:
    """Assign 3-state secondary structure (``'H'``, ``'E'``, ``'C'``) via DSSP H-bonds.

    Reconstructs ideal peptide-plane carbonyl ``O`` and amide ``H`` atoms from
    the backbone ``{N, CA, C}`` coordinates, evaluates the Kabsch-Sander
    electrostatic H-bond energy (``E < -0.5 kcal/mol``), and identifies
    helices (``'H'``: alpha and 3_10), beta-strands (``'E'``: parallel and
    antiparallel ladders of length >= 2), and coil (``'C'``).

    Returns a 1-D numpy string array of shape ``(R,)`` with dtype ``'U1'``.
    """
    r = len(bb)
    ss = np.full(r, "C", dtype="U1")
    if r < 4:
        return ss

    cn = np.linalg.norm(bb.n[1:] - bb.c[:-1], axis=1)
    bonded = (cn >= 1.0) & (cn <= 1.6)
    idx = np.nonzero(bonded)[0]
    if not len(idx):
        return ss

    o_pos = np.full((r, 3), np.nan, dtype=np.float64)
    h_pos = np.full((r, 3), np.nan, dtype=np.float64)

    # Ideal peptide-plane carbonyl O[i] (1.231 A) and amide H[i+1] (1.01 A).
    v1 = bb.ca[idx] - bb.c[idx]
    v1 /= np.maximum(np.linalg.norm(v1, axis=1, keepdims=True), 1e-12)
    v2 = bb.n[idx + 1] - bb.c[idx]
    v2 /= np.maximum(np.linalg.norm(v2, axis=1, keepdims=True), 1e-12)
    bo = -(v1 + v2)
    bo /= np.maximum(np.linalg.norm(bo, axis=1, keepdims=True), 1e-12)
    o_pos[idx] = bb.c[idx] + 1.231 * bo

    u1 = bb.c[idx] - bb.n[idx + 1]
    u1 /= np.maximum(np.linalg.norm(u1, axis=1, keepdims=True), 1e-12)
    u2 = bb.ca[idx + 1] - bb.n[idx + 1]
    u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-12)
    bh = -(u1 + u2)
    bh /= np.maximum(np.linalg.norm(bh, axis=1, keepdims=True), 1e-12)
    h_pos[idx + 1] = bb.n[idx + 1] + 1.01 * bh

    def _pdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = a[:, None, :] - b[None, :, :]
        return np.sqrt(np.einsum("ijk,ijk->ij", d, d))

    # hb[donor, acceptor]: N-H of donor -> C=O of acceptor.
    r_on = _pdist(bb.n, o_pos)
    r_ch = _pdist(h_pos, bb.c)
    r_oh = _pdist(h_pos, o_pos)
    r_cn = _pdist(bb.n, bb.c)
    with np.errstate(divide="ignore", invalid="ignore"):
        energy = 27.888 * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)

    valid_d = np.isfinite(h_pos[:, 0])
    valid_a = np.isfinite(o_pos[:, 0])
    ii, jj = np.ogrid[:r, :r]
    hb = (energy < -0.5) & valid_d[:, None] & valid_a[None, :] & (np.abs(ii - jj) >= 2)

    # Alpha-helices (two consecutive 4-turns) and 3_10 helices (two 3-turns).
    t4 = np.array([bool(hb[i + 4, i]) and bonded[i : i + 4].all() for i in range(r - 4)])
    for i in range(len(t4) - 1):
        if t4[i] and t4[i + 1]:
            ss[i + 1 : i + 5] = "H"

    t3 = np.array([bool(hb[i + 3, i]) and bonded[i : i + 3].all() for i in range(r - 3)])
    for i in range(len(t3) - 1):
        if t3[i] and t3[i + 1]:
            for k in range(i + 1, i + 4):
                if ss[k] == "C":
                    ss[k] = "H"

    # Parallel and antiparallel beta-bridges; promote ladders of length >= 2 to 'E'.
    par = np.zeros((r, r), dtype=bool)
    anti = np.zeros((r, r), dtype=bool)
    for i in range(1, r - 1):
        for j in range(i + 3, r - 1):
            if (hb[j, i - 1] and hb[i + 1, j]) or (hb[i, j - 1] and hb[j + 1, i]):
                par[i, j] = par[j, i] = True
            if (hb[i, j] and hb[j, i]) or (hb[i + 1, j - 1] and hb[j + 1, i - 1]):
                anti[i, j] = anti[j, i] = True

    in_ladder = np.zeros(r, dtype=bool)
    for i in range(1, r - 1):
        for j in range(i + 3, r - 1):
            if par[i, j] and (
                (i + 1 < r and j + 1 < r and par[i + 1, j + 1])
                or (i - 1 >= 0 and j - 1 >= 0 and par[i - 1, j - 1])
            ):
                in_ladder[i] = in_ladder[j] = True
            if anti[i, j] and (
                (i + 1 < r and j - 1 >= 0 and anti[i + 1, j - 1])
                or (i - 1 >= 0 and j + 1 < r and anti[i - 1, j + 1])
            ):
                in_ladder[i] = in_ladder[j] = True

    for i in range(r):
        if in_ladder[i] and ss[i] != "H":
            ss[i] = "E"
    return ss
