# SPDX-License-Identifier: MIT
"""End-to-end checks of the Python surface.

Mirrors tests/test_roundtrip.cpp through the bindings, and additionally checks
that the batch path agrees with the single-chain one.
"""

import math

import numpy as np
import pytest

import gapdb

DEG = math.pi / 180.0
GEOM = dict(l_nca=1.458, l_cac=1.523, l_cn=1.328,
            t_ncac=111.2 * DEG, t_cacn=117.2 * DEG, t_cnca=121.7 * DEG)


def backbone_ic(n_res, omega=180 * DEG, phi=-57 * DEG, psi=-47 * DEG):
    """Canonical backbone IC. See the layout note in gapdb.__doc__."""
    n = 3 * n_res
    bond, val, dih = np.zeros(n), np.zeros(n), np.zeros(n)
    for r in range(n_res):
        for off, (b, t, d) in enumerate([
            (GEOM["l_nca"], GEOM["t_cnca"], omega),
            (GEOM["l_cac"], GEOM["t_ncac"], phi),
            (GEOM["l_cn"], GEOM["t_cacn"], psi),
        ], start=1):
            i = 3 * r + off
            if i < n:
                bond[i], val[i], dih[i] = b, math.pi - t, d
    return bond, val, dih


def test_alpha_helix_roundtrip():
    bond, val, dih = backbone_ic(100)
    xyz = gapdb.to_cartesian(bond, val, dih)
    assert xyz.shape == (300, 3)

    b2, v2, d2 = gapdb.to_internal(xyz)
    r = 50
    assert b2[3 * r + 1] == pytest.approx(GEOM["l_nca"], abs=1e-12)
    assert b2[3 * r + 2] == pytest.approx(GEOM["l_cac"], abs=1e-12)
    assert b2[3 * r + 3] == pytest.approx(GEOM["l_cn"], abs=1e-12)
    assert (math.pi - v2[3 * r + 2]) / DEG == pytest.approx(111.2, abs=1e-9)
    assert d2[3 * r + 2] / DEG == pytest.approx(-57.0, abs=1e-9)
    assert d2[3 * r + 3] / DEG == pytest.approx(-47.0, abs=1e-9)
    assert abs(d2[3 * r + 1] / DEG) == pytest.approx(180.0, abs=1e-8)


def test_alpha_helix_geometry():
    bond, val, dih = backbone_ic(60)
    xyz = gapdb.to_cartesian(bond, val, dih)
    ca = xyz[1::3]
    step = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    assert step.mean() == pytest.approx(3.81, abs=0.01)
    rise4 = np.linalg.norm(ca[4:] - ca[:-4], axis=1)
    assert rise4.mean() == pytest.approx(6.44, abs=0.02)


def test_c2n_congruent_to_n2c():
    rng = np.random.default_rng(1234)
    n = 301
    bond = rng.uniform(1.3, 1.6, n)
    val = rng.uniform(0.5, 1.5, n)
    dih = rng.uniform(-math.pi, math.pi, n)
    bond[0] = val[0] = val[1] = dih[0] = dih[1] = dih[2] = 0.0

    fwd = gapdb.to_cartesian(bond, val, dih, direction="n2c")
    rev = gapdb.to_cartesian(bond, val, dih, direction="c2n")

    # Congruent, not identical: each build picks its own lab frame. Compare
    # internal coordinates, which are the rigid-motion invariants, and use the
    # signed dihedral so a mirror image would show up.
    bf, vf, df = gapdb.to_internal(fwd)
    br, vr, dr = gapdb.to_internal(rev)
    s = slice(4, n)
    assert np.abs(bf[s] - br[s]).max() < 1e-11
    assert np.abs(vf[s] - vr[s]).max() < 1e-9
    dd = np.abs((df[s] - dr[s] + math.pi) % (2 * math.pi) - math.pi)
    assert dd.max() < 1e-9


def test_batch_matches_single():
    rng = np.random.default_rng(7)
    n, nb = 151, 16
    bond, val, _ = backbone_ic(n // 3 + 1)
    bond, val = bond[:n], val[:n]
    dihs = rng.uniform(-math.pi, math.pi, (nb, n))
    dihs[:, :3] = 0.0

    batch = gapdb.to_cartesian_batch(bond, val, dihs)
    assert batch.shape == (nb, n, 3)
    for k in range(nb):
        one = gapdb.to_cartesian(bond, val, dihs[k])
        assert np.abs(batch[k] - one).max() == 0.0  # same code path, bitwise


def test_reverse_ic_is_an_involution_on_geometry():
    rng = np.random.default_rng(99)
    n = 61
    bond = rng.uniform(1.3, 1.6, n)
    val = rng.uniform(0.5, 1.5, n)
    dih = rng.uniform(-math.pi, math.pi, n)
    bond[0] = val[0] = val[1] = dih[0] = dih[1] = dih[2] = 0.0
    rb, rv, rd = gapdb.reverse_ic(bond, val, dih)
    # Reversing twice must restore every coordinate that carries geometry.
    bb, vv, ddh = gapdb.reverse_ic(rb, rv, rd)
    assert np.abs(bb[1:] - bond[1:]).max() < 1e-15
    assert np.abs(vv[2:] - val[2:]).max() < 1e-15
    assert np.abs(ddh[3:] - dih[3:]).max() < 1e-15


def test_bad_direction_rejected():
    bond, val, dih = backbone_ic(3)
    with pytest.raises(ValueError):
        gapdb.to_cartesian(bond, val, dih, direction="sideways")


def test_length_mismatch_rejected():
    bond, val, dih = backbone_ic(3)
    with pytest.raises(ValueError):
        gapdb.to_cartesian(bond, val[:-1], dih)


def test_compress_return_decoded_matches_decompress():
    # The encoder hands back what decompress() will produce, bit for bit, so
    # side chains can be placed on it without a second decode.
    bond, val, dih = backbone_ic(80)
    xyz = gapdb.to_cartesian(bond, val, dih)
    for kw in ({}, {"optimize_dihedrals": True},
               {"exact": True, "grid": 0.001}):
        blob, dec = gapdb.compress(xyz, return_decoded=True, **kw)
        assert blob == gapdb.compress(xyz, **kw)
        assert np.array_equal(dec, gapdb.decompress(blob))


def _ca_trace(n_res=150, seed=3):
    # A CA trace with realistic virtual-bond geometry: 3.80 A bonds, one cis
    # (2.9 A), pseudo-angles and pseudo-dihedrals around helix and strand.
    rng = np.random.default_rng(seed)
    bond = np.full(n_res, 3.80)
    bond[40] = 2.90
    val = np.pi - np.radians(rng.choice([91.0, 120.0], n_res) + rng.normal(0, 4, n_res))
    dih = np.radians(rng.choice([50.0, -170.0], n_res) + rng.normal(0, 10, n_res))
    bond[0] = val[:2] = dih[:3] = 0.0
    xyz = gapdb.to_cartesian(bond, val, dih)
    return np.round(xyz, 3)


def test_compress_ca_roundtrip():
    ca = _ca_trace()
    for kw in ({}, {"optimize_dihedrals": True}, {"compact": True},
               {"delta_stride": 10, "t_bits": 11}):
        blob, dec = gapdb.compress_ca(ca, return_decoded=True, **kw)
        out = gapdb.decompress(blob)
        assert gapdb.is_ca_blob(blob)
        assert out.shape == ca.shape
        assert np.array_equal(dec, out)
        assert np.sqrt(((out - ca) ** 2).sum(1).mean()) < 0.08
        assert len(blob) < 5 * len(ca)


def test_compress_ca_exact_and_breaks():
    ca = _ca_trace(200)
    ca = np.concatenate([ca[:90], ca[95:96] + 20.0, ca[110:]])  # gap, lone residue
    blob = gapdb.compress_ca(ca, exact=True, grid=0.001, compact=True)
    out = gapdb.decompress(blob)
    assert np.array_equal(np.rint(out * 1000), np.rint(ca * 1000))


def test_backbone_blob_is_not_ca():
    xyz = gapdb.read_structure(
        "data/pdb_continuous100/" + sorted(
            __import__("os").listdir("data/pdb_continuous100"))[0]).backbone
    blob = gapdb.compress(xyz)
    assert not gapdb.is_ca_blob(blob)
    ca = np.ascontiguousarray(xyz[1::3])
    cb = gapdb.compress_ca(ca, optimize_dihedrals=True)
    assert gapdb.is_ca_blob(cb)
    assert len(cb) < 0.6 * len(blob)
    out = gapdb.decompress(cb)
    assert np.abs(out - ca).max() < 0.2
