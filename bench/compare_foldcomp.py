#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare foldcomp and GA-pdb on data/pdb_continuous100, and evaluate GA-pdb
alone on data/pdb_broken50 (50 structures with missing-residue chain breaks).
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time
import numpy as np
import gemmi
import foldcomp


def load_chain_pdb(path: str):
    """Load chain 0 with gemmi (matching gapdb::read_structure) and return
    (pid, pdb_str, bb_xyz, sc_map) for fair apples-to-apples comparison."""
    pid = os.path.basename(path).split(".")[0]
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    ch = st[0][0]
    st1 = gemmi.Structure()
    m = gemmi.Model("1")
    c = gemmi.Chain(ch.name[:1] or "A")
    bb = []
    sc_atoms = []  # list of dict(atom_name -> np.array(3)) per residue
    for idx, r in enumerate(ch):
        a = [r.find_atom(x, "*") for x in ("N", "CA", "C")]
        if not all(a):
            continue
        r_copy = r.clone()
        # Renumber positively from 1 so foldcomp's uint16 resseq formatting
        # does not overflow 4 columns on negative PDB residue numbers (e.g. -2 -> 65534).
        r_copy.seqid = gemmi.SeqId(idx + 1, " ")
        c.add_residue(r_copy)
        bb += [[x.pos.x, x.pos.y, x.pos.z] for x in a]
        sc = {}
        for atom in r:
            if atom.name not in ("N", "CA", "C"):
                sc[atom.name] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
        sc_atoms.append(sc)
    m.add_chain(c)
    st1.add_model(m)
    st1.setup_entities()
    return pid, st1.make_pdb_string(), np.asarray(bb, dtype=np.float64), sc_atoms


def bench_foldcomp(directory: str):
    files = sorted(glob.glob(os.path.join(directory, "*.cif.gz")))
    prepared = [load_chain_pdb(f) for f in files]

    n_res = n_bytes = 0
    bb_s2 = sc_s2 = 0.0
    bb_cnt = sc_cnt = 0
    bb_worst = sc_worst = 0.0
    t_comp = t_decomp = 0.0

    for pid, pdb_str, bb_ref, sc_ref in prepared:
        t0 = time.perf_counter()
        fcz = foldcomp.compress(pid, pdb_str)
        t_comp += time.perf_counter() - t0

        t0 = time.perf_counter()
        _, out_pdb = foldcomp.decompress(fcz)
        t_decomp += time.perf_counter() - t0

        st_out = gemmi.read_pdb_string(out_pdb)
        ch_out = st_out[0][0]
        bb_out, sc_out = [], []
        for r in ch_out:
            a = [r.find_atom(x, "*") for x in ("N", "CA", "C")]
            if not all(a):
                continue
            bb_out += [[x.pos.x, x.pos.y, x.pos.z] for x in a]
            sc = {}
            for atom in r:
                if atom.name not in ("N", "CA", "C"):
                    sc[atom.name] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
            sc_out.append(sc)
        bb_out = np.asarray(bb_out, dtype=np.float64)
        assert len(bb_out) == len(bb_ref), f"{pid}: len mismatch {len(bb_out)} vs {len(bb_ref)}"

        d2 = ((bb_ref - bb_out) ** 2).sum(axis=1)
        bb_s2 += float(d2.sum())
        bb_cnt += len(d2)
        bb_worst = max(bb_worst, float(np.sqrt(d2.max())))

        for r_ref, r_out in zip(sc_ref, sc_out):
            for name, p_ref in r_ref.items():
                p_out = r_out.get(name)
                if p_out is not None:
                    d2_sc = float(((p_ref - p_out) ** 2).sum())
                    sc_s2 += d2_sc
                    sc_worst = max(sc_worst, float(np.sqrt(d2_sc)))
                    sc_cnt += 1

        n_res += len(bb_ref) // 3
        n_bytes += len(fcz)

    bb_rmsd = np.sqrt(bb_s2 / bb_cnt)
    sc_rmsd = np.sqrt(sc_s2 / sc_cnt) if sc_cnt else 0.0
    all_rmsd = np.sqrt((bb_s2 + sc_s2) / (bb_cnt + sc_cnt))
    all_worst = max(bb_worst, sc_worst)
    print(f"\n=== foldcomp on {directory}: {len(files)} structures, {n_res} residues ===")
    print(
        f"  {'foldcomp':<28} | {n_bytes/n_res:5.2f} B/res (all atoms)           "
        f"| bb {bb_rmsd:.4f} (max {bb_worst:.3f}) | sc {sc_rmsd:.4f} (max {sc_worst:.3f}) "
        f"| all {all_rmsd:.4f} (max {all_worst:.3f}) A | comp {n_res/1000/t_comp:5.1f} decomp {n_res/1000/t_decomp:5.1f} kres/s"
    )


def main():
    bench_foldcomp("data/pdb_continuous100")
    bin_path = "./build/bench_datasets"
    if os.path.exists(bin_path):
        subprocess.run([bin_path, "data/pdb_continuous100", "data/pdb_broken50"], check=True)


if __name__ == "__main__":
    main()
