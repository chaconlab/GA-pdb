# GA-pdb

Geometric algebra tools for protein structures, in two independent parts:

1. **Chain manipulation** — internal ↔ Cartesian conversion for protein
   backbones via contracted spinor products (Chys & Chacón, 2012), forward,
   backward, and bidirectional, with single-chain and parallel (CPU SIMD,
   threaded, and CUDA GPU) backends. Includes **backbone & side-chain
   compression** as an end-to-end test case.
2. **Cost maps** — conformal geometric algebra orientation maps between
   residue planes (Pepe, Lasenby & Chacón, 2022), with plotting.

Both read and write PDB, mmCIF, and `.gz` files through
[gemmi](https://gemmi.readthedocs.io/) — in Python (`gapdb.read_structure`,
`gapdb.read_backbone`) and in C++ (`include/gapdb/io.hpp` via the `gapdb::io`
CMake target: `read_structure`, `from_gemmi`, `to_gemmi`, `write_pdb`,
`write_mmcif`).

## Install

```sh
pip install .
```

In C++, link `gapdb::core` (header-only, zero dependencies) for the kernels and
codecs, or `gapdb::io` to include `gemmi` PDB/mmCIF/`.gz` I/O.

---

## 1. Chain manipulation

### Construction & bidirectional traversal

Every bond is placed along `σ₁ = x̂`, so each step's two rotors have two zero
components and are stored as `(cos a/2, sin a/2)` pairs. The accumulated spinor
advances as `B[i] = B[i-1]·B(φ)ᵢ·B(θ)ᵢ`, and the bond vector is the first
column of the spinor-to-matrix conversion — the only column needed, since
`b = l·σ₁`. The factor of 2 that conversion carries is folded into the stored
bond lengths and angles are pre-halved, so the inner loop is 25 multiplies and
14 adds with no trigonometry (`include/gapdb/spinor.hpp`,
`include/gapdb/backbone.hpp`, `include/gapdb/internal.hpp`).

Chains can be built **forward** (N→C via `build_n2c` / `build_fwd`) or
**backward** (C→N):

- **State-anchored backward walk (`build_bwd`)**: inverting a single-axis rotor
  negates its sine (`retreat()`), so a chain or block can be walked backwards
  from its C-terminal `(position, spinor)` state with no second kernel and no
  frame-matching pass, then linearly blended with the forward pass.
- **Full-chain C→N reversal (`reverse_ic`)**: remaps the internal-coordinate
  index sequence so the same forward kernel walks from the C-terminus to the
  N-terminus with congruent signed dihedrals.

### Single-chain and batched API

```python
import gapdb

st = gapdb.read_structure("data/pdb_continuous100/1FUA.cif.gz")
bond, val, dih = gapdb.to_internal(st.backbone)

# Single chain: N->C or C->N
xyz_fwd = gapdb.to_cartesian(bond, val, dih, direction="n2c")
xyz_rev = gapdb.to_cartesian(bond, val, dih, direction="c2n")

# Batched ensemble sharing covalent geometry (dih has shape (B, n_atoms))
xyz_batch = gapdb.to_cartesian_batch(bond, val, dih_batch)
```

```cpp
#include "gapdb/io.hpp"
#include "gapdb/internal.hpp"
#include "gapdb/backbone.hpp"

auto st = gapdb::read_structure("data/pdb_continuous100/135L.cif.gz");
std::vector<double> x, y, z;
st.split_backbone_soa(x, y, z);
gapdb::ICChain<double> ic;
gapdb::to_internal(x.data(), y.data(), z.data(), st.n_atoms(), ic);
gapdb::write_mmcif(st, "out.cif");
```

The core C++ kernels (`spinor.hpp`, `backbone.hpp`, `batch.hpp`,
`block_simd.hpp`) are templated on `T` (`double` and `float`, with optional
`renorm_stride` to bound drift in `float`). The Python bindings, codec, and
current CUDA kernel operate in `double` (FP64).

### Parallel versions (CPU and GPU)

The spinor recursion inside a single chain is a serial dependency chain, so
SIMD/GPU width buys nothing *along* one chain. Every parallel backend
parallelises **across** independent units — conformations in an ensemble, or
independently anchored blocks/chains:

| Backend | Scope & precision | Measured |
|---|---|---|
| Scalar C++ (`backbone.hpp`) | single chain / block (`f64`, `f32`) | reference, what tests check |
| CPU SIMD across blocks (`block_simd.hpp`) | NEON/AVX2 lockstep blocks (`f64`, `f32`) | **1.48×** at W=2 double |
| CPU SIMD + threads across conformations (`batch.hpp`) | AoSoA tiled batches (`f64`, `f32`) | **5.2×** (`f64`), **10.3×** (`f32`), 24 threads |
| CPU threaded block decode (`codec.hpp`) | multi-thread block pass (`f64`) | **1.3×** at 60k res; 0.34× at 200 if forced (threshold-guarded) |
| CUDA GPU (`src/backbone_cuda.cu`) | one thread per block or full chain (`f64`) | **5.0×** kernel at 30k atoms, **49×** at 300k atoms (RTX 5090) |

Notes:
- Measured on an Intel Core i9-14900KF (GCC 13.3, single-thread rows pinned to one P-core) and an NVIDIA GeForce RTX 5090 (CUDA 12.9).
- Single-structure CPU threading only pays above ~10k residues; for databases of ordinary proteins, parallelise across structures.
- GPU speedups require batching or keeping device buffers across calls (`DecodeWorkspace`) to amortise PCIe transfer overhead.
- Vectorised and GPU paths match scalar C++ algebraically (minor FMA rounding differences); exact compression mode always uses one fixed reconstruction path.

---

### Test case: Backbone & side-chain compression

Built directly on the spinor chain engine (`include/gapdb/codec.hpp`,
`optimize.hpp`, `sidechain.hpp`, `bfactor.hpp`):

- **Bidirectional, blended blocks:** each block is reconstructed forward from
  its start anchor and backward from the next anchor, then linearly blended by
  distance from each end.
- **Hybrid, break-aware anchoring:** absolute anchors every 200 residues (and at
  every chain break, where C–N distance is outside `[1.0, 1.6] Å`) provide
  random-access reentry points; cheaper delta anchors every 10 residues carry
  accuracy in between, with terminal anchors preserving bidirectional decoding
  before every break.
- **Optional second-pass optimisation (zero format/decoder change):**
  `optimize_dihedrals=True` refines backbone dihedrals per block (Cα-weighted,
  compensated against quantised anchors); `optimize=True` refines each
  residue's side-chain $\chi$ and bond-angle ticks against the decoded backbone.
- **Exact mode:** appends an integer residual on the file's deposition grid
  (`0.001 Å` for PDB, often `0.0001`–`0.00001 Å` for mmCIF; `infer_grid` picks
  it). Decoding returns the parsed input's own doubles bit for bit, including
  the sign of `-0.000` coordinates, which are listed after the residual (a
  flag bit marks the list, so blobs without one are unchanged).
  `bench_datasets` checks bitwise identity for every exact row.
- **Cα-only traces (`encode_ca` / `compress_ca`):** the same machinery on the
  Cα virtual-bond chain — per residue a virtual CA–CA bond (quantised, so cis
  peptides at ~2.9 Å stay in the chain), a virtual bond angle and the Cα
  pseudo-dihedral CA(i−3)–CA(i−2)–CA(i−1)–CA(i). A CA–CA distance outside
  `[2.6, 4.3] Å` is a break; one- and two-residue fragments are stored as
  their anchors. One atom per residue makes anchors relatively three times
  dearer, so the optimum stride moves up: a sweep over (stride, torsion,
  angle, bond bits) puts strides 25–35 on the accuracy/size front, and the
  defaults are tuned at `s=30` (12/10/7 bits, 7-bit delta anchors); `compact`
  uses 11/9/6. Exact mode Rice-codes its residual (−0.48 B/res against fixed
  width). `decompress` recognises the blob (`is_ca_blob`).

```python
import gapdb

st   = gapdb.read_structure("data/pdb_continuous100/1FUA.cif.gz")  # backbone + side chains
blob = gapdb.compress(st.backbone)              # fast single-pass default
xyz  = gapdb.decompress(blob)

# optional 2nd-pass optimisation (lower RMSD, same bitstream & decoder);
# return_decoded also hands back exactly what decompress(blob_opt) will give,
# without a second decode
blob_opt, xyz_opt = gapdb.compress(st.backbone, optimize_dihedrals=True,
                                   return_decoded=True)

# side chains, placed on the reconstructed backbone
sc = gapdb.compress_sidechains(st.backbone, st.types.tolist(),
                               st.sc_xyz, st.sc_present,
                               backbone_decoded=xyz_opt, optimize=True)
types, sc_xyz, present = gapdb.decompress_sidechains(sc, xyz_opt)

# exact: reproduces the input on its own deposition grid
grid = gapdb.infer_grid(st.backbone)            # 1e-3 for PDB, often 1e-5 for mmCIF
blob_ex = gapdb.compress(st.backbone, exact=True, grid=grid)

bf = gapdb.compress_bfactors(st.b_backbone[1::3])  # CA B-factor or pLDDT
b  = gapdb.decompress_bfactors(bf)

# C-alpha only: (n_res, 3) CA trace, s=30 defaults; compact / exact variants
ca      = st.backbone[1::3].copy()
blob_ca = gapdb.compress_ca(ca, optimize_dihedrals=True)          # ~3.65 B/res
blob_cc = gapdb.compress_ca(ca, compact=True, optimize_dihedrals=True)  # ~3.3 B/res
blob_ce = gapdb.compress_ca(ca, exact=True, grid=grid, compact=True,
                            optimize_dihedrals=True)
ca_xyz  = gapdb.decompress(blob_ca)             # (n_res, 3)
```

#### Continuous chains (`data/pdb_continuous100`, 100 X-ray structures, 19,249 residues)

All-atom totals include backbone, side chains, and 1 Cα B-factor/pLDDT per residue; values in parentheses are the **max single-atom deviation** across the dataset. Single-threaded measurements (`bench/compare_foldcomp.py [dir ...]`, one P-core of an i9-14900KF; compress/decompress in kres/s):

| Method | B/res | Backbone RMSD (max) | Side-chain RMSD (max) | All-atom RMSD (max) | Compress | Decompress |
|---|---:|---:|---:|---:|---:|---:|
| [foldcomp](https://github.com/steineggerlab/foldcomp) full | 16.30 | 0.0728 Å (0.288) | 0.1691 Å (3.055) | 0.1404 Å (3.055) | 275.6 | 243.8 |
| foldcomp bb | 16.30 | 0.0728 Å (0.288) | — | — | 492† | 247† |
| foldcomp Cα | 16.30 | 0.0736 Å (0.288) | — | — | 492† | 247† |
| GA-pdb default (`s=10`) | 14.30 | 0.0338 Å (0.137) | 0.0527 Å (0.734) | 0.0454 Å (0.734) | 1382.3 | 1824.3 |
| GA-pdb opt bb+sc (`s=10`) | 14.42 | **0.0205 Å** (**0.105**) | **0.0219 Å** (**0.291**) | **0.0213 Å** (**0.291**) | 165.9 | 1984.6 |
| GA-pdb compact (`s=10, a=0`) | 12.21 | **0.0205 Å** (**0.105**) | 0.0795 Å (0.991) | 0.0611 Å (0.991) | 204.6 | 2397.8 |
| GA-pdb compact bb only (`s=10`) | **7.24** | 0.0338 Å (0.137) | — | — | **3789.6** | **5147.5** |
| GA-pdb compact bb only, opt (`s=10`) | **7.24** | **0.0205 Å** (**0.105**) | — | — | 461.0 | 5135.7 |
| GA-pdb exact (`s=10`, bb+sc) | 31.48 | **0** (0.000) | **0** (0.000) | **0** (0.000) | 164.2 | 1164.8 |
| GA-pdb Cα opt (`s=10`) | 4.21 | 0.0101 Å (0.049) | — | — | 1370† | 10360† |
| GA-pdb Cα (`s=30`) | 3.65 | 0.0297 Å (0.128) | — | — | 8560† | 11840† |
| GA-pdb Cα opt (`s=30`) | 3.65 | 0.0164 Å (0.079) | — | — | 1330† | 11840† |
| GA-pdb Cα compact (`s=30`) | **3.28** | 0.0515 Å (0.214) | — | — | **8800†** | **12070†** |
| GA-pdb Cα compact opt (`s=30`) | **3.28** | 0.0252 Å (0.093) | — | — | 1330† | 12200† |
| GA-pdb Cα exact (`s=30`) | 5.73 | **0** (0.000) | — | — | 1230† | 8880† |

#### Broken chains with missing residues (`data/pdb_broken50`, 50 X-ray structures, 9,440 residues, 53 gaps `3.8–35.6 Å`)

| Method | B/res | Backbone RMSD (max) | Side-chain RMSD (max) | All-atom RMSD (max) | Compress | Decompress |
|---|---:|---:|---:|---:|---:|---:|
| foldcomp full‡ | 16.36 | 1.3619 Å (26.522) | 1.3676 Å (26.479) | 1.3654 Å (26.522) | 262† | 229† |
| foldcomp bb‡ | 16.36 | 1.3619 Å (26.522) | — | — | 467† | 235† |
| foldcomp Cα‡ | 16.36 | 1.3615 Å (26.114) | — | — | 467† | 235† |
| GA-pdb default (`s=10`) | 14.61 | 0.0363 Å (0.159) | 0.0588 Å (0.781) | 0.0502 Å (0.781) | 1374.6 | 1981.1 |
| GA-pdb opt bb+sc (`s=10`) | 14.75 | **0.0226 Å** (**0.125**) | **0.0259 Å** (**0.590**) | **0.0245 Å** (**0.590**) | 161.5 | 1966.7 |
| GA-pdb compact (`s=10, a=0`) | 12.47 | **0.0226 Å** (**0.125**) | 0.0848 Å (0.964) | 0.0652 Å (0.964) | 204.3 | 2388.5 |
| GA-pdb compact bb only (`s=10`) | **7.33** | 0.0363 Å (0.159) | — | — | **3760.6** | 5064.1 |
| GA-pdb compact bb only, opt (`s=10`) | **7.33** | **0.0226 Å** (**0.125**) | — | — | 459.2 | **5080.4** |
| GA-pdb exact (`s=10`, bb+sc) | 35.07 | **0** (0.000) | **0** (0.000) | **0** (0.000) | 159.6 | 1166.7 |
| GA-pdb Cα opt (`s=10`) | 4.33 | 0.0101 Å (0.045) | — | — | 1375† | 10200† |
| GA-pdb Cα (`s=30`) | 3.77 | 0.0316 Å (0.131) | — | — | 8330† | 11570† |
| GA-pdb Cα opt (`s=30`) | 3.77 | 0.0164 Å (0.112) | — | — | 1320† | 11510† |
| GA-pdb Cα compact (`s=30`) | **3.40** | 0.0542 Å (0.223) | — | — | **8500†** | **11750†** |
| GA-pdb Cα compact opt (`s=30`) | **3.40** | 0.0251 Å (0.098) | — | — | 1340† | 11800† |
| GA-pdb Cα exact (`s=30`) | 6.30 | **0** (0.000) | — | — | 1210† | 8470† |

Notes:
- `compact bb only` stores only the backbone (no side chains or B-factors).
- `Cα` rows store only the Cα trace (`compress_ca`); their backbone column is the Cα RMSD. At the same bit widths, `s=30` with `opt` gives 0.0164 Å for 3.65 B/res against 0.0101 Å for 4.21 B/res at `s=10`. Across the full sweep, strides 25–35 hold the size/accuracy front from 3.3 to 4.0 B/res (e.g. `s=30` at 13/10/7 bits reaches 0.0143 Å at 3.77 B/res). `Cα exact` uses the compact widths, the smallest exact setting found; like every exact row it decodes bit-identical to the parsed input.
- `foldcomp bb` / `foldcomp Cα`: foldcomp has no backbone-only or Cα-only mode. Its format stores side-chain torsions for every residue whatever the input holds: a backbone-only PDB compresses to the same bytes, and its decoder rebuilds side chains. A Cα-only PDB crashes it (segfault in `foldcomp.compress`, v1.0.0). These rows are its real files from backbone-only input (N, CA, C, O), with the error over N/CA/C and over Cα respectively, so 16.3 B/res is the least foldcomp can store for those uses.
- ‡ foldcomp on broken chains: it encodes across a missing-residue gap as if the chain were bonded. The worst atom sits right after a gap (e.g. 11LI: gap after residue 415, worst at 416), and the distortion spreads along the chain (up to 9.4 Å even before the first gap). All 48 scored structures exceed 1 Å, against 0.29 Å at most on continuous chains, and the worst is 26.5 Å. It also drops residues in 2 of the 50 structures (12LG, 1EMA: 5 residues), which can't be scored, so its rows cover the other 48 (8,877 residues). The GA-pdb rows cover all 50.
- † Measured while the machine was fully loaded. Each figure is the median of repeated runs pinned to one P-core (7 for GA-pdb Cα, 3 for foldcomp), scaled by the same run's reference row against that row's idle figure above: `GA-pdb default` for GA-pdb Cα, `foldcomp full` on `pdb_continuous100` (275.6 / 243.8) for every foldcomp row, the broken set included (spread ±2%). Re-run on an idle machine to replace them.
- Multi-structure compression (`bench_datasets -j0` on the 24-core i9-14900KF) scales `opt bb+sc (s=10)` from ~166 to ~1510 kres/s on `pdb_continuous100` (~975 kres/s on `pdb_broken50`).

#### GPU side-chain refinement (`src/sidechain_cuda.cu`, `bench/bench_sc_cuda.cu`)

Refinement stage only, RTX 5090 vs 24-core i9-14900KF (including host packing and PCIe transfers):

| Batch | CPU 1 thread | CPU 24 threads | GPU |
|---|---:|---:|---:|
| 1 structure (206 res, `1FUA`) | 0.97 ms | **0.68 ms** | 3.8 ms |
| 100 structures (19k res) | 81 ms | 7.6 ms | **5.0 ms** (4.6 ms compact) |
| 962k residues (`BENCH_REPEAT=50`) | 4.22 s | 0.34 s | **0.044 s** (0.037 s compact) |

Best suited for database-scale batches (~10k+ residues), reaching ~22 Mres/s (**7.7×** the 24-core CPU) at 962k residues; callers that build jobs in the compact wire format (`sc_prepare_dev_job` into `ws.stage()`, then `ws.run_staged()`) skip host packing and reach ~26 Mres/s (`./build/bench_sc_cuda <dir>`).

#### GPU backbone decoding (`src/decode_cuda.cu`)

The whole of `gapdb::decode` on the GPU, one thread per blob: header, block
table, range-coded angles, delta/absolute/terminal anchors, bidirectional blend
and the exact-mode residual. Built for decoding a database of backbone blobs
straight into device memory:

```cpp
#include "src/decode_cuda.cu"   // compile with nvcc; link gapdb::cuda_decode for the flags

// blobs concatenated in `raw`; entry g = raw[rec_off[g], rec_off[g] + rec_len[g])
int bad = gapdb::cuda::decode_backbones(gapdb::cuda::kDecodeBackbone, m, ids, raw, rec_off, rec_len,
                                        /*use_keep=*/0, nullptr, nullptr, out_off, d_rows /* float[*, 3, 3] */);
```

Layouts: `kDecodeCA` (`[*, 3]` float), `kDecodeBackbone` (`[*, 3, 3]` N, CA, C
float), `kDecodeBackboneMean` (`[*, 4, 3]`, plus the chain's mean atom), and
`decode_backbones_f64` (`[*, 3, 3]` double). An optional per-entry keep list
writes only selected residues. It is **bit-exact** with the CPU decoder when
compiled without FMA contraction (`nvcc --fmad=false`, host
`-ffp-contract=off`; the `gapdb::cuda_decode` CMake target adds both):
`tests/test_cuda_decode.cu` compares every double against `gapdb::decode`
over the corpus and codec options, and fails with FMA on. Blobs the kernel
does not take (blocks over 32 residues, angle widths other than the batch's)
are decoded on the host and copied into place. Staging buffers (~2 GiB device
memory by default, `GAPDB_DECODE_*_CAP` to change) persist between calls until
`decode_release()`.

---

## 2. Cost maps

Conformal geometric algebra orientation maps between residue planes
(`include/gapdb/costmap.hpp`, `python/gapdb/costmap.py`, `python/gapdb/plot.py`),
together with pairwise backbone torsion ($\phi, \psi$) rotor cost maps
$C_{ij} = 2 - 2\cos((\theta_i - \theta_j)/2) \in [0, 2]$ and DSSP-based
secondary-structure colouring (`H`/`E`/`C`).
The Python implementation requires no compiled extension.

```python
import gapdb

bb = gapdb.read_backbone("data/pdb_continuous100/1FUA.cif.gz")
m  = gapdb.cost_map(bb)                         # (R, R), values in [0, 2]
ss = gapdb.secondary_structure(bb)              # (R,) in {'H', 'E', 'C'}
m_phi, m_psi, _ = gapdb.torsion_cost_maps(bb)
```

```sh
python -m gapdb.plot data/pdb_continuous100/1FUA.cif.gz -o docs/costmap_1fua.png
python -m gapdb.plot data/pdb_continuous100/1FUA.cif.gz -o docs/torsion_costmaps_1fua.png --mode torsions
```

![Contact, distance, and CGA orientation cost map for 1FUA](docs/costmap_1fua.png)

![Pairwise phi, psi torsion cost maps and secondary-structure-coloured GA cost map for 1FUA](docs/torsion_costmaps_1fua.png)

---

## Build and test

CPU build and tests (with C++ `gemmi` I/O enabled by default):

```sh
cmake -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure
pytest tests/test_python.py
```

With the CUDA backend enabled (requires `nvcc` and an NVIDIA GPU). The CUDA
architecture defaults to `native`, the GPU in the build machine; pass e.g.
`-DCMAKE_CUDA_ARCHITECTURES="89;120"` for a binary that runs natively on
several:

```sh
cmake -B build -G Ninja -DGAPDB_ENABLE_CUDA=ON
cmake --build build && ctest --test-dir build --output-on-failure
```

Add `-DGAPDB_NATIVE=ON` to compile host code with `-march=native` (1–9%
faster on AVX2+FMA, binaries then tied to the host ISA).

Benchmarks:

```sh
./build/bench_backbone 300 100000
./build/bench_block_simd
taskset -c 2 ./build/bench_datasets data/pdb_continuous100 data/pdb_broken50   # pin to one P-core
./build/bench_datasets -j0 data/pdb_continuous100 data/pdb_broken50            # all cores
./build/bench_sc_cuda data/pdb_continuous100                                   # CUDA builds only
python3 bench/compare_foldcomp.py                                              # needs `pip install foldcomp`
```

Twelve `ctest` entries on CPU (fourteen with CUDA enabled) plus the `pytest`
suite cover the spinor algebra, IC round trips, forward/backward and full-chain
bidirectional builds, SIMD block and batched kernels, CUDA device/host-shim/PTX
checks, the GPU whole-blob decoder against `gapdb::decode` bit for bit (`cuda_ptx` generates PTX with clang's NVPTX backend, or with `nvcc`
when that is all there is), C++ `gemmi` I/O (PDB, `.cif.gz`, AFDB read/write), second-pass dihedral
and side-chain optimisation, the compression test case (lossy, exact, chain
breaks, entropy coding, threading, side chains, B-factors), and cost maps.

## Background

- P. Chys & P. Chacón, *Spinor product computations for protein
  conformations*, **J. Comput. Chem.** 33 (2012) 1717.
- A. Pepe, J. Lasenby & P. Chacón, *Geometric algebra models of proteins for
  three-dimensional structure prediction*, EasyChair preprint 8688 (2022).

## License

MIT. See [LICENSE](LICENSE).
