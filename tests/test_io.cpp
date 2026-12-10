// SPDX-License-Identifier: MIT
//
// End-to-end C++ gemmi I/O test: reading PDB, .cif.gz and AFDB structures,
// running the spinor chain engine, codecs and cost maps directly in C++, and
// writing back to PDB and mmCIF with round-trip verification.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/bfactor.hpp"
#include "gapdb/codec.hpp"
#include "gapdb/costmap.hpp"
#include "gapdb/internal.hpp"
#include "gapdb/io.hpp"
#include "gapdb/sidechain.hpp"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-52s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

static double rmsd_of(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    const std::size_t n = a.size() / 3;
    for (std::size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) {
            const double d = a[3 * i + c] - b[3 * i + c];
            s += d * d;
        }
    return n ? std::sqrt(s / double(n)) : 0.0;
}

static double max_abs_diff(const std::vector<double>& a,
                           const std::vector<double>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

int main() {
    char buf[256];

    std::puts("== 1. read .cif.gz and .pdb.gz via C++ gemmi ==");
    {
        const Structure cif = read_structure("data/pdb_continuous100/135L.cif.gz");
        std::snprintf(buf, sizeof buf, "chain %s, %zu res, %zu bb atoms, %zu sc atoms",
                      cif.chain.c_str(), cif.n_res(), cif.n_atoms(),
                      cif.n_side_atoms());
        check(cif.n_res() > 50 && cif.n_atoms() == 3 * cif.n_res() &&
                  cif.n_side_atoms() > 100,
              "read gzipped mmCIF (data/pdb_continuous100/135L.cif.gz)", buf);

        const Structure brk = read_structure("data/pdb_broken50/10AK.cif.gz");
        std::snprintf(buf, sizeof buf, "chain %s, %zu res, %zu bb atoms, %zu sc atoms",
                      brk.chain.c_str(), brk.n_res(), brk.n_atoms(),
                      brk.n_side_atoms());
        check(brk.n_res() > 100 && brk.n_atoms() == 3 * brk.n_res() &&
                  brk.n_side_atoms() > 200,
              "read broken mmCIF (data/pdb_broken50/10AK.cif.gz)", buf);

        const Structure af = read_structure("data/afdb/AF-P42345.pdb.gz");
        std::snprintf(buf, sizeof buf, "chain %s, %zu res, %zu bb atoms",
                      af.chain.c_str(), af.n_res(), af.n_atoms());
        check(af.n_res() > 2000 && af.n_atoms() == 3 * af.n_res(),
              "read gzipped AlphaFold PDB (data/afdb/AF-P42345.pdb.gz)", buf);
    }

    std::puts("\n== 2. full C++ pipeline: chain IC, codec, sidechains, B, cost map ==");
    {
        const Structure st = read_structure("data/pdb_continuous100/1FUA.cif.gz");
        std::vector<double> x, y, z;
        st.split_backbone_soa(x, y, z);

        // Chain manipulation round-trip: Cartesian -> IC -> Cartesian -> IC.
        ICChain<double> ic, ic2;
        to_internal(x.data(), y.data(), z.data(), st.n_atoms(), ic);
        ICPrepared<double> p;
        prepare(ic, p);
        std::vector<double> rx(st.n_atoms()), ry(st.n_atoms()), rz(st.n_atoms());
        build_n2c(p, rx.data(), ry.data(), rz.data());
        to_internal(rx.data(), ry.data(), rz.data(), st.n_atoms(), ic2);
        double db = 0, dv = 0, dd = 0;
        for (std::size_t i = 4; i < st.n_atoms(); ++i) {
            db = std::max(db, std::fabs(ic2.bond[i] - ic.bond[i]));
            dv = std::max(dv, std::fabs(ic2.val[i] - ic.val[i]));
            double d = std::fabs(ic2.dih[i] - ic.dih[i]);
            if (d > M_PI) d = std::fabs(d - 2.0 * M_PI);
            dd = std::max(dd, d);
        }
        std::snprintf(buf, sizeof buf, "db %.2e A, dv %.2e rad, dd %.2e rad",
                      db, dv, dd);
        check(db < 1e-11 && dv < 1e-10 && dd < 1e-10,
              "real PDB IC -> spinor -> IC round-trip", buf);

        // Backbone + side-chain + B-factor codec round-trip.
        CodecParams prm;
        const auto bb_blob = encode(st.backbone.data(), st.n_atoms(), prm);
        const auto bb_dec = decode(bb_blob.data(), bb_blob.size());
        const double bb_rmsd = rmsd_of(st.backbone, bb_dec);

        const auto sc_blob = encode_sidechains(
            st.backbone.data(), st.sidechains, 9, nullptr, 6, 0, false, 0.001,
            bb_dec.data());
        const SideChains sc_dec =
            decode_sidechains(sc_blob.data(), sc_blob.size(), bb_dec.data());
        double sc_s2 = 0.0;
        std::size_t sc_cnt = 0;
        for (std::size_t r = 0; r < st.n_res(); ++r) {
            for (std::size_t k = 0; k < kMaxSideAtoms; ++k) {
                const std::size_t idx = r * kMaxSideAtoms + k;
                if (!st.sidechains.present[idx]) continue;
                for (int c = 0; c < 3; ++c) {
                    const double d = st.sidechains.xyz[3 * idx + c] -
                                     sc_dec.xyz[3 * idx + c];
                    sc_s2 += d * d;
                }
                ++sc_cnt;
            }
        }
        const double sc_rmsd = sc_cnt ? std::sqrt(sc_s2 / double(sc_cnt)) : 0.0;

        const auto b_blob = encode_bfactors(st.b_backbone.data(),
                                            st.b_backbone.size(), 0.1);
        const auto b_dec = decode_bfactors(b_blob.data(), b_blob.size());
        const double b_err = max_abs_diff(st.b_backbone, b_dec);

        std::snprintf(buf, sizeof buf,
                      "bb %.4f A, sc %.4f A (%zu atoms), max |dB| %.3f",
                      bb_rmsd, sc_rmsd, sc_cnt, b_err);
        check(bb_rmsd < 0.05 && sc_rmsd < 0.08 && b_err <= 0.051,
              "C++ backbone + sidechain + B-factor compression", buf);

        // Cost map directly on gemmi-loaded backbone.
        std::vector<double> cmap(st.n_res() * st.n_res(), 0.0);
        cost_map(x.data(), y.data(), z.data(), st.n_res(), 15.0, cmap.data());
        double cmin = 999.0, cmax = -1.0;
        for (double v : cmap) { cmin = std::min(cmin, v); cmax = std::max(cmax, v); }
        std::snprintf(buf, sizeof buf, "%zux%zu map, range [%.3f, %.3f]",
                      st.n_res(), st.n_res(), cmin, cmax);
        check(cmin >= 0.0 && cmax <= 2.0 && cmax > 1.0,
              "C++ cost_map on gemmi-loaded backbone", buf);
    }

    std::puts("\n== 3. write PDB and mmCIF and round-trip back via gemmi ==");
    {
        const Structure st = read_structure("data/pdb_continuous100/1FUA.cif.gz");
        const auto tmpdir = std::filesystem::temp_directory_path();
        const std::string pdb_out = (tmpdir / "gapdb_test_io.pdb").string();
        const std::string cif_out = (tmpdir / "gapdb_test_io.cif").string();

        write_pdb(st, pdb_out, "1FUA");
        write_mmcif(st, cif_out, "1FUA");

        const Structure from_pdb = read_structure(pdb_out);
        const Structure from_cif = read_structure(cif_out);

        const double pdb_bb_diff = max_abs_diff(st.backbone, from_pdb.backbone);
        const double cif_bb_diff = max_abs_diff(st.backbone, from_cif.backbone);
        const double pdb_sc_diff = max_abs_diff(st.sidechains.xyz, from_pdb.sidechains.xyz);
        const double cif_sc_diff = max_abs_diff(st.sidechains.xyz, from_cif.sidechains.xyz);
        const double pdb_b_diff = max_abs_diff(st.b_backbone, from_pdb.b_backbone);
        const double cif_b_diff = max_abs_diff(st.b_backbone, from_cif.b_backbone);

        std::filesystem::remove(pdb_out);
        std::filesystem::remove(cif_out);

        std::snprintf(buf, sizeof buf,
                      "bb %.1e A, sc %.1e A, B %.1e, %zu res, %zu sc atoms",
                      pdb_bb_diff, pdb_sc_diff, pdb_b_diff, from_pdb.n_res(),
                      from_pdb.n_side_atoms());
        check(from_pdb.n_res() == st.n_res() &&
                  from_pdb.n_side_atoms() == st.n_side_atoms() &&
                  pdb_bb_diff < 1e-3 && pdb_sc_diff < 1e-3 && pdb_b_diff < 0.02,
              "write_pdb -> read_structure round-trip", buf);

        std::snprintf(buf, sizeof buf,
                      "bb %.1e A, sc %.1e A, B %.1e, %zu res, %zu sc atoms",
                      cif_bb_diff, cif_sc_diff, cif_b_diff, from_cif.n_res(),
                      from_cif.n_side_atoms());
        check(from_cif.n_res() == st.n_res() &&
                  from_cif.n_side_atoms() == st.n_side_atoms() &&
                  cif_bb_diff < 1e-3 && cif_sc_diff < 1e-3 && cif_b_diff < 0.02,
              "write_mmcif -> read_structure round-trip", buf);
    }

    std::puts("\n== 4. real mmCIF corpus with chain breaks (data/pdb_broken50) ==");
    {
        std::size_t n_loaded = 0, n_broken = 0;
        double worst_rmsd = 0.0;
        for (const auto& entry : std::filesystem::directory_iterator("data/pdb_broken50")) {
            if (entry.path().extension() != ".gz") continue;
            const Structure st = read_structure(entry.path().string());
            if (st.n_res() < 5) continue;
            ++n_loaded;
            const auto segs = block_starts(st.backbone.data(), st.n_atoms(), 0);
            if (segs.size() > 1) ++n_broken;
            CodecParams prm;
            const auto blob = encode(st.backbone.data(), st.n_atoms(), prm);
            const auto dec = decode(blob.data(), blob.size());
            worst_rmsd = std::max(worst_rmsd, rmsd_of(st.backbone, dec));
            if (n_loaded >= 25) break;
        }
        std::snprintf(buf, sizeof buf,
                      "loaded %zu .cif.gz files (%zu with chain breaks), worst RMSD %.4f A",
                      n_loaded, n_broken, worst_rmsd);
        check(n_loaded >= 20 && n_broken >= 1 && worst_rmsd < 0.15,
              "read & compress real .cif.gz structures in C++", buf);
    }

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
