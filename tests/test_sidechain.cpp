// SPDX-License-Identifier: MIT
//
// Side-chain round trips. The geometry table is derived from real structures,
// so these checks use synthetic residues built from the table itself: if
// placement and measurement are consistent, a chain built from known torsions
// must come back with those torsions.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "gapdb/sidechain.hpp"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-48s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

int main() {
    char buf[200];
    std::mt19937 g(31);
    std::uniform_real_distribution<double> ud(-M_PI, M_PI);
    std::uniform_real_distribution<double> pos(-20.0, 20.0);

    std::puts("== table sanity ==");
    {
        std::size_t with_chi = 0, atoms = 0;
        int max_chi = 0;
        for (std::size_t i = 0; i < kScTableSize; ++i) {
            atoms += kScTable[i].n_atoms;
            if (kScTable[i].n_chi > 0) ++with_chi;
            if (kScTable[i].n_chi > max_chi) max_chi = kScTable[i].n_chi;
        }
        std::snprintf(buf, sizeof buf, "%zu types, %zu atoms, max %d torsions",
                      kScTableSize, atoms, max_chi);
        check(kScTableSize == 20 && max_chi <= kMaxChi, "table fits kMaxChi", buf);
        check(sc_lookup("TRP") != nullptr && sc_lookup("XYZ") == nullptr,
              "lookup resolves known and rejects unknown", "");
        // GLY has no side chain; PRO's ring must now carry stored torsions,
        // since freezing it was the single worst error source.
        const ScResidue* gly = sc_lookup("GLY");
        const ScResidue* pro = sc_lookup("PRO");
        std::snprintf(buf, sizeof buf, "GLY %zu atoms, PRO %d torsions",
                      gly->n_atoms, pro->n_chi);
        check(gly->n_atoms == 0 && pro->n_chi > 0, "GLY empty, PRO not frozen", buf);
    }

    std::puts("\n== build / measure are inverses ==");
    {
        double worst = 0;
        for (int trial = 0; trial < 400; ++trial) {
            const ScResidue& rt = kScTable[trial % kScTableSize];
            if (rt.n_atoms == 0) continue;
            double N[3], CA[3], C[3];
            for (int k = 0; k < 3; ++k) {
                CA[k] = pos(g);
                N[k] = CA[k] + 0.8 * ud(g);
                C[k] = CA[k] + 0.8 * ud(g);
            }
            double chi[kMaxChi];
            for (int k = 0; k < kMaxChi; ++k) chi[k] = ud(g);
            std::uint8_t want[kMaxSideAtoms];
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) want[i] = 1;
            double xyz[kMaxSideAtoms * 3];
            std::uint8_t ok[kMaxSideAtoms];
            build_sidechain(rt, N, CA, C, 0.0, chi, want, xyz, ok);
            double back[kMaxChi];
            std::uint8_t back_ok[kMaxChi];
            measure_chi(rt, N, CA, C, xyz, ok, back, back_ok);
            for (int k = 0; k < rt.n_chi; ++k) {
                if (!back_ok[k]) continue;
                double d = std::fabs(back[k] - chi[k]);
                if (d > M_PI) d = std::fabs(d - 2 * M_PI);
                worst = std::max(worst, d);
            }
        }
        std::snprintf(buf, sizeof buf, "max |dtorsion| = %.2e rad", worst);
        check(worst < 1e-9, "torsions survive build then measure", buf);
    }

    std::puts("\n== codec round trip ==");
    {
        const std::size_t nres = 120;
        std::vector<double> bb(3 * nres * 3);
        for (auto& v : bb) v = pos(g);
        SideChains sc;
        sc.resize(nres);
        for (std::size_t r = 0; r < nres; ++r) {
            const std::size_t ti = (r * 7 + 3) % kScTableSize;
            sc.type[r] = int(ti);
            const ScResidue& rt = kScTable[ti];
            double chi[kMaxChi];
            for (int k = 0; k < kMaxChi; ++k) chi[k] = ud(g);
            std::uint8_t want[kMaxSideAtoms];
            // Truncate some side chains, as disorder does in real structures.
            const std::size_t keep = (r % 5 == 0 && rt.n_atoms > 2)
                                         ? rt.n_atoms - 2 : rt.n_atoms;
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
                want[i] = i < keep ? 1 : 0;
            build_sidechain(rt, &bb[9 * r], &bb[9 * r + 3], &bb[9 * r + 6], 0.0,
                            chi, want, &sc.xyz[r * kMaxSideAtoms * 3],
                            &sc.present[r * kMaxSideAtoms]);
        }
        SideChainStats st;
        auto blob = encode_sidechains(bb.data(), sc, 12, &st, 10, 9);
        auto out = decode_sidechains(blob.data(), blob.size(), bb.data());

        bool types_ok = true, mask_ok = true;
        double worst = 0;
        std::size_t n = 0;
        for (std::size_t r = 0; r < nres; ++r) {
            if (out.type[r] != sc.type[r]) types_ok = false;
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                const std::size_t j = r * kMaxSideAtoms + i;
                if (out.present[j] != sc.present[j]) { mask_ok = false; continue; }
                if (!sc.present[j]) continue;
                double d = 0;
                for (int k = 0; k < 3; ++k) {
                    const double e = sc.xyz[3 * j + k] - out.xyz[3 * j + k];
                    d += e * e;
                }
                worst = std::max(worst, std::sqrt(d));
                ++n;
            }
        }
        std::snprintf(buf, sizeof buf, "%zu atoms, %zu torsions, %.2f B/res",
                      st.n_atoms, st.n_chi, double(st.bytes) / double(nres));
        check(types_ok, "residue types round trip", buf);
        check(mask_ok, "presence mask round trips through truncation", "");
        std::snprintf(buf, sizeof buf, "max deviation %.4f A", worst);
        check(worst < 0.02, "atoms reconstruct within quantisation", buf);
    }

    // A missing INTERMEDIATE atom (LEU without CG but with CD1 / CD2): the
    // encoder writes no torsion for atoms whose references are missing, so
    // the decoder must skip the same ones or the stream desynchronises and
    // every later residue decodes garbage.
    std::puts("\n== missing intermediate atoms ==");
    {
        const std::size_t nres = 120;
        std::vector<double> bb(3 * nres * 3);
        for (auto& v : bb) v = pos(g);
        SideChains sc;
        sc.resize(nres);
        std::vector<std::uint8_t> holed(nres, 0);
        for (std::size_t r = 0; r < nres; ++r) {
            const std::size_t ti = (r * 7 + 3) % kScTableSize;
            sc.type[r] = int(ti);
            const ScResidue& rt = kScTable[ti];
            double chi[kMaxChi];
            for (int k = 0; k < kMaxChi; ++k) chi[k] = ud(g);
            std::uint8_t want[kMaxSideAtoms];
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
                want[i] = i < rt.n_atoms ? 1 : 0;
            build_sidechain(rt, &bb[9 * r], &bb[9 * r + 3], &bb[9 * r + 6], 0.0,
                            chi, want, &sc.xyz[r * kMaxSideAtoms * 3],
                            &sc.present[r * kMaxSideAtoms]);
            // drop the second side-chain atom (the gamma: CG, OG1, ...) but
            // keep the atoms built on it
            if (r % 3 == 1 && rt.n_atoms >= 3) {
                sc.present[r * kMaxSideAtoms + 1] = 0;
                holed[r] = 1;
            }
        }
        const auto* leu = sc_lookup("LEU");
        std::size_t n_holed_leu = 0;
        for (std::size_t r = 0; r < nres; ++r)
            if (holed[r] && &kScTable[sc.type[r]] == leu) ++n_holed_leu;
        bool threw = false, mask_ok = true;
        double worst = 0;
        try {
            auto blob = encode_sidechains(bb.data(), sc, 12, nullptr, 10, 9);
            auto out = decode_sidechains(blob.data(), blob.size(), bb.data());
            for (std::size_t r = 0; r < nres; ++r)
                for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                    const std::size_t j = r * kMaxSideAtoms + i;
                    if (out.present[j] != sc.present[j]) mask_ok = false;
                    if (!sc.present[j] || holed[r]) continue;
                    double d = 0;
                    for (int k = 0; k < 3; ++k) {
                        const double e = sc.xyz[3 * j + k] - out.xyz[3 * j + k];
                        d += e * e;
                    }
                    worst = std::max(worst, std::sqrt(d));
                }
        } catch (...) { threw = true; }
        std::snprintf(buf, sizeof buf, "%zu holed residues (%zu LEU), max deviation %.4f A%s",
                      std::size_t(std::count(holed.begin(), holed.end(), 1)), n_holed_leu,
                      worst, threw ? ", decode threw" : "");
        check(!threw && mask_ok && n_holed_leu > 0 && worst < 0.02,
              "complete residues after a missing intermediate atom", buf);
    }

    std::puts("\n== exact mode ==");
    {
        const std::size_t nres = 80;
        std::vector<double> bb(3 * nres * 3), bbd(3 * nres * 3);
        for (std::size_t i = 0; i < bb.size(); ++i) {
            bb[i] = std::round(pos(g) * 1000.0) / 1000.0;
            // Pretend the backbone was itself compressed: the decoder sees a
            // slightly different one, which is the case exact mode must handle.
            bbd[i] = bb[i] + 0.02 * ud(g) / M_PI;
        }
        SideChains sc;
        sc.resize(nres);
        for (std::size_t r = 0; r < nres; ++r) {
            const std::size_t ti = (r * 11 + 5) % kScTableSize;
            sc.type[r] = int(ti);
            const ScResidue& rt = kScTable[ti];
            double chi[kMaxChi];
            for (int k = 0; k < kMaxChi; ++k) chi[k] = ud(g);
            std::uint8_t want[kMaxSideAtoms];
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
                want[i] = i < rt.n_atoms ? 1 : 0;
            build_sidechain(rt, &bb[9 * r], &bb[9 * r + 3], &bb[9 * r + 6], 0.0,
                            chi, want, &sc.xyz[r * kMaxSideAtoms * 3],
                            &sc.present[r * kMaxSideAtoms]);
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                sc.present[r * kMaxSideAtoms + i] = want[i];
                for (int k = 0; k < 3; ++k) {
                    double& v = sc.xyz[(r * kMaxSideAtoms + i) * 3 + k];
                    v = std::round(v * 1000.0) / 1000.0;
                }
            }
        }
        SideChainStats st;
        auto blob = encode_sidechains(bb.data(), sc, 8, &st, 6, 0, true, 0.001,
                                      bbd.data());
        auto out = decode_sidechains(blob.data(), blob.size(), bbd.data());
        // Off the grid, and (stricter) not the input's own doubles.
        auto compare = [&](const SideChains& a, const SideChains& b,
                           std::size_t& off, std::size_t& n, std::size_t& not_bits) {
            off = n = not_bits = 0;
            for (std::size_t r = 0; r < nres; ++r)
                for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                    const std::size_t j = r * kMaxSideAtoms + i;
                    if (!a.present[j]) continue;
                    for (int k = 0; k < 3; ++k) {
                        ++n;
                        if (std::lround(a.xyz[3 * j + k] * 1000.0) !=
                            std::lround(b.xyz[3 * j + k] * 1000.0)) ++off;
                        if (std::memcmp(&a.xyz[3 * j + k], &b.xyz[3 * j + k],
                                        sizeof(double)) != 0) ++not_bits;
                    }
                }
        };
        std::size_t off, n, not_bits;
        compare(sc, out, off, n, not_bits);
        std::snprintf(buf, sizeof buf,
                      "%zu/%zu coords off grid, %zu not bit-identical, %.2f B/res",
                      off, n, not_bits, double(st.bytes) / double(nres));
        check(off == 0 && not_bits == 0, "exact on a DIFFERENT (compressed) backbone", buf);

        // A file's "-0.000" parses as -0.0: exact mode must keep the sign.
        {
            SideChains nz = sc;
            nz.xyz[3 * (3 * kMaxSideAtoms + 0) + 1] = -0.0;
            nz.xyz[3 * (40 * kMaxSideAtoms + 1) + 2] = -0.0;
            auto b2 = encode_sidechains(bb.data(), nz, 8, nullptr, 6, 0, true,
                                        0.001, bbd.data());
            auto o2 = decode_sidechains(b2.data(), b2.size(), bbd.data());
            compare(nz, o2, off, n, not_bits);
            std::snprintf(buf, sizeof buf, "%zu off grid, %zu not bit-identical",
                          off, not_bits);
            check(off == 0 && not_bits == 0 && nz.present[3 * kMaxSideAtoms] &&
                      nz.present[40 * kMaxSideAtoms + 1] && (blob[3] & 2) == 0 &&
                      (b2[3] & 2) != 0,
                  "exact keeps -0.0 coordinates", buf);
        }

        // Per-residue side-chain optimisation on the compressed backbone:
        // lossy RMSD must drop substantially, and exact mode must remain 0 off-grid.
        auto b_lo0 = encode_sidechains(bb.data(), sc, 9, nullptr, 6, 0, false,
                                       0.001, bbd.data(), false);
        auto b_lo1 = encode_sidechains(bb.data(), sc, 9, nullptr, 6, 0, false,
                                       0.001, bbd.data(), true);
        auto o_lo0 = decode_sidechains(b_lo0.data(), b_lo0.size(), bbd.data());
        auto o_lo1 = decode_sidechains(b_lo1.data(), b_lo1.size(), bbd.data());
        double s0 = 0, s1 = 0;
        std::size_t na = 0;
        for (std::size_t r = 0; r < nres; ++r)
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                const std::size_t j = r * kMaxSideAtoms + i;
                if (!sc.present[j]) continue;
                for (int k = 0; k < 3; ++k) {
                    const double e0 = sc.xyz[3 * j + k] - o_lo0.xyz[3 * j + k];
                    const double e1 = sc.xyz[3 * j + k] - o_lo1.xyz[3 * j + k];
                    s0 += e0 * e0; s1 += e1 * e1;
                }
                ++na;
            }
        const double r0 = std::sqrt(s0 / double(na));
        const double r1 = std::sqrt(s1 / double(na));
        std::snprintf(buf, sizeof buf, "RMSD %.4f -> %.4f A (%.2fx)",
                      r0, r1, r0 / r1);
        check(r1 < r0 * 0.75, "per-residue side-chain opt cuts RMSD on bbd", buf);

        auto b_ex1 = encode_sidechains(bb.data(), sc, 8, nullptr, 6, 0, true,
                                       0.001, bbd.data(), true);
        auto o_ex1 = decode_sidechains(b_ex1.data(), b_ex1.size(), bbd.data());
        std::size_t off1 = 0;
        for (std::size_t r = 0; r < nres; ++r)
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                const std::size_t j = r * kMaxSideAtoms + i;
                if (!sc.present[j]) continue;
                for (int k = 0; k < 3; ++k)
                    if (std::lround(sc.xyz[3 * j + k] * 1000.0) !=
                        std::lround(o_ex1.xyz[3 * j + k] * 1000.0)) ++off1;
            }
        std::snprintf(buf, sizeof buf, "%zu off grid, exact %.2f -> %.2f B/res",
                      off1, double(st.bytes) / double(nres),
                      double(b_ex1.size()) / double(nres));
        check(off1 == 0, "exact stays 0-off-grid with side-chain opt", buf);
    }

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
