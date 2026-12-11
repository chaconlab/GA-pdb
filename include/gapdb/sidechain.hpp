// SPDX-License-Identifier: MIT
//
// Side-chain compression.
//
// Each side chain hangs off backbone atoms that are already reconstructed, so
// its atoms are placed one at a time from three references by bond length,
// bond angle and torsion -- the constants coming from sidechain_table.hpp and
// only the free torsions costing bits.
//
// Side chains in real structures are frequently incomplete: a disordered
// lysine often has coordinates up to CG and nothing beyond. Every residue
// therefore carries a presence mask, and a torsion is stored only when the
// atom that needs it is actually present.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "gapdb/rangecoder.hpp"
#include "gapdb/sidechain_table.hpp"

#if defined(__CUDACC__)
#define GAPDB_HD __host__ __device__
#else
#define GAPDB_HD
#endif

namespace gapdb {

//: Longest side chain in the table (TRP).
inline constexpr std::size_t kMaxSideAtoms = 10;

namespace detail {

GAPDB_HD inline void sc_cross(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

GAPDB_HD inline double sc_norm(double* v) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 1e-12) {
        v[0] /= n;
        v[1] /= n;
        v[2] /= n;
    }
    return n;
}

// Place D given A-B-C, |CD| = bond, angle(B,C,D) = angle, torsion(A,B,C,D) = t.
inline void place_atom(const double* A, const double* B, const double* C,
                       double bond, double angle_rad, double tor_rad,
                       double* D) {
    double bc[3] = {C[0] - B[0], C[1] - B[1], C[2] - B[2]};
    sc_norm(bc);
    double ab[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
    double n[3];
    sc_cross(ab, bc, n);
    if (sc_norm(n) < 1e-9) {  // A, B, C collinear: any perpendicular will do
        double alt[3] = {bc[1], -bc[0], 0.0};
        if (sc_norm(alt) < 1e-9) { alt[0] = 0; alt[1] = 1; alt[2] = 0; }
        sc_cross(alt, bc, n);
        sc_norm(n);
    }
    double m[3];
    sc_cross(n, bc, m);

    const double sa = std::sin(angle_rad), ca = std::cos(angle_rad);
    const double st = std::sin(tor_rad), ct = std::cos(tor_rad);
    const double dx = -bond * ca, dy = bond * sa * ct, dz = bond * sa * st;
    for (int k = 0; k < 3; ++k)
        D[k] = C[k] + dx * bc[k] + dy * m[k] + dz * n[k];
}

// Same placement with sin/cos of the angle and torsion supplied by the caller
// (bit-identical to place_atom for sa = sin(angle), ca = cos(angle), ...).
// Lets an optimiser that varies one torsion or angle at a time reuse the
// trigonometry of everything it did not change.
//
// Split in two so the frame -- which depends only on A, B, C -- can be cached:
// sc_frame() writes {bc, m, n} to f[9], sc_place() puts D in it. Together they
// perform exactly place_atom_trig()'s operations.
GAPDB_HD inline void sc_frame(const double* A, const double* B, const double* C,
                              double* f) {
    double* bc = f;
    double* m = f + 3;
    double* n = f + 6;
    bc[0] = C[0] - B[0]; bc[1] = C[1] - B[1]; bc[2] = C[2] - B[2];
    sc_norm(bc);
    double ab[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]};
    sc_cross(ab, bc, n);
    if (sc_norm(n) < 1e-9) {
        double alt[3] = {bc[1], -bc[0], 0.0};
        if (sc_norm(alt) < 1e-9) { alt[0] = 0; alt[1] = 1; alt[2] = 0; }
        sc_cross(alt, bc, n);
        sc_norm(n);
    }
    sc_cross(n, bc, m);
}

GAPDB_HD inline void sc_place(const double* C, const double* f, double bond,
                              double sa, double ca, double st, double ct,
                              double* D) {
    const double dx = -bond * ca, dy = bond * sa * ct, dz = bond * sa * st;
    for (int k = 0; k < 3; ++k)
        D[k] = C[k] + dx * f[k] + dy * f[3 + k] + dz * f[6 + k];
}

GAPDB_HD inline void place_atom_trig(const double* A, const double* B, const double* C,
                            double bond, double sa, double ca, double st,
                            double ct, double* D) {
    double f[9];
    sc_frame(A, B, C, f);
    sc_place(C, f, bond, sa, ca, st, ct, D);
}

inline double sc_torsion(const double* p0, const double* p1, const double* p2,
                         const double* p3) {
    double b0[3], b1[3], b2[3];
    for (int k = 0; k < 3; ++k) {
        b0[k] = p0[k] - p1[k];
        b1[k] = p2[k] - p1[k];
        b2[k] = p3[k] - p2[k];
    }
    sc_norm(b1);
    const double d0 = b0[0]*b1[0] + b0[1]*b1[1] + b0[2]*b1[2];
    const double d2 = b2[0]*b1[0] + b2[1]*b1[1] + b2[2]*b1[2];
    double v[3], w[3];
    for (int k = 0; k < 3; ++k) {
        v[k] = b0[k] - d0 * b1[k];
        w[k] = b2[k] - d2 * b1[k];
    }
    double c[3];
    sc_cross(b1, v, c);
    return std::atan2(c[0]*w[0] + c[1]*w[1] + c[2]*w[2],
                      v[0]*w[0] + v[1]*w[1] + v[2]*w[2]);
}

}  // namespace detail

struct SideChains {
    //: Index into kScTable, or -1 for a residue type the table does not cover.
    std::vector<int> type;
    //: [n_res][kMaxSideAtoms][3], meaningful only where `present` is set.
    std::vector<double> xyz;
    //: [n_res][kMaxSideAtoms]
    std::vector<std::uint8_t> present;

    std::size_t n_res() const { return type.size(); }

    void resize(std::size_t n) {
        type.assign(n, -1);
        xyz.assign(n * kMaxSideAtoms * 3, 0.0);
        present.assign(n * kMaxSideAtoms, 0);
    }
};

//: Resolve an atom name to coordinates: backbone first, then this residue's
//: already-placed side-chain atoms.
namespace detail {
inline const double* sc_resolve(const char* want, const double* bb_n,
                                const double* bb_ca, const double* bb_c,
                                const ScResidue& rt, const double* built,
                                const std::uint8_t* built_ok) {
    auto eq = [](const char* a, const char* b) {
        while (*a && *a == *b) { ++a; ++b; }
        return *a == 0 && *b == 0;
    };
    if (eq(want, "N")) return bb_n;
    if (eq(want, "CA")) return bb_ca;
    if (eq(want, "C")) return bb_c;
    for (std::size_t i = 0; i < rt.n_atoms; ++i)
        if (eq(want, rt.atoms[i].name))
            return built_ok[i] ? built + 3 * i : nullptr;
    return nullptr;
}
// Atom-name references resolved once per residue type. A reference code is
// -1/-2/-3 for backbone N/CA/C, an atom index >= 0 within the residue, or
// -4 when the name matches nothing (the atom is then skipped, as before).
// This replaces three string compares per atom per build in the hot loops.
inline constexpr int kRefN = -1, kRefCA = -2, kRefC = -3, kRefNone = -4;

struct ScLinks {
    std::int8_t ref[kMaxSideAtoms][3];
};

inline int sc_ref_code(const char* want, const ScResidue& rt) {
    auto eq = [](const char* a, const char* b) {
        while (*a && *a == *b) { ++a; ++b; }
        return *a == 0 && *b == 0;
    };
    if (eq(want, "N")) return kRefN;
    if (eq(want, "CA")) return kRefCA;
    if (eq(want, "C")) return kRefC;
    for (std::size_t i = 0; i < rt.n_atoms; ++i)
        if (eq(want, rt.atoms[i].name)) return int(i);
    return kRefNone;
}

//: Precomputed links for a kScTable residue; nullptr for any other ScResidue.
inline const ScLinks* sc_links(const ScResidue& rt) {
    static const std::vector<ScLinks> tbl = [] {
        std::vector<ScLinks> t(kScTableSize);
        for (std::size_t r = 0; r < kScTableSize; ++r) {
            const ScResidue& q = kScTable[r];
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
                for (int j = 0; j < 3; ++j) t[r].ref[i][j] = std::int8_t(kRefNone);
            for (std::size_t i = 0; i < q.n_atoms && i < kMaxSideAtoms; ++i) {
                t[r].ref[i][0] = std::int8_t(sc_ref_code(q.atoms[i].parent, q));
                t[r].ref[i][1] = std::int8_t(sc_ref_code(q.atoms[i].gp, q));
                t[r].ref[i][2] = std::int8_t(sc_ref_code(q.atoms[i].ggp, q));
            }
        }
        return t;
    }();
    const ScResidue* b = kScTable;
    if (!(std::less_equal<const ScResidue*>()(b, &rt) &&
          std::less<const ScResidue*>()(&rt, b + kScTableSize)))
        return nullptr;
    return &tbl[std::size_t(&rt - b)];
}

GAPDB_HD inline const double* sc_ref_ptr(int code, const double* bb_n, const double* bb_ca,
                                const double* bb_c, const double* built,
                                const std::uint8_t* built_ok) {
    if (code >= 0) return built_ok[code] ? built + 3 * code : nullptr;
    if (code == kRefN) return bb_n;
    if (code == kRefCA) return bb_ca;
    if (code == kRefC) return bb_c;
    return nullptr;
}

// Resolve atom i's three references (parent, grandparent, great-grandparent).
inline void sc_resolve3(const ScResidue& rt, const ScLinks* lk, std::size_t i,
                        const double* bb_n, const double* bb_ca,
                        const double* bb_c, const double* built,
                        const std::uint8_t* built_ok, const double*& P,
                        const double*& G, const double*& H) {
    if (lk) {
        P = sc_ref_ptr(lk->ref[i][0], bb_n, bb_ca, bb_c, built, built_ok);
        G = sc_ref_ptr(lk->ref[i][1], bb_n, bb_ca, bb_c, built, built_ok);
        H = sc_ref_ptr(lk->ref[i][2], bb_n, bb_ca, bb_c, built, built_ok);
    } else {
        const ScAtom& a = rt.atoms[i];
        P = sc_resolve(a.parent, bb_n, bb_ca, bb_c, rt, built, built_ok);
        G = sc_resolve(a.gp, bb_n, bb_ca, bb_c, rt, built, built_ok);
        H = sc_resolve(a.ggp, bb_n, bb_ca, bb_c, rt, built, built_ok);
    }
}
}  // namespace detail

// Rebuild one residue's side chain. `chi` supplies the stored torsions in
// index order; `out`/`out_ok` receive kMaxSideAtoms slots.
// `bond_ovr` / `angle_ovr` may be null, meaning use the table constants;
// otherwise they carry kMaxSideAtoms per-atom values.
inline void build_sidechain(const ScResidue& rt, const double* bb_n,
                            const double* bb_ca, const double* bb_c,
                            double psi_rad, const double* chi,
                            const std::uint8_t* want, double* out,
                            std::uint8_t* out_ok,
                            const double* bond_ovr = nullptr,
                            const double* angle_ovr = nullptr) {
    using namespace detail;
    constexpr double kDeg = M_PI / 180.0;
    for (std::size_t i = 0; i < kMaxSideAtoms; ++i) out_ok[i] = 0;
    (void)psi_rad;
    const ScLinks* lk = sc_links(rt);
    for (std::size_t i = 0; i < rt.n_atoms; ++i) {
        if (!want[i]) continue;
        const ScAtom& a = rt.atoms[i];
        const double *P, *G, *H;
        sc_resolve3(rt, lk, i, bb_n, bb_ca, bb_c, out, out_ok, P, G, H);
        if (!P || !G || !H) continue;  // a reference is missing; skip the atom
        const double tor = (a.chi >= 0) ? chi[a.chi] : a.torsion * kDeg;
        const double bl = bond_ovr ? bond_ovr[i] : a.bond;
        const double an = (angle_ovr ? angle_ovr[i] : a.angle) * kDeg;
        place_atom(H, G, P, bl, an, tor, out + 3 * i);
        out_ok[i] = 1;
    }
}

// Measure the stored torsions of one residue from its actual coordinates.
inline void measure_chi(const ScResidue& rt, const double* bb_n,
                        const double* bb_ca, const double* bb_c,
                        const double* sc, const std::uint8_t* ok, double* chi,
                        std::uint8_t* chi_ok) {
    using namespace detail;
    for (int i = 0; i < rt.n_chi && i < kMaxChi; ++i) { chi[i] = 0.0; chi_ok[i] = 0; }
    const ScLinks* lk = sc_links(rt);
    for (std::size_t i = 0; i < rt.n_atoms; ++i) {
        const ScAtom& a = rt.atoms[i];
        if (a.chi < 0 || !ok[i]) continue;
        const double *P, *G, *H;
        sc_resolve3(rt, lk, i, bb_n, bb_ca, bb_c, sc, ok, P, G, H);
        if (!P || !G || !H) continue;
        chi[a.chi] = sc_torsion(sc + 3 * i, P, G, H);
        chi_ok[a.chi] = 1;
    }
}


namespace detail {

// ---------------------------------------------------------------------------
// Side-chain refinement core. Everything from here to the end of the
// namespace is plain arrays + arithmetic (GAPDB_HD), so the SAME source runs
// on the host encoder and in the CUDA kernel (src/sidechain_cuda.cu).
// ---------------------------------------------------------------------------

// Flat, trivially-copyable image of kScTable (names resolved to reference
// codes) that can live in device constant memory.
struct ScTableFlat {
    int n_atoms[kScTableSize];
    int n_chi[kScTableSize];
    double bond[kScTableSize][kMaxSideAtoms];
    double angle[kScTableSize][kMaxSideAtoms];
    double tor_deg[kScTableSize][kMaxSideAtoms];
    int chi[kScTableSize][kMaxSideAtoms];
    std::int8_t ref[kScTableSize][kMaxSideAtoms][3];
};

inline const ScTableFlat& sc_table_flat() {
    static const ScTableFlat t = [] {
        ScTableFlat f{};
        for (std::size_t r = 0; r < kScTableSize; ++r) {
            const ScResidue& q = kScTable[r];
            f.n_atoms[r] = int(q.n_atoms);
            f.n_chi[r] = q.n_chi;
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
                f.chi[r][i] = -1;
                for (int j = 0; j < 3; ++j) f.ref[r][i][j] = std::int8_t(kRefNone);
            }
            for (std::size_t i = 0; i < q.n_atoms && i < kMaxSideAtoms; ++i) {
                const ScAtom& a = q.atoms[i];
                f.bond[r][i] = a.bond;
                f.angle[r][i] = a.angle;
                f.tor_deg[r][i] = a.torsion;
                f.chi[r][i] = a.chi;
                f.ref[r][i][0] = std::int8_t(sc_ref_code(a.parent, q));
                f.ref[r][i][1] = std::int8_t(sc_ref_code(a.gp, q));
                f.ref[r][i][2] = std::int8_t(sc_ref_code(a.ggp, q));
            }
        }
        return f;
    }();
    return t;
}

// Quantisation parameters shared by the measure and refine stages.
struct ScOptParams {
    double chi_levels, ang_levels, bnd_levels;
    std::uint32_t max_qchi, max_qang;
    unsigned chi_bits, angle_bits, bond_bits;
    // Optional host cache of {sin, cos} of every chi tick (index 2*q): the same
    // values std::sin/cos return, without recomputing them per trial.
    const double* chi_trig = nullptr;
    // Likewise for bond-angle ticks, per residue type and atom: index
    // 2 * ((sym * kMaxSideAtoms + i) * (max_qang + 1) + q). Host only; the GPU
    // path launches with both pointers null.
    const double* ang_trig = nullptr;
};

// Process-wide caches behind ScOptParams::chi_trig / ang_trig, built once per
// bit width. Per call they cost more than they save on an ordinary protein
// (the angle table is ~13k sincos at 6 bits); cached, they remove the trig
// from every trial. Each entry is computed by the same expression sc_opt_run()
// and set_angle() evaluate, so the values -- and the output -- are identical.
inline const double* sc_trig_cache(bool angles, unsigned bits) {
    static std::mutex mu;
    static std::map<unsigned, std::vector<double>> chi_tabs, ang_tabs;
    std::lock_guard<std::mutex> lock(mu);
    auto& tabs = angles ? ang_tabs : chi_tabs;
    auto it = tabs.find(bits);
    if (it != tabs.end()) return it->second.data();
    std::vector<double> t;
    const std::uint32_t maxq = (1u << bits) - 1u;
    const double levels = double(maxq);
    if (!angles) {
        t.resize(2 * (std::size_t(maxq) + 1));
        for (std::uint32_t q = 0; q <= maxq; ++q) {
            const double c = -M_PI + double(q) * (2.0 * M_PI) / levels;
            t[2 * q] = std::sin(c);
            t[2 * q + 1] = std::cos(c);
        }
    } else {
        const ScTableFlat& T = sc_table_flat();
        const double span = 8.0;  // kAngleSpanDeg, as in sc_opt_run()
        const std::size_t nq = std::size_t(maxq) + 1;
        t.assign(2 * kScTableSize * kMaxSideAtoms * nq, 0.0);
        for (std::size_t r = 0; r < kScTableSize; ++r)
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
                for (std::uint32_t q = 0; q <= maxq; ++q) {
                    const double deg =
                        T.angle[r][i] - span + double(q) * (2.0 * span) / levels;
                    const double an = deg * (M_PI / 180.0);
                    const std::size_t k = 2 * ((r * kMaxSideAtoms + i) * nq + q);
                    t[k] = std::sin(an);
                    t[k + 1] = std::cos(an);
                }
    }
    return tabs.emplace(bits, std::move(t)).first->second.data();
}

// One residue's complete refinement problem and its result (q_chi / q_ang /
// angle_ovr are updated in place). Plain data: an array of these is what the
// GPU path uploads.
struct ScOptJob {
    int sym;
    std::uint8_t ok[kMaxSideAtoms];
    std::uint8_t has_geo[kMaxSideAtoms];
    std::uint8_t chi_ok[kMaxChi];
    std::uint32_t q_chi[kMaxChi];
    std::uint32_t q_ang[kMaxSideAtoms];
    std::uint32_t q_bnd[kMaxSideAtoms];
    double bond_ovr[kMaxSideAtoms];
    double angle_ovr[kMaxSideAtoms];
    double scx[3 * kMaxSideAtoms];   // true side-chain coordinates
    double bbd[9];                   // decoded backbone N, CA, C of this residue
};

// Incremental side-chain builder for the coordinate-descent optimiser.
//
// The optimiser moves ONE chi (or one bond angle) at a time and asks for the
// sum of squared errors. Atoms are placed in table order from earlier atoms,
// so a change to chi k cannot touch atoms before the first atom that uses it:
// the accepted build's prefix (and its running SSE) is reused and only the
// suffix is rebuilt, with sin/cos cached for everything unchanged. Every
// floating-point operation, and the SSE summation order, match a full
// build_sidechain() + sum, so results are bit-identical to rebuilding.
struct ScIncremental {
    const ScTableFlat* T = nullptr;
    int sym = 0;
    const double *n_ = nullptr, *ca_ = nullptr, *c_ = nullptr;
    const std::uint8_t* want = nullptr;
    const double* scx = nullptr;
    const double* bond = nullptr;
    int na = 0;
    double sa[kMaxSideAtoms], ca[kMaxSideAtoms];    // bond-angle trig
    double ts[kMaxSideAtoms], tc[kMaxSideAtoms];    // constant-torsion trig
    double chs[kMaxChi], chc[kMaxChi];              // chi trig
    int first_atom[kMaxChi];                        // first atom using chi k
    double acc[kMaxSideAtoms * 3], tmp[kMaxSideAtoms * 3];
    std::uint8_t acc_ok[kMaxSideAtoms], tmp_ok[kMaxSideAtoms];
    double acc_sse[kMaxSideAtoms + 1], tmp_sse[kMaxSideAtoms + 1];
    int tmp_valid = 0;  // tmp[0, tmp_valid) already equals acc (saves prefix copies)
    // Frame cache. Atom i's local frame depends only on its three reference
    // atoms; dep[i] is the highest side-chain index among them (-1: backbone
    // only). A trial that rebuilds from i0 leaves every atom with dep < i0 in
    // the same frame, so it reuses acc_fr instead of two normalisations and
    // two cross products -- often the whole cost of a trial the early abort
    // stops after one atom. Entries are filled lazily and dropped on commit
    // for atoms whose references moved.
    signed char dep[kMaxSideAtoms];
    std::uint8_t fr_ok[kMaxSideAtoms];
    double acc_fr[kMaxSideAtoms * 9];

    // Full build; returns the SSE of the starting configuration.
    GAPDB_HD double init(const ScTableFlat& tab, int sym_, const double* bbd,
                         const std::uint8_t* w, const double* sc_xyz,
                         const double* bond_ovr, const double* angle_deg,
                         const double* chi) {
        const double kDeg = M_PI / 180.0;
        T = &tab; sym = sym_; n_ = bbd; ca_ = bbd + 3; c_ = bbd + 6; want = w;
        scx = sc_xyz; bond = bond_ovr; na = tab.n_atoms[sym_];
        for (int i = 0; i < na; ++i) {
            int d = -1;
            for (int r = 0; r < 3; ++r)
                if (tab.ref[sym_][i][r] > d) d = tab.ref[sym_][i][r];
            dep[i] = static_cast<signed char>(d);
            fr_ok[i] = 0;
        }
        for (int k = 0; k < kMaxChi; ++k) { chs[k] = 0.0; chc[k] = 1.0; first_atom[k] = na; }
        for (int i = 0; i < na; ++i) {
            const int ci = tab.chi[sym][i];
            set_angle(i, angle_deg[i]);
            if (ci >= 0 && ci < kMaxChi) {
                if (first_atom[ci] == na) first_atom[ci] = i;
            } else {
                const double t = tab.tor_deg[sym][i] * kDeg;
                ts[i] = std::sin(t);
                tc[i] = std::cos(t);
            }
        }
        const int nc = tab.n_chi[sym] < kMaxChi ? tab.n_chi[sym] : kMaxChi;
        for (int k = 0; k < nc; ++k) set_chi(k, chi[k]);
        return build_from(0, acc, acc_ok, acc_sse, false);
    }

    GAPDB_HD void set_chi(int k, double chi_rad) {
        chs[k] = std::sin(chi_rad);
        chc[k] = std::cos(chi_rad);
    }
    GAPDB_HD void set_angle(int i, double angle_deg) {
        const double an = angle_deg * (M_PI / 180.0);
        sa[i] = std::sin(an);
        ca[i] = std::cos(an);
    }

    // SSE with atoms [0, i0) taken from the accepted build; result goes to
    // the scratch state until commit(i0).
    // `limit`: the caller will reject any result >= limit, and the running SSE only
    // grows, so the build stops as soon as it reaches it. The returned value is
    // then a partial sum (>= limit); the scratch state is not committable.
    GAPDB_HD double eval(int i0, double limit = 1e300) {
        return build_from(i0, tmp, tmp_ok, tmp_sse, true, limit);
    }
    GAPDB_HD void commit(int i0) {
        for (int i = i0; i < na; ++i) {
            acc[3 * i] = tmp[3 * i]; acc[3 * i + 1] = tmp[3 * i + 1];
            acc[3 * i + 2] = tmp[3 * i + 2];
            acc_ok[i] = tmp_ok[i];
        }
        for (int i = i0; i <= na; ++i) acc_sse[i] = tmp_sse[i];
        for (int i = i0; i < na; ++i)
            if (dep[i] >= i0) fr_ok[i] = 0;  // its references moved
        tmp_valid = na;
    }

private:
    GAPDB_HD double build_from(int i0, double* out, std::uint8_t* out_ok,
                               double* sse, bool from_acc,
                               double limit = 1e300) {
        if (from_acc) {
            for (int i = tmp_valid < i0 ? tmp_valid : i0; i < i0; ++i) {
                out[3 * i] = acc[3 * i]; out[3 * i + 1] = acc[3 * i + 1];
                out[3 * i + 2] = acc[3 * i + 2];
                out_ok[i] = acc_ok[i];
                sse[i] = acc_sse[i];
            }
        }
        if (from_acc) tmp_valid = i0;
        double s = from_acc ? acc_sse[i0] : 0.0;
        for (int i = i0; i < na; ++i) {
            sse[i] = s;
            out_ok[i] = 0;
            if (!want[i]) continue;
            const double *P = sc_ref_ptr(T->ref[sym][i][0], n_, ca_, c_, out, out_ok);
            const double *G = sc_ref_ptr(T->ref[sym][i][1], n_, ca_, c_, out, out_ok);
            const double *H = sc_ref_ptr(T->ref[sym][i][2], n_, ca_, c_, out, out_ok);
            if (!P || !G || !H) continue;
            const int ci = T->chi[sym][i];
            const double st = (ci >= 0) ? chs[ci] : ts[i];
            const double ct = (ci >= 0) ? chc[ci] : tc[i];
            // References all from the accepted prefix (or the backbone): the
            // frame is the accepted build's, so cache and reuse it. The full
            // build (!from_acc) writes acc itself, so the same holds there.
            if (!from_acc || dep[i] < i0) {
                double* f = acc_fr + 9 * i;
                if (!fr_ok[i]) { sc_frame(H, G, P, f); fr_ok[i] = 1; }
                sc_place(P, f, bond[i], sa[i], ca[i], st, ct, out + 3 * i);
            } else {
                place_atom_trig(H, G, P, bond[i], sa[i], ca[i], st, ct,
                                out + 3 * i);
            }
            out_ok[i] = 1;
            for (int k = 0; k < 3; ++k) {
                const double d = scx[3 * i + k] - out[3 * i + k];
                s += d * d;
            }
            if (s >= limit) return s;
        }
        sse[na] = s;
        return s;
    }
};

// Coordinate descent over the quantised chi (and angle) ticks of one residue:
// compensates for backbone-frame error, table bond lengths and quantisation
// with zero format change. Updates job.q_chi, job.q_ang and job.angle_ovr.
GAPDB_HD inline void sc_opt_run(const ScTableFlat& T, const ScOptParams& P,
                                ScOptJob& job) {
    const int sym = job.sym;
    const int na = T.n_atoms[sym];
    const int nc = T.n_chi[sym] < kMaxChi ? T.n_chi[sym] : kMaxChi;
    const double span = 8.0;  // kAngleSpanDeg
    double chi[kMaxChi];
    for (int k = 0; k < kMaxChi; ++k) chi[k] = 0.0;
    for (int k = 0; k < nc; ++k)
        if (job.chi_ok[k])
            chi[k] = -M_PI + double(job.q_chi[k]) * (2 * M_PI) / P.chi_levels;

    ScIncremental inc;
    double best = inc.init(T, sym, job.bbd, job.ok, job.scx, job.bond_ovr,
                           job.angle_ovr, chi);
    const int steps_chi[6] = {-1, 1, -2, 2, -4, 4};
    const int steps_ang[4] = {-1, 1, -2, 2};
    for (int pass = 0; pass < 3; ++pass) {
        bool improved = false;
        for (int k = 0; k < nc; ++k) {
            if (!job.chi_ok[k]) continue;
            const std::uint32_t q0 = job.q_chi[k];
            std::uint32_t qbest = q0;
            const int i0 = inc.first_atom[k];
            for (int si = 0; si < 6; ++si) {
                int qn = int(q0) + steps_chi[si];
                if (qn < 0) qn += int(P.max_qchi);
                if (qn > int(P.max_qchi)) qn -= int(P.max_qchi);
                if (P.chi_trig) {
                    inc.chs[k] = P.chi_trig[2 * qn];
                    inc.chc[k] = P.chi_trig[2 * qn + 1];
                } else {
                    chi[k] = -M_PI + double(qn) * (2.0 * M_PI) / P.chi_levels;
                    inc.set_chi(k, chi[k]);
                }
                const double sc_err = inc.eval(i0, best - 1e-12);
                if (sc_err < best - 1e-12) {
                    best = sc_err;
                    qbest = std::uint32_t(qn);
                    improved = true;
                    inc.commit(i0);
                }
            }
            job.q_chi[k] = qbest;
            if (P.chi_trig) {
                inc.chs[k] = P.chi_trig[2 * qbest];
                inc.chc[k] = P.chi_trig[2 * qbest + 1];
            } else {
                chi[k] = -M_PI + double(qbest) * (2.0 * M_PI) / P.chi_levels;
                inc.set_chi(k, chi[k]);
            }
        }
        if (P.angle_bits) {
            for (int i = 0; i < na; ++i) {
                if (!job.has_geo[i]) continue;
                const std::uint32_t q0 = job.q_ang[i];
                std::uint32_t qbest = q0;
                for (int si = 0; si < 4; ++si) {
                    const int qn = int(q0) + steps_ang[si];
                    if (qn < 0 || qn > int(P.max_qang)) continue;
                    job.angle_ovr[i] = T.angle[sym][i] - span +
                                       double(qn) * (2.0 * span) / P.ang_levels;
                    if (P.ang_trig) {
                        const double* a = P.ang_trig +
                            2 * ((std::size_t(sym) * kMaxSideAtoms + i) *
                                     (std::size_t(P.max_qang) + 1) + qn);
                        inc.sa[i] = a[0];
                        inc.ca[i] = a[1];
                    } else {
                        inc.set_angle(i, job.angle_ovr[i]);
                    }
                    const double sc_err = inc.eval(i, best - 1e-12);
                    if (sc_err < best - 1e-12) {
                        best = sc_err;
                        qbest = std::uint32_t(qn);
                        improved = true;
                        inc.commit(i);
                    }
                }
                job.q_ang[i] = qbest;
                job.angle_ovr[i] = T.angle[sym][i] - span +
                                   double(qbest) * (2.0 * span) / P.ang_levels;
                if (P.ang_trig) {
                    const double* a = P.ang_trig +
                        2 * ((std::size_t(sym) * kMaxSideAtoms + i) *
                                 (std::size_t(P.max_qang) + 1) + qbest);
                    inc.sa[i] = a[0];
                    inc.ca[i] = a[1];
                } else {
                    inc.set_angle(i, job.angle_ovr[i]);
                }
            }
        }
        if (!improved) break;
    }
}

}  // namespace detail

struct SideChainStats {
    std::size_t bytes = 0;
    std::size_t n_res = 0;
    std::size_t n_atoms = 0;
    std::size_t n_chi = 0;
    std::size_t n_unknown = 0;   // residues stored verbatim
};

inline constexpr double kAngleSpanDeg = 8.0;   // +- around the table mean
inline constexpr double kBondSpan = 0.08;      // +- angstrom

namespace detail {

// Measure one residue's geometry from the ORIGINAL backbone `bbo` (N, CA, C),
// quantise its stored torsions and optional bond/angle deviations, and fill
// the refinement job. `bbd` is the backbone the decoder will have.
inline void sc_prepare_job(const double* bbo, const double* bbd,
                           const std::uint8_t* ok, const double* scx, int ti,
                           const ScOptParams& OP, ScOptJob& J) {
    const ScResidue& rt = kScTable[unsigned(ti)];
    J = ScOptJob{};
    J.sym = ti;
    for (std::size_t i = 0; i < kMaxSideAtoms; ++i) J.ok[i] = ok[i];
    for (std::size_t i = 0; i < 3 * kMaxSideAtoms; ++i) J.scx[i] = scx[i];
    for (int i = 0; i < 9; ++i) J.bbd[i] = bbd[i];
    double* bond_ovr = J.bond_ovr;
    double* angle_ovr = J.angle_ovr;
    std::uint32_t* q_bnd = J.q_bnd;
    std::uint32_t* q_ang = J.q_ang;
    std::uint8_t* has_geo = J.has_geo;
    for (std::size_t i = 0; i < rt.n_atoms; ++i) {
        bond_ovr[i] = rt.atoms[i].bond;
        angle_ovr[i] = rt.atoms[i].angle;
    }
        if (OP.angle_bits || OP.bond_bits) {
            for (std::size_t i = 0; i < rt.n_atoms; ++i) {
                if (!ok[i]) continue;
                const ScAtom& a = rt.atoms[i];
                const double *P, *G, *Hh;
                sc_resolve3(rt, sc_links(rt), i, bbo,
                            bbo + 3, bbo + 6, scx, ok,
                            P, G, Hh);
                (void)Hh;
                if (!P || !G) continue;
                has_geo[i] = 1;
                if (OP.bond_bits) {
                    double d = 0;
                    for (int k = 0; k < 3; ++k) {
                        const double e = scx[3 * i + k] - P[k];
                        d += e * e;
                    }
                    double v = std::sqrt(d) - a.bond;
                    if (v < -kBondSpan) v = -kBondSpan;
                    if (v > kBondSpan) v = kBondSpan;
                    q_bnd[i] = std::uint32_t(
                        std::llround((v + kBondSpan) / (2.0 * kBondSpan) * OP.bnd_levels));
                    bond_ovr[i] = a.bond - kBondSpan +
                                  double(q_bnd[i]) * (2.0 * kBondSpan) / OP.bnd_levels;
                }
                if (OP.angle_bits) {
                    double u[3], v[3];
                    for (int k = 0; k < 3; ++k) {
                        u[k] = scx[3 * i + k] - P[k];
                        v[k] = G[k] - P[k];
                    }
                    double cr[3];
                    sc_cross(u, v, cr);
                    const double dp = u[0]*v[0] + u[1]*v[1] + u[2]*v[2];
                    const double nn = std::sqrt(cr[0]*cr[0] + cr[1]*cr[1] + cr[2]*cr[2]);
                    double dev = std::atan2(nn, dp) * 180.0 / M_PI - a.angle;
                    if (dev < -kAngleSpanDeg) dev = -kAngleSpanDeg;
                    if (dev > kAngleSpanDeg) dev = kAngleSpanDeg;
                    q_ang[i] = std::uint32_t(
                        std::llround((dev + kAngleSpanDeg) / (2.0 * kAngleSpanDeg) * OP.ang_levels));
                    angle_ovr[i] = a.angle - kAngleSpanDeg +
                                   double(q_ang[i]) * (2.0 * kAngleSpanDeg) / OP.ang_levels;
                }
            }
        }

        double chi[kMaxChi];
        std::uint8_t* chi_ok = J.chi_ok;
        std::uint32_t* q_chi = J.q_chi;
        measure_chi(rt, bbo, bbo + 3,
                    bbo + 6, scx, ok, chi, chi_ok);
        for (int k = 0; k < rt.n_chi && k < kMaxChi; ++k) {
            if (!chi_ok[k]) continue;
            double t = chi[k];
            while (t < -M_PI) t += 2 * M_PI;
            while (t > M_PI) t -= 2 * M_PI;
            q_chi[k] = std::uint32_t(
                std::llround((t + M_PI) / (2 * M_PI) * OP.chi_levels));
            chi[k] = -M_PI + double(q_chi[k]) * (2 * M_PI) / OP.chi_levels;
        }

}

}  // namespace detail

// Encode side chains against the ORIGINAL backbone. The decoder will place
// them on the reconstructed backbone instead, so backbone error and torsion
// quantisation add -- which is the right trade: a side chain pinned to a
// slightly wrong backbone is still a correct side chain.
// Bond lengths and angles default to table constants. That is what dominates
// the residual error -- measured with torsions at 16 bits, side-chain RMSD
// plateaus at 0.2385 A and will not move however many torsion bits are spent,
// because a 1.12 degree angle deviation displaces the next atom by ~0.029 A
// and that compounds along the chain (0.067 A at CB, 0.55 A at a TRP tip).
// Setting angle_bits (and optionally bond_bits) stores the deviation instead.

// `bb` is the ORIGINAL backbone, used to measure torsions from true geometry.
// `bb_decode` is the backbone the DECODER will actually have -- pass the
// reconstruction when the backbone is itself compressed, or `bb` again when it
// is not. Exact mode measures its residual against what the decoder will
// build, so getting this wrong makes "exact" silently approximate.
inline std::vector<std::uint8_t> encode_sidechains(const double* bb,
                                                   const SideChains& sc,
                                                   unsigned chi_bits = 9,
                                                   SideChainStats* st = nullptr,
                                                   unsigned angle_bits = 6,
                                                   unsigned bond_bits = 0,
                                                   bool exact = false,
                                                   double grid = 0.001,
                                                   const double* bb_decode = nullptr,
                                                   bool optimize = false,
                                                   unsigned threads = 1) {
    using namespace detail;
    const std::size_t nres = sc.n_res();
    const double* bbd = bb_decode ? bb_decode : bb;
    std::vector<std::uint8_t> out;
    // Header: residue count and the torsion width.
    const std::uint32_t grid_inv = std::uint32_t(std::llround(1.0 / grid));
    out.push_back(std::uint8_t(chi_bits));
    out.push_back(std::uint8_t(angle_bits));
    out.push_back(std::uint8_t(bond_bits));
    out.push_back(std::uint8_t(exact ? 1 : 0));
    for (int i = 0; i < 4; ++i)
        out.push_back(std::uint8_t((grid_inv >> (8 * i)) & 0xff));
    for (int i = 0; i < 4; ++i) out.push_back(std::uint8_t((nres >> (8 * i)) & 0xff));

    RangeEncoder enc(out);
    AdaptiveModel<32> type_model;          // residue type, 31 = unknown
    AdaptiveModel<2> presence_model;       // per-atom presence
    AdaptiveModel<1u << kPrefixBits> chi_model[kMaxChi];  // one per torsion index
    AdaptiveModel<1u << kPrefixBits> geo_model[2];  // angle and bond deviations

    const unsigned chi_suf = chi_bits > kPrefixBits ? chi_bits - kPrefixBits : 0;
    const double chi_levels = double((1u << chi_bits) - 1);
    const std::uint32_t max_qchi = (1u << chi_bits) - 1u;
    const double ang_levels = angle_bits ? double((1u << angle_bits) - 1) : 1.0;
    const std::uint32_t max_qang = angle_bits ? ((1u << angle_bits) - 1u) : 0u;
    const double bnd_levels = bond_bits ? double((1u << bond_bits) - 1) : 1.0;

    auto encode_quant = [&](AdaptiveModel<1u << kPrefixBits>& m,
                            std::uint32_t q, unsigned bits) {
        const unsigned suf = bits > kPrefixBits ? bits - kPrefixBits : 0;
        const unsigned pfx = unsigned(q >> suf);
        std::uint32_t cc, ff;
        m.range_of(pfx, cc, ff);
        enc.encode(cc, ff, m.total());
        m.update(pfx);
        if (suf) enc.encode(q & ((1u << suf) - 1), 1, 1u << suf);
    };

    std::size_t n_atoms = 0, n_chi = 0, n_unknown = 0;
    std::vector<std::int64_t> res;
    std::int64_t worst_res = 0;
    const double g = double(grid_inv);

    // Per-residue results of the (expensive, independent) measure / quantise /
    // optimise stage. Phase A fills these -- in parallel when `threads` allows
    // -- and phase B entropy-codes them serially in residue order, so the
    // stream is byte-identical for any thread count.
    struct ResQ {
        ScOptJob job;
        std::int64_t res[3 * kMaxSideAtoms];
        int n_res = 0;
    };
    std::vector<ResQ> Qs(nres);
    ScOptParams OP{chi_levels, ang_levels, bnd_levels, max_qchi, max_qang,
                   chi_bits, angle_bits, bond_bits};
    if (optimize) {
        OP.chi_trig = sc_trig_cache(false, chi_bits);
        if (angle_bits) OP.ang_trig = sc_trig_cache(true, angle_bits);
    }
    const ScTableFlat& TF = sc_table_flat();

    // Measure and quantise one residue (cheap); fills the refinement job. The
    // expensive part is sc_opt_run(), which is the code the GPU path runs too.
    auto prepare = [&](std::size_t r, ResQ& Q) {
        sc_prepare_job(bb + 3 * (3 * r), bbd + 3 * (3 * r),
                       &sc.present[r * kMaxSideAtoms],
                       &sc.xyz[r * kMaxSideAtoms * 3], sc.type[r], OP, Q.job);
    };

    auto process = [&](std::size_t r) {
        const int ti = sc.type[r];
        if (ti < 0 || ti >= 31) return;
        ResQ& Q = Qs[r];
        prepare(r, Q);
        if (optimize) sc_opt_run(TF, OP, Q.job);
        if (exact) {
            const ScOptJob& J = Q.job;
            const ScResidue& rt = kScTable[unsigned(ti)];
            const double* scx = &sc.xyz[r * kMaxSideAtoms * 3];
            double chi[kMaxChi];
            for (int k = 0; k < kMaxChi; ++k) chi[k] = 0.0;
            for (int k = 0; k < rt.n_chi && k < kMaxChi; ++k)
                if (J.chi_ok[k])
                    chi[k] = -M_PI + double(J.q_chi[k]) * (2 * M_PI) / chi_levels;
            double built[kMaxSideAtoms * 3];
            std::uint8_t built_ok[kMaxSideAtoms];
            build_sidechain(rt, J.bbd, J.bbd + 3, J.bbd + 6, 0.0, chi, J.ok,
                            built, built_ok, J.bond_ovr, J.angle_ovr);
            for (std::size_t i = 0; i < rt.n_atoms; ++i) {
                if (!J.ok[i]) continue;
                for (int k = 0; k < 3; ++k) {
                    const double want = scx[3 * i + k];
                    const double have = built_ok[i] ? built[3 * i + k] : 0.0;
                    Q.res[Q.n_res++] =
                        std::llround(want * g) - std::llround(have * g);
                }
            }
        }
    };

    {
        unsigned nt = threads;
        if (nt == 0) nt = std::thread::hardware_concurrency();
        if (nt == 0) nt = 1;
        // Thread spawn costs ~30 us each against ~13 us of work per residue, so even
        // a 100-residue protein gains; below ~48 residues it does not.
        constexpr std::size_t kMinParallel = 48, kGrain = 8;
        if (nres < kMinParallel) nt = 1;
        nt = unsigned(std::min<std::size_t>(nt, (nres + kGrain - 1) / kGrain));
        if (nt <= 1) {
            for (std::size_t r = 0; r < nres; ++r) process(r);
        } else {
            std::atomic<std::size_t> next{0};
            auto worker = [&] {
                for (;;) {
                    const std::size_t r0 = next.fetch_add(kGrain);
                    if (r0 >= nres) break;
                    const std::size_t r1 = std::min(nres, r0 + kGrain);
                    for (std::size_t r = r0; r < r1; ++r) process(r);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(nt - 1);
            for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        }
    }

    for (std::size_t r = 0; r < nres; ++r) {
        const int ti = sc.type[r];
        const unsigned sym = (ti < 0 || ti >= 31) ? 31u : unsigned(ti);
        std::uint32_t c, f;
        type_model.range_of(sym, c, f);
        enc.encode(c, f, type_model.total());
        type_model.update(sym);
        if (sym == 31u) { ++n_unknown; continue; }

        const ScResidue& rt = kScTable[sym];
        const std::uint8_t* ok = &sc.present[r * kMaxSideAtoms];
        const ResQ& Q = Qs[r];
        for (std::size_t i = 0; i < rt.n_atoms; ++i) {
            const unsigned b = ok[i] ? 1u : 0u;
            presence_model.range_of(b, c, f);
            enc.encode(c, f, presence_model.total());
            presence_model.update(b);
            n_atoms += b;
        }

        // Write geometry overrides, then torsions (exact v1 stream order).
        if (angle_bits || bond_bits) {
            for (std::size_t i = 0; i < rt.n_atoms; ++i) {
                if (!Q.job.has_geo[i]) continue;
                if (bond_bits) encode_quant(geo_model[1], Q.job.q_bnd[i], bond_bits);
                if (angle_bits) encode_quant(geo_model[0], Q.job.q_ang[i], angle_bits);
            }
        }
        for (int k = 0; k < rt.n_chi; ++k) {
            if (!Q.job.chi_ok[k]) continue;
            const std::uint32_t q = Q.job.q_chi[k];
            const unsigned pfx = unsigned(q >> chi_suf);
            auto& m = chi_model[k < kMaxChi ? k : kMaxChi - 1];
            m.range_of(pfx, c, f);
            enc.encode(c, f, m.total());
            m.update(pfx);
            if (chi_suf) enc.encode(q & ((1u << chi_suf) - 1), 1, 1u << chi_suf);
            ++n_chi;
        }
        for (int i = 0; i < Q.n_res; ++i) {
            res.push_back(Q.res[i]);
            worst_res = std::max<std::int64_t>(worst_res, std::llabs(Q.res[i]));
        }
    }
    // Exact mode must hand back the input's own doubles. A file's "-0.000"
    // parses as -0.0, which the grid residual rebuilds as +0.0, so such
    // coordinates of present atoms are listed after the residuals (bit 2 of
    // the exact byte says the list is there; without one the blob is as before).
    std::vector<std::uint32_t> neg_zero;
    if (exact)
        for (std::size_t j = 0; j < sc.xyz.size(); ++j)
            if (sc.present[j / 3] && sc.xyz[j] == 0.0 && std::signbit(sc.xyz[j]))
                neg_zero.push_back(std::uint32_t(j));
    if (!neg_zero.empty()) out[3] |= 2;
    // Exact mode: write the grid residuals after all residues.
    if (exact) {
        AdaptiveModel<1u << kPrefixBits> res_model;
        unsigned rb = 1;
        while (rb < 40 && (std::uint64_t(1) << rb) <= std::uint64_t(2 * worst_res + 1))
            ++rb;
        const unsigned suf = rb > kPrefixBits ? rb - kPrefixBits : 0;
        enc.encode(rb, 1, 64);                       // width, as a raw field
        for (std::int64_t d : res) {
            const std::uint64_t z =
                std::uint64_t(d < 0 ? (-2 * d - 1) : (2 * d));   // zigzag
            const unsigned pfx = unsigned(z >> suf);
            std::uint32_t cc, ff;
            res_model.range_of(pfx < (1u << kPrefixBits) ? pfx : (1u << kPrefixBits) - 1,
                               cc, ff);
            enc.encode(cc, ff, res_model.total());
            res_model.update(pfx < (1u << kPrefixBits) ? pfx : (1u << kPrefixBits) - 1);
            if (suf) enc.encode(std::uint32_t(z & ((1u << suf) - 1)), 1, 1u << suf);
        }
        if (!neg_zero.empty()) {  // count, then indices: 32 bits as two raw halves
            auto put32 = [&](std::uint32_t v) {
                enc.encode(v & 0xffffu, 1, 1u << 16);
                enc.encode(v >> 16, 1, 1u << 16);
            };
            put32(std::uint32_t(neg_zero.size()));
            for (std::uint32_t j : neg_zero) put32(j);
        }
    }

    enc.flush();
    if (st) {
        st->bytes = out.size();
        st->n_res = nres;
        st->n_atoms = n_atoms;
        st->n_chi = n_chi;
        st->n_unknown = n_unknown;
    }
    return out;
}

// Rebuild side chains onto an already-decoded backbone.
namespace detail {
// Decoder-side sin/cos tables, built once per (chi_bits, angle_bits) with the
// exact expressions decode_sidechains() and build_sidechain() evaluate, so the
// placed atoms are bit-identical to calling place_atom() with the angles:
//   chi:   -pi + q * (2 pi) / levels
//   angle: (a.angle + (-span + q * (2 span) / levels)) * (pi / 180)
//   fixed: a.torsion * (pi / 180), a.angle * (pi / 180) (table constants)
struct ScDecTrig {
    std::vector<double> chi;    // [q] -> {sin, cos}
    std::vector<double> ang;    // [(sym * kMaxSideAtoms + i) * nq + q] -> {sin, cos}
    double tor_fix[kScTableSize][kMaxSideAtoms][2];
    double ang_fix[kScTableSize][kMaxSideAtoms][2];
};
inline const ScDecTrig& sc_dec_trig(unsigned chi_bits, unsigned angle_bits) {
    static std::mutex mu;
    static std::map<std::pair<unsigned, unsigned>, std::unique_ptr<ScDecTrig>> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = cache[{chi_bits, angle_bits}];
    if (slot) return *slot;
    constexpr double kDeg = M_PI / 180.0;
    std::unique_ptr<ScDecTrig> T(new ScDecTrig());
    {
        const std::uint32_t nq = 1u << chi_bits;
        const double levels = double((1u << chi_bits) - 1);
        T->chi.resize(2 * std::size_t(nq));
        for (std::uint32_t q = 0; q < nq; ++q) {
            const double c = -M_PI + double(q) * (2 * M_PI) / levels;
            T->chi[2 * q] = std::sin(c);
            T->chi[2 * q + 1] = std::cos(c);
        }
    }
    for (std::size_t r = 0; r < kScTableSize; ++r)
        for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
            const bool real = i < kScTable[r].n_atoms;
            const double t = real ? kScTable[r].atoms[i].torsion * kDeg : 0.0;
            const double a = real ? kScTable[r].atoms[i].angle * kDeg : 0.0;
            T->tor_fix[r][i][0] = std::sin(t);
            T->tor_fix[r][i][1] = std::cos(t);
            T->ang_fix[r][i][0] = std::sin(a);
            T->ang_fix[r][i][1] = std::cos(a);
        }
    if (angle_bits) {
        const std::size_t nq = std::size_t(1) << angle_bits;
        const double levels = double((1u << angle_bits) - 1);
        const double span = kAngleSpanDeg;
        T->ang.assign(2 * kScTableSize * kMaxSideAtoms * nq, 0.0);
        for (std::size_t r = 0; r < kScTableSize; ++r)
            for (std::size_t i = 0; i < kScTable[r].n_atoms && i < kMaxSideAtoms; ++i)
                for (std::size_t q = 0; q < nq; ++q) {
                    const double dev = -span + double(q) * (2 * span) / levels;
                    const double a = (kScTable[r].atoms[i].angle + dev) * kDeg;
                    double* o = &T->ang[2 * ((r * kMaxSideAtoms + i) * nq + q)];
                    o[0] = std::sin(a);
                    o[1] = std::cos(a);
                }
    }
    slot = std::move(T);
    return *slot;
}
}  // namespace detail

inline SideChains decode_sidechains(const std::uint8_t* data, std::size_t size,
                                    const double* bb) {
    using namespace detail;
    if (size < 12) throw std::runtime_error("decode_sidechains: truncated");
    const unsigned chi_bits = data[0];
    const unsigned angle_bits = data[1];
    const unsigned bond_bits = data[2];
    const bool exact = data[3] != 0;
    const bool neg_zero = (data[3] & 2) != 0;  // exact: -0.0 coordinates listed
    std::uint32_t grid_inv = 0;
    for (int i = 0; i < 4; ++i) grid_inv |= std::uint32_t(data[4 + i]) << (8 * i);
    std::size_t nres = 0;
    for (int i = 0; i < 4; ++i) nres |= std::size_t(data[8 + i]) << (8 * i);

    SideChains sc;
    sc.resize(nres);
    RangeDecoder dec(data + 12, size - 12);
    AdaptiveModel<32> type_model;
    AdaptiveModel<2> presence_model;
    AdaptiveModel<1u << kPrefixBits> chi_model[kMaxChi];
    AdaptiveModel<1u << kPrefixBits> geo_model[2];
    std::vector<std::uint8_t> wanted(nres * kMaxSideAtoms, 0);
    const unsigned chi_suf = chi_bits > kPrefixBits ? chi_bits - kPrefixBits : 0;
    const ScDecTrig& TR = sc_dec_trig(chi_bits, angle_bits);
    const std::size_t ang_nq = std::size_t(1) << angle_bits;

    std::uint8_t want[kMaxSideAtoms];
    for (std::size_t r = 0; r < nres; ++r) {
        std::uint32_t c, f;
        const unsigned sym = type_model.symbol_for(
            dec.decode_target(type_model.total()), c, f);
        dec.decode_update(c, f);
        type_model.update(sym);
        if (sym == 31u) { sc.type[r] = -1; continue; }
        sc.type[r] = int(sym);
        const ScResidue& rt = kScTable[sym];
        const ScLinks* lk = sc_links(rt);

        for (std::size_t i = 0; i < kMaxSideAtoms; ++i) want[i] = 0;
        for (std::size_t i = 0; i < rt.n_atoms; ++i) {
            const unsigned b = presence_model.symbol_for(
                dec.decode_target(presence_model.total()), c, f);
            dec.decode_update(c, f);
            presence_model.update(b);
            want[i] = std::uint8_t(b);
        }

        // Geometry deviations come first, in encoder order.
        double bond_ovr[kMaxSideAtoms], angle_ovr[kMaxSideAtoms];
        for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
            bond_ovr[i] = 0.0;
            angle_ovr[i] = 0.0;
        }
        // sin/cos of each atom's bond angle, as build_sidechain() would take
        // them of angle_ovr[i] * (pi / 180); an atom left at angle_ovr = 0
        // gets sin/cos(0), like the function it replaces.
        double asc[kMaxSideAtoms][2];
        for (std::size_t i = 0; i < kMaxSideAtoms; ++i) {
            asc[i][0] = 0.0;
            asc[i][1] = 1.0;
        }
        std::uint32_t last_q = 0;
        auto get_dev = [&](AdaptiveModel<1u << kPrefixBits>& m, double span,
                           unsigned bits) {
            const unsigned suf = bits > kPrefixBits ? bits - kPrefixBits : 0;
            std::uint32_t cc, ff;
            const unsigned pfx = m.symbol_for(dec.decode_target(m.total()), cc, ff);
            dec.decode_update(cc, ff);
            m.update(pfx);
            std::uint32_t q = std::uint32_t(pfx) << suf;
            if (suf) {
                const std::uint32_t lo = dec.decode_bits(suf);
                q |= lo;
            }
            last_q = q;
            const double levels = double((1u << bits) - 1);
            return -span + double(q) * (2 * span) / levels;
        };
        if (angle_bits || bond_bits) {
            // The encoder skipped atoms whose references were missing; it
            // resolved them against the ORIGINAL coordinates, so reproduce
            // that test against the presence mask, which is all both sides
            // share at this point.
            // A reference is "had" when it is backbone or a wanted atom of
            // this residue (codes precomputed from the names, see ScLinks).
            auto have = [&](int code) {
                return code >= 0 ? want[code] != 0 : code != kRefNone;
            };
            for (std::size_t i = 0; i < rt.n_atoms; ++i) {
                if (!want[i]) continue;
                const ScAtom& a = rt.atoms[i];
                if (!have(lk->ref[i][0]) || !have(lk->ref[i][1])) continue;
                if (bond_bits)
                    bond_ovr[i] = a.bond + get_dev(geo_model[1], kBondSpan,
                                                   bond_bits);
                if (angle_bits) {
                    angle_ovr[i] = a.angle + get_dev(geo_model[0],
                                                     kAngleSpanDeg, angle_bits);
                    const double* t =
                        &TR.ang[2 * ((std::size_t(sym) * kMaxSideAtoms + i) * ang_nq +
                                     last_q)];
                    asc[i][0] = t[0];
                    asc[i][1] = t[1];
                }
            }
        }
        for (std::size_t i = 0; i < rt.n_atoms; ++i) {
            if (!bond_bits) bond_ovr[i] = rt.atoms[i].bond;
            if (!angle_bits) {
                angle_ovr[i] = rt.atoms[i].angle;
                asc[i][0] = TR.ang_fix[sym][i][0];
                asc[i][1] = TR.ang_fix[sym][i][1];
            }
        }

        // A torsion was written only when its atom AND the atom's three
        // references (parent, grandparent, great-grandparent) are present
        // (measure_chi), so the decoder must decide the same way before
        // reading. Testing the atom alone desynchronised the stream for a
        // residue with a missing intermediate atom (e.g. LEU without CG but
        // with CD1 / CD2), and every later residue then decoded garbage.
        auto present_ref = [&](int code) {
            return code >= 0 ? want[code] != 0 : code != kRefNone;
        };
        double chsc[kMaxChi][2];
        for (int k = 0; k < kMaxChi; ++k) { chsc[k][0] = 0.0; chsc[k][1] = 1.0; }
        for (int k = 0; k < rt.n_chi; ++k) {
            bool needed = false;
            for (std::size_t i = 0; i < rt.n_atoms; ++i)
                if (rt.atoms[i].chi == k && want[i] &&
                    present_ref(lk->ref[i][0]) && present_ref(lk->ref[i][1]) &&
                    present_ref(lk->ref[i][2]))
                    needed = true;
            if (!needed) continue;
            auto& m = chi_model[k < kMaxChi ? k : kMaxChi - 1];
            const unsigned pfx =
                m.symbol_for(dec.decode_target(m.total()), c, f);
            dec.decode_update(c, f);
            m.update(pfx);
            std::uint32_t q = std::uint32_t(pfx) << chi_suf;
            if (chi_suf) {
                const std::uint32_t lo = dec.decode_bits(chi_suf);
                q |= lo;
            }
            if (k < kMaxChi) {  // sin/cos of -pi + q * (2 pi) / levels
                chsc[k][0] = TR.chi[2 * q];
                chsc[k][1] = TR.chi[2 * q + 1];
            }
        }

        for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
            wanted[r * kMaxSideAtoms + i] = want[i];
        // build_sidechain() with the trigonometry from the tables: the same
        // operations on the same values, so the same bits.
        {
            const double* bn = bb + 3 * (3 * r);
            double* out = &sc.xyz[r * kMaxSideAtoms * 3];
            std::uint8_t* out_ok = &sc.present[r * kMaxSideAtoms];
            for (std::size_t i = 0; i < kMaxSideAtoms; ++i) out_ok[i] = 0;
            for (std::size_t i = 0; i < rt.n_atoms; ++i) {
                if (!want[i]) continue;
                const ScAtom& a = rt.atoms[i];
                const double *P, *G, *H;
                sc_resolve3(rt, lk, i, bn, bn + 3, bn + 6, out, out_ok, P, G, H);
                if (!P || !G || !H) continue;
                const double* ts = a.chi >= 0 ? chsc[a.chi] : TR.tor_fix[sym][i];
                place_atom_trig(H, G, P, bond_ovr[i], asc[i][0], asc[i][1],
                                ts[0], ts[1], out + 3 * i);
                out_ok[i] = 1;
            }
        }
        // The presence mask is what the encoder measured against; an atom it
        // could not place still owns a residual slot.
        for (std::size_t i = 0; i < kMaxSideAtoms; ++i)
            sc.present[r * kMaxSideAtoms + i] = want[i];
    }
    if (exact) {
        AdaptiveModel<1u << kPrefixBits> res_model;
        const unsigned rb = unsigned(dec.decode_target(64));
        dec.decode_update(rb, 1);
        const unsigned suf = rb > kPrefixBits ? rb - kPrefixBits : 0;
        const double g = double(grid_inv);
        for (std::size_t r = 0; r < nres; ++r) {
            const int ti = sc.type[r];
            if (ti < 0) continue;
            const ScResidue& rt = kScTable[ti];
            for (std::size_t i = 0; i < rt.n_atoms; ++i) {
                if (!wanted[r * kMaxSideAtoms + i]) continue;
                for (int k = 0; k < 3; ++k) {
                    std::uint32_t cc, ff;
                    const unsigned pfx =
                        res_model.symbol_for(dec.decode_target(res_model.total()),
                                             cc, ff);
                    dec.decode_update(cc, ff);
                    res_model.update(pfx);
                    std::uint64_t z = std::uint64_t(pfx) << suf;
                    if (suf) {
                        const std::uint32_t lo = dec.decode_bits(suf);
                        z |= lo;
                    }
                    const std::int64_t d = (z & 1) ? -std::int64_t((z + 1) >> 1)
                                                   : std::int64_t(z >> 1);
                    double& v = sc.xyz[(r * kMaxSideAtoms + i) * 3 + k];
                    v = double(std::llround(v * g) + d) / g;
                }
            }
        }
        if (neg_zero) {
            auto get32 = [&]() {
                const std::uint32_t lo = dec.decode_bits(16);
                return lo | (std::uint32_t(dec.decode_bits(16)) << 16);
            };
            const std::size_t cnt = get32();
            if (cnt > sc.xyz.size())
                throw std::runtime_error("decode_sidechains: bad -0.0 list");
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::size_t j = get32();
                if (j >= sc.xyz.size())
                    throw std::runtime_error("decode_sidechains: bad -0.0 list");
                if (sc.xyz[j] == 0.0) sc.xyz[j] = -0.0;
            }
        }
    }
    return sc;
}

}  // namespace gapdb
