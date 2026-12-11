// SPDX-License-Identifier: MIT
//
// Backbone compression codec.
//
// Design notes (measured on X-ray structures):
//
//  * Real PDB entries break. 30% of that sample has residues missing in the
//    middle, leaving C-N distances of 5.7 to 27 A between residues that are
//    sequential in the file but not bonded. A break always forces a new
//    absolutely-anchored block; quantising such a gap into a covalent range
//    destroys everything downstream.
//
//  * Anchors must be dense. Error grows with distance from an anchor, so at
//    every accuracy target the cheapest configuration used spacing 10-40,
//    never 80+. Stretching blocks to 200 saves 0.92 B/res of anchors but
//    costs ~2.25 B/res to buy the accuracy back. Measured on the backbone:
//    stride 40 / 20 / 10 / 5 gives 0.108 / 0.066 / 0.040 / 0.026 A at
//    6.43 / 6.73 / 7.31 / 8.48 B/res, so 10 buys 1.66x the accuracy of 20 for
//    0.58 B/res and is the default.
//
//  * Anchors should be predicted, not stored. The next block's anchor is
//    nearly where the current block's reconstruction already lands -- 0.125 A
//    median residual at spacing 20 -- so the residual needs ~6 bits per
//    coordinate rather than 18.
//
//  * But a predicted anchor depends on the previous block, which is what
//    anchors existed to avoid. Hence HYBRID anchoring: absolute anchors at a
//    coarse stride (default 200 residues, where they cost 0.28 B/res) act as
//    random-access reentry points, and delta anchors at a fine stride
//    (default 20) carry the accuracy in between.
//
//  * Bidirectional reconstruction halves the worst lever arm for +1.2% size,
//    because consecutive blocks share the anchor between them.
//
// A delta anchor whose residual will not fit its field is promoted to
// absolute, so the format degrades safely on pathological geometry rather
// than clipping.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/bitstream.hpp"
#include "gapdb/internal.hpp"
#include "gapdb/optimize.hpp"
#include "gapdb/rangecoder.hpp"

namespace gapdb {

// Peptide C-N distance outside this range means the chain is broken.
inline constexpr double kCNMin = 1.0;
inline constexpr double kCNMax = 1.6;

// C-alpha traces (encode_ca): consecutive CA atoms are 3.80 A apart across a
// trans peptide and ~2.9 A across a cis one; anything outside this range is
// a chain break (a single missing residue already leaves >= 4.5 A). The same
// range is the quantisation interval of the virtual CA-CA bond.
inline constexpr double kCAMin = 2.6;
inline constexpr double kCAMax = 4.3;

struct CodecParams {
    unsigned t_bits = 11;        // torsions; measured to saturate near 11
    unsigned v_bits = 10;        // valence angles; the error floor below ~10
    unsigned delta_stride = 10;  // residues between delta anchors
    unsigned abs_stride = 200;   // residues between absolute (reentry) anchors
    double anchor_quantum = 0.01;   // A, delta anchor resolution
    double abs_quantum = 0.001;     // A, absolute anchor resolution (PDB grid)
    unsigned delta_bits = 10;    // signed, per delta coordinate
    bool bidirectional = true;
    bool exact = false;          // append a residual reproducing the input grid
    bool entropy = true;         // range-code the angle streams
    bool optimize_dihedrals = false;  // second-pass analytical dihedral refinement
    double opt_ca_weight = 2.0;  // extra weight on CA atoms during 2nd-pass opt
    int opt_iters = 1;           // Levenberg-Marquardt iterations per block candidate; 1 is
                                 // as accurate as 4 once quantisation dominates, ~2.4x faster
    unsigned b_bits = 7;         // C-alpha traces only (encode_ca): virtual CA-CA bond
                                 // over [kCAMin, kCAMax]; 0 stores one mean. Unused by
                                 // the N/CA/C codec, whose bonds are three class means.
};

// The C-alpha trace codec's defaults. A CA trace has one atom per residue, so
// its angles cost a third of a backbone's while an anchor (three atoms) costs
// the same, and the best stride moves up. Over (stride, t, v, b) on
// pdb_continuous100 with optimize_dihedrals, strides 25-35 hold the
// accuracy/size front between 3.3 and 4.0 B/res; at stride 30:
//
//      t  v  b    B/res   CA RMSD (max)
//     11  9  6    3.28    0.0252 (0.093)   compact
//     12  9  6    3.40    0.0204 (0.108)
//     12 10  7    3.65    0.0164 (0.079)   default
//     13 10  7    3.77    0.0143 (0.086)
//
// against 4.53 B/res / 0.0102 A at stride 10 (t 11, v 10, b 8, 10-bit
// deltas). Prefix widths 7-9 for the range coder only cost more (the models
// learn slower than a few-hundred-residue chain repays).
//
// Delta anchors drop to 7 bits (+-0.64 A at 0.01 A): no delta or terminal
// anchor overflowed on either corpus at stride 30, while at 6 bits a few
// terminal anchors fell back to forward-only rebuilds (0.47 A at a chain end).
inline CodecParams ca_params() {
    CodecParams p;
    p.delta_stride = 30;
    p.t_bits = 12;
    p.v_bits = 10;
    p.b_bits = 7;
    p.delta_bits = 7;
    return p;
}

// The compact C-alpha setting of the table above (3.28 B/res at stride 30).
inline CodecParams ca_compact_params() {
    CodecParams p = ca_params();
    p.t_bits = 11;
    p.v_bits = 9;
    p.b_bits = 6;
    return p;
}

struct CodecStats {
    std::size_t bytes = 0;
    std::size_t n_atoms = 0;
    std::size_t n_blocks = 0;
    std::size_t n_absolute = 0;   // including break- and stride-forced
    std::size_t n_promoted = 0;   // delta anchors that did not fit
    std::size_t angle_bits = 0;
    std::size_t anchor_bits = 0;
    std::size_t angle_bits_raw = 0;  // what the angles would cost uncoded
    std::size_t n_bidir = 0;         // blocks rebuilt from both ends
    std::size_t n_terminal = 0;      // segment-final blocks given an end anchor
    std::size_t n_short = 0;         // blocks too short to rebuild both ways
    std::size_t residual_bits = 0;
};

namespace detail {

struct Frame {
    double o[3];
    double e[3][3];  // rows are the orthonormal basis vectors
};

// Orthonormal frame from an N, CA, C triplet. Used instead of a least-squares
// fit because the encoder and decoder only need to agree, and this needs no
// SVD: origin at CA, first axis along CA->C, second from CA->N made
// perpendicular, third their cross product.
inline Frame frame_of(const double* p) {
    const double* N = p;
    const double* CA = p + 3;
    const double* C = p + 6;
    Frame f;
    for (int k = 0; k < 3; ++k) f.o[k] = CA[k];
    double a[3], b[3];
    for (int k = 0; k < 3; ++k) {
        a[k] = C[k] - CA[k];
        b[k] = N[k] - CA[k];
    }
    double na = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (na < 1e-12) na = 1.0;
    for (int k = 0; k < 3; ++k) f.e[0][k] = a[k] / na;
    const double d = b[0] * f.e[0][0] + b[1] * f.e[0][1] + b[2] * f.e[0][2];
    for (int k = 0; k < 3; ++k) b[k] -= d * f.e[0][k];
    double nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if (nb < 1e-12) {  // collinear triplet: pick any perpendicular
        b[0] = f.e[0][1];
        b[1] = -f.e[0][0];
        b[2] = 0.0;
        nb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        if (nb < 1e-12) { b[0] = 0; b[1] = 1; b[2] = 0; nb = 1; }
    }
    for (int k = 0; k < 3; ++k) f.e[1][k] = b[k] / nb;
    f.e[2][0] = f.e[0][1] * f.e[1][2] - f.e[0][2] * f.e[1][1];
    f.e[2][1] = f.e[0][2] * f.e[1][0] - f.e[0][0] * f.e[1][2];
    f.e[2][2] = f.e[0][0] * f.e[1][1] - f.e[0][1] * f.e[1][0];
    return f;
}

// Map points from frame `from` into frame `to`.
inline void reframe(const Frame& from, const Frame& to, const double* in,
                    std::size_t n_pts, double* out) {
    for (std::size_t i = 0; i < n_pts; ++i) {
        double loc[3] = {0, 0, 0};
        const double r[3] = {in[3 * i] - from.o[0], in[3 * i + 1] - from.o[1],
                             in[3 * i + 2] - from.o[2]};
        for (int a = 0; a < 3; ++a)
            loc[a] = from.e[a][0] * r[0] + from.e[a][1] * r[1] +
                     from.e[a][2] * r[2];
        for (int k = 0; k < 3; ++k)
            out[3 * i + k] = to.o[k] + loc[0] * to.e[0][k] +
                             loc[1] * to.e[1][k] + loc[2] * to.e[2][k];
    }
}

inline double quant(double v, double lo, double hi, unsigned bits) {
    const double levels = double((std::uint64_t(1) << bits) - 1);
    const double c = std::min(std::max(v, lo), hi);
    return lo + std::round((c - lo) / (hi - lo) * levels) * (hi - lo) / levels;
}

inline std::uint64_t quant_i(double v, double lo, double hi, unsigned bits) {
    const double levels = double((std::uint64_t(1) << bits) - 1);
    const double c = std::min(std::max(v, lo), hi);
    return std::uint64_t(std::llround((c - lo) / (hi - lo) * levels));
}

inline double dequant_i(std::uint64_t q, double lo, double hi, unsigned bits) {
    const double levels = double((std::uint64_t(1) << bits) - 1);
    return lo + double(q) * (hi - lo) / levels;
}

inline unsigned bits_for(std::uint64_t n) {
    unsigned b = 1;
    while (b < 64 && (std::uint64_t(1) << b) <= n) ++b;
    return b;
}

// Six streams: torsions by i%3 (omega, phi, psi land in distinct classes) and
// the three valence classes. They have very different shapes -- omega is
// concentrated near 180 degrees and the valence angles are tight, while psi is
// nearly uniform -- so one shared model would blur them together.
struct AngleModels {
    AdaptiveModel<1u << kPrefixBits> m[6];
    AdaptiveModel<1u << kPrefixBits> bond;  // C-alpha traces: virtual bonds
};

inline void split_widths(unsigned raw, unsigned& pre, unsigned& suf) {
    pre = raw < kPrefixBits ? raw : kPrefixBits;
    suf = raw - pre;
}

}  // namespace detail

namespace detail {

// What the block machinery needs to know about the chain it walks. The N/CA/C
// backbone has three atoms per residue and breaks only across the peptide
// bond; a C-alpha trace has one, joined by a virtual CA-CA bond.
struct ChainGeom {
    std::uint32_t magic;
    unsigned apr;            // atoms per residue
    double link_lo, link_hi; // inter-residue link outside this = chain break
    double bond_lo, bond_hi; // bonds averaged into the class means
    bool ca;                 // C-alpha trace: per-atom bond stream, no CA weight
};
inline constexpr ChainGeom kBackboneGeom{0x42504147u /* "GAPB" */, 3,
                                         kCNMin, kCNMax, kCNMin, 2.0, false};
inline constexpr ChainGeom kCAGeom{0x41504147u /* "GAPA" */, 1,
                                   kCAMin, kCAMax, kCAMin, kCAMax, true};

// Anchors are three atoms (a frame); a block shorter than that is a whole
// fragment of one or two residues. It is stored as its anchor, padded with
// its last atom, and decoded straight from it.
inline void anchor_want(const double* xyz, std::size_t s, std::size_t e,
                        double want[9]) {
    for (std::size_t a = 0; a < 3; ++a) {
        const std::size_t i = std::min(s + a, e - 1);
        for (int c = 0; c < 3; ++c) want[3 * a + c] = xyz[3 * i + c];
    }
}

// Exact-mode residuals of a CA trace: Rice-coded rather than fixed width.
// They are near Gaussian (sd ~10 grid units at the default settings), so the
// fixed width the worst atom dictates wastes ~3 bits per coordinate; a Rice
// code with the best per-chain k sits within ~0.1 bit of the entropy. A
// quotient of kRiceEsc or more is escaped to a raw zigzag of `rb` bits.
inline constexpr unsigned kRiceEsc = 24;

inline std::uint64_t zigzag(std::int64_t v) {
    return (std::uint64_t(v) << 1) ^ std::uint64_t(v >> 63);
}
inline std::int64_t unzigzag(std::uint64_t z) {
    return std::int64_t(z >> 1) ^ -std::int64_t(z & 1);
}

inline void put_rice(BitWriter& w, const std::vector<std::int64_t>& r,
                     unsigned rb) {
    unsigned best_k = 0;
    std::uint64_t best = ~std::uint64_t(0);
    for (unsigned k = 0; k <= rb; ++k) {
        std::uint64_t bits = 0;
        for (std::int64_t v : r) {
            const std::uint64_t q = zigzag(v) >> k;
            bits += q < kRiceEsc ? q + 1 + k : kRiceEsc + rb;
        }
        if (bits < best) { best = bits; best_k = k; }
    }
    w.put(best_k, 8);
    for (std::int64_t v : r) {
        const std::uint64_t z = zigzag(v), q = z >> best_k;
        if (q < kRiceEsc) {
            for (std::uint64_t i = 0; i < q; ++i) w.put(1, 1);
            w.put(0, 1);
            if (best_k) w.put(z & ((std::uint64_t(1) << best_k) - 1), best_k);
        } else {
            for (unsigned i = 0; i < kRiceEsc; ++i) w.put(1, 1);
            w.put(z, rb);
        }
    }
}

inline std::int64_t get_rice(BitReader& r, unsigned k, unsigned rb) {
    unsigned q = 0;
    while (q < kRiceEsc && r.get(1)) ++q;
    if (q == kRiceEsc) return unzigzag(r.get(rb));
    std::uint64_t z = std::uint64_t(q) << k;
    if (k) z |= r.get(k);
    return unzigzag(z);
}

}  // namespace detail

// CA-trace blocks shorter than this are folded into the previous block (the
// reverse build needs 8 atoms; see block_starts).
inline constexpr std::size_t kCAMinTail = 8;

// Block starts: every chain break, plus the fine stride within each run.
inline std::vector<std::size_t> block_starts(const double* xyz, std::size_t n,
                                             unsigned stride,
                                             const detail::ChainGeom& g =
                                                 detail::kBackboneGeom) {
    const std::size_t apr = g.apr;
    std::vector<std::size_t> seg{0};
    for (std::size_t r = 0; apr * r + apr < n; ++r) {
        const std::size_t i = apr * r + apr - 1;  // last atom of r -> first of r+1
        const double dx = xyz[3 * (i + 1)] - xyz[3 * i];
        const double dy = xyz[3 * (i + 1) + 1] - xyz[3 * i + 1];
        const double dz = xyz[3 * (i + 1) + 2] - xyz[3 * i + 2];
        const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (!(d >= g.link_lo && d <= g.link_hi)) seg.push_back(i + 1);
    }
    if (!stride) return seg;
    std::vector<std::size_t> out;
    const std::size_t step = apr * std::size_t(stride);
    for (std::size_t k = 0; k < seg.size(); ++k) {
        const std::size_t e = (k + 1 < seg.size()) ? seg[k + 1] : n;
        const std::size_t first = out.size();
        for (std::size_t s = seg[k]; s < e; s += step) out.push_back(s);
        // A backbone block is at least one residue, three atoms: enough for
        // its anchor frame. A CA-trace tail can be one or two atoms, which
        // cannot carry a frame; fold any tail under kCAMinTail into the block
        // before it, which also keeps it long enough to rebuild both ways.
        if (g.ca && out.size() - first >= 2 && e - out.back() < kCAMinTail)
            out.pop_back();
    }
    return out;
}

// Bits of a block-table length: blocks hold up to `stride` residues, plus a
// folded tail on a CA trace.
inline unsigned block_len_bits(unsigned stride, const detail::ChainGeom& g) {
    return detail::bits_for(std::uint64_t(stride) + (g.ca ? kCAMinTail : 0));
}


namespace detail {

// Half-angle rotors (cos, sin of ang/2) of an angle slice. The valence angles
// of a block never change while its dihedrals are being refined, so the
// optimiser computes this once per block and hands it to the *_rv builders.
inline void half_rots(const double* ang, std::size_t len, HalfRot<double>* out) {
    for (std::size_t i = 0; i < len; ++i) {
        const double h = 0.5 * ang[i];
        out[i] = {std::cos(h), std::sin(h)};
    }
}

inline HalfRot<double> half_rot(double ang) {
    const double h = 0.5 * ang;
    return {std::cos(h), std::sin(h)};
}

// Build atoms [0, len) from quantised internal coordinates and place the
// result on `anchor3` (the N, CA, C of atom 0). Encoder and decoder call this
// identically; that is what keeps their predictions in step.
//
// `rv[i]` is the half-angle rotor of the valence angle at atom i (see
// half_rots). Arithmetic is exactly build_n2c()'s -- same rotors, same
// operation order -- but with no per-call allocation and no trigonometry for
// anything the caller already has, which is what dominates a refinement loop
// that rebuilds the same block dozens of times.
//
// The dihedral rotor of atom i comes from `dr(i)`: half_rot(qdih[i]) for a
// free-running dihedral, or a precomputed rotor for a quantised one (see
// TickRotors) -- the same value either way.
template <class DihRot>
inline void build_block_fwd_core(const double* qbond, const HalfRot<double>* rv,
                                 DihRot dr, std::size_t len,
                                 const double* anchor3,
                                 std::vector<double>& out) {
    out.resize(3 * len);
    if (len == 0) return;
    double* o = out.data();
    o[0] = o[1] = o[2] = 0.0;
    if (len > 1) {
        Spinor<double> B = advance_from_identity(dr(std::size_t(1)), rv[1]);
        double bx, by, bz;
        bond_vector(B, 2.0 * qbond[1], bx, by, bz);
        o[3] = o[0] + bx;
        o[4] = o[1] + by;
        o[5] = o[2] + bz;
        for (std::size_t i = 2; i < len; ++i) {
            B = advance(B, dr(i), rv[i]);
            bond_vector(B, 2.0 * qbond[i], bx, by, bz);
            o[3 * i] = o[3 * i - 3] + bx;
            o[3 * i + 1] = o[3 * i - 2] + by;
            o[3 * i + 2] = o[3 * i - 1] + bz;
        }
    }
    if (len < 3) return;
    const Frame from = frame_of(out.data());
    const Frame to = frame_of(anchor3);
    reframe(from, to, out.data(), len, out.data());
}

inline void build_block_local_rv(const double* qbond, const HalfRot<double>* rv,
                                 const double* qdih, std::size_t len,
                                 const double* anchor3,
                                 std::vector<double>& out) {
    build_block_fwd_core(
        qbond, rv, [qdih](std::size_t i) { return half_rot(qdih[i]); }, len,
        anchor3, out);
}

inline void build_block_local(const double* qbond, const double* qval,
                              const double* qdih, std::size_t len,
                              const double* anchor3, std::vector<double>& out) {
    thread_local std::vector<HalfRot<double>> rv;
    rv.resize(len);
    half_rots(qval, len, rv.data());
    build_block_local_rv(qbond, rv.data(), qdih, len, anchor3, out);
}

inline void build_block(const std::vector<double>& qbond,
                        const std::vector<double>& qval,
                        const std::vector<double>& qdih, std::size_t s,
                        std::size_t e_ext, const double* anchor3,
                        std::vector<double>& out) {
    build_block_local(qbond.data() + s, qval.data() + s, qdih.data() + s,
                      e_ext - s, anchor3, out);
}

// Reverse (C -> N) build of atoms [0, len), anchored on the LAST three atoms
// at `end_anchor3`. The chain is walked with the same forward kernel over the
// reversed index sequence of reverse_ic(): reversed bond k is original bond
// len-k, reversed valence k is original valence len-k+1 and reversed dihedral
// k is original dihedral len-k+2, with out-of-range sources left at zero.
template <class DihRot>
inline void build_block_rev_core(const double* qbond, const HalfRot<double>* rv,
                                 DihRot dr, std::size_t len,
                                 const double* end_anchor3,
                                 std::vector<double>& out) {
    out.resize(3 * len);
    if (len == 0) return;
    thread_local std::vector<double> pr;  // positions along the reversed walk
    pr.resize(3 * len);
    double* q = pr.data();
    q[0] = q[1] = q[2] = 0.0;
    const HalfRot<double> ident = half_identity<double>();
    if (len > 1) {
        auto val_at = [&](std::size_t k) {  // reversed valence k
            return (k >= 2) ? rv[len - k + 1] : ident;
        };
        auto dih_at = [&](std::size_t k) {  // reversed dihedral k
            return (k >= 3) ? dr(len - k + 2) : ident;
        };
        Spinor<double> B = advance_from_identity(dih_at(1), val_at(1));
        double bx, by, bz;
        bond_vector(B, 2.0 * qbond[len - 1], bx, by, bz);
        q[3] = q[0] + bx;
        q[4] = q[1] + by;
        q[5] = q[2] + bz;
        for (std::size_t k = 2; k < len; ++k) {
            B = advance(B, dih_at(k), val_at(k));
            bond_vector(B, 2.0 * qbond[len - k], bx, by, bz);
            q[3 * k] = q[3 * k - 3] + bx;
            q[3 * k + 1] = q[3 * k - 2] + by;
            q[3 * k + 2] = q[3 * k - 1] + bz;
        }
    }
    double* o = out.data();
    for (std::size_t i = 0; i < len; ++i) {
        const std::size_t j = len - 1 - i;
        o[3 * i] = q[3 * j];
        o[3 * i + 1] = q[3 * j + 1];
        o[3 * i + 2] = q[3 * j + 2];
    }
    if (len < 3) return;
    const Frame from = frame_of(out.data() + 3 * (len - 3));
    const Frame to = frame_of(end_anchor3);
    reframe(from, to, out.data(), len, out.data());
}

inline void build_block_rev_local_rv(const double* qbond,
                                     const HalfRot<double>* rv,
                                     const double* qdih, std::size_t len,
                                     const double* end_anchor3,
                                     std::vector<double>& out) {
    build_block_rev_core(
        qbond, rv, [qdih](std::size_t i) { return half_rot(qdih[i]); }, len,
        end_anchor3, out);
}

inline void build_block_rev_local(const double* qbond, const double* qval,
                                  const double* qdih, std::size_t len,
                                  const double* end_anchor3,
                                  std::vector<double>& out) {
    thread_local std::vector<HalfRot<double>> rv;
    rv.resize(len);
    half_rots(qval, len, rv.data());
    build_block_rev_local_rv(qbond, rv.data(), qdih, len, end_anchor3, out);
}

inline void build_block_rev(const std::vector<double>& qbond,
                            const std::vector<double>& qval,
                            const std::vector<double>& qdih, std::size_t s,
                            std::size_t e, const double* end_anchor3,
                            std::vector<double>& out) {
    build_block_rev_local(qbond.data() + s, qval.data() + s, qdih.data() + s,
                          e - s, end_anchor3, out);
}

// Half-angle rotors of every tick of one quantised angle range, shared
// process-wide per (lo, hi, bits). A quantised angle only ever takes these
// values, so a chain's rotors are a table lookup per atom instead of a sincos
// -- per build, and encoder and decoder each rebuild every block several
// times. Entry q is half_rot(dequant_i(q, lo, hi, bits)), exactly what
// computing it on the spot gives, so nothing downstream changes by a bit.
// nullptr above kMaxTickBits (an implausible width): callers then compute.
inline const HalfRot<double>* tick_rotors(double lo, double hi, unsigned bits) {
    constexpr unsigned kMaxTickBits = 20;
    if (bits == 0 || bits > kMaxTickBits) return nullptr;
    static std::mutex mu;
    static std::map<std::tuple<double, double, unsigned>,
                    std::vector<HalfRot<double>>> tabs;
    std::lock_guard<std::mutex> lock(mu);
    auto& t = tabs[std::make_tuple(lo, hi, bits)];
    if (t.empty()) {
        t.resize(std::size_t(1) << bits);
        for (std::uint64_t q = 0; q < t.size(); ++q)
            t[q] = half_rot(dequant_i(q, lo, hi, bits));
    }
    return t.data();
}

// Rotors of a whole chain's quantised valence angles (rv) and dihedrals
// (rd), in step with qval / qdih. Unquantised slots (qval[0..1],
// qdih[0..2]) hold half_rot(0.0), as computing them would.
struct ChainRotors {
    std::vector<HalfRot<double>> rv, rd;
    const HalfRot<double>* vtab = nullptr;
    const HalfRot<double>* dtab = nullptr;
    unsigned v_bits = 0, t_bits = 0;

    ChainRotors(std::size_t n, unsigned vb, unsigned tb)
        : rv(n, half_rot(0.0)), rd(n, half_rot(0.0)),
          vtab(tick_rotors(0.0, M_PI, vb)), dtab(tick_rotors(-M_PI, M_PI, tb)),
          v_bits(vb), t_bits(tb) {}
    void set_val(std::size_t i, std::uint64_t q) {
        rv[i] = vtab ? vtab[q] : half_rot(dequant_i(q, 0.0, M_PI, v_bits));
    }
    void set_dih(std::size_t i, std::uint64_t q) {
        rd[i] = dtab ? dtab[q] : half_rot(dequant_i(q, -M_PI, M_PI, t_bits));
    }
};

inline void build_block(const std::vector<double>& qbond, const ChainRotors& cr,
                        std::size_t s, std::size_t e_ext, const double* anchor3,
                        std::vector<double>& out) {
    const HalfRot<double>* rd = cr.rd.data() + s;
    build_block_fwd_core(
        qbond.data() + s, cr.rv.data() + s,
        [rd](std::size_t i) { return rd[i]; }, e_ext - s, anchor3, out);
}

inline void build_block_rev(const std::vector<double>& qbond,
                            const ChainRotors& cr, std::size_t s, std::size_t e,
                            const double* end_anchor3, std::vector<double>& out) {
    const HalfRot<double>* rd = cr.rd.data() + s;
    build_block_rev_core(
        qbond.data() + s, cr.rv.data() + s,
        [rd](std::size_t i) { return rd[i]; }, e - s, end_anchor3, out);
}

struct Plan {
    std::vector<std::size_t> starts;
    std::vector<std::uint8_t> continues;     // next block is covalently joined
    std::vector<std::int64_t> term_payload;  // 9 per segment-final block
    std::vector<std::uint8_t> absolute;      // 1 = absolute anchor
    std::vector<std::uint64_t> abs_payload;  // 9 per absolute block
    std::vector<std::int64_t> dlt_payload;   // 9 per delta block
};

}  // namespace detail

// Second-pass dihedral optimisation across a backbone (or per-block when
// `stride > 0`). Refines `qdih` in place against `xyz`, respecting chain
// breaks automatically. Works standalone for chain manipulation or as Pass 2
// inside encode().
inline void optimize_dihedrals(const double* xyz, std::size_t n,
                               const std::vector<double>& qbond,
                               const std::vector<double>& qval,
                               std::vector<double>& qdih,
                               unsigned stride = 0, bool bidirectional = true,
                               const DihedralOptParams& opt = {}) {
    using namespace detail;
    if (n < 4) return;
    const auto seg_only = block_starts(xyz, n, 0);
    const auto starts = block_starts(xyz, n, stride);
    std::vector<std::uint8_t> is_break(n, 0);
    for (std::size_t s : seg_only) is_break[s] = 1;

    const std::size_t nb = starts.size();
    for (std::size_t k = 0; k < nb; ++k) {
        const std::size_t s = starts[k];
        const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
        const std::size_t len = e - s;
        if (len < 4) continue;
        const bool cont = (k + 1 < nb) && !is_break[starts[k + 1]] && (e + 3 <= n);
        const bool rev_ok = bidirectional && len >= 8;
        const std::size_t e_rev = (rev_ok && cont) ? (e + 3) : e;
        const double* a0 = xyz + 3 * s;
        const double* a1 = cont ? (xyz + 3 * e) : (xyz + 3 * (e - 3));
        std::vector<HalfRot<double>> rvb(e_rev - s);
        half_rots(qval.data() + s, e_rev - s, rvb.data());
        auto bf = [&](const std::vector<double>& d, std::vector<double>& out) {
            build_block_local_rv(qbond.data() + s, rvb.data(), d.data(), len,
                                 a0, out);
        };
        auto br = [&](const std::vector<double>& d, std::vector<double>& out) {
            build_block_rev_local_rv(qbond.data() + s, rvb.data(), d.data(),
                                     e_rev - s, a1, out);
        };
        optimize_block_dihedrals_fn(qdih, s, e, e_rev, rev_ok, xyz + 3 * s,
                                    bf, br, opt);
    }
}

namespace detail {

// encode() and encode_ca(): one codec over either chain geometry.
inline std::vector<std::uint8_t> encode_chain(const double* xyz, std::size_t n,
                                              const CodecParams& prm,
                                              const ChainGeom& geom,
                                              CodecStats* stats,
                                              std::vector<double>* decoded) {
    const unsigned apr = geom.apr;
    if (n < 3) throw std::invalid_argument("encode: need at least 3 atoms");
    if (geom.ca && prm.b_bits > 20)
        throw std::invalid_argument("encode_ca: b_bits must be <= 20");

    ICChain<double> ic;
    {
        std::vector<double> x(n), y(n), z(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = xyz[3 * i];
            y[i] = xyz[3 * i + 1];
            z[i] = xyz[3 * i + 2];
        }
        to_internal(x.data(), y.data(), z.data(), n, ic);
    }

    // Covalent geometry is three constants: bond lengths vary by ~0.006 A sd,
    // so the per-class mean costs nothing measurable. Break "bonds" are
    // excluded -- they are not bonds, and the decoder never uses them (a block
    // start's own bond slot is unused).
    //
    // A C-alpha trace has no such luxury: its virtual bond is 3.80 A across a
    // trans peptide and ~2.9 A across a cis one, so it gets its own quantised,
    // range-coded stream (b_bits; 0 falls back to one mean).
    const bool bond_stream = geom.ca && prm.b_bits > 0;
    double mean[3] = {0, 0, 0};
    std::size_t cnt[3] = {0, 0, 0};
    for (std::size_t i = 1; i < n; ++i) {
        if (ic.bond[i] < geom.bond_lo || ic.bond[i] > geom.bond_hi) continue;
        mean[i % apr] += ic.bond[i];
        ++cnt[i % apr];
    }
    const double mean_dflt = geom.ca ? 3.8 : 1.4;
    for (unsigned k = 0; k < apr; ++k)
        mean[k] = cnt[k] ? mean[k] / double(cnt[k]) : mean_dflt;
    const float meanf[3] = {float(mean[0]), float(mean[1]), float(mean[2])};

    std::vector<double> qbond(n), qval(n, 0.0), qdih(n, 0.0);
    std::vector<std::uint64_t> qb;
    if (bond_stream) {
        qb.assign(n, 0);
        for (std::size_t i = 1; i < n; ++i) {
            qb[i] = quant_i(ic.bond[i], kCAMin, kCAMax, prm.b_bits);
            qbond[i] = dequant_i(qb[i], kCAMin, kCAMax, prm.b_bits);
        }
    } else {
        for (std::size_t i = 1; i < n; ++i) qbond[i] = double(meanf[i % apr]);
    }
    std::vector<std::uint64_t> qv(n, 0), qd(n, 0);
    for (std::size_t i = 2; i < n; ++i) {
        qv[i] = quant_i(ic.val[i], 0.0, M_PI, prm.v_bits);
        qval[i] = dequant_i(qv[i], 0.0, M_PI, prm.v_bits);
    }
    for (std::size_t i = 3; i < n; ++i) {
        qd[i] = quant_i(ic.dih[i], -M_PI, M_PI, prm.t_bits);
        qdih[i] = dequant_i(qd[i], -M_PI, M_PI, prm.t_bits);
    }
    ChainRotors rot(n, prm.v_bits, prm.t_bits);
    for (std::size_t i = 2; i < n; ++i) rot.set_val(i, qv[i]);
    for (std::size_t i = 3; i < n; ++i) rot.set_dih(i, qd[i]);

    const auto starts = block_starts(xyz, n, prm.delta_stride, geom);
    const std::size_t nb = starts.size();

    // Absolute coordinate field: origin at the box corner, width from extent.
    double lo[3] = {xyz[0], xyz[1], xyz[2]}, hi[3] = {xyz[0], xyz[1], xyz[2]};
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], xyz[3 * i + k]);
            hi[k] = std::max(hi[k], xyz[3 * i + k]);
        }
    double extent = 1.0;
    for (int k = 0; k < 3; ++k) extent = std::max(extent, hi[k] - lo[k]);
    // The header carries lo and extent as float32, so the encoder must
    // quantise against the SAME rounded values the decoder will see.
    // Quantising against the double originals instead leaves absolute anchors
    // landing a fraction off, which shows up as a handful of coordinates one
    // grid unit out in exact mode.
    for (int k = 0; k < 3; ++k) lo[k] = double(float(lo[k]));
    extent = double(float(extent * 1.0001));
    const unsigned abs_bits =
        bits_for(std::uint64_t(extent / prm.abs_quantum) + 2);

    // Which starts must be absolute: the first, every chain break, and every
    // abs_stride residues. Breaks are detected the same way block_starts does.
    const auto seg_only = block_starts(xyz, n, 0, geom);
    std::vector<std::uint8_t> is_break(n, 0);
    for (std::size_t s : seg_only) is_break[s] = 1;

    Plan plan;
    plan.starts = starts;
    plan.absolute.assign(nb, 0);
    // A reverse build is extended by three atoms into the next block to reach
    // its anchor, so it must never span a chain break -- the "bond" there is a
    // multi-angstrom gap that the per-class mean would silently replace.
    plan.continues.assign(nb, 0);
    for (std::size_t k = 0; k + 1 < nb; ++k)
        plan.continues[k] = is_break[starts[k + 1]] ? 0 : 1;
    std::size_t last_abs_atom = 0;
    for (std::size_t k = 0; k < nb; ++k) {
        const std::size_t s = starts[k];
        const bool forced =
            (k == 0) || is_break[s] ||
            ((s - last_abs_atom) / apr >= prm.abs_stride);
        if (forced) {
            plan.absolute[k] = 1;
            last_abs_atom = s;
        }
    }

    // Sequential simulation: reproduce exactly what the decoder will do, so
    // delta residuals are measured against the decoder's own prediction.
    // When `optimize_dihedrals` is enabled, each block's dihedrals are refined
    // right after its own start anchor is fixed, compensating for both bond/
    // angle quantisation and the start anchor's frame quantisation while
    // keeping encoder and decoder replay bit-identical.
    std::vector<double> anchor(3 * nb * 3, 0.0);  // 9 doubles per block
    const double dq = prm.anchor_quantum;
    const std::int64_t dmax = (std::int64_t(1) << (prm.delta_bits - 1)) - 1;
    std::vector<double> tmp;
    std::size_t promoted = 0;
    DihedralOptParams opt_prm{};
    // Every atom of a CA trace is a CA: weight them alike.
    opt_prm.ca_weight = geom.ca ? 1.0 : prm.opt_ca_weight;
    opt_prm.max_iters = prm.opt_iters;

    for (std::size_t k = 0; k < nb; ++k) {
        const std::size_t s = starts[k];
        double want[9];
        anchor_want(xyz, s, (k + 1 < nb) ? starts[k + 1] : n, want);

        bool use_abs = plan.absolute[k] != 0;
        double got[9];
        std::int64_t res[9];
        if (!use_abs) {
            // Predict: rebuild the previous block extended by three atoms.
            const std::size_t ps = starts[k - 1];
            build_block(qbond, rot, ps, std::min(s + 3, n),
                        &anchor[9 * (k - 1)], tmp);
            bool fits = (s + 3 <= n) && (tmp.size() >= 9);
            if (fits) {
                const std::size_t off = tmp.size() - 9;
                for (int j = 0; j < 9; ++j) {
                    const double pred = tmp[off + j];
                    const double r = (want[j] - pred) / dq;
                    res[j] = std::llround(r);
                    if (res[j] > dmax || res[j] < -dmax - 1) fits = false;
                    got[j] = pred + double(res[j]) * dq;
                }
            }
            if (!fits) {
                use_abs = true;
                plan.absolute[k] = 1;
                ++promoted;
            }
        }
        if (use_abs) {
            for (int j = 0; j < 9; ++j) {
                const std::uint64_t q =
                    quant_i(want[j], lo[j % 3], lo[j % 3] + extent, abs_bits);
                plan.abs_payload.push_back(q);
                got[j] = dequant_i(q, lo[j % 3], lo[j % 3] + extent, abs_bits);
            }
        } else {
            for (int j = 0; j < 9; ++j) plan.dlt_payload.push_back(res[j]);
        }
        for (int j = 0; j < 9; ++j) anchor[9 * k + j] = got[j];

        if (prm.optimize_dihedrals) {
            const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
            const std::size_t len = e - s;
            if (len >= 4) {
                const bool cont = plan.continues[k] != 0 && (e + 3 <= n);
                const bool rev_ok = prm.bidirectional && len >= 8;
                const std::size_t e_rev = (rev_ok && cont) ? (e + 3) : e;
                const std::size_t end_d = rev_ok ? e_rev : e;
                const double* a0 = &anchor[9 * k];

                // Simulate the exact far anchor the decoder will actually see
                // for a slice-local candidate `d_loc` of length (end_d - s).
                const std::size_t loc_len = end_d - s;
                // Valence angles are fixed while dihedrals are refined: take
                // their half-angle rotors once per block.
                const HalfRot<double>* rvb = rot.rv.data() + s;
                auto predict_a1 = [&](const std::vector<double>& d_loc,
                                      double out_a1[9]) -> bool {
                    if (!rev_ok) return false;
                    if (cont) {
                        double next_want[9];
                        for (int a = 0; a < 3; ++a)
                            for (int c = 0; c < 3; ++c)
                                next_want[3 * a + c] = xyz[3 * (e + a) + c];
                        bool next_abs = plan.absolute[k + 1] != 0;
                        if (!next_abs) {
                            std::vector<double> ptmp;
                            build_block_local_rv(qbond.data() + s, rvb,
                                              d_loc.data(), loc_len, a0, ptmp);
                            bool fits = (e + 3 <= n) && (ptmp.size() >= 9);
                            if (fits) {
                                const std::size_t off = ptmp.size() - 9;
                                for (int j = 0; j < 9; ++j) {
                                    const double pred = ptmp[off + j];
                                    const std::int64_t rr =
                                        std::llround((next_want[j] - pred) / dq);
                                    if (rr > dmax || rr < -dmax - 1) fits = false;
                                    out_a1[j] = pred + double(rr) * dq;
                                }
                            }
                            if (!fits) next_abs = true;
                        }
                        if (next_abs) {
                            for (int j = 0; j < 9; ++j) {
                                const std::uint64_t qq = quant_i(
                                    next_want[j], lo[j % 3],
                                    lo[j % 3] + extent, abs_bits);
                                out_a1[j] = dequant_i(qq, lo[j % 3],
                                                      lo[j % 3] + extent,
                                                      abs_bits);
                            }
                        }
                        return true;
                    } else {
                        std::vector<double> ptmp;
                        build_block_local_rv(qbond.data() + s, rvb,
                                          d_loc.data(), len, a0, ptmp);
                        const std::size_t off = ptmp.size() - 9;
                        for (int j = 0; j < 9; ++j) {
                            const double pred = ptmp[off + j];
                            const std::int64_t rr = std::llround(
                                (xyz[3 * (e - 3) + j] - pred) / dq);
                            if (rr > dmax || rr < -dmax - 1) return false;
                            out_a1[j] = pred + double(rr) * dq;
                        }
                        return true;
                    }
                };

                // Exact decoded SSE (plus small fwd-bwd penalty) using the
                // true decoder anchors (a0 and the predicted a1).
                auto eval_decoded = [&](const std::vector<double>& d_loc,
                                        double out_a1[9]) -> double {
                    const bool has_a1 = predict_a1(d_loc, out_a1);
                    std::vector<double> f, r;
                    build_block_local_rv(qbond.data() + s, rvb,
                                      d_loc.data(), len, a0, f);
                    double sc = 0.0;
                    if (has_a1) {
                        build_block_rev_local_rv(qbond.data() + s, rvb,
                                              d_loc.data(), loc_len, out_a1, r);
                        const double inv = 1.0 / double(len - 1);
                        for (std::size_t j = 0; j < len; ++j) {
                            const double aw = (((s + j) % 3) == 1) ? opt_prm.ca_weight : 1.0;
                            const double w = double(j) * inv;
                            for (int c = 0; c < 3; ++c) {
                                const double fj = f[3 * j + c];
                                const double rj = r[3 * j + c];
                                const double eb = ((1.0 - w) * fj + w * rj) -
                                                  xyz[3 * (s + j) + c];
                                const double efb = fj - rj;
                                sc += aw * (eb * eb + opt_prm.fb_weight * efb * efb);
                            }
                        }
                    } else {
                        for (std::size_t j = 0; j < len; ++j) {
                            const double aw = (((s + j) % 3) == 1) ? opt_prm.ca_weight : 1.0;
                            for (int c = 0; c < 3; ++c) {
                                const double eb = f[3 * j + c] - xyz[3 * (s + j) + c];
                                sc += aw * eb * eb;
                            }
                        }
                    }
                    return sc;
                };

                auto run_opt = [&](const double* target_a1,
                                   std::vector<double>& d_loc) {
                    auto bf = [&](const std::vector<double>& d,
                                  std::vector<double>& out) {
                        build_block_local_rv(qbond.data() + s, rvb,
                                          d.data(), len, a0, out);
                    };
                    auto br = [&](const std::vector<double>& d,
                                  std::vector<double>& out) {
                        build_block_rev_local_rv(qbond.data() + s, rvb,
                                              d.data(), loc_len, target_a1,
                                              out);
                    };
                    optimize_block_dihedrals_fn(d_loc, 0, len, loc_len, rev_ok,
                                                xyz + 3 * s, bf, br, opt_prm);
                    for (std::size_t i = 3; i < loc_len; ++i)
                        d_loc[i] = dequant_i(
                            quant_i(d_loc[i], -M_PI, M_PI, prm.t_bits),
                            -M_PI, M_PI, prm.t_bits);
                };

                double a1_best[9] = {}, a1_try[9] = {};
                const std::vector<double> orig_loc(qdih.begin() + s,
                                                   qdih.begin() + end_d);
                std::vector<double> best_loc = orig_loc;
                double best_sc = eval_decoded(best_loc, a1_best);

                // Candidate 1: optimise against exact far anchor.
                std::vector<double> cand1 = orig_loc;
                const double* exact_a1 =
                    cont ? (xyz + 3 * e) : (xyz + 3 * (e - 3));
                run_opt(exact_a1, cand1);
                const double sc1 = eval_decoded(cand1, a1_try);
                if (sc1 < best_sc) {
                    best_sc = sc1;
                    best_loc = cand1;
                    std::memcpy(a1_best, a1_try, sizeof a1_best);
                }

                // Candidate 2: optimise against the actual quantised far anchor
                // so dihedrals compensate for its delta-anchor frame tilt.
                if (rev_ok) {
                    std::vector<double> cand2 = orig_loc;
                    run_opt(a1_best, cand2);
                    const double sc2 = eval_decoded(cand2, a1_try);
                    if (sc2 < best_sc) {
                        best_sc = sc2;
                        best_loc = std::move(cand2);
                    }
                }

                for (std::size_t i = 3; i < loc_len; ++i) {
                    qd[s + i] = quant_i(best_loc[i], -M_PI, M_PI, prm.t_bits);
                    qdih[s + i] = dequant_i(qd[s + i], -M_PI, M_PI, prm.t_bits);
                    rot.set_dih(s + i, qd[s + i]);
                }
            }
        }
    }

    // Terminal anchors. A block that ends a segment cannot be rebuilt from
    // both ends, and the measurement shows exactly that: in structures with a
    // chain break, atoms within 15 of a segment end carry 0.098 A of error
    // against 0.070 A far from one. Storing the block's own last three atoms
    // -- as a residual against what its forward build already predicts, so
    // nearly free -- restores bidirectional reconstruction there.
    std::vector<double> term_anchor(9 * nb, 0.0);
    std::vector<std::uint8_t> has_term(nb, 0);
    for (std::size_t k = 0; k < nb; ++k) {
        if (plan.continues[k]) continue;         // not a segment end
        const std::size_t s0 = starts[k];
        const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
        if (e - s0 < 8) continue;                // too short to bother
        build_block(qbond, rot, s0, e, &anchor[9 * k], tmp);
        const std::size_t off = tmp.size() - 9;
        bool fits = true;
        std::int64_t res[9];
        double got[9];
        for (int j = 0; j < 9; ++j) {
            const double want = xyz[3 * (e - 3) + j];
            const double pred = tmp[off + j];
            res[j] = std::llround((want - pred) / dq);
            if (res[j] > dmax || res[j] < -dmax - 1) fits = false;
            got[j] = pred + double(res[j]) * dq;
        }
        if (!fits) continue;                     // fall back to one-directional
        has_term[k] = 1;
        for (int j = 0; j < 9; ++j) {
            plan.term_payload.push_back(res[j]);
            term_anchor[9 * k + j] = got[j];
        }
    }

    // ---- serialise -------------------------------------------------------
    BitWriter w;
    w.put(geom.magic, 32);   // "GAPB" (N/CA/C) or "GAPA" (C-alpha trace)
    w.put(1, 8);             // version
    // Exact mode must give back the input's own doubles, and a file's
    // "-0.000" parses as -0.0, which the residual (an integer on the grid)
    // rebuilds as +0.0. Such coordinates are listed after the residual; flag
    // 4 says the list is there, so a blob without one is unchanged.
    std::vector<std::uint64_t> neg_zero;
    if (prm.exact)
        for (std::size_t j = 0; j < 3 * n; ++j)
            if (xyz[j] == 0.0 && std::signbit(xyz[j])) neg_zero.push_back(j);
    w.put((prm.bidirectional ? 1u : 0u) | (prm.exact ? 2u : 0u) |
              (neg_zero.empty() ? 0u : 4u),
          8);
    w.put(prm.t_bits, 8);
    w.put(prm.v_bits, 8);
    w.put(prm.delta_stride, 16);
    w.put(prm.abs_stride, 16);
    w.put(prm.delta_bits, 8);
    w.put(abs_bits, 8);
    const std::uint64_t aq_inv = std::uint64_t(std::llround(1.0 / prm.abs_quantum));
    w.put(std::uint64_t(std::llround(1.0 / prm.anchor_quantum)), 32);
    w.put(aq_inv, 32);
    w.put(n, 32);
    if (geom.ca) w.put(prm.b_bits, 8);
    for (unsigned k = 0; k < (bond_stream ? 0u : apr); ++k) {
        std::uint32_t bits;
        std::memcpy(&bits, &meanf[k], 4);
        w.put(bits, 32);
    }
    for (int k = 0; k < 3; ++k) {
        float f = float(lo[k]);
        std::uint32_t bits;
        std::memcpy(&bits, &f, 4);
        w.put(bits, 32);
    }
    {
        float f = float(extent);
        std::uint32_t bits;
        std::memcpy(&bits, &f, 4);
        w.put(bits, 32);
    }

    const unsigned len_bits = block_len_bits(prm.delta_stride, geom);
    w.put(nb, 32);
    for (std::size_t k = 0; k < nb; ++k) {
        const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
        w.put((e - starts[k]) / apr, len_bits);
        w.put(plan.absolute[k], 1);
        w.put(plan.continues[k], 1);
        w.put(has_term[k], 1);
    }

    // Angle payload. Either range-coded into its own byte section or written
    // raw inline; the header flag says which, and the section length lets the
    // decoder find what follows.
    std::vector<std::uint8_t> angle_bytes;
    std::size_t angle_bits = 0;
    const std::size_t angle_bits_raw =
        (n >= 2 ? (n - 2) * prm.v_bits : 0) + (n >= 3 ? (n - 3) * prm.t_bits : 0) +
        (bond_stream ? (n - 1) * prm.b_bits : 0);
    if (prm.entropy) {
        AngleModels am;
        unsigned vpre, vsuf, tpre, tsuf, bpre, bsuf;
        split_widths(prm.v_bits, vpre, vsuf);
        split_widths(prm.t_bits, tpre, tsuf);
        split_widths(bond_stream ? prm.b_bits : 0, bpre, bsuf);
        RangeEncoder enc(angle_bytes);
        auto put_sym = [&](AdaptiveModel<1u << kPrefixBits>& m,
                           std::uint64_t q, unsigned suf) {
            const unsigned pfx = unsigned(q >> suf);
            std::uint32_t c, f;
            m.range_of(pfx, c, f);
            enc.encode(c, f, m.total());
            m.update(pfx);
            if (suf) enc.encode(std::uint32_t(q & ((1u << suf) - 1)), 1,
                                1u << suf);
        };
        for (std::size_t i = 2; i < n; ++i)
            put_sym(am.m[3 + i % apr], qv[i], vsuf);
        for (std::size_t i = 3; i < n; ++i)
            put_sym(am.m[i % apr], qd[i], tsuf);
        if (bond_stream)
            for (std::size_t i = 1; i < n; ++i) put_sym(am.bond, qb[i], bsuf);
        enc.flush();
        angle_bits = 8 * angle_bytes.size();
    } else {
        angle_bits = angle_bits_raw;
    }
    w.put(prm.entropy ? 1u : 0u, 1);
    w.put(prm.entropy ? angle_bytes.size() : 0u, 32);
    if (!prm.entropy) {
        for (std::size_t i = 2; i < n; ++i) w.put(qv[i], prm.v_bits);
        for (std::size_t i = 3; i < n; ++i) w.put(qd[i], prm.t_bits);
        if (bond_stream)
            for (std::size_t i = 1; i < n; ++i) w.put(qb[i], prm.b_bits);
    }

    std::size_t ai = 0, di = 0;
    const std::size_t bits_before_anchors = w.bits_written();
    for (std::size_t k = 0; k < nb; ++k) {
        if (plan.absolute[k])
            for (int j = 0; j < 9; ++j) w.put(plan.abs_payload[ai++], abs_bits);
        else
            for (int j = 0; j < 9; ++j)
                w.put_signed(plan.dlt_payload[di++], prm.delta_bits);
    }
    for (std::size_t ti = 0; ti < plan.term_payload.size(); ++ti)
        w.put_signed(plan.term_payload[ti], prm.delta_bits);
    const std::size_t anchor_bits = w.bits_written() - bits_before_anchors;

    std::size_t residual_bits = 0;
    // Reconstruct exactly as the decoder will: needed for the exact-mode
    // residual, and handed back through `decoded` when asked for.
    std::vector<double> rec;
    if (prm.exact || decoded) {
        rec.assign(3 * n, 0.0);
        std::vector<double> fwd, rev;
        for (std::size_t k = 0; k < nb; ++k) {
            const std::size_t s = starts[k];
            const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
            const std::size_t len = e - s;
            if (len < 3) {  // a one- or two-residue fragment: its anchor
                for (std::size_t j = 0; j < 3 * len; ++j)
                    rec[3 * s + j] = anchor[9 * k + j];
                continue;
            }
            build_block(qbond, rot, s, e, &anchor[9 * k], fwd);
            const bool rev_ok =
                prm.bidirectional && len >= 8 &&
                ((plan.continues[k] && e + 3 <= n) || has_term[k]);
            if (rev_ok) {
                if (has_term[k])
                    build_block_rev(qbond, rot, s, e,
                                    &term_anchor[9 * k], rev);
                else
                    build_block_rev(qbond, rot, s, e + 3,
                                    &anchor[9 * (k + 1)], rev);
                // See the note on blending in decode().
                for (std::size_t i = 0; i < len; ++i) {
                    const double w = double(i) / double(len - 1);
                    for (int c = 0; c < 3; ++c)
                        rec[3 * (s + i) + c] = (1.0 - w) * fwd[3 * i + c] +
                                               w * rev[3 * i + c];
                }
            } else {
                for (std::size_t i = 0; i < len; ++i)
                    for (int c = 0; c < 3; ++c)
                        rec[3 * (s + i) + c] = fwd[3 * i + c];
            }
        }
    }
    if (prm.exact) {
        // Store what is left on the file's own grid. "Exact" means exact to
        // the deposited coordinates (PDB writes 3 decimals), not to binary64
        // -- chasing float64 would cost far more and mean nothing here.
        //
        // Work on the integer grid throughout. 1/1000 is not representable in
        // binary, so dividing by abs_quantum and multiplying by its inverse
        // disagree in the last bit and leave a few coordinates one unit off.
        std::int64_t worst = 0;
        std::vector<std::int64_t> r(3 * n);
        const double g = double(aq_inv);
        for (std::size_t j = 0; j < 3 * n; ++j) {
            r[j] = std::llround(xyz[j] * g) - std::llround(rec[j] * g);
            worst = std::max<std::int64_t>(worst, std::llabs(r[j]));
        }
        const unsigned rb = bits_for(std::uint64_t(worst) + 1) + 1;
        const std::size_t before = w.bits_written();
        w.put(rb, 8);
        if (geom.ca)
            put_rice(w, r, rb);
        else
            for (std::size_t j = 0; j < 3 * n; ++j) w.put_signed(r[j], rb);
        if (!neg_zero.empty()) {
            const unsigned ib = bits_for(3 * n);
            w.put(neg_zero.size(), 32);
            for (std::uint64_t j : neg_zero) w.put(j, ib);
        }
        residual_bits = w.bits_written() - before;
        // decode() applies the residual to its own reconstruction in exactly
        // this form.
        if (decoded) {
            for (std::size_t j = 0; j < 3 * n; ++j)
                rec[j] = double(std::llround(rec[j] * g) + r[j]) / g;
            for (std::uint64_t j : neg_zero) rec[j] = -0.0;
        }
    }
    if (decoded) *decoded = std::move(rec);

    auto tail = w.finish();
    std::vector<std::uint8_t> blob;
    if (prm.entropy) {
        // header+table+anchors first, then the coded angles. The angle section
        // is byte aligned, which is what lets the range coder own it outright.
        blob.reserve(tail.size() + angle_bytes.size() + 4);
        const std::uint32_t head = std::uint32_t(tail.size());
        for (int i = 0; i < 4; ++i)
            blob.push_back(std::uint8_t((head >> (8 * i)) & 0xff));
        blob.insert(blob.end(), tail.begin(), tail.end());
        blob.insert(blob.end(), angle_bytes.begin(), angle_bytes.end());
    } else {
        blob.reserve(tail.size() + 4);
        const std::uint32_t head = std::uint32_t(tail.size());
        for (int i = 0; i < 4; ++i)
            blob.push_back(std::uint8_t((head >> (8 * i)) & 0xff));
        blob.insert(blob.end(), tail.begin(), tail.end());
    }
    if (stats) {
        stats->bytes = blob.size();
        stats->angle_bits_raw = angle_bits_raw;
        stats->n_atoms = n;
        stats->n_blocks = nb;
        stats->n_absolute = 0;
        for (auto a : plan.absolute) stats->n_absolute += a;
        stats->n_promoted = promoted;
        stats->angle_bits = angle_bits;
        stats->anchor_bits = anchor_bits;
        for (std::size_t k = 0; k < nb; ++k) {
            const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
            const std::size_t len = e - starts[k];
            if (has_term[k]) ++stats->n_terminal;
            if (len < 8) ++stats->n_short;
            if (prm.bidirectional && len >= 8 &&
                ((plan.continues[k] && e + 3 <= n) || has_term[k]))
                ++stats->n_bidir;
        }
        stats->residual_bits = residual_bits;
    }
    return blob;
}

}  // namespace detail

// Encode a backbone. `xyz` is (n_atoms, 3) row-major, atoms ordered N, CA, C
// per residue. Returns the compressed blob; `stats` is optional.
//
// `decoded`, if given, receives what decode() will return for this blob,
// bit for bit (test_codec checks it). The encoder has every anchor and angle
// the decoder will see, so this costs one block pass instead of a full
// decode: side chains are placed on the decoded backbone, and a separate
// decode() was ~30% of a default all-atom compress.
inline std::vector<std::uint8_t> encode(const double* xyz, std::size_t n,
                                        const CodecParams& prm,
                                        CodecStats* stats = nullptr,
                                        std::vector<double>* decoded = nullptr) {
    return detail::encode_chain(xyz, n, prm, detail::kBackboneGeom, stats,
                                decoded);
}

// Encode a C-alpha trace: `ca` is (n_res, 3) row-major, one CA per residue.
//
// The chain is the CA virtual-bond chain: a virtual bond (CA(i-1)-CA(i),
// stored per residue, b_bits), a virtual bond angle and the CA pseudo-
// dihedral CA(i-3)-CA(i-2)-CA(i-1)-CA(i), all on the same spinor builder,
// hybrid anchors, bidirectional blend, optional dihedral refinement and
// exact-mode residual as the backbone codec. Pass ca_params() for the tuned
// defaults (stride 30). decode() recognises the blob and returns (n_res, 3).
inline std::vector<std::uint8_t> encode_ca(const double* ca, std::size_t n_res,
                                           const CodecParams& prm = ca_params(),
                                           CodecStats* stats = nullptr,
                                           std::vector<double>* decoded = nullptr) {
    return detail::encode_chain(ca, n_res, prm, detail::kCAGeom, stats, decoded);
}

// Is this blob a C-alpha trace (encode_ca) rather than an N/CA/C backbone?
inline bool is_ca_blob(const std::uint8_t* data, std::size_t size) {
    if (size < 8) return false;
    std::uint32_t head = 0;
    for (int i = 0; i < 4; ++i) head |= std::uint32_t(data[i]) << (8 * i);
    if (head < 4 || std::size_t(head) + 4 > size) return false;
    BitReader r(data + 4, head);
    return r.get(32) == detail::kCAGeom.magic;
}


// Decode a blob produced by encode() or encode_ca(). Returns (n_atoms, 3)
// row-major: N/CA/C atoms for a backbone blob, one CA per residue for a
// C-alpha trace (is_ca_blob tells them apart).
//
// Decoding is sequential across a run of delta-anchored blocks, because each
// delta anchor is a correction to what the previous block predicts. It can
// restart at any absolutely-anchored block, which is what the coarse
// abs_stride buys: random access into the middle of a long chain, and a
// parallel decode boundary.
inline std::vector<double> decode(const std::uint8_t* data, std::size_t size,
                                  CodecStats* stats = nullptr,
                                  unsigned n_threads = 1) {
    using namespace detail;
    // The blob is a 4-byte length, then the bit-packed header/table/anchors,
    // then the range-coded angle section (if any).
    if (size < 8) throw std::runtime_error("decode: truncated");
    std::uint32_t head = 0;
    for (int i = 0; i < 4; ++i) head |= std::uint32_t(data[i]) << (8 * i);
    if (std::size_t(head) + 4 > size)
        throw std::runtime_error("decode: bad section length");
    BitReader r(data + 4, head);
    const std::uint32_t magic = std::uint32_t(r.get(32));
    if (magic != kBackboneGeom.magic && magic != kCAGeom.magic)
        throw std::runtime_error("decode: bad magic");
    const ChainGeom& geom = magic == kCAGeom.magic ? kCAGeom : kBackboneGeom;
    const unsigned apr = geom.apr;
    const unsigned version = unsigned(r.get(8));
    if (version != 1) throw std::runtime_error("decode: unsupported version");
    const unsigned flags = unsigned(r.get(8));
    const bool bidir = flags & 1u;
    const bool exact = flags & 2u;
    const bool neg_zero = flags & 4u;  // exact mode: -0.0 coordinates listed
    CodecParams prm;
    prm.t_bits = unsigned(r.get(8));
    prm.v_bits = unsigned(r.get(8));
    prm.delta_stride = unsigned(r.get(16));
    prm.abs_stride = unsigned(r.get(16));
    prm.delta_bits = unsigned(r.get(8));
    const unsigned abs_bits = unsigned(r.get(8));
    const double dq = 1.0 / double(r.get(32));
    const std::uint64_t aq_inv = r.get(32);
    const std::size_t n = std::size_t(r.get(32));
    if (geom.ca) {
        prm.b_bits = unsigned(r.get(8));
        if (prm.b_bits > 20) throw std::runtime_error("decode: bad bond width");
    }
    const bool bond_stream = geom.ca && prm.b_bits > 0;

    float meanf[3] = {0, 0, 0};
    for (unsigned k = 0; k < (bond_stream ? 0u : apr); ++k) {
        const std::uint32_t bits = std::uint32_t(r.get(32));
        std::memcpy(&meanf[k], &bits, 4);
    }
    double lo[3];
    for (int k = 0; k < 3; ++k) {
        const std::uint32_t bits = std::uint32_t(r.get(32));
        float f;
        std::memcpy(&f, &bits, 4);
        lo[k] = f;
    }
    double extent;
    {
        const std::uint32_t bits = std::uint32_t(r.get(32));
        float f;
        std::memcpy(&f, &bits, 4);
        extent = f;
    }

    const unsigned len_bits = block_len_bits(prm.delta_stride, geom);
    const std::size_t nb = std::size_t(r.get(32));
    std::vector<std::size_t> starts(nb);
    std::vector<std::uint8_t> absolute(nb), continues(nb), has_term(nb);
    {
        std::size_t at = 0;
        for (std::size_t k = 0; k < nb; ++k) {
            starts[k] = at;
            at += apr * std::size_t(r.get(len_bits));
            absolute[k] = std::uint8_t(r.get(1));
            continues[k] = std::uint8_t(r.get(1));
            has_term[k] = std::uint8_t(r.get(1));
        }
        if (at != n) throw std::runtime_error("decode: block lengths disagree");
    }

    std::vector<double> qbond(n, 0.0), qval(n, 0.0), qdih(n, 0.0);
    if (!bond_stream)
        for (std::size_t i = 1; i < n; ++i) qbond[i] = double(meanf[i % apr]);
    ChainRotors rot(n, prm.v_bits, prm.t_bits);

    const bool entropy = r.get(1) != 0;
    const std::size_t angle_len = std::size_t(r.get(32));
    if (entropy) {
        if (4 + std::size_t(head) + angle_len > size)
            throw std::runtime_error("decode: angle section overruns blob");
        AngleModels am;
        unsigned vpre, vsuf, tpre, tsuf, bpre, bsuf;
        split_widths(prm.v_bits, vpre, vsuf);
        split_widths(prm.t_bits, tpre, tsuf);
        split_widths(bond_stream ? prm.b_bits : 0, bpre, bsuf);
        RangeDecoder dec(data + 4 + head, angle_len);
        auto get_sym = [&](AdaptiveModel<1u << kPrefixBits>& m,
                           unsigned suf) -> std::uint64_t {
            std::uint32_t c, f;
            const unsigned pfx = m.symbol_for(dec.decode_target(m.total()), c, f);
            dec.decode_update(c, f);
            m.update(pfx);
            std::uint64_t q = std::uint64_t(pfx) << suf;
            if (suf) {
                const std::uint32_t lo = dec.decode_bits(suf);
                q |= lo;
            }
            return q;
        };
        for (std::size_t i = 2; i < n; ++i) {
            const std::uint64_t q = get_sym(am.m[3 + i % apr], vsuf);
            qval[i] = dequant_i(q, 0.0, M_PI, prm.v_bits);
            rot.set_val(i, q);
        }
        for (std::size_t i = 3; i < n; ++i) {
            const std::uint64_t q = get_sym(am.m[i % apr], tsuf);
            qdih[i] = dequant_i(q, -M_PI, M_PI, prm.t_bits);
            rot.set_dih(i, q);
        }
        if (bond_stream)
            for (std::size_t i = 1; i < n; ++i)
                qbond[i] = dequant_i(get_sym(am.bond, bsuf), kCAMin, kCAMax,
                                     prm.b_bits);
    } else {
        for (std::size_t i = 2; i < n; ++i) {
            const std::uint64_t q = r.get(prm.v_bits);
            qval[i] = dequant_i(q, 0.0, M_PI, prm.v_bits);
            rot.set_val(i, q);
        }
        for (std::size_t i = 3; i < n; ++i) {
            const std::uint64_t q = r.get(prm.t_bits);
            qdih[i] = dequant_i(q, -M_PI, M_PI, prm.t_bits);
            rot.set_dih(i, q);
        }
        if (bond_stream)
            for (std::size_t i = 1; i < n; ++i)
                qbond[i] = dequant_i(r.get(prm.b_bits), kCAMin, kCAMax,
                                     prm.b_bits);
    }

    // Anchors, in the same order the encoder simulated them.
    std::vector<double> anchor(9 * nb, 0.0);
    std::vector<double> tmp;
    for (std::size_t k = 0; k < nb; ++k) {
        if (absolute[k]) {
            for (int j = 0; j < 9; ++j)
                anchor[9 * k + j] = dequant_i(r.get(abs_bits), lo[j % 3],
                                              lo[j % 3] + extent, abs_bits);
        } else {
            if (k == 0) throw std::runtime_error("decode: first anchor not absolute");
            const std::size_t ps = starts[k - 1];
            const std::size_t s = starts[k];
            build_block(qbond, rot, ps, std::min(s + 3, n),
                        &anchor[9 * (k - 1)], tmp);
            if (tmp.size() < 9) throw std::runtime_error("decode: bad delta anchor");
            const std::size_t off = tmp.size() - 9;
            for (int j = 0; j < 9; ++j) {
                const std::int64_t res = r.get_signed(prm.delta_bits);
                anchor[9 * k + j] = tmp[off + j] + double(res) * dq;
            }
        }
    }

    // Terminal anchors, in the same order the encoder wrote them. Each is a
    // residual against what the block's own forward build predicts for its
    // last three atoms.
    std::vector<double> term_anchor(9 * nb, 0.0);
    for (std::size_t k = 0; k < nb; ++k) {
        if (!has_term[k]) continue;
        const std::size_t s0 = starts[k];
        const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
        build_block(qbond, rot, s0, e, &anchor[9 * k], tmp);
        if (tmp.size() < 9) throw std::runtime_error("decode: bad terminal anchor");
        const std::size_t off = tmp.size() - 9;
        for (int j = 0; j < 9; ++j)
            term_anchor[9 * k + j] =
                tmp[off + j] + double(r.get_signed(prm.delta_bits)) * dq;
    }

    // Blocks. Independent now that every anchor is known, so this pass is
    // where parallel decoding would go.
    std::vector<double> out(3 * n, 0.0);
    // Anchors are all known by now, so blocks no longer depend on each other.
    // This is the only pass worth parallelising: the anchor pass above is
    // sequential by construction, since a delta anchor corrects what the
    // previous block predicts.
    auto block_range = [&](std::size_t kbeg, std::size_t kend) {
    std::vector<double> fwd, rev;
    for (std::size_t k = kbeg; k < kend; ++k) {
        const std::size_t s = starts[k];
        const std::size_t e = (k + 1 < nb) ? starts[k + 1] : n;
        const std::size_t len = e - s;
        if (len < 3) {  // a one- or two-residue fragment: its anchor
            for (std::size_t j = 0; j < 3 * len; ++j)
                out[3 * s + j] = anchor[9 * k + j];
            continue;
        }
        build_block(qbond, rot, s, e, &anchor[9 * k], fwd);
        const bool rev_ok = bidir && len >= 8 &&
                            ((continues[k] && e + 3 <= n) || has_term[k]);
        if (rev_ok) {
            if (has_term[k])
                build_block_rev(qbond, rot, s, e, &term_anchor[9 * k],
                                rev);
            else
                build_block_rev(qbond, rot, s, e + 3,
                                &anchor[9 * (k + 1)], rev);
            // Blend rather than splice. A hard cut at the midpoint discards one of two
            // independent estimates exactly where both are worst: the measured error
            // across a block is an arch, 0.017 A beside an anchor and 0.062 A in the
            // middle. Weighting each reconstruction by its distance from its own anchor
            // averages the independent halves of their error where they overlap.
            for (std::size_t i = 0; i < len; ++i) {
                const double w = double(i) / double(len - 1);
                for (int c = 0; c < 3; ++c)
                    out[3 * (s + i) + c] =
                        (1.0 - w) * fwd[3 * i + c] + w * rev[3 * i + c];
            }
        } else {
            for (std::size_t i = 0; i < len; ++i)
                for (int c = 0; c < 3; ++c) out[3 * (s + i) + c] = fwd[3 * i + c];
        }
    }
    };

    // Threading only pays above a threshold. A 170-residue protein is ~17
    // blocks and ~0.1 ms of work, where spawning costs more than it saves --
    // measured on a 24-core i9-14900KF with the guard off: 0.34x at 200
    // residues on all cores, breaking even near 10000 and reaching 1.3x at
    // 60000 (the anchor pass stays serial). For a database of ordinary proteins the parallel axis is
    // the structure, not the block, so the default is one thread and this
    // guard keeps an explicit request from backfiring.
    constexpr std::size_t kThreadThreshold = 30000;  // atoms
    if (n_threads == 0)
        n_threads = n >= kThreadThreshold ? std::thread::hardware_concurrency() : 1;
    if (n_threads == 0) n_threads = 1;
    if (n < kThreadThreshold) n_threads = 1;
    n_threads = unsigned(std::min<std::size_t>(n_threads, nb));
    if (n_threads <= 1) {
        block_range(0, nb);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        const std::size_t per = (nb + n_threads - 1) / n_threads;
        for (unsigned t = 0; t < n_threads; ++t) {
            const std::size_t a = std::min<std::size_t>(t * per, nb);
            const std::size_t b = std::min<std::size_t>(a + per, nb);
            if (a < b) pool.emplace_back(block_range, a, b);
        }
        for (auto& th : pool) th.join();
    }

    if (exact) {
        const unsigned rb = unsigned(r.get(8));
        if (rb == 0 || rb > 63) throw std::runtime_error("decode: bad residual width");
        const unsigned rice_k = geom.ca ? unsigned(r.get(8)) : 0;
        if (rice_k > rb) throw std::runtime_error("decode: bad residual code");
        const double g = double(aq_inv);
        for (std::size_t j = 0; j < 3 * n; ++j) {
            const std::int64_t res =
                geom.ca ? get_rice(r, rice_k, rb) : r.get_signed(rb);
            out[j] = double(std::llround(out[j] * g) + res) / g;
        }
        if (neg_zero) {
            const unsigned ib = bits_for(3 * n);
            const std::size_t cnt = std::size_t(r.get(32));
            if (cnt > 3 * n) throw std::runtime_error("decode: bad -0.0 list");
            for (std::size_t i = 0; i < cnt; ++i) {
                const std::size_t j = std::size_t(r.get(ib));
                if (j >= 3 * n || out[j] != 0.0)
                    throw std::runtime_error("decode: bad -0.0 list");
                out[j] = -0.0;
            }
        }
    }

    if (stats) {
        stats->bytes = size;
        stats->n_atoms = n;
        stats->n_blocks = nb;
        stats->n_absolute = 0;
        for (auto a : absolute) stats->n_absolute += a;
    }
    return out;
}

}  // namespace gapdb
