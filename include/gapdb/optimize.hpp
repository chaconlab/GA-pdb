// SPDX-License-Identifier: MIT
//
// Second-pass analytical dihedral optimization for protein backbone chains.
//
// Open-loop quantisation rounds every dihedral and valence angle independently
// and replaces bond lengths with per-class means; those tiny local errors then
// compound along the kinematic chain. Because the spinor construction is a
// rigid chain of single-axis rotations, the exact Jacobian of atom j with
// respect to dihedral phi_k is closed-form:
//
//   Forward  (j >= k):     d x_j / d phi_k = u_{k-1} x (x_j - x_{k-1})
//   Backward (j <= k - 3): d x_j / d phi_k = (-u_{k-1}) x (x_j - x_{k-2})
//
// where u_{k-1} is the unit bond vector from atom k-2 to atom k-1.
//
// This header refines the dihedrals in a second pass to minimise:
//
//   E(phi) = ||blend(fwd, rev) - ref||^2
//          + fb_weight * ||fwd - rev||^2
//          + reg * ||phi - phi_0||^2
//
// For ordinary codec blocks (m <= 96 dihedrals) it runs damped Gauss-Newton
// (Levenberg-Marquardt) with an exact Cholesky solve; for long blocks or full
// unanchored chains (m > 96) it falls back to Barzilai-Borwein gradient descent
// using the exact O(len) torque suffix/prefix-sum gradient.
//
// Because the refinement only adjusts the dihedral values before quantisation
// and anchor replay, it requires zero bitstream changes and zero decoder cost.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gapdb/backbone.hpp"

namespace gapdb {

struct DihedralOptParams {
    double fb_weight = 0.15;      // weight on ||fwd - rev||^2 (keeps |fwd-bwd| small)
    double reg = 1e-3;            // Tikhonov weight on (phi - phi_0)^2 (A^2 / rad^2)
    double ca_weight = 2.0;       // extra weight on CA atoms (atom_idx % 3 == 1)
    double max_delta_rad = 0.15;  // clamp per-dihedral adjustment (~8.6 deg)
    int max_iters = 4;            // LM iterations (small blocks) or x10 for BB (long chains)
};

namespace detail {

inline void opt_cross3(const double* a, const double* b, double* o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

inline double opt_wrap_pi(double a) {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a < -M_PI) a += 2.0 * M_PI;
    return a;
}

// In-place Cholesky solve A x = b for symmetric positive-definite m x m A.
//
// Each L[i][j] is a serial chain of subtractions, so the textbook loop runs at
// the latency of one add per term. Four consecutive j of a row share their
// prefix k < j, so their chains run interleaved over it and are then finished
// one by one; every chain still subtracts its terms in ascending k, so the
// result is bit-identical to the plain loop. What remains is the chain of
// divisions along each row, which only a reciprocal (not bit-identical) would
// break; this gains ~4% on the whole backbone optimiser (i9-14900KF).
inline bool opt_cholesky_solve(std::vector<double>& A, std::vector<double>& b,
                               std::size_t m) {
    double* L = A.data();
    for (std::size_t i = 0; i < m; ++i) {
        double* Li = L + i * m;
        std::size_t j = 0;
        for (; j + 4 <= i; j += 4) {
            const double* L0 = L + j * m;
            const double* L1 = L0 + m;
            const double* L2 = L1 + m;
            const double* L3 = L2 + m;
            double s0 = Li[j], s1 = Li[j + 1], s2 = Li[j + 2], s3 = Li[j + 3];
            for (std::size_t k = 0; k < j; ++k) {
                const double x = Li[k];
                s0 -= x * L0[k];
                s1 -= x * L1[k];
                s2 -= x * L2[k];
                s3 -= x * L3[k];
            }
            Li[j] = s0 / L0[j];
            s1 -= Li[j] * L1[j];
            Li[j + 1] = s1 / L1[j + 1];
            s2 -= Li[j] * L2[j];
            s2 -= Li[j + 1] * L2[j + 1];
            Li[j + 2] = s2 / L2[j + 2];
            s3 -= Li[j] * L3[j];
            s3 -= Li[j + 1] * L3[j + 1];
            s3 -= Li[j + 2] * L3[j + 2];
            Li[j + 3] = s3 / L3[j + 3];
        }
        for (; j < i; ++j) {
            const double* Lj = L + j * m;
            double s = Li[j];
            for (std::size_t k = 0; k < j; ++k) s -= Li[k] * Lj[k];
            Li[j] = s / Lj[j];
        }
        double s = Li[i];
        for (std::size_t k = 0; k < i; ++k) s -= Li[k] * Li[k];
        if (s <= 1e-18) return false;
        Li[i] = std::sqrt(s);
    }
    for (std::size_t i = 0; i < m; ++i) {
        double s = b[i];
        for (std::size_t k = 0; k < i; ++k) s -= A[i * m + k] * b[k];
        b[i] = s / A[i * m + i];
    }
    for (std::size_t i = m; i-- > 0;) {
        double s = b[i];
        for (std::size_t k = i + 1; k < m; ++k) s -= A[k * m + i] * b[k];
        b[i] = s / A[i * m + i];
    }
    return true;
}

// Compute exact half-gradient g = 0.5 * dE/dphi (O(len) via torque suffix/prefix
// sums when H_out == nullptr, or exact Gauss-Newton H = J^T J when H_out != nullptr).
inline void opt_block_derivatives(const std::vector<double>& fwd,
                                  const std::vector<double>& rev,
                                  const double* dih, const double* dih0,
                                  std::size_t len, std::size_t n_rev,
                                  bool rev_ok, const double* ref,
                                  double lam_fb, double lam_reg,
                                  std::vector<double>& grad,
                                  std::vector<double>* H_out,
                                  double ca_weight = 1.0,
                                  std::size_t atom_offset = 0) {
    const std::size_t end_d = rev_ok ? n_rev : len;
    const std::size_t m = (end_d > 3) ? (end_d - 3) : 0;
    grad.assign(m, 0.0);
    if (m == 0) return;

    std::vector<double> uf(3 * m, 0.0), pf(3 * m, 0.0);
    std::vector<double> ur(3 * m, 0.0), pr(3 * m, 0.0);
    for (std::size_t idx = 0; idx < m; ++idx) {
        const std::size_t k = idx + 3;
        if (k < len) {
            const double* p1 = &fwd[3 * (k - 1)];
            const double* p0 = &fwd[3 * (k - 2)];
            const double dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
            const double inv = 1.0 / std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
            uf[3 * idx + 0] = dx * inv;
            uf[3 * idx + 1] = dy * inv;
            uf[3 * idx + 2] = dz * inv;
            pf[3 * idx + 0] = p1[0];
            pf[3 * idx + 1] = p1[1];
            pf[3 * idx + 2] = p1[2];
        }
        if (rev_ok && k < n_rev) {
            const double* p1 = &rev[3 * (k - 1)];
            const double* p0 = &rev[3 * (k - 2)];
            const double dx = p0[0] - p1[0], dy = p0[1] - p1[1], dz = p0[2] - p1[2];
            const double inv = 1.0 / std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
            ur[3 * idx + 0] = dx * inv;
            ur[3 * idx + 1] = dy * inv;
            ur[3 * idx + 2] = dz * inv;
            pr[3 * idx + 0] = p0[0];
            pr[3 * idx + 1] = p0[1];
            pr[3 * idx + 2] = p0[2];
        }
    }

    const double inv_len = len > 1 ? 1.0 / double(len - 1) : 0.0;

    {
        // Exact O(len) gradient via cumulative force & moment (torque) sums.
        std::vector<double> rf(3 * len, 0.0), rr(3 * len, 0.0);
        for (std::size_t j = 0; j < len; ++j) {
            const double aw = (((atom_offset + j) % 3) == 1) ? ca_weight : 1.0;
            const double w = rev_ok ? double(j) * inv_len : 0.0;
            for (int c = 0; c < 3; ++c) {
                const double fj = fwd[3 * j + c];
                const double rj = rev_ok ? rev[3 * j + c] : fj;
                const double eb = ((1.0 - w) * fj + w * rj) - ref[3 * j + c];
                const double efb = fj - rj;
                rf[3 * j + c] = aw * ((1.0 - w) * eb + lam_fb * efb);
                if (rev_ok) rr[3 * j + c] = aw * (w * eb - lam_fb * efb);
            }
        }
        double F[3] = {0, 0, 0}, M[3] = {0, 0, 0};
        for (std::size_t j = len; j-- > 0;) {
            double xr[3];
            opt_cross3(&fwd[3 * j], &rf[3 * j], xr);
            for (int c = 0; c < 3; ++c) { F[c] += rf[3 * j + c]; M[c] += xr[c]; }
            if (j >= 3) {
                const std::size_t idx = j - 3;
                double pF[3];
                opt_cross3(&pf[3 * idx], F, pF);
                double g = 0.0;
                for (int c = 0; c < 3; ++c) g += uf[3 * idx + c] * (M[c] - pF[c]);
                grad[idx] += g;
            }
        }
        if (rev_ok) {
            double Fr[3] = {0, 0, 0}, Mr[3] = {0, 0, 0};
            for (std::size_t k = 3; k < n_rev; ++k) {
                const std::size_t j = k - 3;
                if (j < len) {
                    double xr[3];
                    opt_cross3(&rev[3 * j], &rr[3 * j], xr);
                    for (int c = 0; c < 3; ++c) { Fr[c] += rr[3 * j + c]; Mr[c] += xr[c]; }
                }
                const std::size_t idx = k - 3;
                double pF[3];
                opt_cross3(&pr[3 * idx], Fr, pF);
                double g = 0.0;
                for (int c = 0; c < 3; ++c) g += ur[3 * idx + c] * (Mr[c] - pF[c]);
                grad[idx] += g;
            }
        }
        for (std::size_t idx = 0; idx < m; ++idx)
            grad[idx] += lam_reg * opt_wrap_pi(dih[3 + idx] - dih0[3 + idx]);
    }
    if (!H_out) return;

    // Gauss-Newton H = J^T J from moments, O(m^2 + len) instead of O(m^2 len).
    //
    // Dihedral idx moves atom j through the forward build when idx + 3 <= j,
    // through the reverse build when idx >= j, and not at all in between; its
    // derivative there is g = u_idx x (x_j - p_idx) (x_j the forward or the
    // reverse position). Each H[a][b] (a >= b) is therefore a weighted sum
    // over j of (A x (x - p_a)) . (B x (y - p_b)) on three ranges of j:
    //   both forward  j in [a+3, len)          x = y = f_j   weight alpha_j
    //   both reverse  j in [0, b]              x = y = r_j   weight beta_j
    //   mixed         j in [b+3, a]  b fwd, a rev, x = f_j, y = r_j, gamma_j
    // and with (A x x).(B x y) = (A.B)(x.y) - (A.y)(B.x) every term reduces
    // to sums over j of 1, x, y, x.y and y x^T. Forward ranges are suffixes
    // and reverse ranges prefixes, precomputed once; the mixed range is
    // accumulated as a grows, so no moment is ever a difference of sums.
    // Coordinates are taken relative to the block's first atom to keep the
    // quadratic moments small. The per-pair weights are those of the blend
    // and fwd-bwd residuals: cb_a cb_b + cf_a cf_b with cb = sqrt(aw) * (1-w)
    // or sqrt(aw) * w and cf = +-sqrt(aw * lam_fb).
    auto& H = *H_out;
    H.assign(m * m, 0.0);
    const bool use_fb = rev_ok && lam_fb > 0.0;
    const double fb2 = use_fb ? lam_fb : 0.0;
    const double o[3] = {fwd[0], fwd[1], fwd[2]};

    // Per dihedral: unit axis u and c = u x p (pivot p relative to o).
    std::vector<double> cfw(3 * m, 0.0), crv(3 * m, 0.0);
    for (std::size_t idx = 0; idx < m; ++idx) {
        double p[3];
        for (int c = 0; c < 3; ++c) p[c] = pf[3 * idx + c] - o[c];
        opt_cross3(&uf[3 * idx], p, &cfw[3 * idx]);
        if (rev_ok) {
            for (int c = 0; c < 3; ++c) p[c] = pr[3 * idx + c] - o[c];
            opt_cross3(&ur[3 * idx], p, &crv[3 * idx]);
        }
    }

    // Moments over a set of j of weight*(1, x, y, x.y, y x^T):
    // [0] s0, [1..3] sx, [4..6] sy, [7] sxy, [8..16] row-major Y = sum y x^T.
    constexpr int kMom = 17;
    auto add_mom = [](double* M, double wt, const double* x, const double* y) {
        M[0] += wt;
        for (int c = 0; c < 3; ++c) { M[1 + c] += wt * x[c]; M[4 + c] += wt * y[c]; }
        M[7] += wt * (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) M[8 + 3 * r + c] += wt * y[r] * x[c];
    };
    // T = sum_j wt (A x (x - pa)) . (B x (y - pb)), with ca = A x pa and
    // cb = B x pb, is bilinear in (A, ca) and (B, cb):
    //   T = (A.B) sxy - A.(Y B) - cb.(A x sx) - B.(sy x ca) + (ca.cb) s0.
    // Fixing one side leaves two dot products for the other:
    //   T = B.P + cb.Q   with P = sxy A - Y^T A - sy x ca,  Q = s0 ca - A x sx
    //   T = A.P + ca.Q   with P = sxy B - Y B  - sx x cb,  Q = s0 cb - B x sy
    auto fix_A = [](const double* M, const double* A, const double* ca,
                    double* P, double* Q) {
        double syca[3], Asx[3];
        opt_cross3(&M[4], ca, syca);
        opt_cross3(A, &M[1], Asx);
        for (int c = 0; c < 3; ++c) {
            const double ytA = M[8 + c] * A[0] + M[11 + c] * A[1] + M[14 + c] * A[2];
            P[c] = M[7] * A[c] - ytA - syca[c];
            Q[c] = M[0] * ca[c] - Asx[c];
        }
    };
    auto fix_B = [](const double* M, const double* B, const double* cb,
                    double* P, double* Q) {
        double sxcb[3], Bsy[3];
        opt_cross3(&M[1], cb, sxcb);
        opt_cross3(B, &M[4], Bsy);
        for (int c = 0; c < 3; ++c) {
            const double yB = M[8 + 3 * c] * B[0] + M[9 + 3 * c] * B[1] + M[10 + 3 * c] * B[2];
            P[c] = M[7] * B[c] - yB - sxcb[c];
            Q[c] = M[0] * cb[c] - Bsy[c];
        }
    };
    auto dot6 = [](const double* u, const double* c, const double* P,
                   const double* Q) {
        return u[0] * P[0] + u[1] * P[1] + u[2] * P[2] +
               c[0] * Q[0] + c[1] * Q[1] + c[2] * Q[2];
    };

    std::vector<double> fx(3 * len), rx(rev_ok ? 3 * len : 0);
    std::vector<double> aw_j(len), w_j(len);
    for (std::size_t j = 0; j < len; ++j) {
        aw_j[j] = (((atom_offset + j) % 3) == 1) ? ca_weight : 1.0;
        w_j[j] = rev_ok ? double(j) * inv_len : 0.0;
        for (int c = 0; c < 3; ++c) {
            fx[3 * j + c] = fwd[3 * j + c] - o[c];
            if (rev_ok) rx[3 * j + c] = rev[3 * j + c] - o[c];
        }
    }

    // Both forward, j in [a+3, len): suffix moments; P/Q fixed on row a.
    std::vector<double> FP(3 * m, 0.0), FQ(3 * m, 0.0);
    {
        double M[kMom] = {};
        std::size_t j = len;
        for (std::size_t a = m; a-- > 0;) {
            for (; j > a + 3; ) {
                --j;
                const double wf = 1.0 - w_j[j];
                add_mom(M, aw_j[j] * (wf * wf + fb2), &fx[3 * j], &fx[3 * j]);
            }
            if (a + 3 < len) fix_A(M, &uf[3 * a], &cfw[3 * a], &FP[3 * a], &FQ[3 * a]);
        }
    }
    // Both reverse, j in [0, b] (j < len, j < m): prefix moments; fixed on b
    // (the moments are symmetric in x and y here, so either side will do).
    std::vector<double> RP(3 * m, 0.0), RQ(3 * m, 0.0);
    // Mixed, j in [b+3, a]: PM(a+1) - PM(b+3) with prefix moments PM(j) over
    // [0, j). The first part is fixed on a (B side), the second on b (A side).
    std::vector<double> XP(3 * m, 0.0), XQ(3 * m, 0.0);  // PM(a+1), fixed on a
    std::vector<double> YP(3 * m, 0.0), YQ(3 * m, 0.0);  // PM(b+3), fixed on b
    if (rev_ok) {
        const std::size_t jr = std::min(len, m);
        double MR[kMom] = {};
        for (std::size_t b = 0; b < m; ++b) {
            if (b < jr) {
                const double w = w_j[b];
                add_mom(MR, aw_j[b] * (w * w + fb2), &rx[3 * b], &rx[3 * b]);
            }
            fix_A(MR, &ur[3 * b], &crv[3 * b], &RP[3 * b], &RQ[3 * b]);
        }
        std::vector<double> PM((len + 1) * kMom, 0.0);
        for (std::size_t j = 0; j < len; ++j) {
            std::copy(&PM[j * kMom], &PM[(j + 1) * kMom], &PM[(j + 1) * kMom]);
            const double w = w_j[j];
            add_mom(&PM[(j + 1) * kMom], aw_j[j] * ((1.0 - w) * w - fb2),
                    &fx[3 * j], &rx[3 * j]);
        }
        for (std::size_t i = 0; i < m; ++i) {
            fix_B(&PM[std::min(i + 1, len) * kMom], &ur[3 * i], &crv[3 * i],
                  &XP[3 * i], &XQ[3 * i]);
            if (i + 3 < len)
                fix_A(&PM[(i + 3) * kMom], &uf[3 * i], &cfw[3 * i], &YP[3 * i],
                      &YQ[3 * i]);
        }
    }

    for (std::size_t a = 0; a < m; ++a) {
        double* Ha = &H[a * m];
        const bool ff = a + 3 < len;
        for (std::size_t b = 0; b <= a; ++b) {
            double h = 0.0;
            if (ff) h += dot6(&uf[3 * b], &cfw[3 * b], &FP[3 * a], &FQ[3 * a]);
            if (rev_ok) {
                h += dot6(&ur[3 * a], &crv[3 * a], &RP[3 * b], &RQ[3 * b]);
                if (b + 3 <= a && b + 3 < len)
                    h += dot6(&uf[3 * b], &cfw[3 * b], &XP[3 * a], &XQ[3 * a]) -
                         dot6(&ur[3 * a], &crv[3 * a], &YP[3 * b], &YQ[3 * b]);
            }
            Ha[b] = h;
        }
    }
    for (std::size_t a = 0; a < m; ++a) {
        H[a * m + a] += lam_reg;
        for (std::size_t b = 0; b < a; ++b) H[b * m + a] = H[a * m + b];
    }
}

}  // namespace detail

// Second-pass refinement of dihedrals inside one block [s, e) (with optional
// reverse build over [s, e_rev) anchored at end_anchor3).
//
// `build_fwd_fn(dih_slice, out)` and `build_rev_fn(dih_slice, out)` reconstruct
// the block given local dihedrals of length (rev_ok ? e_rev - s : e - s),
// decoupling this optimiser from how anchors are represented (3-atom frames in
// codec.hpp or state anchors in backbone.hpp).
template <class BuildFwdFn, class BuildRevFn>
inline void optimize_block_dihedrals_fn(std::vector<double>& qdih,
                                        std::size_t s, std::size_t e,
                                        std::size_t e_rev, bool rev_ok,
                                        const double* ref_xyz,
                                        BuildFwdFn&& build_fwd_fn,
                                        BuildRevFn&& build_rev_fn,
                                        const DihedralOptParams& opt = {}) {
    using namespace detail;
    const std::size_t len = e - s;
    const std::size_t n_rev = rev_ok ? (e_rev - s) : len;
    const std::size_t m = (n_rev > 3) ? (n_rev - 3) : 0;
    if (m == 0 || len < 4) return;

    std::vector<double> dih0(qdih.begin() + s, qdih.begin() + s + n_rev);
    std::vector<double> dih = dih0;

    auto eval = [&](const std::vector<double>& d, std::vector<double>& fwd,
                    std::vector<double>& rev) -> double {
        build_fwd_fn(d, fwd);
        double loss = 0.0;
        if (rev_ok) {
            build_rev_fn(d, rev);
            const double inv = 1.0 / double(len - 1);
            for (std::size_t j = 0; j < len; ++j) {
                const double aw = (((s + j) % 3) == 1) ? opt.ca_weight : 1.0;
                const double w = double(j) * inv;
                for (int c = 0; c < 3; ++c) {
                    const double fj = fwd[3 * j + c];
                    const double rj = rev[3 * j + c];
                    const double eb = ((1.0 - w) * fj + w * rj) - ref_xyz[3 * j + c];
                    const double efb = fj - rj;
                    loss += aw * (eb * eb + opt.fb_weight * efb * efb);
                }
            }
        } else {
            for (std::size_t j = 0; j < len; ++j) {
                const double aw = (((s + j) % 3) == 1) ? opt.ca_weight : 1.0;
                for (int c = 0; c < 3; ++c) {
                    const double err = fwd[3 * j + c] - ref_xyz[3 * j + c];
                    loss += aw * err * err;
                }
            }
        }
        for (std::size_t idx = 0; idx < m; ++idx) {
            const double dp = opt_wrap_pi(d[3 + idx] - dih0[3 + idx]);
            loss += opt.reg * dp * dp;
        }
        return loss;
    };

    auto apply_clamped = [&](const std::vector<double>& base,
                             const std::vector<double>& delta, double scale,
                             std::vector<double>& cand) {
        cand = base;
        for (std::size_t i = 0; i < m; ++i) {
            double dp = opt_wrap_pi(base[3 + i] + scale * delta[i] - dih0[3 + i]);
            if (opt.max_delta_rad > 0.0)
                dp = std::max(-opt.max_delta_rad, std::min(opt.max_delta_rad, dp));
            cand[3 + i] = opt_wrap_pi(dih0[3 + i] + dp);
        }
    };

    std::vector<double> fwd, rev, grad;
    double cur = eval(dih, fwd, rev);

    if (m <= 96) {
        // Exact damped Gauss-Newton (Levenberg-Marquardt) for small blocks.
        std::vector<double> H, Htry, step, cand, cf, cr;
        double mu = 1e-2;
        for (int it = 0; it < opt.max_iters; ++it) {
            opt_block_derivatives(fwd, rev, dih.data(), dih0.data(), len, n_rev,
                                  rev_ok, ref_xyz, opt.fb_weight, opt.reg, grad,
                                  &H, opt.ca_weight, s);
            bool accepted = false;
            for (int tries = 0; tries < 5; ++tries) {
                Htry = H;
                step.resize(m);
                for (std::size_t i = 0; i < m; ++i) {
                    Htry[i * m + i] += mu;
                    step[i] = -grad[i];
                }
                if (!opt_cholesky_solve(Htry, step, m)) { mu *= 10.0; continue; }
                apply_clamped(dih, step, 1.0, cand);
                const double nxt = eval(cand, cf, cr);
                if (nxt < cur) {
                    const double imp = cur - nxt;
                    dih = std::move(cand);
                    fwd = std::move(cf);
                    rev = std::move(cr);
                    cur = nxt;
                    mu = std::max(1e-6, mu * 0.3);
                    accepted = true;
                    if (imp < 1e-8) it = opt.max_iters;
                    break;
                }
                mu *= 5.0;
            }
            if (!accepted) break;
        }
    } else {
        // O(len) Barzilai-Borwein gradient descent for long blocks / full chains.
        std::vector<double> prev_dih, prev_grad, step(m), cand, cf, cr;
        double alpha = 0.0;
        const int bb_iters = std::max(opt.max_iters * 10, 40);
        for (int it = 0; it < bb_iters; ++it) {
            opt_block_derivatives(fwd, rev, dih.data(), dih0.data(), len, n_rev,
                                  rev_ok, ref_xyz, opt.fb_weight, opt.reg, grad,
                                  nullptr, opt.ca_weight, s);
            double g2 = 0.0, ginf = 0.0;
            for (double g : grad) {
                g2 += g * g;
                ginf = std::max(ginf, std::fabs(g));
            }
            if (g2 < 1e-14 || ginf < 1e-12) break;
            if (it == 0 || alpha <= 0.0) {
                alpha = std::min(1e-2, 0.02 / ginf);
            } else {
                double sy = 0.0, yy = 0.0;
                for (std::size_t i = 0; i < m; ++i) {
                    const double ds = opt_wrap_pi(dih[3 + i] - prev_dih[3 + i]);
                    const double dy = grad[i] - prev_grad[i];
                    sy += ds * dy;
                    yy += dy * dy;
                }
                if (sy > 1e-18 && yy > 1e-18)
                    alpha = std::min(0.1 / ginf, std::max(1e-9, sy / yy));
                else
                    alpha = std::min(1e-2, 0.02 / ginf);
            }
            for (std::size_t i = 0; i < m; ++i) step[i] = -grad[i];
            bool accepted = false;
            double a = alpha;
            for (int ls = 0; ls < 16; ++ls) {
                apply_clamped(dih, step, a, cand);
                const double nxt = eval(cand, cf, cr);
                if (nxt < cur) {
                    const double imp = cur - nxt;
                    prev_dih = dih;
                    prev_grad = grad;
                    dih = std::move(cand);
                    fwd = std::move(cf);
                    rev = std::move(cr);
                    cur = nxt;
                    alpha = a * 1.25;
                    accepted = true;
                    if (imp < 1e-7) it = bb_iters;
                    break;
                }
                a *= 0.35;
            }
            if (!accepted) break;
        }
    }

    for (std::size_t i = 3; i < n_rev; ++i) qdih[s + i] = dih[i];
}

}  // namespace gapdb
