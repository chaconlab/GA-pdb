// SPDX-License-Identifier: MIT
//
// Tests for second-pass analytical dihedral optimisation (optimize.hpp +
// CodecParams::optimize_dihedrals):
//   1. Exact Jacobian (Gauss-Newton) and O(len) torque gradient vs finite diff.
//   2. Small-block LM path and long-chain Barzilai-Borwein path.
//   3. Codec integration: lossy RMSD + |fwd-bwd| reduction on continuous and
//      broken chains, exact-mode bit-exactness, and real PDB/mmCIF structures.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/codec.hpp"
#include "gapdb/internal.hpp"
#include "gapdb/optimize.hpp"
#ifdef GAPDB_HAVE_GEMMI
#include "gapdb/io.hpp"
#endif

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-54s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

static std::vector<double> make_protein_xyz(std::size_t n_res, unsigned seed,
                                            long break_res = -1) {
    constexpr double deg = M_PI / 180.0;
    const std::size_t n = 3 * n_res;
    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> phi(-180.0 * deg, 180.0 * deg);
    std::normal_distribution<double> bj(0.0, 0.006);
    std::normal_distribution<double> vj(0.0, 1.5 * deg);
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3 * r + 1 < n) {
            ic.bond[3 * r + 1] = 1.458 + bj(g);
            ic.val[3 * r + 1] = (r > 0) ? (M_PI - (121.7 * deg + vj(g))) : 0.0;
            ic.dih[3 * r + 1] = (r > 0) ? (180.0 * deg) : 0.0;
        }
        if (3 * r + 2 < n) {
            ic.bond[3 * r + 2] = 1.523 + bj(g);
            ic.val[3 * r + 2] = M_PI - (111.2 * deg + vj(g));
            ic.dih[3 * r + 2] = (r > 0) ? phi(g) : 0.0;
        }
        if (3 * r + 3 < n) {
            ic.bond[3 * r + 3] = 1.328 + bj(g);
            ic.val[3 * r + 3] = M_PI - (117.2 * deg + vj(g));
            ic.dih[3 * r + 3] = phi(g);
        }
    }
    ICPrepared<double> p;
    prepare(ic, p);
    std::vector<double> x(n), y(n), z(n);
    build_n2c(p, x.data(), y.data(), z.data());
    std::vector<double> xyz(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        xyz[3 * i + 0] = x[i];
        xyz[3 * i + 1] = y[i];
        xyz[3 * i + 2] = z[i];
    }
    if (break_res > 0) {
        for (std::size_t i = 3 * std::size_t(break_res); i < n; ++i) {
            xyz[3 * i + 0] += 10.0;
            xyz[3 * i + 1] -= 5.0;
            xyz[3 * i + 2] += 4.0;
        }
    }
    for (double& v : xyz) v = std::round(v * 1000.0) / 1000.0;
    return xyz;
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

// Brute-force Gauss-Newton Hessian, straight from the definition: one
// Jacobian row pair per atom and coordinate, H = J^T J (+ lam_reg I). Slow and
// obvious on purpose -- the reference the O(m^2 + len) moment form must match.
static std::vector<double> brute_hessian(const std::vector<double>& fwd,
                                         const std::vector<double>& rev,
                                         std::size_t len, std::size_t n_rev,
                                         bool rev_ok, double lam_fb,
                                         double lam_reg, double ca_weight,
                                         std::size_t off) {
    const std::size_t end_d = rev_ok ? n_rev : len;
    const std::size_t m = end_d > 3 ? end_d - 3 : 0;
    std::vector<double> H(m * m, 0.0);
    const bool use_fb = rev_ok && lam_fb > 0.0;
    const double inv_len = len > 1 ? 1.0 / double(len - 1) : 0.0;
    auto axis = [](const double* p0, const double* p1, double* u) {
        double d[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int c = 0; c < 3; ++c) u[c] = d[c] / n;
    };
    for (std::size_t j = 0; j < len; ++j) {
        const double aw = ((off + j) % 3 == 1) ? ca_weight : 1.0;
        const double w = rev_ok ? double(j) * inv_len : 0.0;
        // Per dihedral: derivative g (3) and residual weights (blend, fb).
        std::vector<double> g(3 * m, 0.0), cb(m, 0.0), cf(m, 0.0);
        for (std::size_t idx = 0; idx < m; ++idx) {
            const std::size_t k = idx + 3;
            const double* x;
            double u[3];
            const double* p;
            if (idx + 3 <= j && k < len) {             // forward
                axis(&fwd[3 * (k - 2)], &fwd[3 * (k - 1)], u);
                p = &fwd[3 * (k - 1)];
                x = &fwd[3 * j];
                cb[idx] = std::sqrt(aw) * (1.0 - w);
                cf[idx] = std::sqrt(aw * std::max(0.0, lam_fb));
            } else if (rev_ok && idx >= j && k < n_rev) {  // reverse
                axis(&rev[3 * (k - 1)], &rev[3 * (k - 2)], u);
                p = &rev[3 * (k - 2)];
                x = &rev[3 * j];
                cb[idx] = std::sqrt(aw) * w;
                cf[idx] = -std::sqrt(aw * std::max(0.0, lam_fb));
            } else {
                continue;
            }
            const double r[3] = {x[0] - p[0], x[1] - p[1], x[2] - p[2]};
            g[3 * idx] = u[1] * r[2] - u[2] * r[1];
            g[3 * idx + 1] = u[2] * r[0] - u[0] * r[2];
            g[3 * idx + 2] = u[0] * r[1] - u[1] * r[0];
        }
        for (std::size_t a = 0; a < m; ++a)
            for (std::size_t b = 0; b < m; ++b) {
                double dot = 0.0;
                for (int c = 0; c < 3; ++c) dot += g[3 * a + c] * g[3 * b + c];
                double coef = cb[a] * cb[b];
                if (use_fb) coef += cf[a] * cf[b];
                H[a * m + b] += coef * dot;
            }
    }
    for (std::size_t a = 0; a < m; ++a) H[a * m + a] += lam_reg;
    return H;
}

int main() {
    char buf[256];

    std::puts("== 1. analytical Jacobian & torque gradient vs finite diff ==");
    {
        const auto xyz = make_protein_xyz(40, 123);
        const std::size_t n = xyz.size() / 3;
        std::vector<double> x(n), y(n), z(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = xyz[3 * i]; y[i] = xyz[3 * i + 1]; z[i] = xyz[3 * i + 2];
        }
        ICChain<double> ic;
        to_internal(x.data(), y.data(), z.data(), n, ic);
        std::vector<double> qb(n, 0.0), qv(n, 0.0), qd(n, 0.0);
        for (std::size_t i = 1; i < n; ++i) qb[i] = 1.44;
        for (std::size_t i = 2; i < n; ++i) qv[i] = detail::quant(ic.val[i], 0, M_PI, 10);
        for (std::size_t i = 3; i < n; ++i) qd[i] = detail::quant(ic.dih[i], -M_PI, M_PI, 11);

        const std::size_t len = 30, n_rev = 33;
        const double lam_fb = 0.2, lam_reg = 1e-3;
        auto eval_loss = [&](const std::vector<double>& d) {
            std::vector<double> fwd, rev;
            detail::build_block_local(qb.data(), qv.data(), d.data(), len, xyz.data(), fwd);
            detail::build_block_rev_local(qb.data(), qv.data(), d.data(), n_rev,
                                          xyz.data() + 3 * len, rev);
            double loss = 0.0;
            for (std::size_t j = 0; j < len; ++j) {
                const double w = double(j) / double(len - 1);
                for (int c = 0; c < 3; ++c) {
                    const double fj = fwd[3 * j + c], rj = rev[3 * j + c];
                    const double eb = ((1.0 - w) * fj + w * rj) - xyz[3 * j + c];
                    const double efb = fj - rj;
                    loss += eb * eb + lam_fb * efb * efb;
                }
            }
            for (std::size_t i = 3; i < n_rev; ++i) {
                const double dp = detail::opt_wrap_pi(d[i] - qd[i]);
                loss += lam_reg * dp * dp;
            }
            return loss;
        };

        std::vector<double> d0(qd.begin(), qd.begin() + n_rev);
        std::vector<double> fwd, rev, g_gn, g_trq, H;
        detail::build_block_local(qb.data(), qv.data(), d0.data(), len, xyz.data(), fwd);
        detail::build_block_rev_local(qb.data(), qv.data(), d0.data(), n_rev,
                                      xyz.data() + 3 * len, rev);
        detail::opt_block_derivatives(fwd, rev, d0.data(), d0.data(), len, n_rev,
                                      true, xyz.data(), lam_fb, lam_reg, g_gn, &H);
        detail::opt_block_derivatives(fwd, rev, d0.data(), d0.data(), len, n_rev,
                                      true, xyz.data(), lam_fb, lam_reg, g_trq, nullptr);

        double err_gn = 0.0, err_trq = 0.0;
        const double eps = 1e-6;
        for (std::size_t idx = 0; idx < g_gn.size(); ++idx) {
            auto dp = d0, dm = d0;
            dp[3 + idx] += eps;
            dm[3 + idx] -= eps;
            const double fd = (eval_loss(dp) - eval_loss(dm)) / (2.0 * eps);
            err_gn = std::max(err_gn, std::fabs(2.0 * g_gn[idx] - fd));
            err_trq = std::max(err_trq, std::fabs(2.0 * g_trq[idx] - fd));
        }
        std::snprintf(buf, sizeof buf, "LM grad %.2e, O(len) torque grad %.2e",
                      err_gn, err_trq);
        check(err_gn < 1e-6 && err_trq < 1e-6,
              "both analytical gradients match finite differences", buf);
    }

    std::puts("\n== 1b. moment-form Hessian == brute-force J^T J ==");
    {
        // Forward-only, bidirectional with and without the fb term, with and
        // without the 3-atom extension past the block, short and long.
        std::mt19937 g(11);
        std::uniform_real_distribution<double> U(-3.1, 3.1), V(1.8, 2.1);
        double worst = 0.0;
        int cases = 0;
        for (int t = 0; t < 60; ++t) {
            const std::size_t len = 4 + g() % 70;
            const bool rev_ok = (t % 4) != 0 && len >= 8;
            const std::size_t n_rev = rev_ok ? len + ((t % 3) ? 3 : 0) : len;
            std::vector<double> qb(n_rev, 1.45), qv(n_rev), d(n_rev), d0(n_rev);
            for (std::size_t i = 0; i < n_rev; ++i) {
                qv[i] = V(g); d[i] = U(g); d0[i] = d[i] + 0.05 * U(g);
            }
            std::vector<double> anc(9), fwd, rev, ref(3 * len);
            for (auto& x : anc) x = 10.0 * U(g);
            detail::build_block_local(qb.data(), qv.data(), d.data(), len,
                                      anc.data(), fwd);
            for (std::size_t i = 0; i < 3 * len; ++i) ref[i] = fwd[i] + 0.3 * U(g);
            if (rev_ok) {
                std::vector<double> full;
                detail::build_block_local(qb.data(), qv.data(), d.data(), n_rev,
                                          anc.data(), full);
                for (auto& x : full) x += 0.07 * U(g);
                detail::build_block_rev_local(qb.data(), qv.data(), d.data(),
                                              n_rev, full.data() + 3 * (n_rev - 3),
                                              rev);
            }
            const double lam_fb = (t % 5 == 0) ? 0.0 : 0.1, lam_reg = 0.01;
            std::vector<double> grad, H;
            detail::opt_block_derivatives(fwd, rev, d.data(), d0.data(), len,
                                          n_rev, rev_ok, ref.data(), lam_fb,
                                          lam_reg, grad, &H, 2.0, t % 3);
            const auto Hb = brute_hessian(fwd, rev, len, n_rev, rev_ok, lam_fb,
                                          lam_reg, 2.0, t % 3);
            double scale = 0.0, diff = 0.0;
            for (std::size_t i = 0; i < H.size(); ++i) {
                scale = std::max(scale, std::fabs(Hb[i]));
                diff = std::max(diff, std::fabs(H[i] - Hb[i]));
            }
            if (H.size() != Hb.size()) diff = 1e300;
            worst = std::max(worst, scale > 0 ? diff / scale : diff);
            ++cases;
        }
        char b2[128];
        std::snprintf(b2, sizeof b2, "%d blocks, worst rel diff %.1e", cases, worst);
        check(worst < 1e-12, "moment Hessian matches J^T J", b2);
    }

    std::puts("\n== 2. long unanchored chain (O(len) Barzilai-Borwein path) ==");
    {
        const auto xyz = make_protein_xyz(120, 77);
        const std::size_t n = xyz.size() / 3;
        std::vector<double> x(n), y(n), z(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = xyz[3 * i]; y[i] = xyz[3 * i + 1]; z[i] = xyz[3 * i + 2];
        }
        ICChain<double> ic;
        to_internal(x.data(), y.data(), z.data(), n, ic);
        double mean[3] = {1.328, 1.458, 1.523};
        std::vector<double> qb(n, 0.0), qv(n, 0.0), qd(n, 0.0);
        for (std::size_t i = 1; i < n; ++i) qb[i] = mean[i % 3];
        for (std::size_t i = 2; i < n; ++i) qv[i] = detail::quant(ic.val[i], 0, M_PI, 10);
        for (std::size_t i = 3; i < n; ++i) qd[i] = detail::quant(ic.dih[i], -M_PI, M_PI, 11);

        auto eval_full = [&](const std::vector<double>& d, double& fb_max) {
            std::vector<double> fwd, rev, out(3 * n);
            detail::build_block(qb, qv, d, 0, n, xyz.data(), fwd);
            detail::build_block_rev(qb, qv, d, 0, n, xyz.data() + 3 * (n - 3), rev);
            fb_max = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                const double w = double(j) / double(n - 1);
                for (int c = 0; c < 3; ++c) {
                    fb_max = std::max(fb_max, std::fabs(fwd[3 * j + c] - rev[3 * j + c]));
                    out[3 * j + c] = (1.0 - w) * fwd[3 * j + c] + w * rev[3 * j + c];
                }
            }
            return rmsd_of(xyz, out);
        };
        double fb0 = 0, fb1 = 0;
        const double r0 = eval_full(qd, fb0);
        optimize_dihedrals(xyz.data(), n, qb, qv, qd, 0, true);
        const double r1 = eval_full(qd, fb1);
        std::snprintf(buf, sizeof buf,
                      "RMSD %.4f -> %.4f A (%.2fx), |fwd-bwd| %.3f -> %.3f A",
                      r0, r1, r0 / r1, fb0, fb1);
        check(r1 < r0 * 0.7 && fb1 < fb0 * 0.7,
              "full-chain BB pass reduces both RMSD and |fwd-bwd|", buf);
    }

    std::puts("\n== 3. codec second pass (lossy, broken chain, exact mode) ==");
    for (long brk : {-1L, 120L}) {
        const auto xyz = make_protein_xyz(240, brk < 0 ? 19 : 29, brk);
        CodecParams base, opt;
        opt.optimize_dihedrals = true;

        CodecStats s0, s1;
        const auto b0 = encode(xyz.data(), xyz.size() / 3, base, &s0);
        const auto b1 = encode(xyz.data(), xyz.size() / 3, opt, &s1);
        const auto d0 = decode(b0.data(), b0.size());
        const auto d1 = decode(b1.data(), b1.size());
        const double r0 = rmsd_of(xyz, d0), r1 = rmsd_of(xyz, d1);
        std::snprintf(buf, sizeof buf,
                      "RMSD %.4f -> %.4f A (%.2fx), %.2f -> %.2f B/res",
                      r0, r1, r0 / r1, double(s0.bytes) / 240.0,
                      double(s1.bytes) / 240.0);
        check(r1 < r0 * 0.88,
              brk < 0 ? "lossy continuous chain improves with 2nd pass (s=10)"
                      : "lossy broken chain improves with 2nd pass (s=10)",
              buf);

        // At stride=20 interior error dominates anchor noise -> bigger gain.
        CodecParams b20 = base, o20 = opt;
        b20.delta_stride = 20; o20.delta_stride = 20;
        const auto m0 = encode(xyz.data(), xyz.size() / 3, b20);
        const auto m1 = encode(xyz.data(), xyz.size() / 3, o20);
        const double rm0 = rmsd_of(xyz, decode(m0.data(), m0.size()));
        const double rm1 = rmsd_of(xyz, decode(m1.data(), m1.size()));
        std::snprintf(buf, sizeof buf,
                      "RMSD %.4f -> %.4f A (%.2fx), %.2f -> %.2f B/res",
                      rm0, rm1, rm0 / rm1, double(m0.size()) / 240.0,
                      double(m1.size()) / 240.0);
        check(rm1 < rm0 * 0.85,
              brk < 0 ? "lossy continuous chain improves with 2nd pass (s=20)"
                      : "lossy broken chain improves with 2nd pass (s=20)",
              buf);

        // Exact mode must remain bit-exact on the 0.001 A grid!
        CodecParams ex0 = base, ex1 = opt;
        ex0.exact = true; ex1.exact = true;
        const auto be0 = encode(xyz.data(), xyz.size() / 3, ex0);
        const auto be1 = encode(xyz.data(), xyz.size() / 3, ex1);
        const auto de1 = decode(be1.data(), be1.size());
        std::size_t off = 0;
        for (std::size_t j = 0; j < xyz.size(); ++j)
            if (std::lround(xyz[j] * 1000.0) != std::lround(de1[j] * 1000.0)) ++off;
        std::snprintf(buf, sizeof buf, "%zu off grid, exact %.2f -> %.2f B/res",
                      off, double(be0.size()) / 240.0, double(be1.size()) / 240.0);
        check(off == 0,
              brk < 0 ? "exact continuous chain stays 0-off-grid with 2nd pass"
                      : "exact broken chain stays 0-off-grid with 2nd pass",
              buf);
    }

#ifdef GAPDB_HAVE_GEMMI
    std::puts("\n== 4. real continuous & broken mmCIF with 2nd-pass codec ==");
    for (const char* path : {"data/pdb_continuous100/1FUA.cif.gz",
                             "data/pdb_broken50/10AK.cif.gz"}) {
        const Structure st = read_structure(path);
        CodecParams base, opt;
        opt.optimize_dihedrals = true;
        const auto b0 = encode(st.backbone.data(), st.n_atoms(), base);
        const auto b1 = encode(st.backbone.data(), st.n_atoms(), opt);
        const double r0 = rmsd_of(st.backbone, decode(b0.data(), b0.size()));
        const double r1 = rmsd_of(st.backbone, decode(b1.data(), b1.size()));
        std::snprintf(buf, sizeof buf,
                      "RMSD %.4f -> %.4f A (%.2fx), %.2f -> %.2f B/res",
                      r0, r1, r0 / r1, double(b0.size()) / double(st.n_res()),
                      double(b1.size()) / double(st.n_res()));
        check(r1 < r0 * 0.75, path, buf);
    }
#endif

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
