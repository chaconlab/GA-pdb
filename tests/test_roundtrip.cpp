// SPDX-License-Identifier: MIT
//
// Golden tests for the spinor backbone kernel.
//
//  1. IC -> Cartesian -> IC reproduces the input internal coordinates.
//  2. The alpha-helix built from canonical IC has canonical geometry.
//  3. Ct->Nt construction (reverse_ic + the same forward kernel) is congruent
//     to the Nt->Ct chain, including signed dihedrals.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/internal.hpp"

using namespace gapdb;
using T = double;

static int g_failures = 0;

static void check(bool ok, const char* what, double got, double want,
                  double tol) {
    const char* tag = ok ? "  ok  " : " FAIL ";
    if (!ok) ++g_failures;
    std::printf("%s %-42s got %14.8f  want %14.8f  tol %.1e\n", tag, what, got,
                want, tol);
}

static void close(const char* what, double got, double want, double tol) {
    check(std::fabs(got - want) <= tol, what, got, want, tol);
}

static constexpr T deg = M_PI / 180.0;

// Backbone IC layout, derived from the index convention in backbone.hpp:
//   atom 3r+0 = N, 3r+1 = CA, 3r+2 = C
//   bond[3r+1] = N-CA     bond[3r+2] = CA-C     bond[3r+3] = C-N
//   val [3r+1] = pi - theta(C-N-CA)   val[3r+2] = pi - theta(N-CA-C)
//   val [3r+3] = pi - theta(CA-C-N)
//   dih [3r+1] = omega    dih [3r+2] = phi      dih [3r+3] = psi
struct Geom {
    T l_nca = 1.458, l_cac = 1.523, l_cn = 1.328;
    T t_ncac = 111.2 * deg, t_cacn = 117.2 * deg, t_cnca = 121.7 * deg;
};

static ICChain<T> make_backbone(std::size_t n_res, T omega, T phi, T psi,
                                const Geom& g = {}) {
    ICChain<T> ic;
    ic.resize(3 * n_res);
    const std::size_t n = ic.n_atoms();
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3 * r + 1 < n) {
            ic.bond[3 * r + 1] = g.l_nca;
            ic.val[3 * r + 1] = M_PI - g.t_cnca;
            ic.dih[3 * r + 1] = omega;
        }
        if (3 * r + 2 < n) {
            ic.bond[3 * r + 2] = g.l_cac;
            ic.val[3 * r + 2] = M_PI - g.t_ncac;
            ic.dih[3 * r + 2] = phi;
        }
        if (3 * r + 3 < n) {
            ic.bond[3 * r + 3] = g.l_cn;
            ic.val[3 * r + 3] = M_PI - g.t_cacn;
            ic.dih[3 * r + 3] = psi;
        }
    }
    return ic;
}

static void build(const ICChain<T>& ic, std::vector<T>& x, std::vector<T>& y,
                  std::vector<T>& z) {
    ICPrepared<T> p;
    prepare(ic, p);
    const std::size_t n = ic.n_atoms();
    x.assign(n, 0);
    y.assign(n, 0);
    z.assign(n, 0);
    build_n2c(p, x.data(), y.data(), z.data());
}

static T dist(const std::vector<T>& x, const std::vector<T>& y,
              const std::vector<T>& z, std::size_t a, std::size_t b) {
    const T dx = x[a] - x[b], dy = y[a] - y[b], dz = z[a] - z[b];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

int main() {
    const Geom g;

    // ---- 1 & 2: canonical alpha helix, round trip ----------------------
    std::puts("== alpha helix: IC -> Cartesian -> IC ==");
    const std::size_t n_res = 300;
    ICChain<T> ic = make_backbone(n_res, 180 * deg, -57 * deg, -47 * deg, g);
    std::vector<T> x, y, z;
    build(ic, x, y, z);

    ICChain<T> back;
    to_internal(x.data(), y.data(), z.data(), ic.n_atoms(), back);

    // Inspect a residue in the middle, away from the frame-setting head.
    const std::size_t r = 150;
    close("bond N-CA", back.bond[3 * r + 1], g.l_nca, 1e-12);
    close("bond CA-C", back.bond[3 * r + 2], g.l_cac, 1e-12);
    close("bond C-N", back.bond[3 * r + 3], g.l_cn, 1e-12);
    close("angle C-N-CA  (deg)", (M_PI - back.val[3 * r + 1]) / deg, 121.7, 1e-10);
    close("angle N-CA-C  (deg)", (M_PI - back.val[3 * r + 2]) / deg, 111.2, 1e-10);
    close("angle CA-C-N  (deg)", (M_PI - back.val[3 * r + 3]) / deg, 117.2, 1e-10);
    close("omega (deg)", std::fabs(back.dih[3 * r + 1] / deg), 180.0, 1e-9);
    close("phi   (deg)", back.dih[3 * r + 2] / deg, -57.0, 1e-9);
    close("psi   (deg)", back.dih[3 * r + 3] / deg, -47.0, 1e-9);

    // Worst-case over the whole chain, not just one residue.
    T worst_b = 0, worst_v = 0, worst_d = 0;
    for (std::size_t i = 4; i < ic.n_atoms(); ++i) {
        worst_b = std::max(worst_b, std::fabs(back.bond[i] - ic.bond[i]));
        worst_v = std::max(worst_v, std::fabs(back.val[i] - ic.val[i]));
        T dd = std::fabs(back.dih[i] - ic.dih[i]);
        if (dd > M_PI) dd = std::fabs(dd - 2 * M_PI);  // +-pi wrap on omega
        worst_d = std::max(worst_d, dd);
    }
    std::printf("       worst over %zu atoms: dbond %.2e A  dval %.2e rad  ddih %.2e rad\n",
                ic.n_atoms(), worst_b, worst_v, worst_d);
    check(worst_b < 1e-12, "worst |dbond| over chain", worst_b, 0.0, 1e-12);
    check(worst_v < 1e-11, "worst |dval|  over chain", worst_v, 0.0, 1e-11);
    check(worst_d < 1e-11, "worst |ddih|  over chain", worst_d, 0.0, 1e-11);

    std::puts("\n== alpha helix: canonical geometry ==");
    close("CA(i)-CA(i+1)", dist(x, y, z, 3 * r + 1, 3 * r + 4), 3.81, 0.01);
    close("CA(i)-CA(i+4)", dist(x, y, z, 3 * r + 1, 3 * r + 13), 6.44, 0.02);

    // ---- 3: bidirectionality -------------------------------------------
    std::puts("\n== Ct->Nt congruent to Nt->Ct ==");
    std::mt19937 gen(12345);
    std::uniform_real_distribution<T> ud(-M_PI, M_PI);
    for (std::size_t n_atoms : {13u, 61u, 301u, 3000u}) {
        ICChain<T> a;
        a.resize(n_atoms);
        for (std::size_t i = 1; i < n_atoms; ++i) {
            a.bond[i] = 1.3 + 0.3 * (i % 7) / 7.0;
            a.val[i] = 0.5 + 1.0 * (i % 5) / 5.0;
            a.dih[i] = ud(gen);
        }
        std::vector<T> fx, fy, fz, rx, ry, rz;
        build(a, fx, fy, fz);
        ICChain<T> ra = reverse_ic(a);
        build(ra, rx, ry, rz);
        // The reverse build emerges in reversed atom order; flip it back.
        std::reverse(rx.begin(), rx.end());
        std::reverse(ry.begin(), ry.end());
        std::reverse(rz.begin(), rz.end());

        ICChain<T> fi, ri;
        to_internal(fx.data(), fy.data(), fz.data(), n_atoms, fi);
        to_internal(rx.data(), ry.data(), rz.data(), n_atoms, ri);
        T db = 0, dv = 0, dd = 0;
        for (std::size_t i = 4; i < n_atoms; ++i) {
            db = std::max(db, std::fabs(fi.bond[i] - ri.bond[i]));
            dv = std::max(dv, std::fabs(fi.val[i] - ri.val[i]));
            T t = std::fabs(fi.dih[i] - ri.dih[i]);
            if (t > M_PI) t = std::fabs(t - 2 * M_PI);
            dd = std::max(dd, t);
        }
        std::printf("   n=%-5zu dbond %.2e  dval %.2e  ddih(signed) %.2e\n",
                    n_atoms, db, dv, dd);
        check(db < 1e-11 && dv < 1e-9 && dd < 1e-9, "congruence", 
              std::max(db, std::max(dv, dd)), 0.0, 1e-9);
    }

    std::printf("\n%s (%d failures)\n", g_failures ? "FAILED" : "ALL PASSED",
                g_failures);
    return g_failures ? 1 : 0;
}
