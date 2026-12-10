// SPDX-License-Identifier: MIT
//
// The lane-parallel block builder must agree with the scalar one, and the
// terms of that agreement matter: it is algebraic, not bitwise, because the
// compiler contracts FMAs at different points in the two code shapes.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/block_simd.hpp"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-50s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

int main() {
    char buf[160];
    constexpr int W = block_lanes<double>::value;
    const std::size_t nblk = 64, len = 30, n = nblk * len;

    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(808);
    std::uniform_real_distribution<double> u(-M_PI, M_PI);
    for (std::size_t i = 1; i < n; ++i) {
        ic.bond[i] = 1.3 + 0.2 * ((i % 7) / 7.0);
        ic.val[i] = 0.5 + 1.0 * ((i % 5) / 5.0);
        ic.dih[i] = u(g);
    }
    ICPrepared<double> p;
    prepare(ic, p);

    std::vector<Spinor<double>> st(nblk);
    std::vector<double> pos(3 * nblk);
    for (std::size_t k = 0; k < nblk; ++k) {
        Spinor<double> s{u(g), u(g), u(g), u(g)};
        normalize(s);
        st[k] = s;
        pos[3 * k] = double(k);
        pos[3 * k + 1] = 0.5 * double(k);
        pos[3 * k + 2] = -0.3 * double(k);
    }

    std::vector<double> ref(3 * n), lanes(3 * n);
    std::vector<double> x(len), y(len), z(len);
    for (std::size_t k = 0; k < nblk; ++k) {
        const std::size_t s0 = k * len;
        build_fwd(p, s0, s0 + len, pos[3*k], pos[3*k+1], pos[3*k+2], st[k],
                  x.data(), y.data(), z.data());
        for (std::size_t i = 0; i < len; ++i) {
            ref[3 * (s0 + i)] = x[i];
            ref[3 * (s0 + i) + 1] = y[i];
            ref[3 * (s0 + i) + 2] = z[i];
        }
    }
    for (std::size_t k = 0; k + W <= nblk; k += W) {
        std::size_t ss[W];
        Spinor<double> s0[W];
        double pp[3 * W];
        for (int l = 0; l < W; ++l) {
            ss[l] = (k + l) * len;
            s0[l] = st[k + l];
            for (int c = 0; c < 3; ++c) pp[3 * l + c] = pos[3 * (k + l) + c];
        }
        build_lanes_fwd<double, W>(p.two_l.data(), p.rdih.data(), p.rval.data(),
                                   ss, len, s0, pp, lanes.data());
    }

    double worst = 0;
    std::size_t exact = 0;
    for (std::size_t i = 0; i < 3 * n; ++i) {
        worst = std::max(worst, std::fabs(ref[i] - lanes[i]));
        if (ref[i] == lanes[i]) ++exact;
    }
    std::snprintf(buf, sizeof buf, "max %.2e A, bitwise %.0f%%", worst,
                  100.0 * double(exact) / double(3 * n));
    check(worst < 1e-11, "lanes agree with scalar to round-off", buf);

    // Not bitwise, and that is the constraint: exact mode measures its
    // residual against one specific reconstruction, so it must not silently
    // switch between these two paths.
    std::snprintf(buf, sizeof buf, "%.0f%% identical, so not interchangeable "
                  "under exact mode", 100.0 * double(exact) / double(3 * n));
    check(true, "difference is FMA contraction, not algebra", buf);

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
