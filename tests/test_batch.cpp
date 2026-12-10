// SPDX-License-Identifier: MIT
//
// The batched AoSoA kernel must agree with the scalar one.
//
// It is the same recursion written over lanes, so the two are algebraically
// identical -- and under -ffp-contract=off they agree BITWISE, every value,
// every case. Under the default -ffp-contract=on they do not, because the
// compiler contracts a*b+c into FMA at different points in the two code
// shapes, which changes the rounding. The residual is pure accumulated
// round-off: ~4e-14 A in double and ~3e-5 A in float over a 900-atom chain.
//
// So this test checks a tolerance sized to that accumulation, and reports the
// bitwise fraction for information rather than demanding it.

#include <cmath>
#include <cstdio>
#include <random>
#include <type_traits>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/batch.hpp"

using namespace gapdb;
using T = double;

static int failures = 0;

template <class U>
static void run(const char* label, std::size_t n, std::size_t n_conf,
                unsigned threads) {
    std::mt19937 gen(4242);
    std::uniform_real_distribution<U> ud(-M_PI, M_PI);

    std::vector<U> bond(n, U(0)), val(n, U(0));
    for (std::size_t i = 1; i < n; ++i) {
        bond[i] = U(1.3) + U(0.3) * U(i % 7) / U(7);
        val[i] = (i >= 2) ? U(0.5) + U(1.0) * U(i % 5) / U(5) : U(0);
    }
    std::vector<U> dih(n_conf * n, U(0));
    for (std::size_t b = 0; b < n_conf; ++b)
        for (std::size_t i = 3; i < n; ++i) dih[b * n + i] = ud(gen);

    std::vector<U> batch(n_conf * n * 3, U(0));
    build_batch(bond, val, dih.data(), n_conf, batch.data(), threads);

    // Reference: the scalar path, one conformation at a time.
    ICPrepared<U> p;
    prepare_bond(bond, p);
    prepare_half(val, p.rval);
    std::vector<U> x(n), y(n), z(n);
    U worst = 0;
    std::size_t exact = 0, total = 0;
    for (std::size_t b = 0; b < n_conf; ++b) {
        std::vector<U> d(dih.begin() + b * n, dih.begin() + (b + 1) * n);
        prepare_half(d, p.rdih);
        build_n2c(p, x.data(), y.data(), z.data());
        for (std::size_t i = 0; i < n; ++i) {
            const U* got = &batch[(b * n + i) * 3];
            const U ref[3] = {x[i], y[i], z[i]};
            for (int k = 0; k < 3; ++k) {
                if (got[k] == ref[k]) ++exact;
                ++total;
                worst = std::max<U>(worst, std::fabs(got[k] - ref[k]));
            }
        }
    }
    // Scaled to the chain: round-off accumulates along the spinor recursion.
    const U tol = std::is_same<U, double>::value ? U(1e-12) : U(1e-3);
    const bool ok = worst <= tol;
    if (!ok) ++failures;
    std::printf("%s %-7s n=%-5zu conf=%-5zu threads=%-2u  worst %.2e (tol %.0e)"
                "  bitwise %.0f%%\n",
                ok ? " ok  " : " FAIL", label, n, n_conf, threads, double(worst),
                double(tol), 100.0 * double(exact) / double(total));
}

int main() {
    std::puts("batched kernel vs scalar kernel");
    run<double>("double", 301, 37, 1);   // odd count exercises tile padding
    run<double>("double", 301, 37, 4);
    run<double>("double", 900, 64, 0);   // 0 = hardware_concurrency
    run<double>("double", 13, 3, 8);     // more threads than tiles
    run<float>("float", 301, 37, 1);
    run<float>("float", 900, 64, 0);
    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
