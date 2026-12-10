// SPDX-License-Identifier: MIT
//
// B-factor / pLDDT round trips. The stream is one absolute value followed by
// deltas, so the things worth checking are that the chain of deltas does not
// drift, that the declared resolution is actually honoured, and that the
// pathological inputs -- constant, sawtooth, huge jumps -- survive.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gapdb/bfactor.hpp"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-46s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

static double round_trip(const std::vector<double>& v, double q,
                         double& bytes_per_value) {
    BFactorStats st;
    const auto blob = encode_bfactors(v.data(), v.size(), q, &st);
    const auto back = decode_bfactors(blob.data(), blob.size());
    bytes_per_value = double(blob.size()) / double(v.size());
    if (back.size() != v.size()) return 1e9;
    double worst = 0;
    for (std::size_t i = 0; i < v.size(); ++i)
        worst = std::max(worst, std::fabs(back[i] - v[i]));
    return worst;
}

int main() {
    char buf[180];
    std::mt19937 g(606);

    std::puts("== resolution is honoured ==");
    {
        // A realistic profile: smooth with a slow drift, as B-factors are.
        std::vector<double> v(3000);
        double x = 18.0;
        std::normal_distribution<double> step(0.0, 2.2);
        for (auto& b : v) {
            x = std::max(3.0, std::min(110.0, x + step(g)));
            b = std::round(x * 100.0) / 100.0;
        }
        for (double q : {1.0, 0.1, 0.01}) {
            double bpv = 0;
            const double worst = round_trip(v, q, bpv);
            std::snprintf(buf, sizeof buf,
                          "q=%.2f: max err %.4f (bound %.4f), %.2f B/atom",
                          q, worst, q / 2, bpv);
            check(worst <= q / 2 + 1e-9, "error stays inside half a quantum", buf);
        }
    }

    std::puts("\n== deltas do not drift ==");
    {
        // 50000 values: if the decoder's running total diverged from the
        // encoder's, it would show here and not on a short chain.
        std::vector<double> v(50000);
        double x = 30.0;
        std::normal_distribution<double> step(0.0, 3.0);
        for (auto& b : v) { x = std::max(1.0, std::min(200.0, x + step(g))); b = x; }
        double bpv = 0;
        const double worst = round_trip(v, 0.1, bpv);
        std::snprintf(buf, sizeof buf, "50000 values, max err %.4f, %.2f B/atom",
                      worst, bpv);
        check(worst <= 0.05 + 1e-9, "no accumulation over a long chain", buf);
    }

    std::puts("\n== awkward inputs ==");
    {
        double bpv = 0;
        std::vector<double> flat(5000, 42.17);
        check(round_trip(flat, 0.01, bpv) <= 0.005 + 1e-9,
              "constant values", [&]{
                  std::snprintf(buf, sizeof buf, "%.3f B/atom", bpv);
                  return buf; }());

        std::vector<double> saw(5000);
        for (std::size_t i = 0; i < saw.size(); ++i) saw[i] = (i % 2) ? 5.0 : 95.0;
        const double w2 = round_trip(saw, 0.1, bpv);
        std::snprintf(buf, sizeof buf, "max err %.4f, %.2f B/atom", w2, bpv);
        check(w2 <= 0.05 + 1e-9, "alternating extremes", buf);

        std::vector<double> one{73.5};
        check(round_trip(one, 0.1, bpv) <= 0.05 + 1e-9, "a single value", "");

        std::vector<double> none;
        const auto blob = encode_bfactors(none.data(), 0, 0.1);
        check(decode_bfactors(blob.data(), blob.size()).empty(), "an empty stream", "");

        // pLDDT: the same column, 0..100.
        std::vector<double> plddt(2000);
        std::uniform_real_distribution<double> u(40.0, 99.0);
        for (auto& p : plddt) p = std::round(u(g) * 100.0) / 100.0;
        const double w3 = round_trip(plddt, 0.1, bpv);
        std::snprintf(buf, sizeof buf, "max err %.4f, %.2f B/atom", w3, bpv);
        check(w3 <= 0.05 + 1e-9, "pLDDT range, unsmoothed", buf);
    }

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
