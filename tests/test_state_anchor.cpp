// SPDX-License-Identifier: MIT
//
// The recursion's state -- a position and the accumulated spinor -- is all an
// anchor needs. These tests cover the three pieces that makes possible:
// stepping backwards without a reverse kernel, running both directions off a
// single state per boundary, and storing a spinor in 3 degrees of freedom.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gapdb/backbone.hpp"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-52s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

int main() {
    char buf[160];
    std::mt19937 g(2026);
    std::uniform_real_distribution<double> ud(-M_PI, M_PI);
    std::normal_distribution<double> nd(0.0, 1.0);

    std::puts("== retreat undoes advance ==");
    {
        double worst = 0;
        for (int k = 0; k < 20000; ++k) {
            Spinor<double> B{nd(g), nd(g), nd(g), nd(g)};
            normalize(B);
            const double a = ud(g), b = ud(g);
            const HalfRot<double> d{std::cos(a / 2), std::sin(a / 2)};
            const HalfRot<double> v{std::cos(b / 2), std::sin(b / 2)};
            const Spinor<double> r = retreat(advance(B, d, v), d, v);
            worst = std::max({worst, std::fabs(r.a - B.a), std::fabs(r.x - B.x),
                              std::fabs(r.y - B.y), std::fabs(r.z - B.z)});
        }
        std::snprintf(buf, sizeof buf, "max error %.2e", worst);
        check(worst < 1e-12, "a single-axis rotor inverts by negating its sine",
              buf);
    }

    std::puts("\n== both directions from one state per boundary ==");
    {
        const std::size_t n = 301, stride = 30;
        ICChain<double> ic;
        ic.resize(n);
        for (std::size_t i = 1; i < n; ++i) {
            ic.bond[i] = 1.3 + 0.2 * ((i % 7) / 7.0);
            ic.val[i] = i >= 2 ? 0.5 + 1.0 * ((i % 5) / 5.0) : 0.0;
            ic.dih[i] = i >= 3 ? ud(g) : 0.0;
        }
        ICPrepared<double> p;
        prepare(ic, p);
        std::vector<double> x(n), y(n), z(n);
        build_fwd(p, 0, n, 0.0, 0.0, 0.0, identity<double>(), x.data(), y.data(),
                  z.data());

        double wf = 0, wb = 0;
        double sx = 0, sy = 0, sz = 0;
        Spinor<double> SB = identity<double>();
        for (std::size_t s = 0; s + 1 < n; s += stride) {
            const std::size_t e = std::min(s + stride, n - 1);
            std::vector<double> fx(e - s + 1), fy(e - s + 1), fz(e - s + 1);
            build_fwd(p, s, e + 1, sx, sy, sz, SB, fx.data(), fy.data(), fz.data());
            for (std::size_t k = 0; k <= e - s; ++k)
                wf = std::max(wf, std::fabs(fx[k] - x[s + k]));

            double ex = sx, ey = sy, ez = sz;
            const Spinor<double> EB = advance_state(p, s, e, SB, ex, ey, ez);
            std::vector<double> bx(e - s), by(e - s), bz(e - s);
            build_bwd(p, s, e, ex, ey, ez, EB, bx.data(), by.data(), bz.data());
            for (std::size_t k = 0; k < e - s; ++k)
                wb = std::max(wb, std::fabs(bx[k] - x[s + k]));
            sx = ex; sy = ey; sz = ez; SB = EB;
        }
        std::snprintf(buf, sizeof buf, "forward %.2e A", wf);
        check(wf == 0.0, "forward from (x0,B0) reproduces the chain", buf);
        std::snprintf(buf, sizeof buf, "backward %.2e A", wb);
        check(wb < 1e-10, "backward from the NEXT boundary's state too", buf);
    }

    std::puts("\n== packing a spinor into 3 degrees of freedom ==");
    {
        // 31 A is the p99 span of a 10-residue block, so that is the lever
        // arm an anchor's rotation error gets multiplied by.
        constexpr double kLever = 31.0;
        for (unsigned bits : {16u, 19u}) {
            double worst = 0;
            for (int k = 0; k < 40000; ++k) {
                Spinor<double> s{nd(g), nd(g), nd(g), nd(g)};
                normalize(s);
                const Spinor<double> r = unpack_spinor(pack_spinor(s, bits), bits);
                double d = std::fabs(s.a * r.a + s.x * r.x + s.y * r.y + s.z * r.z);
                if (d > 1) d = 1;
                worst = std::max(worst, 2 * std::acos(d));
            }
            std::snprintf(buf, sizeof buf, "%u bits: %.2e rad, %.2e A at %.0f A",
                          bits, worst, worst * kLever, kLever);
            if (bits >= 19)
                check(worst * kLever < 5e-4, "19 bits stays inside half a grid unit", buf);
            else
                std::printf("      %-52s %s\n", "(16 bits, for reference)", buf);
        }
        // The dropped component is the largest, so it is never near zero.
        double smallest = 1.0;
        for (int k = 0; k < 40000; ++k) {
            Spinor<double> s{nd(g), nd(g), nd(g), nd(g)};
            normalize(s);
            const auto p = pack_spinor(s, 19u);
            const double v[4] = {s.a, s.x, s.y, s.z};
            smallest = std::min(smallest, std::fabs(v[p.largest]));
        }
        std::snprintf(buf, sizeof buf, "smallest dropped component %.4f (>= 0.5)",
                      smallest);
        check(smallest >= 0.49, "dropping the largest keeps it conditioned", buf);
    }

    std::printf("\nanchor: position 3x20 + spinor (2 + 3x19) = %d bits, "
                "against %d for three atoms\n", 3 * 20 + 2 + 3 * 19, 9 * 21);
    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
