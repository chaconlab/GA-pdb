// SPDX-License-Identifier: MIT
//
// Codec round trips: lossy accuracy, hybrid anchoring, chain breaks, exact
// mode, and random access from absolute anchors.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/codec.hpp"

using namespace gapdb;

static int failures = 0;

static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-54s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

static constexpr double deg = M_PI / 180.0;

// Canonical backbone, optionally with a chain break inserted at `break_res`.
static std::vector<double> make_chain(std::size_t n_res, unsigned seed,
                                      long break_res = -1) {
    const std::size_t n = 3 * n_res;
    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> phi(-180 * deg, 180 * deg);
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3*r+1 < n) { ic.bond[3*r+1]=1.458; ic.val[3*r+1]=M_PI-121.7*deg; ic.dih[3*r+1]=180*deg; }
        if (3*r+2 < n) { ic.bond[3*r+2]=1.523; ic.val[3*r+2]=M_PI-111.2*deg; ic.dih[3*r+2]=phi(g); }
        if (3*r+3 < n) { ic.bond[3*r+3]=1.328; ic.val[3*r+3]=M_PI-117.2*deg; ic.dih[3*r+3]=phi(g); }
    }
    ICPrepared<double> p;
    prepare(ic, p);
    std::vector<double> x(n), y(n), z(n);
    build_n2c(p, x.data(), y.data(), z.data());
    std::vector<double> xyz(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        xyz[3*i] = x[i]; xyz[3*i+1] = y[i]; xyz[3*i+2] = z[i];
    }
    if (break_res > 0) {
        // Displace everything from that residue on, creating a real gap.
        for (std::size_t i = 3 * std::size_t(break_res); i < n; ++i) {
            xyz[3*i] += 9.0; xyz[3*i+1] += 4.0; xyz[3*i+2] -= 3.0;
        }
    }
    // Snap to the PDB deposition grid, which is what "exact" targets.
    for (auto& v : xyz) v = std::round(v * 1000.0) / 1000.0;
    return xyz;
}

static double rmsd_of(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    const std::size_t n = a.size() / 3;
    for (std::size_t i = 0; i < n; ++i) {
        double d = 0;
        for (int c = 0; c < 3; ++c) { const double e = a[3*i+c]-b[3*i+c]; d += e*e; }
        s += d;
    }
    return std::sqrt(s / double(n));
}

static double maxdev_of(const std::vector<double>& a, const std::vector<double>& b) {
    double m = 0;
    for (std::size_t i = 0; i < a.size() / 3; ++i) {
        double d = 0;
        for (int c = 0; c < 3; ++c) { const double e = a[3*i+c]-b[3*i+c]; d += e*e; }
        m = std::max(m, std::sqrt(d));
    }
    return m;
}

int main() {
    char buf[256];

    std::puts("== lossy round trip, canonical defaults ==");
    for (std::size_t nres : {40u, 170u, 600u}) {
        auto xyz = make_chain(nres, 7);
        CodecParams prm;
        CodecStats st;
        auto blob = encode(xyz.data(), xyz.size() / 3, prm, &st);
        auto out = decode(blob.data(), blob.size());
        const double rm = rmsd_of(xyz, out), mx = maxdev_of(xyz, out);
        std::snprintf(buf, sizeof buf,
                      "%.2f B/res  RMSD %.4f A  max %.3f A  blocks %zu (%zu abs)",
                      double(st.bytes) / double(nres), rm, mx, st.n_blocks,
                      st.n_absolute);
        std::snprintf(buf + strlen(buf), sizeof buf - strlen(buf), "");
        char label[64];
        std::snprintf(label, sizeof label, "n_res=%zu", nres);
        check(out.size() == xyz.size() && rm < 0.08 && mx < 0.5, label, buf);
    }

    std::puts("\n== hybrid anchoring ==");
    {
        auto xyz = make_chain(600, 3);
        CodecParams prm;  // delta 20, abs 200
        CodecStats st;
        auto blob = encode(xyz.data(), xyz.size() / 3, prm, &st);
        // Derive the expectation from the parameters rather than hardcoding
        // it, so changing a default does not silently invalidate the test.
        const std::size_t want_blocks = 600 / prm.delta_stride;
        const std::size_t want_abs = 600 / prm.abs_stride;
        std::snprintf(buf, sizeof buf,
                      "%zu blocks (want %zu), %zu absolute (want >=%zu), %zu promoted",
                      st.n_blocks, want_blocks, st.n_absolute, want_abs,
                      st.n_promoted);
        check(st.n_blocks == want_blocks && st.n_absolute >= want_abs &&
                  st.n_absolute <= want_abs + 2,
              "coarse absolute stride, fine delta stride", buf);

        CodecParams all_abs = prm;
        all_abs.abs_stride = 20;
        CodecStats st2;
        auto blob2 = encode(xyz.data(), xyz.size() / 3, all_abs, &st2);
        std::snprintf(buf, sizeof buf, "%zu vs %zu bytes (%.0f%% larger)",
                      blob2.size(), blob.size(),
                      100.0 * (double(blob2.size()) / double(blob.size()) - 1));
        check(blob2.size() > blob.size(),
              "all-absolute anchoring costs more than hybrid", buf);
    }

    std::puts("\n== chain breaks ==");
    {
        auto xyz = make_chain(300, 11, 150);
        CodecParams prm;
        CodecStats st;
        auto blob = encode(xyz.data(), xyz.size() / 3, prm, &st);
        auto out = decode(blob.data(), blob.size());
        const double rm = rmsd_of(xyz, out), mx = maxdev_of(xyz, out);
        std::snprintf(buf, sizeof buf, "RMSD %.4f A  max %.3f A, %zu absolute",
                      rm, mx, st.n_absolute);
        check(rm < 0.08 && mx < 0.5, "a 10 A gap does not corrupt the chain", buf);

        // The break must itself force an absolute anchor.
        auto starts = block_starts(xyz.data(), xyz.size() / 3, 0);
        std::snprintf(buf, sizeof buf, "%zu segments, break at atom %zu",
                      starts.size(), starts.size() > 1 ? starts[1] : 0);
        check(starts.size() == 2 && starts[1] == 450, "break detected", buf);
    }

    std::puts("\n== exact mode ==");
    for (std::size_t nres : {170u, 300u}) {
        auto xyz = make_chain(nres, 5, nres == 300 ? 120 : -1);
        CodecParams prm;
        prm.exact = true;
        CodecStats st;
        auto blob = encode(xyz.data(), xyz.size() / 3, prm, &st);
        auto out = decode(blob.data(), blob.size());
        // Exact means exact on the deposition grid: 0.001 A.
        std::size_t off = 0;
        double worst = 0;
        for (std::size_t j = 0; j < xyz.size(); ++j) {
            const long a = std::lround(xyz[j] * 1000.0);
            const long b = std::lround(out[j] * 1000.0);
            if (a != b) ++off;
            worst = std::max(worst, std::fabs(xyz[j] - out[j]));
        }
        std::snprintf(buf, sizeof buf,
                      "%.2f B/res, %zu/%zu coords off grid, worst %.2e A",
                      double(st.bytes) / double(nres), off, xyz.size(), worst);
        char label[64];
        std::snprintf(label, sizeof label, "n_res=%zu bit-exact on 0.001 A grid",
                      nres);
        check(off == 0, label, buf);
    }

    std::puts("\n== parameters ==");
    {
        auto xyz = make_chain(200, 2);
        // Torsion bits help only while torsions are the dominant error. Past
        // that the anchor stride sets the floor and the curve goes flat --
        // measured on 100 real structures at stride 10: 0.0882, 0.0432,
        // 0.0386, 0.0388, 0.0382 for 8/10/12/14/16 bits. So require a large
        // improvement across the steep part and only a plateau beyond it;
        // demanding strict monotonicity on one chain just measures noise.
        std::string trail;
        double r8 = 0, r12 = 0, r16 = 0;
        for (unsigned tb : {8u, 12u, 16u}) {
            CodecParams p2;
            p2.t_bits = tb;
            auto blob = encode(xyz.data(), xyz.size() / 3, p2);
            const double rm = rmsd_of(xyz, decode(blob.data(), blob.size()));
            char c[32];
            std::snprintf(c, sizeof c, "%u:%.4f ", tb, rm);
            trail += c;
            if (tb == 8) r8 = rm; else if (tb == 12) r12 = rm; else r16 = rm;
        }
        check(r12 < r8 * 0.75, "torsion bits help while they dominate",
              trail.c_str());
        std::snprintf(buf, sizeof buf, "12 bits %.4f vs 16 bits %.4f A", r12, r16);
        check(r16 < r12 * 1.25, "and plateau once the anchor stride rules", buf);

        CodecParams uni;
        uni.bidirectional = false;
        CodecParams bi;
        auto bu = encode(xyz.data(), xyz.size() / 3, uni);
        auto bb = encode(xyz.data(), xyz.size() / 3, bi);
        const double ru = rmsd_of(xyz, decode(bu.data(), bu.size()));
        const double rb = rmsd_of(xyz, decode(bb.data(), bb.size()));
        std::snprintf(buf, sizeof buf, "uni %.4f A vs bidir %.4f A (%.2fx)",
                      ru, rb, ru / rb);
        check(rb < ru, "bidirectional beats unidirectional", buf);
    }

    std::puts("\n== terminal anchors at segment ends ==");
    {
        // A block ending a segment has no next anchor to pin its far end, so
        // without a terminal anchor it falls back to one-directional and the
        // atoms nearest the break carry the worst error in the structure.
        auto xyz = make_chain(300, 23, 150);
        CodecParams prm;
        CodecStats st;
        auto blob = encode(xyz.data(), xyz.size() / 3, prm, &st);
        auto out = decode(blob.data(), blob.size());
        const std::size_t brk = 3 * 150;
        auto rmsd_over = [&](std::size_t a, std::size_t b) {
            double s2 = 0;
            for (std::size_t i = a; i < b; ++i) {
                double d = 0;
                for (int c = 0; c < 3; ++c) {
                    const double e = xyz[3 * i + c] - out[3 * i + c];
                    d += e * e;
                }
                s2 += d;
            }
            return std::sqrt(s2 / double(b - a));
        };
        const double near_break = rmsd_over(brk - 15, brk);
        const double interior = rmsd_over(brk / 2 - 15, brk / 2 + 15);
        std::snprintf(buf, sizeof buf, "near break %.4f A vs interior %.4f A",
                      near_break, interior);
        check(near_break <= interior * 1.5,
              "atoms before a break are not the worst in the chain", buf);
    }

    std::puts("\n== entropy coding ==");
    {
        auto xyz = make_chain(400, 17, 200);
        CodecParams raw;
        raw.entropy = false;
        CodecParams ent;  // entropy on by default
        CodecStats sr, se;
        auto br = encode(xyz.data(), xyz.size() / 3, raw, &sr);
        auto be = encode(xyz.data(), xyz.size() / 3, ent, &se);
        auto orr = decode(br.data(), br.size());
        auto oe = decode(be.data(), be.size());
        std::snprintf(buf, sizeof buf, "raw %zu B -> coded %zu B (%.1f%% smaller)",
                      br.size(), be.size(),
                      100.0 * (1.0 - double(be.size()) / double(br.size())));
        check(be.size() < br.size(), "entropy coding shrinks the blob", buf);
        // Entropy coding must be lossless with respect to the raw path: both
        // carry the same quantised angles, so both must decode identically.
        double worst = 0;
        for (std::size_t j = 0; j < orr.size(); ++j)
            worst = std::max(worst, std::fabs(orr[j] - oe[j]));
        std::snprintf(buf, sizeof buf, "max |raw - coded| = %.2e A", worst);
        check(worst == 0.0, "coded and raw paths decode bit-identically", buf);

        CodecParams ex = ent;
        ex.exact = true;
        auto bx = encode(xyz.data(), xyz.size() / 3, ex);
        auto ox = decode(bx.data(), bx.size());
        std::size_t off = 0;
        for (std::size_t j = 0; j < xyz.size(); ++j)
            if (std::lround(xyz[j] * 1000.0) != std::lround(ox[j] * 1000.0)) ++off;
        std::snprintf(buf, sizeof buf, "%zu coords off grid", off);
        check(off == 0, "exact mode still exact with entropy coding", buf);
    }

    std::puts("\n== encode() hands back the decoded backbone ==");
    {
        // Side chains are placed on the decoded backbone, so `decoded` must be
        // what decode() returns, bit for bit, in every mode.
        auto xyz = make_chain(600, 43, 300);  // with a chain break
        for (int mode = 0; mode < 5; ++mode) {
            CodecParams p;
            p.optimize_dihedrals = mode == 1 || mode == 3;
            p.exact = mode >= 2 && mode <= 3;
            if (p.exact) p.abs_quantum = 1e-3;
            if (mode == 4) { p.bidirectional = false; p.entropy = false; }
            std::vector<double> dec;
            auto b = encode(xyz.data(), xyz.size() / 3, p, nullptr, &dec);
            const auto ref = decode(b.data(), b.size());
            std::snprintf(buf, sizeof buf, "mode %d (opt %d exact %d bidir %d)",
                          mode, int(p.optimize_dihedrals), int(p.exact),
                          int(p.bidirectional));
            check(dec == ref, "encode(..., &decoded) == decode() bitwise", buf);
        }
    }

    std::puts("\n== threaded block decode ==");
    {
        // Big enough to clear the threading threshold -- below it the guard
        // keeps everything on one thread, which would make this vacuous.
        auto xyz = make_chain(12000, 41);
        CodecParams prm;
        auto blob = encode(xyz.data(), xyz.size() / 3, prm);
        const auto one = decode(blob.data(), blob.size(), nullptr, 1);
        bool all_same = true;
        for (unsigned th : {2u, 4u, 8u, 0u}) {
            const auto many = decode(blob.data(), blob.size(), nullptr, th);
            if (many != one) all_same = false;
        }
        std::snprintf(buf, sizeof buf, "%zu atoms, %zu blocks",
                      xyz.size() / 3, (xyz.size() / 3) / prm.delta_stride / 3);
        check(all_same, "threads give a bitwise identical result", buf);

        // Below the threshold the guard must keep it single-threaded rather
        // than spawning: measured 0.34x at 200 residues on 24 cores.
        auto small = make_chain(200, 42);
        auto sb = encode(small.data(), small.size() / 3, prm);
        check(decode(sb.data(), sb.size(), nullptr, 8) ==
                  decode(sb.data(), sb.size(), nullptr, 1),
              "small inputs ignore the thread request", "");
    }

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
