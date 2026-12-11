// SPDX-License-Identifier: MIT
//
// C-alpha trace codec (encode_ca): lossy accuracy at the tuned stride-30
// defaults, the encoder's decoded copy, cis peptides, chain breaks down to
// one- and two-residue fragments, folded block tails, exact mode on 0.001 and
// 0.00001 A grids, raw (unentropy-coded) streams, and that backbone blobs are
// untouched by it.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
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

// An N/CA/C backbone with random phi/psi (omega trans unless listed in
// `cis`), snapped to `grid`.
static std::vector<double> make_backbone(std::size_t n_res, unsigned seed,
                                         const std::vector<std::size_t>& cis = {},
                                         double grid = 1e-3) {
    const std::size_t n = 3 * n_res;
    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(seed);
    // Mostly helix and strand, as real chains are.
    std::uniform_real_distribution<double> u(0.0, 1.0), jit(-12 * deg, 12 * deg);
    double phi = -60 * deg, psi = -45 * deg;
    for (std::size_t r = 0; r < n_res; ++r) {
        if (r % 8 == 0) {
            const double x = u(g);
            if (x < 0.45) { phi = -63 * deg; psi = -42 * deg; }
            else if (x < 0.85) { phi = -120 * deg; psi = 130 * deg; }
            else { phi = (u(g) * 360 - 180) * deg; psi = (u(g) * 360 - 180) * deg; }
        }
        const bool is_cis = std::find(cis.begin(), cis.end(), r) != cis.end();
        if (3*r+1 < n) { ic.bond[3*r+1]=1.458; ic.val[3*r+1]=M_PI-121.7*deg;
                         ic.dih[3*r+1]=is_cis ? 0.0 : 180*deg; }
        if (3*r+2 < n) { ic.bond[3*r+2]=1.523; ic.val[3*r+2]=M_PI-111.2*deg; ic.dih[3*r+2]=phi+jit(g); }
        if (3*r+3 < n) { ic.bond[3*r+3]=1.328; ic.val[3*r+3]=M_PI-117.2*deg; ic.dih[3*r+3]=psi+jit(g); }
    }
    ICPrepared<double> p;
    prepare(ic, p);
    std::vector<double> x(n), y(n), z(n);
    build_n2c(p, x.data(), y.data(), z.data());
    std::vector<double> xyz(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        xyz[3*i] = x[i]; xyz[3*i+1] = y[i]; xyz[3*i+2] = z[i];
    }
    // What a parser reads from the file's text: the double nearest k * grid,
    // i.e. k / (1/grid) -- not round(v / grid) * grid, which can be an ulp off.
    const double inv = std::round(1.0 / grid);
    for (auto& v : xyz) v = double(std::llround(v * inv)) / inv;
    return xyz;
}

static std::vector<double> ca_of(const std::vector<double>& bb) {
    std::vector<double> ca(bb.size() / 3);
    for (std::size_t r = 0; r < ca.size() / 3; ++r)
        for (int c = 0; c < 3; ++c) ca[3*r+c] = bb[3*(3*r+1)+c];
    return ca;
}

static std::vector<double> make_ca(std::size_t n_res, unsigned seed,
                                   const std::vector<std::size_t>& cis = {},
                                   double grid = 1e-3) {
    return ca_of(make_backbone(n_res, seed, cis, grid));
}

// Keep only residues [a, b) of each listed range: what a deposited entry with
// missing residues looks like.
static std::vector<double> keep_ranges(const std::vector<double>& ca,
                                       const std::vector<std::pair<std::size_t, std::size_t>>& rs) {
    std::vector<double> out;
    for (auto [a, b] : rs)
        out.insert(out.end(), ca.begin() + 3 * a, ca.begin() + 3 * b);
    return out;
}

static double rmsd_of(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size() / 3; ++i)
        for (int c = 0; c < 3; ++c) { const double e = a[3*i+c]-b[3*i+c]; s += e*e; }
    return std::sqrt(s / double(a.size() / 3));
}

static double maxdev_of(const std::vector<double>& a, const std::vector<double>& b,
                        std::size_t from = 0, std::size_t to = ~std::size_t(0)) {
    double m = 0;
    to = std::min(to, a.size() / 3);
    for (std::size_t i = from; i < to; ++i) {
        double d = 0;
        for (int c = 0; c < 3; ++c) { const double e = a[3*i+c]-b[3*i+c]; d += e*e; }
        m = std::max(m, std::sqrt(d));
    }
    return m;
}

// Coordinates whose bits differ (-0.0 against +0.0 included).
static std::size_t not_identical(const std::vector<double>& a,
                                 const std::vector<double>& b) {
    std::size_t bad = a.size() == b.size() ? 0 : 1;
    for (std::size_t j = 0; j < std::min(a.size(), b.size()); ++j)
        if (std::memcmp(&a[j], &b[j], sizeof(double)) != 0) ++bad;
    return bad;
}

static std::size_t off_grid(const std::vector<double>& a, const std::vector<double>& b,
                            double grid) {
    std::size_t bad = 0;
    for (std::size_t j = 0; j < a.size(); ++j)
        if (std::llround(a[j] / grid) != std::llround(b[j] / grid)) ++bad;
    return bad;
}

// Encode, decode, and check the encoder's decoded copy is the decoder's.
static std::vector<double> roundtrip(const std::vector<double>& ca,
                                     const CodecParams& prm, CodecStats* st,
                                     bool* same) {
    std::vector<double> dec;
    auto blob = encode_ca(ca.data(), ca.size() / 3, prm, st, &dec);
    auto out = decode(blob.data(), blob.size());
    *same = (out == dec) && is_ca_blob(blob.data(), blob.size());
    return out;
}

int main() {
    char buf[256], label[96];

    std::puts("== lossy round trip, tuned defaults (stride 30) ==");
    for (std::size_t nres : {3u, 4u, 9u, 40u, 61u, 67u, 170u, 600u}) {
        auto ca = make_ca(nres, 7);
        for (bool opt : {false, true}) {
            CodecParams prm = ca_params();
            prm.optimize_dihedrals = opt;
            CodecStats st;
            bool same = false;
            auto out = roundtrip(ca, prm, &st, &same);
            const double rm = rmsd_of(ca, out), mx = maxdev_of(ca, out);
            std::snprintf(buf, sizeof buf, "%.2f B/res  RMSD %.4f  max %.3f A  %zu blocks",
                          double(st.bytes) / double(nres), rm, mx, st.n_blocks);
            std::snprintf(label, sizeof label, "n_res=%zu%s", nres, opt ? " opt" : "");
            check(same && out.size() == ca.size() && rm < 0.05 && mx < 0.25, label, buf);
        }
    }

    std::puts("\n== refinement lowers the error at the same size ==");
    {
        auto ca = make_ca(400, 11);
        CodecParams a = ca_params(), b = ca_params();
        b.optimize_dihedrals = true;
        CodecStats sa, sb;
        bool s1, s2;
        auto oa = roundtrip(ca, a, &sa, &s1), ob = roundtrip(ca, b, &sb, &s2);
        std::snprintf(buf, sizeof buf, "%.4f -> %.4f A, %zu -> %zu bytes",
                      rmsd_of(ca, oa), rmsd_of(ca, ob), sa.bytes, sb.bytes);
        check(s1 && s2 && rmsd_of(ca, ob) < rmsd_of(ca, oa) &&
                  sb.bytes <= sa.bytes + sa.bytes / 50,
              "optimize_dihedrals", buf);
    }

    std::puts("\n== cis peptides (CA-CA ~2.9 A) ==");
    {
        auto ca = make_ca(200, 5, {20, 21, 95, 150});
        double dmin = 9;
        for (std::size_t r = 1; r < ca.size() / 3; ++r) {
            double d = 0;
            for (int c = 0; c < 3; ++c) { const double e = ca[3*r+c]-ca[3*r-3+c]; d += e*e; }
            dmin = std::min(dmin, std::sqrt(d));
        }
        CodecStats st;
        bool same;
        auto out = roundtrip(ca, ca_params(), &st, &same);
        std::snprintf(buf, sizeof buf, "min CA-CA %.2f A, RMSD %.4f max %.3f, %zu blocks",
                      dmin, rmsd_of(ca, out), maxdev_of(ca, out), st.n_blocks);
        check(same && dmin < 3.1 && st.n_blocks == 7 && maxdev_of(ca, out) < 0.25,
              "cis bonds stay in the chain, not breaks", buf);
    }

    std::puts("\n== chain breaks and tiny fragments ==");
    {
        // 0-40 | gap | 45 (one residue) | gap | 50-52 (two) | gap | 60-133 | gap | 140-142
        auto full = make_ca(160, 9);
        auto ca = keep_ranges(full, {{0, 40}, {45, 46}, {50, 52}, {60, 133}, {140, 142}});
        const auto segs = block_starts(ca.data(), ca.size() / 3, 0, detail::kCAGeom);
        for (CodecParams prm : {ca_params(), ca_compact_params()}) {
            CodecStats st;
            bool same;
            auto out = roundtrip(ca, prm, &st, &same);
            // Fragments are stored as absolute anchors on the 0.001 grid.
            const double frag = std::max({maxdev_of(ca, out, 40, 43),
                                          maxdev_of(ca, out, 116, 118)});
            std::snprintf(buf, sizeof buf,
                          "%zu segments, %zu blocks (%zu abs), max %.3f, fragments %.4f A",
                          segs.size(), st.n_blocks, st.n_absolute, maxdev_of(ca, out), frag);
            check(same && segs.size() == 5 && out.size() == ca.size() &&
                      maxdev_of(ca, out) < 0.3 && frag < 0.001,
                  prm.t_bits == 12 ? "breaks, default" : "breaks, compact", buf);
        }
    }

    std::puts("\n== block tails are folded, never shorter than 8 ==");
    for (std::size_t nres : {31u, 37u, 38u, 61u, 95u}) {
        auto ca = make_ca(nres, 21);
        const auto st = block_starts(ca.data(), nres, 30, detail::kCAGeom);
        std::size_t shortest = nres;
        for (std::size_t k = 0; k < st.size(); ++k)
            shortest = std::min(shortest, ((k + 1 < st.size()) ? st[k + 1] : nres) - st[k]);
        CodecStats cs;
        bool same;
        auto out = roundtrip(ca, ca_params(), &cs, &same);
        std::snprintf(buf, sizeof buf, "%zu blocks, shortest %zu, max %.3f A",
                      st.size(), shortest, maxdev_of(ca, out));
        std::snprintf(label, sizeof label, "n_res=%zu", nres);
        check(same && shortest >= std::min<std::size_t>(8, nres) &&
                  maxdev_of(ca, out) < 0.25,
              label, buf);
    }

    std::puts("\n== exact mode: the input's own doubles, bit for bit ==");
    for (double grid : {1e-3, 1e-5}) {
        auto full = make_ca(300, 13, {77}, grid);
        auto ca = keep_ranges(full, {{0, 120}, {124, 125}, {130, 300}});
        // A file's "-0.000" parses as -0.0, and a few "0.000" as +0.0.
        ca[3 * 10 + 1] = -0.0;
        ca[3 * 120 + 2] = -0.0;  // the lone fragment
        ca[3 * 200] = 0.0;
        for (bool opt : {false, true}) {
            CodecParams prm = ca_compact_params();
            prm.exact = true;
            prm.abs_quantum = grid;
            prm.optimize_dihedrals = opt;
            CodecStats st;
            bool same;
            auto out = roundtrip(ca, prm, &st, &same);
            const std::size_t bad = off_grid(ca, out, grid);
            const std::size_t diff = not_identical(ca, out);
            std::snprintf(buf, sizeof buf,
                          "%.2f B/res, %zu off-grid, %zu not bit-identical, max %.2g A",
                          double(st.bytes) / double(ca.size() / 3), bad, diff,
                          maxdev_of(ca, out));
            std::snprintf(label, sizeof label, "grid %g%s", grid, opt ? " opt" : "");
            check(same && bad == 0 && diff == 0 && maxdev_of(ca, out) == 0.0 &&
                      std::signbit(out[3 * 10 + 1]) && std::signbit(out[3 * 120 + 2]) &&
                      !std::signbit(out[3 * 200]),
                  label, buf);
        }
    }

    std::puts("\n== raw streams and a single bond mean ==");
    {
        auto ca = make_ca(150, 17);
        CodecParams coded = ca_params(), raw = ca_params();
        raw.entropy = false;
        CodecStats sc, sr;
        bool s1, s2;
        auto oc = roundtrip(ca, coded, &sc, &s1), orw = roundtrip(ca, raw, &sr, &s2);
        std::snprintf(buf, sizeof buf, "coded %zu B, raw %zu B", sc.bytes, sr.bytes);
        check(s1 && s2 && oc == orw && sc.bytes < sr.bytes,
              "entropy=false decodes to the same chain", buf);

        CodecParams mean = ca_params();
        mean.b_bits = 0;  // all-trans chain: one mean bond is enough
        CodecStats sm;
        bool s3;
        auto om = roundtrip(ca, mean, &sm, &s3);
        std::snprintf(buf, sizeof buf, "%zu B, RMSD %.4f max %.3f A", sm.bytes,
                      rmsd_of(ca, om), maxdev_of(ca, om));
        check(s3 && sm.bytes < sc.bytes && maxdev_of(ca, om) < 0.3, "b_bits=0", buf);
    }

    std::puts("\n== backbone exact mode keeps -0.0 too ==");
    {
        auto bb = make_backbone(150, 4);
        bb[3 * 100 + 1] = -0.0;  // an N or C at y = -0.000
        bb[3 * 7] = -0.0;
        CodecParams prm;
        prm.exact = true;
        std::vector<double> dec;
        auto blob = encode(bb.data(), bb.size() / 3, prm, nullptr, &dec);
        auto out = decode(blob.data(), blob.size());
        std::snprintf(buf, sizeof buf, "%zu not bit-identical", not_identical(bb, out));
        check(out == dec && not_identical(bb, out) == 0 && not_identical(dec, out) == 0,
              "N/CA/C exact, two -0.0 coordinates", buf);

        // No -0.0 in the input: the flag stays clear and the blob is as before.
        auto clean = make_backbone(150, 4);
        auto b2 = encode(clean.data(), clean.size() / 3, prm);
        check(((b2[9] >> 2) & 1u) == 0 && not_identical(clean, decode(b2.data(), b2.size())) == 0,
              "no -0.0: no list, still bit-identical");
    }

    std::puts("\n== backbone blobs are not CA blobs ==");
    {
        auto bb = make_backbone(120, 3);
        CodecParams prm;
        auto blob = encode(bb.data(), bb.size() / 3, prm);
        auto out = decode(blob.data(), blob.size());
        check(!is_ca_blob(blob.data(), blob.size()) && out.size() == bb.size() &&
                  maxdev_of(bb, out) < 0.5,
              "N/CA/C blob decodes as before");

        auto ca = ca_of(bb);
        auto cblob = encode_ca(ca.data(), ca.size() / 3);
        bool threw = false;
        try {
            auto cut = cblob;
            cut.resize(cut.size() / 2);
            (void)decode(cut.data(), cut.size());
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "truncated CA blob is rejected");
    }

    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "all passed",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
