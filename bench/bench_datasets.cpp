// SPDX-License-Identifier: MIT
//
// Benchmark GA-pdb (backbone + side chains + B-factors, lossy and exact,
// open-loop and second-pass dihedral optimisation) on a directory of .cif.gz
// structures using the C++ gemmi I/O layer (gapdb::io).
//
// Usage: ./build/bench_datasets [-jN] [-tN] data/pdb_continuous100 [data/pdb_broken50 ...]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "gapdb/bfactor.hpp"
#include "gapdb/codec.hpp"
#include "gapdb/io.hpp"
#include "gapdb/sidechain.hpp"

using namespace gapdb;

static unsigned g_jobs = 1;        // -jN: structures compressed in parallel
static unsigned g_sc_threads = 1;  // -tN: threads inside one side-chain encode

// Run fn(0..n-1) on `jobs` threads (dynamic scheduling; jobs<=1 runs inline).
template <class F>
static void parallel_for(std::size_t n, unsigned jobs, F&& fn) {
    if (jobs <= 1 || n <= 1) {
        for (std::size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<std::size_t> next{0};
    auto worker = [&] {
        for (std::size_t i; (i = next.fetch_add(1)) < n;) fn(i);
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < std::min<std::size_t>(jobs, n); ++t)
        pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

// Infer the deposition grid (0.001, 0.0001, or 0.00001 A) from coordinates.
static double infer_grid_cpp(const std::vector<double>& xyz) {
    for (double g : {1e-3, 1e-4, 1e-5}) {
        const double inv = 1.0 / g;
        bool ok = true;
        for (double v : xyz) {
            if (std::fabs(v - std::round(v * inv) / inv) > 1e-6) {
                ok = false;
                break;
            }
        }
        if (ok) return g;
    }
    return 1e-3;
}

// Exact rows: on the grid is not enough, the decoded doubles must be the
// input's own (bitwise, so -0.0 against +0.0 counts).
static const char* exact_tag(bool exact, std::size_t off_grid, std::size_t not_bits) {
    if (!exact) return "";
    if (off_grid) return " [OFF-GRID!]";
    return not_bits ? " [NOT BIT-IDENTICAL!]" : " [bit-identical]";
}

static void run_mode(const std::vector<Structure>& corpus, const char* label,
                     unsigned stride, bool opt_dih, bool opt_sc, bool exact,
                     unsigned t_bits = 11, unsigned v_bits = 10,
                     unsigned chi_bits = 9, unsigned angle_bits = 6,
                     bool bb_only = false) {
    std::size_t n_res = 0, bb_bytes = 0, sc_bytes = 0, bf_bytes = 0;
    double bb_s2 = 0.0, sc_s2 = 0.0, bb_worst = 0.0, sc_worst = 0.0;
    std::size_t bb_cnt = 0, sc_cnt = 0, off_grid = 0, not_bits = 0;
    double t_comp = 0.0, t_decomp = 0.0;

    // Phase C (compress) and phase D (decompress) run over the whole corpus.
    // Each structure is independent, so with -jN they are spread over N
    // threads; the optimiser itself stays exact and sequential along a chain
    // (a block's start anchor depends on the previous block's final
    // dihedrals), so structure-level parallelism is where the scaling is.
    // Timings are wall-clock per phase: with -j1 that is the single-thread
    // figure the README reports.
    struct Item {
        CodecParams prm;
        std::vector<std::uint8_t> bb_blob, sc_blob, bf_blob;
        std::vector<double> bb_dec;
        SideChains sc_dec;
    };
    std::vector<Item> items(corpus.size());
    using clk = std::chrono::steady_clock;

    const auto tc0 = clk::now();
    parallel_for(corpus.size(), g_jobs, [&](std::size_t si) {
        const auto& st = corpus[si];
        Item& it = items[si];
        CodecParams& prm = it.prm;
        prm.delta_stride = stride;
        prm.t_bits = t_bits;
        prm.v_bits = v_bits;
        prm.optimize_dihedrals = opt_dih;
        prm.exact = exact;
        if (exact) prm.abs_quantum = infer_grid_cpp(st.backbone);

        std::vector<double> b_ca(st.n_res());
        for (std::size_t r = 0; r < st.n_res(); ++r)
            b_ca[r] = st.b_backbone[3 * r + 1];  // CA B-factor / pLDDT

        // Side chains are placed on the backbone the decoder will produce;
        // encode() hands it back directly instead of a second decode().
        std::vector<double> bb_for_sc;
        it.bb_blob = encode(st.backbone.data(), st.n_atoms(), prm, nullptr,
                            bb_only ? nullptr : &bb_for_sc);
        if (bb_only) return;  // backbone-only row: no side chains, no B-factors
        it.sc_blob = encode_sidechains(
            st.backbone.data(), st.sidechains, chi_bits, nullptr, angle_bits, 0,
            exact, prm.abs_quantum, bb_for_sc.data(), opt_sc, g_sc_threads);
        it.bf_blob = encode_bfactors(b_ca.data(), b_ca.size(), 0.1);
    });
    t_comp = std::chrono::duration<double>(clk::now() - tc0).count();

    const auto td0 = clk::now();
    parallel_for(corpus.size(), g_jobs, [&](std::size_t si) {
        Item& it = items[si];
        it.bb_dec = decode(it.bb_blob.data(), it.bb_blob.size());
        if (bb_only) return;
        it.sc_dec = decode_sidechains(it.sc_blob.data(), it.sc_blob.size(),
                                      it.bb_dec.data());
        const auto bf_dec = decode_bfactors(it.bf_blob.data(), it.bf_blob.size());
        (void)bf_dec;
    });
    t_decomp = std::chrono::duration<double>(clk::now() - td0).count();

    for (std::size_t si = 0; si < corpus.size(); ++si) {
        const auto& st = corpus[si];
        const CodecParams& prm = items[si].prm;
        const auto& bb_blob = items[si].bb_blob;
        const auto& sc_blob = items[si].sc_blob;
        const auto& bf_blob = items[si].bf_blob;
        const auto& bb_dec = items[si].bb_dec;
        const SideChains& sc_dec = items[si].sc_dec;

        n_res += st.n_res();
        bb_bytes += bb_blob.size();
        sc_bytes += sc_blob.size();
        bf_bytes += bf_blob.size();

        const double g_inv = 1.0 / prm.abs_quantum;
        for (std::size_t i = 0; i < st.n_atoms(); ++i) {
            double d2 = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double a = st.backbone[3 * i + c];
                const double b = bb_dec[3 * i + c];
                const double d = a - b;
                d2 += d * d;
                if (exact && std::llround(a * g_inv) != std::llround(b * g_inv))
                    ++off_grid;
                if (exact && std::memcmp(&a, &b, sizeof a) != 0) ++not_bits;
            }
            bb_s2 += d2;
            bb_worst = std::max(bb_worst, std::sqrt(d2));
            ++bb_cnt;
        }
        for (std::size_t r = 0; !bb_only && r < st.n_res(); ++r) {
            for (std::size_t k = 0; k < kMaxSideAtoms; ++k) {
                const std::size_t idx = r * kMaxSideAtoms + k;
                if (!st.sidechains.present[idx]) continue;
                double d2 = 0.0;
                for (int c = 0; c < 3; ++c) {
                    const double a = st.sidechains.xyz[3 * idx + c];
                    const double b = sc_dec.xyz[3 * idx + c];
                    const double d = a - b;
                    d2 += d * d;
                    if (exact && std::llround(a * g_inv) != std::llround(b * g_inv))
                        ++off_grid;
                    if (exact && std::memcmp(&a, &b, sizeof a) != 0) ++not_bits;
                }
                sc_s2 += d2;
                sc_worst = std::max(sc_worst, std::sqrt(d2));
                ++sc_cnt;
            }
        }
    }

    const double tot_b = double(bb_bytes + sc_bytes + bf_bytes) / double(n_res);
    const double bb_b = double(bb_bytes) / double(n_res);
    const double sc_b = double(sc_bytes) / double(n_res);
    const double bf_b = double(bf_bytes) / double(n_res);
    const double bb_rmsd = std::sqrt(bb_s2 / double(bb_cnt));
    const double sc_rmsd = sc_cnt ? std::sqrt(sc_s2 / double(sc_cnt)) : 0.0;
    const double all_rmsd = std::sqrt((bb_s2 + sc_s2) / double(bb_cnt + sc_cnt));
    const double all_worst = std::max(bb_worst, sc_worst);
    std::printf(
        "  %-28s | %5.2f B/res (bb %4.2f sc %4.2f B %4.2f) | bb %.4f (max %.3f) | sc %.4f (max %.3f) | all %.4f (max %.3f) A | comp %5.1f decomp %5.1f kres/s%s\n",
        label, tot_b, bb_b, sc_b, bf_b, bb_rmsd, bb_worst, sc_rmsd, sc_worst,
        all_rmsd, all_worst, double(n_res) / 1000.0 / t_comp,
        double(n_res) / 1000.0 / t_decomp,
        exact_tag(exact, off_grid, not_bits));
}

// C-alpha traces (encode_ca): the CA of every residue, nothing else. RMSD is
// over CA atoms.
static void run_mode_ca(const std::vector<Structure>& corpus, const char* label,
                        CodecParams base, bool opt, bool exact) {
    std::size_t n_res = 0, bytes = 0, cnt = 0, off_grid = 0, not_bits = 0;
    double s2 = 0.0, worst = 0.0;
    std::vector<std::vector<double>> ca(corpus.size()), dec(corpus.size());
    std::vector<std::vector<std::uint8_t>> blob(corpus.size());
    std::vector<double> grid(corpus.size(), base.abs_quantum);
    for (std::size_t si = 0; si < corpus.size(); ++si) {
        const auto& st = corpus[si];
        ca[si].resize(3 * st.n_res());
        for (std::size_t r = 0; r < st.n_res(); ++r)
            for (int c = 0; c < 3; ++c)
                ca[si][3 * r + c] = st.backbone[3 * (3 * r + 1) + c];
        if (exact) grid[si] = infer_grid_cpp(ca[si]);
    }
    using clk = std::chrono::steady_clock;
    const auto tc0 = clk::now();
    parallel_for(corpus.size(), g_jobs, [&](std::size_t si) {
        CodecParams prm = base;
        prm.optimize_dihedrals = opt;
        prm.exact = exact;
        prm.abs_quantum = grid[si];
        blob[si] = encode_ca(ca[si].data(), ca[si].size() / 3, prm);
    });
    const double t_comp = std::chrono::duration<double>(clk::now() - tc0).count();
    const auto td0 = clk::now();
    parallel_for(corpus.size(), g_jobs, [&](std::size_t si) {
        dec[si] = decode(blob[si].data(), blob[si].size());
    });
    const double t_decomp = std::chrono::duration<double>(clk::now() - td0).count();

    for (std::size_t si = 0; si < corpus.size(); ++si) {
        n_res += ca[si].size() / 3;
        bytes += blob[si].size();
        const double g_inv = 1.0 / grid[si];
        for (std::size_t i = 0; i < ca[si].size() / 3; ++i) {
            double d2 = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double a = ca[si][3 * i + c], b = dec[si][3 * i + c];
                d2 += (a - b) * (a - b);
                if (exact && std::llround(a * g_inv) != std::llround(b * g_inv))
                    ++off_grid;
                if (exact && std::memcmp(&a, &b, sizeof a) != 0) ++not_bits;
            }
            s2 += d2;
            worst = std::max(worst, std::sqrt(d2));
            ++cnt;
        }
    }
    std::printf(
        "  %-28s | %5.2f B/res (CA only) | CA %.4f (max %.3f) A | comp %5.1f decomp %5.1f kres/s%s\n",
        label, double(bytes) / double(n_res), std::sqrt(s2 / double(cnt)), worst,
        double(n_res) / 1000.0 / t_comp, double(n_res) / 1000.0 / t_decomp,
        exact_tag(exact, off_grid, not_bits));
}

static void bench_dir(const char* dir) {
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".gz")
            files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());

    std::vector<Structure> corpus;
    std::size_t n_res = 0, n_broken = 0, n_breaks = 0;
    double min_gap = 1e9, max_gap = 0.0;
    for (const auto& f : files) {
        Structure st = read_structure(f);
        n_res += st.n_res();
        const auto segs = block_starts(st.backbone.data(), st.n_atoms(), 0);
        if (segs.size() > 1) {
            ++n_broken;
            n_breaks += segs.size() - 1;
            for (std::size_t k = 1; k < segs.size(); ++k) {
                const std::size_t i = segs[k] - 1;
                double d2 = 0.0;
                for (int c = 0; c < 3; ++c) {
                    const double d = st.backbone[3 * (i + 1) + c] -
                                     st.backbone[3 * i + c];
                    d2 += d * d;
                }
                const double d = std::sqrt(d2);
                min_gap = std::min(min_gap, d);
                max_gap = std::max(max_gap, d);
            }
        }
        corpus.push_back(std::move(st));
    }

    std::printf("\n=== %s: %zu structures, %zu residues (%zu broken, %zu gaps",
                dir, corpus.size(), n_res, n_broken, n_breaks);
    if (n_breaks) std::printf(", %.1f..%.1f A", min_gap, max_gap);
    std::printf(") ===\n");

    run_mode(corpus, "GA-pdb default (s=10)",        10, false, false, false);
    run_mode(corpus, "GA-pdb opt bb+sc (s=10)",      10, true,  true,  false);
    run_mode(corpus, "GA-pdb compact (s=10, a=0)",   10, true,  true,  false, 11, 10, 9, 0);
    run_mode(corpus, "GA-pdb exact (s=10, bb+sc)",   10, true,  true,  true);
    run_mode(corpus, "GA-pdb compact bb only (s=10)",     10, false, false, false, 11, 10, 9, 6, true);
    run_mode(corpus, "GA-pdb compact bb only opt (s=10)", 10, true,  false, false, 11, 10, 9, 6, true);

    CodecParams ca10 = ca_params();  // stride 10 at the stride-30 bit widths
    ca10.delta_stride = 10;
    run_mode_ca(corpus, "GA-pdb CA (s=10)",              ca10, false, false);
    run_mode_ca(corpus, "GA-pdb CA opt (s=10)",          ca10, true,  false);
    run_mode_ca(corpus, "GA-pdb CA (s=30)",              ca_params(), false, false);
    run_mode_ca(corpus, "GA-pdb CA opt (s=30)",          ca_params(), true,  false);
    run_mode_ca(corpus, "GA-pdb CA compact (s=30)",      ca_compact_params(), false, false);
    run_mode_ca(corpus, "GA-pdb CA compact opt (s=30)",  ca_compact_params(), true,  false);
    run_mode_ca(corpus, "GA-pdb CA exact (s=30)",        ca_compact_params(), true,  true);
}

int main(int argc, char** argv) {
    // Usage: bench_datasets [-jN] [-tN] [dir ...]
    //   -jN  compress/decompress N structures at a time (0 = all cores)
    //   -tN  threads inside one side-chain encode (0 = all cores)
    std::vector<const char*> dirs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto num = [&](const std::string& v) {
            unsigned n = unsigned(std::stoul(v));
            return n ? n : std::max(1u, std::thread::hardware_concurrency());
        };
        if (a.rfind("-j", 0) == 0 && a.size() > 2) g_jobs = num(a.substr(2));
        else if (a.rfind("-t", 0) == 0 && a.size() > 2) g_sc_threads = num(a.substr(2));
        else dirs.push_back(argv[i]);
    }
    if (dirs.empty()) {
        bench_dir("data/pdb_continuous100");
        bench_dir("data/pdb_broken50");
    } else {
        for (const char* d : dirs) bench_dir(d);
    }
    return 0;
}
