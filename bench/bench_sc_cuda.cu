// SPDX-License-Identifier: MIT
//
// Side-chain refinement: GPU vs CPU (1 thread and N threads) on a corpus.
//
// All structures' residues are batched into ONE launch, which is how a
// database-scale encoder would use the GPU. For each run it reports wall time
// for the refinement stage only (the host measure stage and the range coder
// are identical in every configuration), the GPU transfer/kernel breakdown,
// and how the GPU's chosen ticks compare with the CPU's.
//
// Usage: bench_sc_cuda <dir> [<dir> ...]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "gapdb/codec.hpp"
#include "gapdb/io.hpp"
#include "gapdb/sidechain.hpp"
#include "../src/sidechain_cuda.cu"

using namespace gapdb;
using detail::ScOptJob;
using detail::ScOptParams;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void cpu_run(std::vector<ScOptJob>& jobs, const ScOptParams& P, unsigned nt) {
    const auto& T = detail::sc_table_flat();
    std::atomic<std::size_t> next{0};
    const std::size_t n = jobs.size(), grain = 64;
    auto worker = [&] {
        for (;;) {
            const std::size_t a = next.fetch_add(grain);
            if (a >= n) break;
            for (std::size_t i = a; i < std::min(n, a + grain); ++i)
                detail::sc_opt_run(T, P, jobs[i]);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

// SSE of a refined job against the true coordinates.
static double job_sse(const ScOptJob& j) {
    using namespace detail;
    const ScResidue& rt = kScTable[unsigned(j.sym)];
    double chi[kMaxChi] = {};
    for (int k = 0; k < rt.n_chi && k < kMaxChi; ++k)
        if (j.chi_ok[k]) chi[k] = -M_PI + double(j.q_chi[k]) * (2 * M_PI) / 511.0;
    double built[3 * kMaxSideAtoms];
    std::uint8_t bok[kMaxSideAtoms];
    build_sidechain(rt, j.bbd, j.bbd + 3, j.bbd + 6, 0.0, chi, j.ok, built, bok,
                    j.bond_ovr, j.angle_ovr);
    double s = 0;
    for (std::size_t i = 0; i < rt.n_atoms; ++i) {
        if (!j.ok[i] || !bok[i]) continue;
        for (int k = 0; k < 3; ++k) {
            const double d = j.scx[3 * i + k] - built[3 * i + k];
            s += d * d;
        }
    }
    return s;
}

int main(int argc, char** argv) {
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i)
        for (auto& e : std::filesystem::directory_iterator(argv[i]))
            if (e.path().extension() == ".gz") files.push_back(e.path().string());
    std::sort(files.begin(), files.end());

    const unsigned chi_bits = 9, angle_bits = 6;
    ScOptParams P{double((1u << chi_bits) - 1), double((1u << angle_bits) - 1), 1.0,
                  (1u << chi_bits) - 1u, (1u << angle_bits) - 1u, chi_bits,
                  angle_bits, 0};

    std::vector<ScOptJob> jobs0;
    std::size_t n_res = 0;
    for (const auto& f : files) {
        Structure st = read_structure(f);
        CodecParams prm;
        prm.optimize_dihedrals = true;
        const auto blob = encode(st.backbone.data(), st.n_atoms(), prm);
        const auto bbd = decode(blob.data(), blob.size());
        for (std::size_t r = 0; r < st.n_res(); ++r) {
            const int ti = st.sidechains.type[r];
            if (ti < 0 || ti >= 31) continue;
            ScOptJob j;
            detail::sc_prepare_job(st.backbone.data() + 3 * (3 * r), bbd.data() + 3 * (3 * r),
                                   &st.sidechains.present[r * kMaxSideAtoms],
                                   &st.sidechains.xyz[r * kMaxSideAtoms * 3], ti, P, j);
            jobs0.push_back(j);
        }
        n_res += st.n_res();
    }
    // BENCH_REPEAT=k replicates the corpus k times to emulate a database-scale
    // batch (the GPU is latency-bound at small sizes and scales with batch).
    if (const char* rep = std::getenv("BENCH_REPEAT")) {
        const int k = std::max(1, std::atoi(rep));
        const std::vector<ScOptJob> base = jobs0;
        for (int i = 1; i < k; ++i) jobs0.insert(jobs0.end(), base.begin(), base.end());
        n_res *= std::size_t(k);
    }
    std::printf("%zu structures, %zu residues, %zu side-chain jobs (%zu B each)\n",
                files.size(), n_res, jobs0.size(), sizeof(ScOptJob));

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::vector<ScOptJob> ref;
    for (unsigned nt : {1u, hw}) {
        std::vector<ScOptJob> j = jobs0;
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            j = jobs0;
            const double t0 = now_ms();
            cpu_run(j, P, nt);
            best = std::min(best, now_ms() - t0);
        }
        std::printf("CPU %2u thread%s : %8.2f ms  (%6.1f kres/s)\n", nt,
                    nt > 1 ? "s" : " ", best, double(jobs0.size()) / best);
        if (nt == 1) ref = j;
    }

    gapdb::cuda::ScOptWorkspace ws;
    std::vector<ScOptJob> g = jobs0;
    ws.run(g, P);  // warm-up: context, constant table, allocation
    struct Cfg { int tpb; unsigned ht; bool sort; const char* name; };
    const Cfg cfgs[] = {{64, 1, true, "tpb=64 sort, 1 host thr "},
                        {64, hw, true, "tpb=64 sort, N host thr "},
                        {64, hw, false, "tpb=64 nosort, N host  "},
                        {128, hw, true, "tpb=128 sort, N host thr"}};
    for (const Cfg& c : cfgs) {
        double best = 1e30, tb[4] = {}, bt[4] = {};
        for (int rep = 0; rep < 7; ++rep) {
            g = jobs0;
            const double t0 = now_ms();
            if (ws.run(g, P, c.tpb, tb, c.ht, c.sort) != cudaSuccess) { std::puts("CUDA error"); return 1; }
            const double t = now_ms() - t0;
            if (t < best) { best = t; for (int k = 0; k < 4; ++k) bt[k] = tb[k]; }
        }
        // Pipelined stages overlap: host time split into pack, waiting on
        // the GPU, and unpack (bt[1] is unused).
        std::printf("GPU %s: %7.2f ms (%6.1f kres/s) | host pack %.2f gpu wait %.2f unpack %.2f ms\n",
                    c.name, best, double(jobs0.size()) / best, bt[0], bt[2], bt[3]);
    }
    g = jobs0;
    ws.run(g, P, 64, nullptr, hw, true);

    // Compact-job path: jobs written straight into the pinned wire-format
    // buffer (a real caller would use sc_prepare_dev_job; here they come from
    // the already-prepared full jobs, timed separately), then run_staged().
    {
        double best = 1e30, bt[4] = {}, tb[4] = {}, best_fill = 1e30;
        for (int rep = 0; rep < 7; ++rep) {
            const double f0 = now_ms();
            gapdb::cuda::ScDevJob* st = ws.stage(jobs0.size(), P, hw);
            if (!st) { std::puts("CUDA stage error"); return 1; }
            for (std::size_t i = 0; i < jobs0.size(); ++i) gapdb::cuda::sc_pack_job(jobs0[i], st[i]);
            best_fill = std::min(best_fill, now_ms() - f0);
            const double t0 = now_ms();
            if (ws.run_staged(jobs0.size(), P, 64, tb) != cudaSuccess) { std::puts("CUDA error"); return 1; }
            const double t = now_ms() - t0;
            if (t < best) { best = t; for (int k = 0; k < 4; ++k) bt[k] = tb[k]; }
        }
        std::printf("GPU compact jobs, staged   : %7.2f ms (%6.1f kres/s) | type sort %.2f gpu wait %.2f ms"
                    " (filling the stage from full jobs, 1 thr: %.2f ms)\n",
                    best, double(jobs0.size()) / best, bt[0], bt[2], best_fill);
        // Same ticks as run().
        const gapdb::cuda::ScDevOut* o = ws.results();
        std::size_t mism = 0;
        for (std::size_t i = 0; i < g.size(); ++i) {
            for (int k = 0; k < kMaxChi; ++k) mism += o[i].q_chi[k] != g[i].q_chi[k];
            for (int k = 0; k < int(kMaxSideAtoms); ++k) mism += o[i].q_ang[k] != g[i].q_ang[k];
        }
        std::printf("compact vs full-job path: %zu tick mismatches\n", mism);
        if (mism) return 1;
    }

    // Agreement with the CPU result.
    std::size_t diff_chi = 0, diff_ang = 0, n_chi = 0, n_ang = 0;
    double sse_cpu = 0, sse_gpu = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const int nc = detail::sc_table_flat().n_chi[ref[i].sym];
        for (int k = 0; k < nc && k < kMaxChi; ++k) {
            if (!ref[i].chi_ok[k]) continue;
            ++n_chi;
            diff_chi += ref[i].q_chi[k] != g[i].q_chi[k];
        }
        for (std::size_t a = 0; a < kMaxSideAtoms; ++a) {
            if (!ref[i].has_geo[a]) continue;
            ++n_ang;
            diff_ang += ref[i].q_ang[a] != g[i].q_ang[a];
        }
        sse_cpu += job_sse(ref[i]);
        sse_gpu += job_sse(g[i]);
    }
    std::printf("GPU vs CPU ticks: chi differ %zu/%zu (%.4f%%), angle differ %zu/%zu (%.4f%%)\n",
                diff_chi, n_chi, 100.0 * diff_chi / std::max<std::size_t>(1, n_chi),
                diff_ang, n_ang, 100.0 * diff_ang / std::max<std::size_t>(1, n_ang));
    std::printf("total SSE: CPU %.6f  GPU %.6f  (GPU/CPU = %.9f)\n", sse_cpu, sse_gpu,
                sse_gpu / sse_cpu);
    // A different tick choice is legal, but it must never be worse.
    return sse_gpu <= sse_cpu * (1.0 + 1e-6) ? 0 : 1;
}
