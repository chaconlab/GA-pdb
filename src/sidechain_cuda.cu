// SPDX-License-Identifier: MIT
//
// CUDA backend for the side-chain refinement pass (encode_sidechains with
// optimize = true).
//
// Once the decoded backbone is fixed, every residue's coordinate descent over
// its quantised chi / bond-angle ticks is independent, so one thread takes one
// residue and runs the SAME code the host runs (detail::sc_opt_run, shared via
// GAPDB_HD). Only the refinement is offloaded; the cheap measure/quantise
// stage and the serial range coder stay on the host.
//
// The device uses the host's (glibc) sin/cos tables of the quantised ticks,
// so trigonometry never differs from the CPU. Results are still not
// guaranteed bit-identical (other FP64 arithmetic may contract differently);
// any tick choice is a valid stream (the decoder only sees the ticks), and the
// benchmark reports how often they differ and the resulting RMSD.
//
// Large batches are pipelined over several streams from pinned buffers, so
// host packing, PCIe copies and the kernel overlap.
//
// Include this file directly (like backbone_cuda.cu); it compiles with nvcc.

#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#include "gapdb/sidechain.hpp"

namespace gapdb {
namespace cuda {

__constant__ detail::ScTableFlat c_sc_table;

// Persistent host worker pool for the pipelined pack/unpack. The pipeline
// calls parallel_for twice per chunk; spawning and joining 23 threads each
// time cost ~0.35 ms a call -- ~23 ms of a 57 ms run at 962k residues.
class HostPool {
public:
    explicit HostPool(unsigned nt) {
        for (unsigned k = 1; k < nt; ++k) th_.emplace_back([this] { loop(); });
    }
    ~HostPool() {
        { std::lock_guard<std::mutex> l(mu_); stop_ = true; }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    unsigned size() const { return unsigned(th_.size()) + 1; }

    // fn(i) for i in [0, n), in chunks of 512, on the pool plus the caller.
    template <class F>
    void parallel_for(std::size_t n, F&& fn) { run_grain(n, 512, fn); }
    // The same, one item at a time (for few, large items).
    template <class F>
    void parallel_for_each(std::size_t n, F&& fn) { run_grain(n, 1, fn); }

private:
    template <class F>
    void run_grain(std::size_t n, const std::size_t kChunk, F& fn) {
        if (th_.empty() || n <= kChunk) { for (std::size_t i = 0; i < n; ++i) fn(i); return; }
        std::atomic<std::size_t> next{0};
        std::function<void()> work = [&] {
            for (;;) {
                const std::size_t a = next.fetch_add(kChunk);
                if (a >= n) break;
                const std::size_t b = std::min(n, a + kChunk);
                for (std::size_t i = a; i < b; ++i) fn(i);
            }
        };
        {
            std::lock_guard<std::mutex> l(mu_);
            task_ = &work;
            busy_ = unsigned(th_.size());
            ++gen_;
        }
        cv_.notify_all();
        work();
        std::unique_lock<std::mutex> l(mu_);
        done_.wait(l, [&] { return busy_ == 0; });
        task_ = nullptr;
    }

    void loop() {
        std::uint64_t seen = 0;
        for (;;) {
            std::function<void()>* t;
            {
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                t = task_;
            }
            (*t)();
            std::lock_guard<std::mutex> l(mu_);
            if (--busy_ == 0) done_.notify_one();
        }
    }
    std::vector<std::thread> th_;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    std::function<void()>* task_ = nullptr;
    std::uint64_t gen_ = 0;
    unsigned busy_ = 0;
    bool stop_ = false;
};

// Compact wire format. A full ScOptJob is 616 B, but on a PCIe-bound machine
// bytes are time, and most of it is derivable: bond/angle overrides follow
// from the table and the angle ticks, the true coordinates are the only large
// field. Only bond_bits == 0 is supported (bond overrides are then the table
// constants); chi_bits <= 16, angle_bits <= 8.
struct ScDevJob {
    double scx[3 * kMaxSideAtoms];
    double bbd[9];
    std::uint16_t q_chi[kMaxChi];
    std::uint8_t q_ang[kMaxSideAtoms];
    std::uint16_t ok_mask, geo_mask;
    std::uint8_t chi_ok_mask, sym;
};
struct ScDevOut {
    std::uint16_t q_chi[kMaxChi];
    std::uint8_t q_ang[kMaxSideAtoms];
    std::uint8_t pad[6];
};

// Compact a full job into the wire format.
inline void sc_pack_job(const detail::ScOptJob& j, ScDevJob& d) {
    std::memcpy(d.scx, j.scx, sizeof d.scx);
    std::memcpy(d.bbd, j.bbd, sizeof d.bbd);
    d.ok_mask = d.geo_mask = 0;
    d.chi_ok_mask = 0;
    d.sym = std::uint8_t(j.sym);
    for (int a = 0; a < kMaxSideAtoms; ++a) {
        d.ok_mask |= std::uint16_t(j.ok[a] ? 1u << a : 0u);
        d.geo_mask |= std::uint16_t(j.has_geo[a] ? 1u << a : 0u);
        d.q_ang[a] = std::uint8_t(j.q_ang[a]);
    }
    for (int c = 0; c < kMaxChi; ++c) {
        d.chi_ok_mask |= std::uint8_t(j.chi_ok[c] ? 1u << c : 0u);
        d.q_chi[c] = std::uint16_t(j.q_chi[c]);
    }
}

// detail::sc_prepare_job() straight into the wire format: the full job only
// lives on the stack (in cache), so a batch never materialises 616 B jobs in
// memory just to gather them again. Fill ScOptWorkspace::stage() with it.
inline void sc_prepare_dev_job(const double* bbo, const double* bbd,
                               const std::uint8_t* ok, const double* scx,
                               int ti, const detail::ScOptParams& P,
                               ScDevJob& d) {
    detail::ScOptJob j;
    detail::sc_prepare_job(bbo, bbd, ok, scx, ti, P, j);
    sc_pack_job(j, d);
}

// angle override for atom i given its tick (table value when not measured).
__host__ __device__ inline double sc_angle_ovr(const detail::ScTableFlat& T,
                                               const detail::ScOptParams& P,
                                               int sym, int i, bool geo,
                                               unsigned q) {
    return (geo && P.angle_bits)
               ? T.angle[sym][i] - 8.0 + double(q) * (2.0 * 8.0) / P.ang_levels
               : T.angle[sym][i];
}

// Thread t refines job perm[t] (or t without a permutation). The permutation
// groups jobs by residue type so a warp runs one type's control flow, while
// the host packs and unpacks in plain sequential order.
__global__ void sc_opt_kernel(const ScDevJob* __restrict__ in,
                              ScDevOut* __restrict__ out, std::size_t n,
                              detail::ScOptParams P,
                              const std::uint32_t* __restrict__ perm) {
    const std::size_t t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const std::size_t i = perm ? perm[t] : t;
    const ScDevJob& d = in[i];
    const detail::ScTableFlat& T = c_sc_table;
    detail::ScOptJob j;
    j.sym = d.sym;
    for (int a = 0; a < kMaxSideAtoms; ++a) {
        j.ok[a] = (d.ok_mask >> a) & 1;
        j.has_geo[a] = (d.geo_mask >> a) & 1;
        j.q_ang[a] = d.q_ang[a];
        j.q_bnd[a] = 0;
        j.bond_ovr[a] = T.bond[d.sym][a];
        j.angle_ovr[a] = sc_angle_ovr(T, P, d.sym, a, j.has_geo[a], d.q_ang[a]);
    }
    for (int k = 0; k < kMaxChi; ++k) {
        j.chi_ok[k] = (d.chi_ok_mask >> k) & 1;
        j.q_chi[k] = d.q_chi[k];
    }
    for (int k = 0; k < 3 * kMaxSideAtoms; ++k) j.scx[k] = d.scx[k];
    for (int k = 0; k < 9; ++k) j.bbd[k] = d.bbd[k];
    detail::sc_opt_run(T, P, j);
    ScDevOut& o = out[i];
    for (int k = 0; k < kMaxChi; ++k) o.q_chi[k] = std::uint16_t(j.q_chi[k]);
    for (int a = 0; a < kMaxSideAtoms; ++a) o.q_ang[a] = std::uint8_t(j.q_ang[a]);
}

// Reusable device workspace: buffers persist between calls (see
// DecodeWorkspace in backbone_cuda.cu for why).
class ScOptWorkspace {
public:
    ScOptWorkspace() = default;
    ScOptWorkspace(const ScOptWorkspace&) = delete;
    ScOptWorkspace& operator=(const ScOptWorkspace&) = delete;
    ~ScOptWorkspace() {
        release();
        if (d_chi_trig_) cudaFree(d_chi_trig_);
        if (d_ang_trig_) cudaFree(d_ang_trig_);
        for (auto& st : streams_) if (st) cudaStreamDestroy(st);
        for (auto& ev : done_) if (ev) cudaEventDestroy(ev);
    }

    // Device copies of detail::sc_trig_cache() for the current bit widths.
    cudaError_t upload_trig(const detail::ScOptParams& P) {
        cudaError_t e = cudaSuccess;
        if (P.chi_bits != trig_chi_bits_) {
            if (d_chi_trig_) cudaFree(d_chi_trig_);
            d_chi_trig_ = nullptr;
            const std::size_t nb = 2 * ((std::size_t(1) << P.chi_bits)) * sizeof(double);
            e = cudaMalloc((void**)&d_chi_trig_, nb);
            if (e == cudaSuccess)
                e = cudaMemcpy(d_chi_trig_, detail::sc_trig_cache(false, P.chi_bits),
                               nb, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
            trig_chi_bits_ = P.chi_bits;
        }
        if (P.angle_bits && P.angle_bits != trig_ang_bits_) {
            if (d_ang_trig_) cudaFree(d_ang_trig_);
            d_ang_trig_ = nullptr;
            const std::size_t nb = 2 * kScTableSize * kMaxSideAtoms *
                                   (std::size_t(1) << P.angle_bits) * sizeof(double);
            e = cudaMalloc((void**)&d_ang_trig_, nb);
            if (e == cudaSuccess)
                e = cudaMemcpy(d_ang_trig_, detail::sc_trig_cache(true, P.angle_bits),
                               nb, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) return e;
            trig_ang_bits_ = P.angle_bits;
        }
        return cudaSuccess;
    }

    cudaError_t release() {
        cap_ = 0;
        cudaError_t e = cudaSuccess;
        auto keep = [&](cudaError_t e2) { if (e == cudaSuccess) e = e2; };
        if (d_in_) keep(cudaFree(d_in_));
        if (d_out_) keep(cudaFree(d_out_));
        if (h_in_) keep(cudaFreeHost(h_in_));
        if (h_out_) keep(cudaFreeHost(h_out_));
        if (d_perm_) keep(cudaFree(d_perm_));
        if (h_perm_) keep(cudaFreeHost(h_perm_));
        d_in_ = nullptr; d_out_ = nullptr; h_in_ = nullptr; h_out_ = nullptr;
        d_perm_ = nullptr; h_perm_ = nullptr;
        return e;
    }

    // Refine `jobs` in place; returns cudaErrorNotSupported for settings the
    // compact format cannot carry (the caller should use the CPU path).
    // Within each chunk the kernel visits jobs grouped by residue type (a
    // device-side permutation), so a warp runs one type's control flow (atom
    // counts differ 10x between GLY and TRP); results land in the caller's
    // order.
    // Timing (ms), if `t`: {pack, 0, waiting on the GPU, unpack} -- the
    // stages overlap, so this splits host time, not the GPU pipeline.
    cudaError_t run(std::vector<detail::ScOptJob>& jobs,
                    const detail::ScOptParams& P, int tpb = 64,
                    double* t = nullptr, unsigned host_threads = 1,
                    bool sort_by_type = true) {
        if (!supported(P)) return cudaErrorNotSupported;
        const std::size_t n = jobs.size();
        if (n == 0) return cudaSuccess;
        const auto t0 = clk::now();
        cudaError_t err = setup(n, P, host_threads);
        if (err != cudaSuccess) return err;
        const detail::ScTableFlat& T = detail::sc_table_flat();
        return pipeline(
            n, tpb, sort_by_type, t, ms(t0, clk::now()),
            [&](std::size_t k) { sc_pack_job(jobs[k], h_in_[k]); },
            [&](std::size_t k) {
                detail::ScOptJob& j = jobs[k];
                const ScDevOut& o = h_out_[k];
                for (int c = 0; c < kMaxChi; ++c) j.q_chi[c] = o.q_chi[c];
                for (int a = 0; a < kMaxSideAtoms; ++a) {
                    j.q_ang[a] = o.q_ang[a];
                    j.angle_ovr[a] =
                        sc_angle_ovr(T, P, j.sym, a, j.has_geo[a] != 0, o.q_ang[a]);
                }
            });
    }

    // Compact-job path, for callers that build jobs in the wire format
    // themselves (sc_prepare_dev_job): stage(n, P) returns a pinned buffer of
    // n jobs to fill, run_staged() refines them, and results() holds the n
    // refined ticks in the same order. No full job is ever gathered or
    // scattered, which is what bounds run() on large batches. stage() may
    // reallocate, so call it before filling, and again for each batch.
    ScDevJob* stage(std::size_t n, const detail::ScOptParams& P,
                    unsigned host_threads = 1) {
        if (!supported(P) || n == 0) return nullptr;
        return setup(n, P, host_threads) == cudaSuccess ? h_in_ : nullptr;
    }
    cudaError_t run_staged(std::size_t n, const detail::ScOptParams& P,
                           int tpb = 64, double* t = nullptr,
                           bool sort_by_type = true) {
        if (!supported(P)) return cudaErrorNotSupported;
        if (n == 0) return cudaSuccess;
        if (n > cap_ || !h_in_) return cudaErrorInvalidValue;  // stage() first
        cudaError_t err = upload_trig(P);
        if (err != cudaSuccess) return err;
        set_device_params(P);
        return pipeline(n, tpb, sort_by_type, t, 0.0, nullptr, nullptr);
    }
    const ScDevOut* results() const { return h_out_; }

private:
    using clk = std::chrono::steady_clock;
    static double ms(clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    static bool supported(const detail::ScOptParams& P) {
        return P.bond_bits == 0 && P.chi_bits <= 16 && P.angle_bits <= 8;
    }
    void set_device_params(const detail::ScOptParams& P) {
        // The device reads the same sin/cos tables the host uses (glibc
        // values, uploaded once per bit width): no FP64 trig per trial -- slow
        // on GeForce parts -- and no CUDA-vs-glibc last-ulp differences in the
        // values the search compares. Host pointers never reach the device.
        Pd_ = P;
        Pd_.chi_trig = d_chi_trig_;
        Pd_.ang_trig = P.angle_bits ? d_ang_trig_ : nullptr;
    }

    // Capacity for n jobs, streams, host pool, constant and trig tables.
    cudaError_t setup(std::size_t n, const detail::ScOptParams& P,
                      unsigned host_threads) {
        if (!pool_ || pool_->size() != std::max(1u, host_threads))
            pool_.reset(new HostPool(std::max(1u, host_threads)));
        cudaError_t err = cudaSuccess;
        if (!table_loaded_) {
            err = cudaMemcpyToSymbol(c_sc_table, &detail::sc_table_flat(),
                                     sizeof(detail::ScTableFlat));
            if (err != cudaSuccess) return err;
            table_loaded_ = true;
        }
        if (n > cap_) {
            release();
            cap_ = n + n / 4;
            // Pinned host staging: DMA straight from it, and the only way the
            // copies can run asynchronously.
            err = cudaMalloc((void**)&d_in_, cap_ * sizeof(ScDevJob));
            if (err == cudaSuccess)
                err = cudaMalloc((void**)&d_out_, cap_ * sizeof(ScDevOut));
            if (err == cudaSuccess)
                err = cudaMallocHost((void**)&h_in_, cap_ * sizeof(ScDevJob));
            if (err == cudaSuccess)
                err = cudaMallocHost((void**)&h_out_, cap_ * sizeof(ScDevOut));
            if (err == cudaSuccess)
                err = cudaMalloc((void**)&d_perm_, cap_ * sizeof(std::uint32_t));
            if (err == cudaSuccess)
                err = cudaMallocHost((void**)&h_perm_, cap_ * sizeof(std::uint32_t));
            if (err != cudaSuccess) { release(); return err; }
        }
        if (!streams_[0]) {
            for (int k = 0; k < kStreams; ++k) {
                err = cudaStreamCreateWithFlags(&streams_[k], cudaStreamNonBlocking);
                if (err != cudaSuccess) return err;
            }
        }
        err = upload_trig(P);
        if (err != cudaSuccess) return err;
        set_device_params(P);
        return cudaSuccess;
    }

    // Pipeline over chunks, round-robin on kStreams streams: while the GPU
    // copies and refines chunk c, the host packs c+1 and unpacks the chunk
    // that finished before. Each job still runs the same kernel on the same
    // input, so the result does not depend on the chunking. Small batches are
    // one chunk (nothing to overlap). pack/unpack may be nullptr (staged
    // jobs, results read in place).
    template <class Pack, class Unpack>
    cudaError_t pipeline(std::size_t n, int tpb, bool sort_by_type, double* t,
                         double t_pack, Pack&& pack, Unpack&& unpack) {
        constexpr bool kPack = !std::is_same<std::decay_t<Pack>, std::nullptr_t>::value;
        constexpr bool kUnpack = !std::is_same<std::decay_t<Unpack>, std::nullptr_t>::value;
        cudaError_t err = cudaSuccess;
        const std::size_t chunk =
            n <= 2 * kMinChunk ? n
                               : std::max(kMinChunk, (n + kMaxChunks - 1) / kMaxChunks);
        const std::size_t nchunks = (n + chunk - 1) / chunk;
        double t_unpack = 0.0, t_wait = 0.0;
        std::size_t next_unpack = 0;
        // Counting sort of one chunk by residue type into h_perm_.
        auto sort_chunk = [&](std::size_t a, std::size_t b) {
            std::uint32_t cnt[kScTableSize + 1] = {};
            for (std::size_t k = a; k < b; ++k) ++cnt[std::size_t(h_in_[k].sym) + 1];
            for (std::size_t q = 1; q <= kScTableSize; ++q) cnt[q] += cnt[q - 1];
            for (std::size_t k = a; k < b; ++k)
                h_perm_[a + cnt[std::size_t(h_in_[k].sym)]++] = std::uint32_t(k - a);
        };
        // Staged jobs are all in place already: sort every chunk at once, in
        // parallel (serially in the issue loop it cost ~8 ms at 962k jobs).
        if (!kPack && sort_by_type) {
            const auto s0 = clk::now();
            pool_->parallel_for_each(nchunks, [&](std::size_t c) {
                sort_chunk(c * chunk, std::min(n, c * chunk + chunk));
            });
            t_pack += ms(s0, clk::now());
        }
        auto finish = [&](std::size_t c) -> cudaError_t {
            const auto w0 = clk::now();
            const cudaError_t e = cudaEventSynchronize(done_[c % kStreams]);
            const auto w1 = clk::now();
            t_wait += ms(w0, w1);
            if (e != cudaSuccess) return e;
            if constexpr (kUnpack) {
                const std::size_t a = c * chunk, b = std::min(n, a + chunk);
                pool_->parallel_for(b - a, [&](std::size_t k) { unpack(a + k); });
                t_unpack += ms(w1, clk::now());
            }
            return cudaSuccess;
        };
        for (std::size_t c = 0; c < nchunks; ++c) {
            const std::size_t a = c * chunk, b = std::min(n, a + chunk), m = b - a;
            const int sidx = int(c % kStreams);
            // The stream's previous chunk must be finished before its event is
            // reused (its staging slots are distinct, but the event is not).
            if (c >= std::size_t(kStreams)) {
                err = finish(next_unpack++);
                if (err != cudaSuccess) return err;
            }
            const auto p0 = clk::now();
            if constexpr (kPack)
                pool_->parallel_for(m, [&](std::size_t k) { pack(a + k); });
            if (kPack && sort_by_type) sort_chunk(a, b);
            t_pack += ms(p0, clk::now());
            cudaStream_t st = streams_[sidx];
            err = cudaMemcpyAsync(d_in_ + a, h_in_ + a, m * sizeof(ScDevJob),
                                  cudaMemcpyHostToDevice, st);
            if (err == cudaSuccess && sort_by_type)
                err = cudaMemcpyAsync(d_perm_ + a, h_perm_ + a,
                                      m * sizeof(std::uint32_t),
                                      cudaMemcpyHostToDevice, st);
            if (err != cudaSuccess) return err;
            sc_opt_kernel<<<unsigned((m + tpb - 1) / tpb), unsigned(tpb), 0, st>>>(
                d_in_ + a, d_out_ + a, m, Pd_, sort_by_type ? d_perm_ + a : nullptr);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            err = cudaMemcpyAsync(h_out_ + a, d_out_ + a, m * sizeof(ScDevOut),
                                  cudaMemcpyDeviceToHost, st);
            if (err != cudaSuccess) return err;
            if (!done_[sidx]) {
                err = cudaEventCreateWithFlags(&done_[sidx], cudaEventDisableTiming);
                if (err != cudaSuccess) return err;
            }
            err = cudaEventRecord(done_[sidx], st);
            if (err != cudaSuccess) return err;
        }
        while (next_unpack < nchunks) {
            err = finish(next_unpack++);
            if (err != cudaSuccess) return err;
        }
        // Pipelined, the stages overlap, so the split is by host activity:
        // {pack (+ type sort), (unused), waiting on the GPU, unpack}.
        if (t) { t[0] = t_pack; t[1] = 0.0; t[2] = t_wait; t[3] = t_unpack; }
        return cudaSuccess;
    }

    static constexpr int kStreams = 16;
    static constexpr std::size_t kMinChunk = 16384;  // jobs; below, launch cost shows
    static constexpr std::size_t kMaxChunks = 16;
    ScDevJob* d_in_ = nullptr;
    ScDevOut* d_out_ = nullptr;
    ScDevJob* h_in_ = nullptr;   // pinned
    ScDevOut* h_out_ = nullptr;  // pinned
    std::size_t cap_ = 0;
    bool table_loaded_ = false;
    cudaStream_t streams_[kStreams] = {};
    cudaEvent_t done_[kStreams] = {};
    std::uint32_t* d_perm_ = nullptr;
    std::uint32_t* h_perm_ = nullptr;  // pinned
    std::unique_ptr<HostPool> pool_;
    double* d_chi_trig_ = nullptr;
    double* d_ang_trig_ = nullptr;
    unsigned trig_chi_bits_ = 0, trig_ang_bits_ = 0;
    detail::ScOptParams Pd_{};
};

}  // namespace cuda
}  // namespace gapdb
