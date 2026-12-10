// SPDX-License-Identifier: MIT
//
// Batched backbone construction.
//
// WHY BATCH RATHER THAN SCAN
// --------------------------
// The contracted-spinor recursion B[i] = B[i-1] * ... is a serial dependency
// chain: each step waits on the previous one's multiply latency, so a single
// chain leaves most of the machine idle no matter how wide it is. Breaking the
// chain with a parallel scan costs extra products and only pays off when there
// is exactly one chain to build.
//
// Sampling and compression workloads have the opposite shape -- many
// conformations over one fixed covalent geometry -- so the cheap parallel axis
// is the batch. Running W conformations in lockstep fills the pipeline with
// independent work and needs no extra arithmetic at all. That is what this
// header does: an AoSoA layout with W conformations per tile, written as a
// plain inner loop over lanes so the compiler vectorises it for whatever ISA
// it is targeting (SSE2/AVX2 on x86, NEON on arm64) without intrinsics.
//
// Note what does NOT vectorise: the per-conformation sincos. bench_backbone
// measures it at ~62% of per-conformation cost in double on an i9-14900KF
// (glibc), and libm calls block the vectoriser, so width alone mostly buys
// latency hiding: more independent chains in flight around each call. Threading applies to all of it, and the
// quantised codec path removes the trigonometry entirely via a half-angle LUT.

#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

#include "gapdb/backbone.hpp"

namespace gapdb {

// Lanes per tile: exactly one 128-bit register's worth.
//
// This matters more than it looks. The lane loop keeps seven live arrays (the
// 4-component spinor plus 3 coordinate accumulators), so a tile wider than one
// register multiplies register pressure by the overflow factor. At W=4 in
// double, clang's cost model rejects the main arithmetic loop outright --
// "vectorization is not beneficial" -- and the kernel pays the gather/scatter
// transpose for no SIMD at all. W=2 for double fixes that. Check with
// -Rpass-missed=loop-vectorize after changing these.
template <class T>
struct batch_width;

template <>
struct batch_width<double> {
    static constexpr int value = 2;
};

// float on x86 is the exception: GCC keeps W=8 in two SSE registers (or one
// AVX register with -march=native) without spilling, and the extra independent
// chains hide sincosf latency -- 176 vs 131 Matom/s per core for build_tile on
// an i9-14900KF, identical output. Elsewhere W=4 stays, per the note above.
template <>
struct batch_width<float> {
#if defined(__x86_64__) || defined(_M_X64)
    static constexpr int value = 8;
#else
    static constexpr int value = 4;
#endif
};

// Build W conformations that share `two_l` and `rval`.
//
// `dih_tile` is [n][W] -- angles, not rotors, transposed so lanes are
// contiguous. `out` is [n][3][W], likewise lane-contiguous; de-interleave with
// scatter_tile().
template <class T, int W>
inline void build_tile(const T* __restrict two_l,
                       const HalfRot<T>* __restrict rval,
                       const T* __restrict dih_tile, std::size_t n,
                       T* __restrict out) {
    T sa[W], sx[W], sy[W], sz[W];
    T px[W], py[W], pz[W];
    T dc[W], ds[W];

    for (int l = 0; l < W; ++l) {
        px[l] = py[l] = pz[l] = T(0);
        out[0 * 3 * W + 0 * W + l] = T(0);
        out[0 * 3 * W + 1 * W + l] = T(0);
        out[0 * 3 * W + 2 * W + l] = T(0);
    }
    if (n < 2) return;

    // Atom 1: the accumulated spinor is still the identity, so use the
    // reduced form (6 multiplies instead of 16).
    {
        const T vc = rval[1].c, vs = rval[1].s;
        for (int l = 0; l < W; ++l) {
            const T h = T(0.5) * dih_tile[1 * W + l];
            dc[l] = std::cos(h);
            ds[l] = std::sin(h);
        }
        for (int l = 0; l < W; ++l) {
            sa[l] = dc[l] * vc;
            sx[l] = ds[l] * vc;
            sy[l] = -ds[l] * vs;
            sz[l] = dc[l] * vs;
        }
        const T tl = two_l[1];
        for (int l = 0; l < W; ++l) {
            px[l] += tl * (sx[l] * sx[l] + sa[l] * sa[l] - T(0.5));
            py[l] += tl * (sx[l] * sy[l] + sa[l] * sz[l]);
            pz[l] += tl * (sx[l] * sz[l] - sa[l] * sy[l]);
            out[1 * 3 * W + 0 * W + l] = px[l];
            out[1 * 3 * W + 1 * W + l] = py[l];
            out[1 * 3 * W + 2 * W + l] = pz[l];
        }
    }

    for (std::size_t i = 2; i < n; ++i) {
        // Trigonometry first, in its own loop: it cannot vectorise, and
        // keeping it separate lets the arithmetic below do so.
        for (int l = 0; l < W; ++l) {
            const T h = T(0.5) * dih_tile[i * W + l];
            dc[l] = std::cos(h);
            ds[l] = std::sin(h);
        }
        const T vc = rval[i].c, vs = rval[i].s;
        const T tl = two_l[i];
        for (int l = 0; l < W; ++l) {
            // B *= Rx(phi) -- rotation about x
            const T a0 = sa[l] * dc[l] - sx[l] * ds[l];
            const T x0 = sx[l] * dc[l] + sa[l] * ds[l];
            const T y0 = sy[l] * dc[l] + sz[l] * ds[l];
            const T z0 = sz[l] * dc[l] - sy[l] * ds[l];
            // B *= Rz(theta) -- rotation about z
            sa[l] = a0 * vc - z0 * vs;
            sx[l] = x0 * vc + y0 * vs;
            sy[l] = y0 * vc - x0 * vs;
            sz[l] = z0 * vc + a0 * vs;
            // First column of Eq. 36, with the factor 2 already in two_l.
            px[l] += tl * (sx[l] * sx[l] + sa[l] * sa[l] - T(0.5));
            py[l] += tl * (sx[l] * sy[l] + sa[l] * sz[l]);
            pz[l] += tl * (sx[l] * sz[l] - sa[l] * sy[l]);
            out[i * 3 * W + 0 * W + l] = px[l];
            out[i * 3 * W + 1 * W + l] = py[l];
            out[i * 3 * W + 2 * W + l] = pz[l];
        }
    }
}

// Transpose `count` conformations of dihedral angles from row-major [B][n]
// into one [n][W] tile, padding unused lanes with the first conformation so
// they stay finite (their output is discarded).
template <class T, int W>
inline void gather_tile(const T* __restrict dih, std::size_t n, std::size_t b0,
                        std::size_t count, T* __restrict tile) {
    for (std::size_t i = 0; i < n; ++i)
        for (int l = 0; l < W; ++l)
            tile[i * W + l] =
                dih[(b0 + (static_cast<std::size_t>(l) < count ? l : 0)) * n + i];
}

template <class T, int W>
inline void scatter_tile(const T* __restrict tile, std::size_t n,
                         std::size_t b0, std::size_t count,
                         T* __restrict out) {
    for (std::size_t l = 0; l < count; ++l) {
        T* dst = out + (b0 + l) * n * 3;
        for (std::size_t i = 0; i < n; ++i) {
            dst[3 * i + 0] = tile[i * 3 * W + 0 * W + l];
            dst[3 * i + 1] = tile[i * 3 * W + 1 * W + l];
            dst[3 * i + 2] = tile[i * 3 * W + 2 * W + l];
        }
    }
}

// Build a batch whose dihedrals are ALREADY lane-contiguous: `dih` is
// [n_tiles][n][W] and `out` is [n_tiles][n][3][W], so no transpose happens at
// all. This is the layout the kernel actually wants, and a sampler that
// generates conformations can emit it directly at no cost.
//
// Prefer this over build_batch() when you control how conformations are
// produced. The gather/scatter that build_batch() performs is not free: at
// W=2 in double it costs more than the vectorisation it enables, so the
// row-major entry point is a threading win but a slight single-thread loss.
template <class T>
inline void build_batch_tiled(const std::vector<T>& bond,
                              const std::vector<T>& val,
                              const T* __restrict dih, std::size_t n_tiles,
                              T* __restrict out, unsigned n_threads = 0) {
    constexpr int W = batch_width<T>::value;
    const std::size_t n = bond.size();
    if (n == 0 || n_tiles == 0) return;

    ICPrepared<T> p;
    prepare_bond(bond, p);
    prepare_half(val, p.rval);

    if (n_threads == 0) n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 1;
    n_threads = static_cast<unsigned>(std::min<std::size_t>(n_threads, n_tiles));

    auto worker = [&](std::size_t a, std::size_t b) {
        for (std::size_t t = a; t < b; ++t)
            build_tile<T, W>(p.two_l.data(), p.rval.data(), dih + t * n * W, n,
                             out + t * n * 3 * W);
    };
    if (n_threads <= 1) { worker(0, n_tiles); return; }
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    const std::size_t per = (n_tiles + n_threads - 1) / n_threads;
    for (unsigned k = 0; k < n_threads; ++k) {
        const std::size_t a = std::min<std::size_t>(k * per, n_tiles);
        const std::size_t b = std::min<std::size_t>(a + per, n_tiles);
        if (a < b) pool.emplace_back(worker, a, b);
    }
    for (auto& th : pool) th.join();
}

// Build a whole batch. `dih` is [n_conf][n] angles; `out` is [n_conf][n][3].
// n_threads = 0 picks hardware_concurrency(); 1 stays on the calling thread.
template <class T>
inline void build_batch(const std::vector<T>& bond, const std::vector<T>& val,
                        const T* __restrict dih, std::size_t n_conf,
                        T* __restrict out, unsigned n_threads = 0) {
    constexpr int W = batch_width<T>::value;
    const std::size_t n = bond.size();
    if (n == 0 || n_conf == 0) return;

    // Shared covalent geometry: prepared once for the entire batch.
    ICPrepared<T> p;
    prepare_bond(bond, p);
    prepare_half(val, p.rval);

    if (n_threads == 0) n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 1;
    const std::size_t n_tiles = (n_conf + W - 1) / W;
    n_threads = static_cast<unsigned>(
        std::min<std::size_t>(n_threads, n_tiles));

    auto worker = [&](std::size_t tile_begin, std::size_t tile_end) {
        std::vector<T> dtile(n * W), otile(n * 3 * W);
        for (std::size_t t = tile_begin; t < tile_end; ++t) {
            const std::size_t b0 = t * W;
            const std::size_t count = std::min<std::size_t>(W, n_conf - b0);
            gather_tile<T, W>(dih, n, b0, count, dtile.data());
            build_tile<T, W>(p.two_l.data(), p.rval.data(), dtile.data(), n,
                             otile.data());
            scatter_tile<T, W>(otile.data(), n, b0, count, out);
        }
    };

    if (n_threads <= 1) {
        worker(0, n_tiles);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    const std::size_t per = (n_tiles + n_threads - 1) / n_threads;
    for (unsigned k = 0; k < n_threads; ++k) {
        const std::size_t a = std::min<std::size_t>(k * per, n_tiles);
        const std::size_t b = std::min<std::size_t>(a + per, n_tiles);
        if (a < b) pool.emplace_back(worker, a, b);
    }
    for (auto& th : pool) th.join();
}

}  // namespace gapdb
