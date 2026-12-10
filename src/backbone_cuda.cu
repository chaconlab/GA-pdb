// SPDX-License-Identifier: MIT
//
// CUDA backend for block reconstruction.
//
// Only the block pass is here. Decoding the anchors is sequential by
// construction -- a delta anchor is a correction to what the previous block
// predicts -- so the host does that, then every block is independent and one
// thread takes one block.
//
// Validated end-to-end on real NVIDIA hardware (RTX 5090, sm_120, CUDA 12.9)
// via tests/test_cuda_device.cu and compute-sanitizer (memcheck, initcheck,
// racecheck, synccheck). On machines without NVIDIA hardware, this exact
// source also compiles to PTX via tests/compile_cuda_ptx.sh and runs on the
// host via tests/cuda_host_shim.hpp and tests/test_cuda_kernel.cpp.

// The kernel uses only CUDA's built-ins. nvcc supplies them; clang without
// the SDK gets them from cuda_min.hpp, which is what lets this compile to
// PTX on a machine with no NVIDIA anything. tests/cuda_host_shim.hpp defines
// them away again so the same source runs as plain C++.
#include "gapdb/cuda_min.hpp"

#include <cstddef>
#include <cstdint>

namespace gapdb {
namespace cuda {

struct DSpinor {
    double a, x, y, z;
};

__device__ __forceinline__ DSpinor mul_x(DSpinor t, double c, double s) {
    return {t.a * c - t.x * s, t.x * c + t.a * s,
            t.y * c + t.z * s, t.z * c - t.y * s};
}

__device__ __forceinline__ DSpinor mul_z(DSpinor t, double c, double s) {
    return {t.a * c - t.z * s, t.x * c + t.y * s,
            t.y * c - t.x * s, t.z * c + t.a * s};
}

__device__ __forceinline__ DSpinor advance(DSpinor t, double dc, double ds,
                                           double vc, double vs) {
    return mul_z(mul_x(t, dc, ds), vc, vs);
}

// Undoing a step negates each rotor's sine; see retreat() in spinor.hpp.
__device__ __forceinline__ DSpinor retreat(DSpinor t, double dc, double ds,
                                           double vc, double vs) {
    return mul_x(mul_z(t, vc, -vs), dc, -ds);
}

// First column of the spinor-to-matrix conversion, with the factor 2 folded
// into two_l by the caller.
__device__ __forceinline__ void bond_vector(DSpinor s, double two_l,
                                            double& bx, double& by, double& bz) {
    bx = two_l * (s.x * s.x + s.a * s.a - 0.5);
    by = two_l * (s.x * s.y + s.a * s.z);
    bz = two_l * (s.x * s.z - s.a * s.y);
}

// One block per thread.
//
// `starts` has n_blocks+1 entries so a thread finds its own end. `state_*`
// hold the decoded anchor of every boundary: a position and a spinor, which
// is all the recursion needs to start cold. `bidir` blends a forward pass
// from this block's anchor with a backward pass from the next one.
__global__ void decode_blocks(const std::uint32_t* __restrict__ starts,
                              const double* __restrict__ two_l,
                              const double* __restrict__ rdih,   // 2 per atom
                              const double* __restrict__ rval,   // 2 per atom
                              const double* __restrict__ state_pos,  // 3 per boundary
                              const double* __restrict__ state_rot,  // 4 per boundary
                              const std::uint8_t* __restrict__ can_blend,
                              std::size_t n_blocks, double* __restrict__ out) {
    const std::size_t k = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n_blocks) return;

    const std::size_t s = starts[k], e = starts[k + 1];
    const std::size_t len = e - s;
    if (len == 0) return;

    // Forward from this boundary's state.
    DSpinor B{state_rot[4 * k], state_rot[4 * k + 1], state_rot[4 * k + 2],
              state_rot[4 * k + 3]};
    double px = state_pos[3 * k], py = state_pos[3 * k + 1],
           pz = state_pos[3 * k + 2];
    out[3 * s] = px;
    out[3 * s + 1] = py;
    out[3 * s + 2] = pz;
    double bx, by, bz;
    for (std::size_t i = s + 1; i < e; ++i) {
        B = advance(B, rdih[2 * i], rdih[2 * i + 1], rval[2 * i], rval[2 * i + 1]);
        bond_vector(B, two_l[i], bx, by, bz);
        px += bx; py += by; pz += bz;
        out[3 * i] = px;
        out[3 * i + 1] = py;
        out[3 * i + 2] = pz;
    }
    if (!can_blend[k] || len < 8) return;

    // Backward from the NEXT boundary's state, blended in by distance from
    // each end: the error across a block is an arch peaking in the middle,
    // and a hard splice there would discard one of two equal estimates.
    DSpinor Bb{state_rot[4 * (k + 1)], state_rot[4 * (k + 1) + 1],
               state_rot[4 * (k + 1) + 2], state_rot[4 * (k + 1) + 3]};
    double qx = state_pos[3 * (k + 1)], qy = state_pos[3 * (k + 1) + 1],
           qz = state_pos[3 * (k + 1) + 2];
    const double inv = 1.0 / double(len - 1);
    for (std::size_t i = e; i > s; --i) {
        bond_vector(Bb, two_l[i], bx, by, bz);
        qx -= bx; qy -= by; qz -= bz;
        Bb = retreat(Bb, rdih[2 * i], rdih[2 * i + 1], rval[2 * i], rval[2 * i + 1]);
        const std::size_t j = i - 1;
        const double w = double(j - s) * inv;
        out[3 * j] = (1.0 - w) * out[3 * j] + w * qx;
        out[3 * j + 1] = (1.0 - w) * out[3 * j + 1] + w * qy;
        out[3 * j + 2] = (1.0 - w) * out[3 * j + 2] + w * qz;
    }
}

}  // namespace cuda
}  // namespace gapdb

// --------------------------------------------------------------------------
// Host side
// --------------------------------------------------------------------------
//
// Compiled with a real CUDA toolchain (__CUDACC__) or with the mock runtime
// (GAPDB_CUDA_MOCK) used by tests/test_cuda_kernel.cpp on non-CUDA hosts.

#if defined(__CUDACC__) || defined(GAPDB_CUDA_MOCK)

namespace gapdb {
namespace cuda {

struct DeviceBuffers {
    std::uint32_t* starts = nullptr;
    double* two_l = nullptr;
    double* rdih = nullptr;
    double* rval = nullptr;
    double* state_pos = nullptr;
    double* state_rot = nullptr;
    std::uint8_t* can_blend = nullptr;
    double* out = nullptr;
};

inline cudaError_t free_buffers(DeviceBuffers& b) {
    cudaError_t first = cudaSuccess;
    auto drop = [&](void* p) {
        if (!p) return;
        const cudaError_t e = cudaFree(p);
        if (e != cudaSuccess && first == cudaSuccess) first = e;
    };
    drop(b.starts); drop(b.two_l); drop(b.rdih); drop(b.rval);
    drop(b.state_pos); drop(b.state_rot); drop(b.can_blend); drop(b.out);
    b = DeviceBuffers{};
    return first;
}

// Persistent device workspace for repeated decodes.
//
// The kernel itself is tiny (~0.06 ms for 300k atoms on an RTX 5090); what a
// one-shot call spends its time on is eight cudaMalloc + cudaFree pairs (the
// frees synchronise the device) around the copies. A workspace keeps the
// buffers alive between calls and reallocates only when a larger problem
// arrives, so steady-state cost is the PCIe copies plus the kernel. Not
// thread-safe: use one workspace per host thread.
class DecodeWorkspace {
public:
    DecodeWorkspace() = default;
    DecodeWorkspace(const DecodeWorkspace&) = delete;
    DecodeWorkspace& operator=(const DecodeWorkspace&) = delete;
    ~DecodeWorkspace() { release(); }

    cudaError_t release() {
        cap_blocks_ = cap_atoms_ = 0;
        return free_buffers(d_);
    }

    // Same contract as decode_blocks_device(); on any error the workspace is
    // released (nothing stays half-allocated) and the first error returned.
    cudaError_t decode(const std::uint32_t* starts, const double* two_l,
                       const double* rdih, const double* rval,
                       const double* state_pos, const double* state_rot,
                       const std::uint8_t* can_blend, std::size_t n_blocks,
                       std::size_t n_atoms, double* out,
                       int threads_per_block = 128) {
        if (n_blocks == 0 || n_atoms == 0) return cudaSuccess;
        cudaError_t err = reserve(n_blocks, n_atoms);

        auto h2d = [&](void* dst, const void* src, std::size_t bytes) {
            if (err == cudaSuccess)
                err = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        };
        h2d(d_.starts, starts, (n_blocks + 1) * sizeof(std::uint32_t));
        h2d(d_.two_l, two_l, n_atoms * sizeof(double));
        h2d(d_.rdih, rdih, 2 * n_atoms * sizeof(double));
        h2d(d_.rval, rval, 2 * n_atoms * sizeof(double));
        h2d(d_.state_pos, state_pos, 3 * (n_blocks + 1) * sizeof(double));
        h2d(d_.state_rot, state_rot, 4 * (n_blocks + 1) * sizeof(double));
        h2d(d_.can_blend, can_blend, n_blocks * sizeof(std::uint8_t));
        if (err != cudaSuccess) { release(); return err; }

        const int tpb = threads_per_block > 0 ? threads_per_block : 128;
        const std::size_t grid = (n_blocks + tpb - 1) / tpb;
#ifdef GAPDB_CUDA_MOCK
        GAPDB_MOCK_LAUNCH(decode_blocks, grid, tpb, d_.starts, d_.two_l, d_.rdih,
                          d_.rval, d_.state_pos, d_.state_rot, d_.can_blend,
                          n_blocks, d_.out);
#else
        decode_blocks<<<unsigned(grid), unsigned(tpb)>>>(
            d_.starts, d_.two_l, d_.rdih, d_.rval, d_.state_pos, d_.state_rot,
            d_.can_blend, n_blocks, d_.out);
#endif
        err = cudaGetLastError();
        // The blocking D2H copy below already orders after the kernel on the
        // default stream, so no separate cudaDeviceSynchronize is needed; it
        // also surfaces asynchronous kernel faults.
        if (err == cudaSuccess)
            err = cudaMemcpy(out, d_.out, 3 * n_atoms * sizeof(double),
                             cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) { release(); return err; }
        return cudaSuccess;
    }

    // Device buffers (for callers that launch decode_blocks themselves).
    const DeviceBuffers& buffers() const { return d_; }

private:
    // Allocate in the same order as the one-shot path. Capacity grows
    // geometrically (x1.5) so a run of slowly growing inputs does not
    // reallocate every call.
    cudaError_t reserve(std::size_t n_blocks, std::size_t n_atoms) {
        if (n_blocks <= cap_blocks_ && n_atoms <= cap_atoms_) return cudaSuccess;
        release();
        const std::size_t nb = n_blocks > cap_blocks_ ? n_blocks + n_blocks / 2 : cap_blocks_;
        const std::size_t na = n_atoms > cap_atoms_ ? n_atoms + n_atoms / 2 : cap_atoms_;
        cudaError_t err = cudaSuccess;
        auto alloc = [&](void** dst, std::size_t bytes) {
            if (err == cudaSuccess) err = cudaMalloc(dst, bytes);
        };
        alloc((void**)&d_.starts, (nb + 1) * sizeof(std::uint32_t));
        alloc((void**)&d_.two_l, na * sizeof(double));
        alloc((void**)&d_.rdih, 2 * na * sizeof(double));
        alloc((void**)&d_.rval, 2 * na * sizeof(double));
        alloc((void**)&d_.state_pos, 3 * (nb + 1) * sizeof(double));
        alloc((void**)&d_.state_rot, 4 * (nb + 1) * sizeof(double));
        alloc((void**)&d_.can_blend, nb * sizeof(std::uint8_t));
        alloc((void**)&d_.out, 3 * na * sizeof(double));
        if (err != cudaSuccess) { release(); return err; }
        cap_blocks_ = nb;
        cap_atoms_ = na;
        return cudaSuccess;
    }

    DeviceBuffers d_;
    std::size_t cap_blocks_ = 0, cap_atoms_ = 0;
};

// One-shot convenience wrapper: a temporary workspace, freed on return
// (including on error, returning the first CUDA error encountered). Prefer a
// long-lived DecodeWorkspace when decoding repeatedly.
inline cudaError_t decode_blocks_device(
    const std::uint32_t* starts, const double* two_l, const double* rdih,
    const double* rval, const double* state_pos, const double* state_rot,
    const std::uint8_t* can_blend, std::size_t n_blocks, std::size_t n_atoms,
    double* out, int threads_per_block = 128) {
    DecodeWorkspace ws;
    cudaError_t err = ws.decode(starts, two_l, rdih, rval, state_pos, state_rot,
                                can_blend, n_blocks, n_atoms, out,
                                threads_per_block);
    const cudaError_t ferr = ws.release();
    return err != cudaSuccess ? err : ferr;
}

}  // namespace cuda
}  // namespace gapdb

#endif  // __CUDACC__ || GAPDB_CUDA_MOCK
