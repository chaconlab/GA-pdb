// SPDX-License-Identifier: MIT
//
// A fake CUDA runtime, so the host launcher's logic can be tested without a
// GPU: that it allocates everything it needs, computes the right grid, frees
// on every path including a failure part-way through, and reports the first
// error rather than the last.
//
// This does not test the driver. It tests decode_blocks_device(), which is
// where leaks and missed error paths live.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2,
                   cudaErrorInvalidValue = 11, cudaErrorLaunchFailure = 719 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };

namespace mock {
struct State {
    std::size_t allocs = 0, frees = 0, h2d = 0, d2h = 0, launches = 0;
    unsigned last_grid = 0, last_block = 0;
    //: Make the Nth cudaMalloc fail; 0 disables.
    std::size_t fail_alloc_at = 0;
    bool fail_launch = false;
    std::vector<void*> live;
};
inline State& state() {
    static State s;
    return s;
}
inline void reset() { state() = State{}; }
}  // namespace mock

inline cudaError_t cudaMalloc(void** p, std::size_t bytes) {
    auto& s = mock::state();
    ++s.allocs;
    if (s.fail_alloc_at && s.allocs == s.fail_alloc_at) {
        *p = nullptr;
        return cudaErrorMemoryAllocation;
    }
    *p = std::malloc(bytes ? bytes : 1);
    s.live.push_back(*p);
    return cudaSuccess;
}

inline cudaError_t cudaFree(void* p) {
    auto& s = mock::state();
    ++s.frees;
    for (auto& q : s.live)
        if (q == p) { q = nullptr; break; }
    std::free(p);
    return cudaSuccess;
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes,
                              cudaMemcpyKind kind) {
    auto& s = mock::state();
    if (kind == cudaMemcpyHostToDevice) ++s.h2d; else ++s.d2h;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() {
    return mock::state().fail_launch ? cudaErrorLaunchFailure : cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

//: Stands in for kernel<<<grid, block>>>(...), recording the launch shape and
//: running the kernel serially so the output is still correct.
#define GAPDB_MOCK_LAUNCH(kernel, grid, block, ...)                        \
    do {                                                                   \
        auto& st_ = mock::state();                                         \
        ++st_.launches;                                                    \
        st_.last_grid = unsigned(grid);                                    \
        st_.last_block = unsigned(block);                                  \
        blockDim.x = unsigned(block);                                      \
        for (unsigned g_ = 0; g_ < unsigned(grid); ++g_)                   \
            for (unsigned t_ = 0; t_ < unsigned(block); ++t_) {            \
                blockIdx.x = g_;                                           \
                threadIdx.x = t_;                                          \
                kernel(__VA_ARGS__);                                       \
            }                                                              \
    } while (0)
