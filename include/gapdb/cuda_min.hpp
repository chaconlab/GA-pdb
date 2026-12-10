// SPDX-License-Identifier: MIT
//
// Minimal CUDA declarations, so the kernel can be compiled to PTX without the
// CUDA SDK installed.
//
// nvcc supplies all of this itself; clang in CUDA mode normally gets it from
// __clang_cuda_runtime_wrapper.h, which needs the toolkit. With -nocudainc
// that wrapper is skipped, and this fills the gap: the attributes, and the
// launch variables read through clang's NVVM special-register builtins. That
// is enough to type-check and code-generate device code on a machine with no
// NVIDIA anything, which is the point.

#pragma once

#if defined(__CUDA__) && !defined(__CUDACC__)
// clang CUDA mode without the SDK wrapper.
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __host__ __attribute__((host))
#define __forceinline__ __attribute__((always_inline)) inline

struct __gapdb_uint3 {
    unsigned x, y, z;
};

#define __GAPDB_SREG(name, builtin)                            \
    __attribute__((device)) inline unsigned name() {           \
        return builtin();                                      \
    }
__GAPDB_SREG(__gapdb_ctaid_x, __nvvm_read_ptx_sreg_ctaid_x)
__GAPDB_SREG(__gapdb_tid_x, __nvvm_read_ptx_sreg_tid_x)
__GAPDB_SREG(__gapdb_ntid_x, __nvvm_read_ptx_sreg_ntid_x)
#undef __GAPDB_SREG

// Only .x is used by the kernel, which is all a 1-D launch needs.
struct __gapdb_blockIdx {
    __attribute__((device)) operator __gapdb_uint3() const {
        return {__gapdb_ctaid_x(), 0, 0};
    }
};
struct __gapdb_threadIdx {
    __attribute__((device)) operator __gapdb_uint3() const {
        return {__gapdb_tid_x(), 0, 0};
    }
};

#define blockIdx __gapdb_uint3{__gapdb_ctaid_x(), 0, 0}
#define threadIdx __gapdb_uint3{__gapdb_tid_x(), 0, 0}
#define blockDim __gapdb_uint3{__gapdb_ntid_x(), 0, 0}

#endif  // __CUDA__ && !__CUDACC__
