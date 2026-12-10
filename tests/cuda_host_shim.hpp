// SPDX-License-Identifier: MIT
//
// Compile a .cu on the host.
//
// Defines the CUDA keywords away and turns the launch variables into
// thread-local values a driver loop can set, so the kernel source runs
// unmodified as plain C++. This validates its arithmetic and indexing without
// a GPU -- not its launch configuration, memory transfers or divergence.

#pragma once

#ifndef __CUDACC__

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline

struct GapdbDim3 {
    unsigned x = 0, y = 1, z = 1;
};

//: Set by the driver loop before each "thread" runs.
inline thread_local GapdbDim3 blockIdx;
inline thread_local GapdbDim3 threadIdx;
inline thread_local GapdbDim3 blockDim{1, 1, 1};

#endif  // __CUDACC__
