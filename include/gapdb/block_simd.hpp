// SPDX-License-Identifier: MIT
//
// Lane-parallel block reconstruction.
//
// The spinor recursion inside one block is a serial dependency chain, so
// width buys nothing there. The parallel axis is across blocks: the decoder's
// block pass has them all independent once anchors are known, and most are
// exactly the same length (3 * delta_stride), the exceptions being runts at
// segment ends. So equal-length blocks run in lockstep, W at a time, written
// as a plain inner loop over lanes for the compiler to vectorise -- SSE2/AVX2
// on x86, NEON on arm64, with no intrinsics. 1.48x over scalar at W=2 double
// on an i9-14900KF (bench_block_simd).
//
// Lane width is one 128-bit register. Wider multiplies register pressure on
// the seven live arrays (a 4-component spinor plus 3 accumulators), and at
// W=4 in double clang's cost model rejects the loop outright; see batch.hpp,
// which hit the same wall.

#pragma once

#include <cstddef>
#include <vector>

#include "gapdb/spinor.hpp"

namespace gapdb {

template <class T>
struct block_lanes {
    static constexpr int value = 2;
};
template <>
struct block_lanes<float> {
    static constexpr int value = 4;
};

// Build W equal-length blocks forward from their own (position, spinor)
// states. `starts[l]` is lane l's first atom; all spans are `len` atoms.
template <class T, int W>
inline void build_lanes_fwd(const T* __restrict two_l,
                            const HalfRot<T>* __restrict rdih,
                            const HalfRot<T>* __restrict rval,
                            const std::size_t* starts, std::size_t len,
                            const Spinor<T>* st0, const T* pos0,
                            T* __restrict out) {
    T sa[W], sx[W], sy[W], sz[W], px[W], py[W], pz[W];
    for (int l = 0; l < W; ++l) {
        sa[l] = st0[l].a; sx[l] = st0[l].x; sy[l] = st0[l].y; sz[l] = st0[l].z;
        px[l] = pos0[3 * l]; py[l] = pos0[3 * l + 1]; pz[l] = pos0[3 * l + 2];
        T* o = out + 3 * starts[l];
        o[0] = px[l]; o[1] = py[l]; o[2] = pz[l];
    }
    for (std::size_t i = 1; i < len; ++i) {
        // Each lane reads its own rotors; the gather is the price of letting
        // blocks sit wherever the segmentation put them.
        T dc[W], ds[W], vc[W], vs[W], tl[W];
        for (int l = 0; l < W; ++l) {
            const std::size_t g = starts[l] + i;
            dc[l] = rdih[g].c; ds[l] = rdih[g].s;
            vc[l] = rval[g].c; vs[l] = rval[g].s;
            tl[l] = two_l[g];
        }
        for (int l = 0; l < W; ++l) {
            const T a0 = sa[l]*dc[l] - sx[l]*ds[l];
            const T x0 = sx[l]*dc[l] + sa[l]*ds[l];
            const T y0 = sy[l]*dc[l] + sz[l]*ds[l];
            const T z0 = sz[l]*dc[l] - sy[l]*ds[l];
            sa[l] = a0*vc[l] - z0*vs[l];
            sx[l] = x0*vc[l] + y0*vs[l];
            sy[l] = y0*vc[l] - x0*vs[l];
            sz[l] = z0*vc[l] + a0*vs[l];
            px[l] += tl[l] * (sx[l]*sx[l] + sa[l]*sa[l] - T(0.5));
            py[l] += tl[l] * (sx[l]*sy[l] + sa[l]*sz[l]);
            pz[l] += tl[l] * (sx[l]*sz[l] - sa[l]*sy[l]);
        }
        for (int l = 0; l < W; ++l) {
            T* o = out + 3 * (starts[l] + i);
            o[0] = px[l]; o[1] = py[l]; o[2] = pz[l];
        }
    }
}

}  // namespace gapdb
