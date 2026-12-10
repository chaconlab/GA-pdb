// SPDX-License-Identifier: MIT
//
// Cartesian -> internal coordinates. The inverse of backbone.hpp's
// build_n2c(), using the same index convention (see backbone.hpp).
//
// Both angle extractions use atan2 rather than acos. The original
// dihedralfind() in construct_serial*.cpp normalised two plane normals, took
// acos of their clamped dot product, then recovered the sign from a separate
// triple product. That form loses relative precision as the angle approaches
// 0 or pi (where acos has unbounded derivative), needs the clamp to survive
// round-off pushing |cos| past 1, and branches. The atan2 form below is
// accurate across the whole range, needs no clamp, and has no branch.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "gapdb/backbone.hpp"

namespace gapdb {

namespace detail {

template <class T>
struct Vec3 {
    T x, y, z;
};

template <class T>
inline Vec3<T> vsub(const T* x, const T* y, const T* z, std::size_t a,
                    std::size_t b) {
    return {x[a] - x[b], y[a] - y[b], z[a] - z[b]};
}

template <class T>
inline T vdot(const Vec3<T>& a, const Vec3<T>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <class T>
inline Vec3<T> vcross(const Vec3<T>& a, const Vec3<T>& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

template <class T>
inline T vnorm(const Vec3<T>& a) {
    return std::sqrt(vdot(a, a));
}

}  // namespace detail

// Exterior angle between consecutive bond vectors, i.e. pi minus the valence
// angle at the shared atom -- exactly the quantity build_n2c() consumes as
// val[]. Stable at both 0 and pi.
template <class T>
inline T exterior_angle(const detail::Vec3<T>& b_prev,
                        const detail::Vec3<T>& b_cur) {
    const auto c = detail::vcross(b_prev, b_cur);
    return std::atan2(detail::vnorm(c), detail::vdot(b_prev, b_cur));
}

// Torsion of four points about the p1-p2 axis, in radians, range (-pi, pi].
template <class T>
inline T torsion(const detail::Vec3<T>& b0, const detail::Vec3<T>& b1,
                 const detail::Vec3<T>& b2) {
    const T n = detail::vnorm(b1);
    const detail::Vec3<T> u{b1.x / n, b1.y / n, b1.z / n};
    const T d0 = detail::vdot(b0, u), d2 = detail::vdot(b2, u);
    const detail::Vec3<T> v{b0.x - d0 * u.x, b0.y - d0 * u.y, b0.z - d0 * u.z};
    const detail::Vec3<T> w{b2.x - d2 * u.x, b2.y - d2 * u.y, b2.z - d2 * u.z};
    return std::atan2(detail::vdot(detail::vcross(u, v), w), detail::vdot(v, w));
}

// Recover internal coordinates from an SoA coordinate array.
//
// Slots that carry no internal coordinate (bond[0], val[0..1], dih[0..2]) are
// zeroed; they are the lab-frame degrees of freedom. Feeding the result
// straight back into prepare() + build_n2c() reproduces the input up to a
// rigid motion -- see tests/test_roundtrip.cpp.
template <class T>
inline void to_internal(const T* __restrict x, const T* __restrict y,
                        const T* __restrict z, std::size_t n, ICChain<T>& ic) {
    using detail::Vec3;
    ic.resize(n);
    if (n < 2) return;

    for (std::size_t i = 1; i < n; ++i) {
        const Vec3<T> b = detail::vsub(x, y, z, i, i - 1);
        ic.bond[i] = detail::vnorm(b);
    }
    for (std::size_t i = 2; i < n; ++i) {
        const Vec3<T> bp = detail::vsub(x, y, z, i - 1, i - 2);
        const Vec3<T> bc = detail::vsub(x, y, z, i, i - 1);
        ic.val[i] = exterior_angle(bp, bc);
    }
    for (std::size_t i = 3; i < n; ++i) {
        // dih[i] is the torsion about bond i-1, i.e. atoms i-3..i.
        const Vec3<T> b0 = detail::vsub(x, y, z, i - 3, i - 2);
        const Vec3<T> b1 = detail::vsub(x, y, z, i - 1, i - 2);
        const Vec3<T> b2 = detail::vsub(x, y, z, i, i - 1);
        ic.dih[i] = torsion(b0, b1, b2);
    }
}

}  // namespace gapdb
