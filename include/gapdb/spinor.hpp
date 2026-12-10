// SPDX-License-Identifier: MIT
//
// Spinor (rotor) algebra for protein backbone construction.
//
// Reference: P. Chys & P. Chacon, "Spinor product computations for protein
// conformations", J. Comput. Chem. 33 (2012). Equation numbers below refer to
// that paper.
//
// The construction scheme (paper "Chain construction", Eq. 34) places every
// bond along sigma_1 = x_hat and alternates two single-axis rotations:
//
//     B(phi)_i  = (cos(phi/2), sin(phi/2), 0, 0)   -- rotation about x
//     B(theta)_i= (cos(theta/2), 0, 0, sin(theta/2)) -- rotation about z
//
// Both have two zero components, so each is stored as a 2-tuple (HalfRot)
// rather than a full spinor. The accumulated ("contracted", Eq. 16/20) spinor
// advances as
//
//     B[i] = B[i-1] * B(phi)_i * B(theta)_i          (Eq. 19/22)
//
// and the bond vector is recovered from the first column of the spinor-to-
// matrix conversion (Eq. 36) -- only the first column is needed because
// b_{i+1} = l_{i+1} * sigma_1 has two zero components.

#pragma once

#include <cmath>
#include <cstddef>

namespace gapdb {

// A rotor in G3 == unit quaternion. Component order (alpha, bx, by, bz)
// matches the paper's (alpha, b) convention; isomorphic to (w, x, y, z).
template <class T>
struct Spinor {
    T a, x, y, z;
};

// Half-angle rotor about a single basis axis: (cos(angle/2), sin(angle/2)).
// Which axis it refers to is encoded by the function that consumes it, not by
// the type -- see mul_x / mul_z.
template <class T>
struct HalfRot {
    T c, s;
};

template <class T>
constexpr Spinor<T> identity() {
    return {T(1), T(0), T(0), T(0)};
}

template <class T>
constexpr HalfRot<T> half_identity() {
    return {T(1), T(0)};
}

// t * R where R = (c, s, 0, 0) is a rotation about x. Paper Eq. 6 with
// b2 = (s, 0, 0).
template <class T>
inline Spinor<T> mul_x(const Spinor<T>& t, const HalfRot<T>& r) {
    return {t.a * r.c - t.x * r.s,
            t.x * r.c + t.a * r.s,
            t.y * r.c + t.z * r.s,
            t.z * r.c - t.y * r.s};
}

// t * R where R = (c, 0, 0, s) is a rotation about z. Paper Eq. 6 with
// b2 = (0, 0, s).
template <class T>
inline Spinor<T> mul_z(const Spinor<T>& t, const HalfRot<T>& r) {
    return {t.a * r.c - t.z * r.s,
            t.x * r.c + t.y * r.s,
            t.y * r.c - t.x * r.s,
            t.z * r.c + t.a * r.s};
}

// One step of the contracted-spinor recursion, Eq. 19/22:
//     B[i] = B[i-1] * B(phi)_i * B(theta)_i
// 16 multiplies, 8 adds. The dihedral rotor is applied before the valence
// rotor; that order is what lets the whole {B[i]} set be built from the
// initial bond frame without ever recomputing an axis (paper Fig. 8).
template <class T>
inline Spinor<T> advance(const Spinor<T>& t, const HalfRot<T>& dih,
                         const HalfRot<T>& val) {
    return mul_z(mul_x(t, dih), val);
}

// Inverse of one advance() step: B[i-1] from B[i].
//
// Undoing B[i] = B[i-1]·Rx(phi)·Rz(theta) means right-multiplying by the two
// inverses in reverse order, and a single-axis rotor inverts by negating its
// sine. So walking a chain backwards needs no reverse kernel and no remapped
// index sequence -- just the same rotors with one sign flipped.
template <class T>
inline Spinor<T> retreat(const Spinor<T>& t, const HalfRot<T>& dih,
                         const HalfRot<T>& val) {
    return mul_x(mul_z(t, {val.c, -val.s}), {dih.c, -dih.s});
}

// Specialisation of advance() for t == identity: saves 10 of the 16 multiplies
// on the first bond of a chain or of a block.
template <class T>
inline Spinor<T> advance_from_identity(const HalfRot<T>& dih,
                                       const HalfRot<T>& val) {
    return {dih.c * val.c,
            dih.s * val.c,
            -dih.s * val.s,
            dih.c * val.s};
}

// Bond vector b = R(s) * (two_l/2) * sigma_1, i.e. the first column of Eq. 36
// scaled by a bond length. The factor 2 that Eq. 36 carries out front is
// folded into the caller's bond length (two_l = 2 * l), which removes one
// multiply per coordinate from the inner loop.
template <class T>
inline void bond_vector(const Spinor<T>& s, T two_l, T& bx, T& by, T& bz) {
    bx = two_l * (s.x * s.x + s.a * s.a - T(0.5));
    by = two_l * (s.x * s.y + s.a * s.z);
    bz = two_l * (s.x * s.z - s.a * s.y);
}

// Full spinor product, Eq. 5/6. Only needed for block fixups and for composing
// rigid-body rotors; the hot construction loop uses mul_x / mul_z instead.
template <class T>
inline Spinor<T> mul(const Spinor<T>& p, const Spinor<T>& q) {
    return {p.a * q.a - p.x * q.x - p.y * q.y - p.z * q.z,
            p.a * q.x + p.x * q.a + p.y * q.z - p.z * q.y,
            p.a * q.y - p.x * q.z + p.y * q.a + p.z * q.x,
            p.a * q.z + p.x * q.y - p.y * q.x + p.z * q.a};
}

// Reverse spinor R^dagger (Eq. 2): negate the bivector part.
template <class T>
inline Spinor<T> reverse(const Spinor<T>& s) {
    return {s.a, -s.x, -s.y, -s.z};
}

template <class T>
inline T norm2(const Spinor<T>& s) {
    return s.a * s.a + s.x * s.x + s.y * s.y + s.z * s.z;
}

// Renormalise an accumulated spinor to a unit rotor. The paper reports that
// backward spinors need no renormalisation even at 30000 atoms in double
// precision; in single precision drift is measurable, so callers may apply
// this every K steps (see backbone.hpp renorm_stride).
template <class T>
inline void normalize(Spinor<T>& s) {
    const T inv = T(1) / std::sqrt(norm2(s));
    s.a *= inv;
    s.x *= inv;
    s.y *= inv;
    s.z *= inv;
}

// Rotate an arbitrary vector by the rotor: v' = R v R^dagger. Used for rigid
// body placement of a reconstructed block onto its anchor, not in the hot
// loop (the hot loop only ever rotates sigma_1, which bond_vector handles).
template <class T>
inline void rotate(const Spinor<T>& s, T vx, T vy, T vz, T& ox, T& oy, T& oz) {
    const T aa = s.a * s.a, xx = s.x * s.x, yy = s.y * s.y, zz = s.z * s.z;
    const T ax = s.a * s.x, ay = s.a * s.y, az = s.a * s.z;
    const T xy = s.x * s.y, xz = s.x * s.z, yz = s.y * s.z;
    ox = vx * (aa + xx - yy - zz) + vy * T(2) * (xy - az) + vz * T(2) * (xz + ay);
    oy = vx * T(2) * (xy + az) + vy * (aa - xx + yy - zz) + vz * T(2) * (yz - ax);
    oz = vx * T(2) * (xz - ay) + vy * T(2) * (yz + ax) + vz * (aa - xx - yy + zz);
}

// Rotation matrix (rows are the basis vectors) to spinor, by Shepperd's
// method: pick the branch with the largest denominator so the division is
// never by something small.
template <class T>
inline Spinor<T> spinor_of_matrix(const T m[3][3]) {
    const T tr = m[0][0] + m[1][1] + m[2][2];
    Spinor<T> q;
    if (tr > 0) {
        const T r = std::sqrt(T(1) + tr), f = T(0.5) / r;
        q = {T(0.5) * r, (m[2][1] - m[1][2]) * f, (m[0][2] - m[2][0]) * f,
             (m[1][0] - m[0][1]) * f};
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        const T r = std::sqrt(T(1) + m[0][0] - m[1][1] - m[2][2]), f = T(0.5) / r;
        q = {(m[2][1] - m[1][2]) * f, T(0.5) * r, (m[0][1] + m[1][0]) * f,
             (m[0][2] + m[2][0]) * f};
    } else if (m[1][1] > m[2][2]) {
        const T r = std::sqrt(T(1) - m[0][0] + m[1][1] - m[2][2]), f = T(0.5) / r;
        q = {(m[0][2] - m[2][0]) * f, (m[0][1] + m[1][0]) * f, T(0.5) * r,
             (m[1][2] + m[2][1]) * f};
    } else {
        const T r = std::sqrt(T(1) - m[0][0] - m[1][1] + m[2][2]), f = T(0.5) / r;
        q = {(m[1][0] - m[0][1]) * f, (m[0][2] + m[2][0]) * f,
             (m[1][2] + m[2][1]) * f, T(0.5) * r};
    }
    normalize(q);
    return q;
}

template <class T>
inline void matrix_of_spinor(const Spinor<T>& q, T m[3][3]) {
    const T aa = q.a*q.a, xx = q.x*q.x, yy = q.y*q.y, zz = q.z*q.z;
    const T ax = q.a*q.x, ay = q.a*q.y, az = q.a*q.z;
    const T xy = q.x*q.y, xz = q.x*q.z, yz = q.y*q.z;
    m[0][0]=aa+xx-yy-zz; m[0][1]=T(2)*(xy-az);  m[0][2]=T(2)*(xz+ay);
    m[1][0]=T(2)*(xy+az); m[1][1]=aa-xx+yy-zz;  m[1][2]=T(2)*(yz-ax);
    m[2][0]=T(2)*(xz-ay); m[2][1]=T(2)*(yz+ax); m[2][2]=aa-xx-yy+zz;
}

// --------------------------------------------------------------------------
// Storing a spinor
// --------------------------------------------------------------------------
//
// A unit spinor has 3 degrees of freedom, so an anchor holding a position and
// a spinor is 6 -- against the 9 numbers three atoms spend on the same frame,
// with the surplus duplicating bond lengths and an angle the IC stream already
// carries.
//
// The encoding is "smallest three": drop the largest-magnitude component,
// which is recoverable from the unit constraint, and store the other three.
// Dropping the largest is what keeps it well conditioned -- that component is
// at least 1/2 in magnitude, so recovering it by a square root never divides
// by something small, and the three kept components are bounded by 1/sqrt(2).
// Naively storing the bivector and recovering the scalar fails exactly where
// the scalar is near zero.
template <class T>
struct PackedSpinor {
    unsigned largest;      // 0..3, which component was dropped
    std::uint32_t c[3];    // the others, quantised
};

template <class T>
inline PackedSpinor<T> pack_spinor(const Spinor<T>& s, unsigned bits) {
    const T v[4] = {s.a, s.x, s.y, s.z};
    unsigned big = 0;
    for (unsigned i = 1; i < 4; ++i)
        if (std::fabs(v[i]) > std::fabs(v[big])) big = i;
    // Fix the dropped component's sign to positive so it need not be stored.
    const T sign = v[big] < 0 ? T(-1) : T(1);
    const T k = T(0.7071067811865476);      // 1/sqrt(2)
    const T levels = T((std::uint32_t(1) << bits) - 1);
    PackedSpinor<T> out;
    out.largest = big;
    unsigned j = 0;
    for (unsigned i = 0; i < 4; ++i) {
        if (i == big) continue;
        T u = sign * v[i] / k;              // into [-1, 1]
        if (u < T(-1)) u = T(-1);
        if (u > T(1)) u = T(1);
        out.c[j++] = std::uint32_t(std::llround((u + T(1)) * T(0.5) * levels));
    }
    return out;
}

template <class T>
inline Spinor<T> unpack_spinor(const PackedSpinor<T>& p, unsigned bits) {
    const T k = T(0.7071067811865476);
    const T levels = T((std::uint32_t(1) << bits) - 1);
    T v[4];
    T sum = 0;
    unsigned j = 0;
    for (unsigned i = 0; i < 4; ++i) {
        if (i == p.largest) continue;
        const T u = T(p.c[j++]) / levels * T(2) - T(1);
        v[i] = u * k;
        sum += v[i] * v[i];
    }
    v[p.largest] = std::sqrt(sum < T(1) ? T(1) - sum : T(0));
    Spinor<T> s{v[0], v[1], v[2], v[3]};
    normalize(s);                            // quantisation breaks the norm
    return s;
}

}  // namespace gapdb
