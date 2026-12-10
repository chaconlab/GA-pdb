// SPDX-License-Identifier: MIT
//
// Conformal geometric algebra orientational cost maps between residues.
//
// Reference: A. Pepe, J. Lasenby & P. Chacon, "Geometric algebra models of
// proteins for three-dimensional structure prediction", EasyChair preprint
// 8688 (2022). Equation numbers below refer to that preprint.
//
// Each residue contributes the plane through its {N, CA, C} triplet, as the
// CGA 4-blade Pi_i = A_i ^ B_i ^ C_i ^ n_inf (Eq. 4). The rotor taking one
// plane to another (Eq. 5) is scored by the cost function of Eq. 6, which
// measures how far the rotor is from the identity:
//
//     C(R) = l1 * <R_par ~R_par>_0 + l2 * <(R_perp - 1)(~R_perp - 1)>_0
//
// The published map uses l1 = 0, l2 = 1 -- purely orientational (Eq. 9).
//
// TWO NOTES ON THE PREPRINT
// -------------------------
// 1. Eq. 5 is printed as R = (1/<K>_0)(1 - Pi_i Pi_j). That normalisation is
//    wrong: since <K>_0 = 2 - 2c and the scalar part of (1 - Pi_i Pi_j) is
//    1 - c, it would make R's scalar part identically 1/2 for every pair, R
//    would not be a unit rotor, and the [0,2] bound the paper states would
//    not hold. The correct normalisation, used here and in the original
//    scripts, divides by sqrt(<K>_0).
//
// 2. With l1 = 0 the cost collapses to a closed form. Writing n_i for the unit
//    normal of residue i's plane, the unit rotor has scalar part cos(phi/2)
//    with cos(phi) = n_i . n_j, so
//
//        C = (R0 - 1)^2 + |R_biv|^2 = 2 - 2*cos(phi/2)
//
//    This is exact, not an approximation, and it is what cost_lambda0() below
//    computes. Consequences: the whole map is a Gram matrix of unit normals
//    followed by an elementwise transform -- one SYRK, not an O(N^2) loop of
//    7-component geometric products -- and the metric has a single degree of
//    freedom. It is blind to relative rotation about the shared normal and,
//    because cosine is even, to chirality.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace gapdb {

// ---------------------------------------------------------------------------
// Fast path: l1 = 0, the published map.
// ---------------------------------------------------------------------------

// Unit normal of the {N, CA, C} plane: normalize((N - CA) x (C - CA)).
// Atom layout is the same as backbone.hpp: 3 atoms per residue, N CA C.
template <class T>
inline void plane_normals(const T* __restrict x, const T* __restrict y,
                          const T* __restrict z, std::size_t n_res,
                          T* __restrict nx, T* __restrict ny,
                          T* __restrict nz) {
    for (std::size_t r = 0; r < n_res; ++r) {
        const std::size_t N = 3 * r, CA = 3 * r + 1, C = 3 * r + 2;
        const T ux = x[N] - x[CA], uy = y[N] - y[CA], uz = z[N] - z[CA];
        const T vx = x[C] - x[CA], vy = y[C] - y[CA], vz = z[C] - z[CA];
        T cx = uy * vz - uz * vy;
        T cy = uz * vx - ux * vz;
        T cz = ux * vy - uy * vx;
        const T inv = T(1) / std::sqrt(cx * cx + cy * cy + cz * cz);
        nx[r] = cx * inv;
        ny[r] = cy * inv;
        nz[r] = cz * inv;
    }
}

// C = 2 - 2*cos(phi/2) from cos(phi) = n_i . n_j, via the half-angle identity
// cos(phi/2) = sqrt((1 + cos phi)/2). Range [0, 2].
template <class T>
inline T cost_lambda0(T ndot) {
    // Guard only against round-off pushing the dot product outside [-1,1];
    // the clamp is never active for genuinely distinct unit normals.
    if (ndot > T(1)) ndot = T(1);
    if (ndot < T(-1)) ndot = T(-1);
    return T(2) - T(2) * std::sqrt((T(1) + ndot) * T(0.5));
}

// Full symmetric cost map. `cutoff` is the CA-CA distance beyond which the
// entry is zeroed (Eq. 9 uses 15 A); pass a non-positive value to disable
// masking. `out` is row-major n_res x n_res.
//
// This is the reference scalar form. The BLAS path computes the same thing as
// one SYRK over the normals plus an elementwise transform; see costmap.cpp.
template <class T>
inline void cost_map(const T* __restrict x, const T* __restrict y,
                     const T* __restrict z, std::size_t n_res, T cutoff,
                     T* __restrict out) {
    std::vector<T> nx(n_res), ny(n_res), nz(n_res);
    plane_normals(x, y, z, n_res, nx.data(), ny.data(), nz.data());
    const T cut2 = cutoff > T(0) ? cutoff * cutoff : T(0);

    for (std::size_t i = 0; i < n_res; ++i) {
        out[i * n_res + i] = T(0);
        const std::size_t cai = 3 * i + 1;
        for (std::size_t j = i + 1; j < n_res; ++j) {
            const std::size_t caj = 3 * j + 1;
            T v = T(0);
            if (cut2 > T(0)) {
                const T dx = x[cai] - x[caj], dy = y[cai] - y[caj],
                        dz = z[cai] - z[caj];
                if (dx * dx + dy * dy + dz * dz >= cut2) {
                    out[i * n_res + j] = out[j * n_res + i] = T(0);
                    continue;
                }
            }
            v = cost_lambda0(nx[i] * nx[j] + ny[i] * ny[j] + nz[i] * nz[j]);
            out[i * n_res + j] = out[j * n_res + i] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// General path: arbitrary l1, needed for the translational term and for the
// alternative rigid-body metrics explored in the original cost_maps_cay.py.
// Slower; kept for reference and to validate the fast path against.
// ---------------------------------------------------------------------------

// CGA plane through three points as a normalised 4-blade. Component order
// follows the original GAplane(): [e1234, e1245, e1345, e2345], of which the
// last three carry the normal as (P4, -P3, P2) and the first the offset.
template <class T>
struct Plane4 {
    T c[4];
};

template <class T>
inline Plane4<T> ga_plane(T a1, T a2, T a3, T b1, T b2, T b3, T c1, T c2,
                          T c3) {
    const T P1 = (a1 * b2 - a2 * b1) * c3 - (a1 * b3 - a3 * b1) * c2 +
                 (a2 * b3 - a3 * b2) * c1;
    const T P2 = -(a1 * b2 - a2 * b1 - (a1 - b1) * c2 + (a2 - b2) * c1);
    const T P3 = -(a1 * b3 - a3 * b1 - (a1 - b1) * c3 + (a3 - b3) * c1);
    const T P4 = -(a2 * b3 - a3 * b2 - (a2 - b2) * c3 + (a3 - b3) * c2);
    const T inv = T(1) / std::sqrt(P2 * P2 + P3 * P3 + P4 * P4);
    return {{P1 * inv, P2 * inv, P3 * inv, P4 * inv}};
}

// Eq. 5 + Eq. 6. lambda_r weights the translational part (l1/l2); pass 0 for
// the published purely orientational cost.
template <class T>
inline T cost_general(const Plane4<T>& C1, const Plane4<T>& C2, T lambda_r) {
    const T* p = C1.c;
    const T* q = C2.c;
    T P[7];
    P[0] = -q[1] * p[1] - q[2] * p[2] - q[3] * p[3];
    P[1] = q[2] * p[3] - q[3] * p[2];
    P[2] = -q[1] * p[3] + q[3] * p[1];
    P[3] = q[0] * p[3] - q[3] * p[0];
    P[4] = q[1] * p[2] - q[2] * p[1];
    P[5] = -q[0] * p[2] + q[2] * p[0];
    P[6] = q[0] * p[1] - q[1] * p[0];

    // sqrt, not <K>_0 -- see note 1 at the top of this file.
    const T inv = T(1) / std::sqrt(T(2) - T(2) * P[0]);
    const T R0 = (T(1) - P[0]) * inv;
    const T R1 = P[1] * inv, R2 = P[2] * inv, R3 = P[3] * inv;
    const T R4 = P[4] * inv, R5 = P[5] * inv, R6 = P[6] * inv;

    // Rotational term, then the translational one. The reverse flips the sign
    // of each bivector component, which is why these enter as +X^2.
    return (R0 - T(1)) * (R0 - T(1)) + R1 * R1 + R2 * R2 + R4 * R4 +
           lambda_r * (R3 * R3 + R5 * R5 + R6 * R6);
}

}  // namespace gapdb
