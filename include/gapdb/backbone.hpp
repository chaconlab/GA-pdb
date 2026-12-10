// SPDX-License-Identifier: MIT
//
// Internal coordinates <-> Cartesian for protein backbones, via contracted
// spinor products (Chys & Chacon, JCC 2012).
//
// INDEX CONVENTION
// ----------------
// Atoms are indexed 0..n-1. Bond i joins atom i-1 to atom i, for i in [1,n).
// Arrays are sized n with slot 0 unused, so that a bond, its valence angle and
// its dihedral all share one index (this is the convention of the original
// construct_serial* sources, and it avoids an i+1 in the hot loop).
//
//   bond[i] = |x_i - x_{i-1}|
//   val[i]  = pi - (valence angle at atom i-1)    <-- SUPPLEMENT, see note
//   dih[i]  = dihedral about bond i-1, i.e. the torsion of atoms i-3..i
//
// The supplement convention for val[] is what the construction scheme needs:
// the z-axis rotor turns the incoming bond by the *exterior* angle. Callers
// working with real valence angles should pass pi - theta. Verified
// empirically: valence angle at atom j == pi - val[j+1].
//
// val[1], dih[1] and dih[2] do not correspond to any internal coordinate --
// a dihedral needs four atoms, a valence angle three. They only fix the
// initial orientation of the chain in the lab frame, and are free parameters.

#pragma once

#include <cstddef>
#include <vector>

#include "gapdb/spinor.hpp"

namespace gapdb {

// Raw internal coordinates, angles in radians.
template <class T>
struct ICChain {
    std::vector<T> bond, val, dih;  // all sized n_atoms, slot 0 unused

    std::size_t n_atoms() const { return bond.size(); }

    void resize(std::size_t n) {
        bond.assign(n, T(0));
        val.assign(n, T(0));
        dih.assign(n, T(0));
    }
};

// Build-ready form: half-angle rotors and pre-doubled bond lengths.
//
// The three streams are kept separate on purpose. Bond lengths and valence
// angles are fixed by covalent geometry and do not change between
// conformations, so prepare_bond() and prepare_val() are called once while
// prepare_dih() runs per conformation. The original AOSv5 loop recomputed the
// valence sincos on every run, which is half the trigonometry wasted.
template <class T>
struct ICPrepared {
    std::vector<T> two_l;            // 2 * bond[i]; the 2 of Eq. 36 folded in
    std::vector<HalfRot<T>> rdih;    // (cos, sin) of dih[i]/2
    std::vector<HalfRot<T>> rval;    // (cos, sin) of val[i]/2

    std::size_t n_atoms() const { return two_l.size(); }

    void resize(std::size_t n) {
        two_l.assign(n, T(0));
        rdih.assign(n, half_identity<T>());
        rval.assign(n, half_identity<T>());
    }
};

template <class T>
inline void prepare_bond(const std::vector<T>& bond, ICPrepared<T>& out) {
    const std::size_t n = bond.size();
    out.two_l.resize(n);
    for (std::size_t i = 0; i < n; ++i) out.two_l[i] = T(2) * bond[i];
}

template <class T>
inline void prepare_half(const std::vector<T>& ang,
                         std::vector<HalfRot<T>>& out) {
    const std::size_t n = ang.size();
    out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const T h = T(0.5) * ang[i];
        out[i] = {std::cos(h), std::sin(h)};
    }
}

template <class T>
inline void prepare(const ICChain<T>& ic, ICPrepared<T>& out) {
    prepare_bond(ic.bond, out);
    prepare_half(ic.dih, out.rdih);
    prepare_half(ic.val, out.rval);
}

// Forward construction, N-terminus to C-terminus. Paper Eq. 20:
//     x_i = x_{i-1} + k_i * B[i] * sigma_1
// Coordinates are written SoA. renorm_stride = 0 disables renormalisation
// (correct for double precision at any chain length the paper tested);
// a small stride bounds drift in single precision.
template <class T>
inline void build_n2c(const ICPrepared<T>& p, T* __restrict x, T* __restrict y,
                      T* __restrict z, T x0 = T(0), T y0 = T(0), T z0 = T(0),
                      std::size_t renorm_stride = 0) {
    const std::size_t n = p.n_atoms();
    if (n == 0) return;
    x[0] = x0;
    y[0] = y0;
    z[0] = z0;
    if (n == 1) return;

    // First bond starts from identity, so use the cheap specialisation.
    Spinor<T> B = advance_from_identity(p.rdih[1], p.rval[1]);
    T bx, by, bz;
    bond_vector(B, p.two_l[1], bx, by, bz);
    x[1] = x[0] + bx;
    y[1] = y[0] + by;
    z[1] = z[0] + bz;

    for (std::size_t i = 2; i < n; ++i) {
        B = advance(B, p.rdih[i], p.rval[i]);
        if (renorm_stride && (i % renorm_stride) == 0) normalize(B);
        bond_vector(B, p.two_l[i], bx, by, bz);
        x[i] = x[i - 1] + bx;
        y[i] = y[i - 1] + by;
        z[i] = z[i - 1] + bz;
    }
}

// Build atoms [s, e) walking forward from the state at atom s.
//
// The recursion carries exactly one piece of state -- a position and the
// accumulated spinor -- so an anchor holding (x0, B0) lets a block start
// already placed. That removes the frame-matching pass the alternative needs,
// and it is the minimum state a thread needs to take a block on its own.
template <class T>
inline void build_fwd(const ICPrepared<T>& p, std::size_t s, std::size_t e,
                      T x0, T y0, T z0, Spinor<T> B, T* __restrict x,
                      T* __restrict y, T* __restrict z) {
    if (e <= s) return;
    x[0] = x0;
    y[0] = y0;
    z[0] = z0;
    T bx, by, bz;
    for (std::size_t i = s + 1; i < e; ++i) {
        B = advance(B, p.rdih[i], p.rval[i]);
        bond_vector(B, p.two_l[i], bx, by, bz);
        const std::size_t k = i - s;
        x[k] = x[k - 1] + bx;
        y[k] = y[k - 1] + by;
        z[k] = z[k - 1] + bz;
    }
}

// Build atoms [s, e) walking backward from the state at atom e -- that is,
// from the NEXT boundary's anchor, not from anything inside the block.
//
// Undoing a step needs no reverse kernel: retreat() negates one sine, and the
// position steps back by the bond vector the current spinor already gives. So
// both directions run off a single state per boundary, which is what keeps
// the anchor at 6 degrees of freedom rather than 9.
template <class T>
inline void build_bwd(const ICPrepared<T>& p, std::size_t s, std::size_t e,
                      T xe, T ye, T ze, Spinor<T> B, T* __restrict x,
                      T* __restrict y, T* __restrict z) {
    if (e <= s) return;
    T cx = xe, cy = ye, cz = ze;
    T bx, by, bz;
    for (std::size_t i = e; i > s; --i) {
        bond_vector(B, p.two_l[i], bx, by, bz);
        cx -= bx;
        cy -= by;
        cz -= bz;
        B = retreat(B, p.rdih[i], p.rval[i]);
        const std::size_t k = i - 1 - s;
        x[k] = cx;
        y[k] = cy;
        z[k] = cz;
    }
}

// Advance a state across [s, e) without emitting coordinates: what the
// encoder needs to know the anchor of the next block.
template <class T>
inline Spinor<T> advance_state(const ICPrepared<T>& p, std::size_t s,
                               std::size_t e, Spinor<T> B, T& x, T& y, T& z) {
    T bx, by, bz;
    for (std::size_t i = s + 1; i <= e; ++i) {
        B = advance(B, p.rdih[i], p.rval[i]);
        bond_vector(B, p.two_l[i], bx, by, bz);
        x += bx;
        y += by;
        z += bz;
    }
    return B;
}

// Remap internal coordinates so that running build_n2c() on the result walks
// the chain from the C-terminus to the N-terminus.
//
// Reversed bond k joins reversed atoms k-1 -> k, which are original atoms
// n-k -> n-1-k; so reversed bond k is original bond n-k traversed backwards.
// Propagating that through the index convention above:
//
//     bond_rev[k] = bond[n-k]        reversed bond k == original bond n-k
//     val_rev[k]  = val[n-k+1]       valence at original atom n-k
//     dih_rev[k]  = dih[n-k+2]       dihedral about original bond n-k+1
//
// Out-of-range sources are the frame degrees of freedom noted at the top of
// this file and are left at zero. A dihedral is invariant under reversal of
// its four atoms, so no sign changes are needed anywhere.
//
// This is why there is no separate reverse kernel: Ct->Nt is the same verified
// forward kernel fed a remapped index sequence. Verified to 9e-13 degrees on
// signed dihedrals (which would expose a mirror image) up to n = 301.
//
// The resulting chain is built in its own lab frame; superimpose it onto the
// C-terminal anchor to place it.
template <class T>
inline ICChain<T> reverse_ic(const ICChain<T>& ic) {
    const std::size_t n = ic.n_atoms();
    ICChain<T> r;
    r.resize(n);
    const auto at = [n](const std::vector<T>& v, std::size_t i) -> T {
        return (i >= 1 && i < n) ? v[i] : T(0);
    };
    for (std::size_t k = 1; k < n; ++k) {
        r.bond[k] = at(ic.bond, n - k);
        r.val[k] = at(ic.val, n - k + 1);
        r.dih[k] = at(ic.dih, n - k + 2);
    }
    return r;
}

}  // namespace gapdb
