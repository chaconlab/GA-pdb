// SPDX-License-Identifier: MIT
//
// Validates the closed-form cost map against the general 7-component rotor
// path. Reads a gzipped mmCIF structure via gapdb::io when gemmi is enabled,
// or builds a synthetic protein backbone when built without gemmi.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/costmap.hpp"
#ifdef GAPDB_HAVE_GEMMI
#include "gapdb/io.hpp"
#endif

using namespace gapdb;
using T = double;

int main(int argc, char** argv) {
    std::vector<T> x, y, z;
    const char* label = "synthetic 150-res chain";
#ifdef GAPDB_HAVE_GEMMI
    const char* path = argc > 1 ? argv[1] : "data/pdb_continuous100/135L.cif.gz";
    label = path;
    const Structure st = read_structure(path);
    st.split_backbone_soa(x, y, z);
#else
    (void)argc; (void)argv;
    constexpr std::size_t n_res = 150, n_atoms = 3 * n_res;
    constexpr T deg = T(M_PI / 180.0);
    ICChain<T> ic;
    ic.resize(n_atoms);
    std::mt19937 rng(42);
    std::uniform_real_distribution<T> u(-T(M_PI), T(M_PI));
    const T bl[3] = {T(1.328), T(1.458), T(1.523)};
    const T va[3] = {T(M_PI) - T(117.2) * deg, T(M_PI) - T(121.7) * deg,
                     T(M_PI) - T(111.2) * deg};
    for (std::size_t i = 1; i < n_atoms; ++i) ic.bond[i] = bl[i % 3];
    for (std::size_t i = 2; i < n_atoms; ++i) ic.val[i] = va[i % 3];
    for (std::size_t i = 3; i < n_atoms; ++i)
        ic.dih[i] = (i % 3 == 1) ? T(M_PI) : u(rng);
    ICPrepared<T> p;
    prepare(ic, p);
    x.resize(n_atoms); y.resize(n_atoms); z.resize(n_atoms);
    build_n2c(p, x.data(), y.data(), z.data());
#endif
    const std::size_t n = x.size() / 3;
    std::printf("%s: %zu complete residues\n", label, n);
    if (n < 10) { std::fprintf(stderr, "too few residues\n"); return 2; }

    // Fast path, unmasked so every pair is compared.
    std::vector<T> M(n * n, T(0));
    cost_map(x.data(), y.data(), z.data(), n, T(-1), M.data());

    // General path, replicating cost_maps_ga2.py exactly: both planes are
    // expressed in a frame centred on CA_i before forming the rotor.
    T worst = 0, lo = 1e30, hi = -1e30;
    std::size_t pairs = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const T ax = x[3*i], ay = y[3*i], az = z[3*i];
        const T bx = x[3*i+1], by = y[3*i+1], bz = z[3*i+1];
        const T cx = x[3*i+2], cy = y[3*i+2], cz = z[3*i+2];
        const auto P1 = ga_plane<T>(ax-bx, ay-by, az-bz, 0, 0, 0, cx-bx, cy-by, cz-bz);
        for (std::size_t j = i + 1; j < n; ++j) {
            const auto P2 = ga_plane<T>(
                x[3*j]-bx,   y[3*j]-by,   z[3*j]-bz,
                x[3*j+1]-bx, y[3*j+1]-by, z[3*j+1]-bz,
                x[3*j+2]-bx, y[3*j+2]-by, z[3*j+2]-bz);
            const T g = cost_general(P2, P1, T(0));
            worst = std::max(worst, std::fabs(g - M[i * n + j]));
            lo = std::min(lo, g);
            hi = std::max(hi, g);
            ++pairs;
        }
    }

    std::printf("pairs compared:                %zu\n", pairs);
    std::printf("max |closed form - general|:   %.3e\n", worst);
    std::printf("cost range:                    [%.6f, %.6f]  (paper: [0,2])\n", lo, hi);

    // Symmetry and zero diagonal.
    T asym = 0;
    for (std::size_t i = 0; i < n; ++i) {
        asym = std::max(asym, std::fabs(M[i * n + i]));
        for (std::size_t j = 0; j < n; ++j)
            asym = std::max(asym, std::fabs(M[i * n + j] - M[j * n + i]));
    }
    std::printf("max asymmetry + |diagonal|:    %.3e\n", asym);

    // Masking at the paper's 15 A cutoff must only ever zero entries.
    std::vector<T> Mc(n * n, T(0));
    cost_map(x.data(), y.data(), z.data(), n, T(15), Mc.data());
    std::size_t kept = 0;
    bool mask_ok = true;
    for (std::size_t i = 0; i < n * n; ++i) {
        if (Mc[i] != T(0)) { ++kept; if (std::fabs(Mc[i] - M[i]) > 1e-15) mask_ok = false; }
    }
    std::printf("entries kept at 15 A cutoff:   %zu / %zu (%.1f%%)\n", kept, n * n,
                100.0 * double(kept) / double(n * n));

    const bool pass = worst < 1e-12 && lo >= 0 && hi <= 2 && asym < 1e-15 && mask_ok;
    std::printf("\n%s\n", pass ? "ALL PASSED" : "FAILED");
    return pass ? 0 : 1;
}
