// SPDX-License-Identifier: MIT
//
// Throughput of the spinor construction kernel, reported as atoms/s so the
// numbers are comparable across chain lengths and against the timings quoted
// in the original construct_serial* headers.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/batch.hpp"
#include "gapdb/internal.hpp"

using namespace gapdb;

template <class T>
static double run(const char* label, std::size_t n_res, std::size_t runs) {
    const std::size_t n = 3 * n_res;
    ICChain<T> ic;
    ic.resize(n);
    const T deg = T(M_PI) / T(180);
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3*r+1 < n) { ic.bond[3*r+1]=T(1.458); ic.val[3*r+1]=T(M_PI)-T(121.7)*deg; ic.dih[3*r+1]=T(180)*deg; }
        if (3*r+2 < n) { ic.bond[3*r+2]=T(1.523); ic.val[3*r+2]=T(M_PI)-T(111.2)*deg; ic.dih[3*r+2]=T(-57)*deg; }
        if (3*r+3 < n) { ic.bond[3*r+3]=T(1.328); ic.val[3*r+3]=T(M_PI)-T(117.2)*deg; ic.dih[3*r+3]=T(-47)*deg; }
    }

    // Bond lengths and valence angles are fixed by covalent geometry, so they
    // are prepared once. Only the dihedral rotors are refreshed per
    // conformation -- that split is the point of ICPrepared.
    ICPrepared<T> p;
    prepare_bond(ic.bond, p);
    prepare_half(ic.val, p.rval);

    std::vector<T> x(n), y(n), z(n);
    double t_full = 0, t_build = 0;

    for (std::size_t k = 0; k < runs; ++k) {
        auto a = std::chrono::steady_clock::now();
        prepare_half(ic.dih, p.rdih);          // the per-conformation part
        auto b = std::chrono::steady_clock::now();
        build_n2c(p, x.data(), y.data(), z.data());
        auto c = std::chrono::steady_clock::now();
        t_full += std::chrono::duration<double>(c - a).count();
        t_build += std::chrono::duration<double>(c - b).count();
    }

    const double atoms = double(n) * double(runs);
    std::printf("  %-8s n_res=%-5zu runs=%-7zu  total %6.3f s   %7.1f Matom/s"
                "  (build only %7.1f Matom/s)\n",
                label, n_res, runs, t_full, atoms / t_full / 1e6,
                atoms / t_build / 1e6);
    // Keep the result alive so nothing is optimised away.
    if (x[n - 1] == T(12345.6789)) std::printf("");
    return atoms / t_full / 1e6;
}

template <class T>
static void run_batch(const char* label, std::size_t n_res, std::size_t n_conf,
                      unsigned threads, double baseline) {
    const std::size_t n = 3 * n_res;
    const T deg = T(M_PI) / T(180);
    std::vector<T> bond(n, T(0)), val(n, T(0));
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3*r+1 < n) { bond[3*r+1]=T(1.458); val[3*r+1]=T(M_PI)-T(121.7)*deg; }
        if (3*r+2 < n) { bond[3*r+2]=T(1.523); val[3*r+2]=T(M_PI)-T(111.2)*deg; }
        if (3*r+3 < n) { bond[3*r+3]=T(1.328); val[3*r+3]=T(M_PI)-T(117.2)*deg; }
    }
    std::vector<T> dih(n_conf * n, T(0)), out(n_conf * n * 3, T(0));
    for (std::size_t b = 0; b < n_conf; ++b)
        for (std::size_t i = 3; i < n; ++i)
            dih[b*n+i] = T(((i * 37 + b * 11) % 360) - 180) * deg;

    auto a = std::chrono::steady_clock::now();
    build_batch(bond, val, dih.data(), n_conf, out.data(), threads);
    auto b = std::chrono::steady_clock::now();
    const double t = std::chrono::duration<double>(b - a).count();
    const double rate = double(n) * double(n_conf) / t / 1e6;
    std::printf("  %-8s n_res=%-5zu conf=%-6zu threads=%-3s %6.3f s  %8.1f Matom/s",
                label, n_res, n_conf,
                threads ? std::to_string(threads).c_str() : "auto", t, rate);
    if (baseline > 0) std::printf("   %5.2fx", rate / baseline);
    std::printf("\n");
    if (out[out.size()-1] == T(12345.6789)) std::printf("");
}

template <class T>
static void run_tiled(const char* label, std::size_t n_res, std::size_t n_conf,
                      unsigned threads, double baseline) {
    constexpr int W = gapdb::batch_width<T>::value;
    const std::size_t n = 3 * n_res;
    const std::size_t n_tiles = (n_conf + W - 1) / W;
    const T deg = T(M_PI) / T(180);
    std::vector<T> bond(n, T(0)), val(n, T(0));
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3*r+1 < n) { bond[3*r+1]=T(1.458); val[3*r+1]=T(M_PI)-T(121.7)*deg; }
        if (3*r+2 < n) { bond[3*r+2]=T(1.523); val[3*r+2]=T(M_PI)-T(111.2)*deg; }
        if (3*r+3 < n) { bond[3*r+3]=T(1.328); val[3*r+3]=T(M_PI)-T(117.2)*deg; }
    }
    std::vector<T> dih(n_tiles * n * W, T(0)), out(n_tiles * n * 3 * W, T(0));
    for (std::size_t t = 0; t < n_tiles; ++t)
        for (std::size_t i = 3; i < n; ++i)
            for (int l = 0; l < W; ++l)
                dih[(t * n + i) * W + l] = T(((i*37 + t*11 + l*7) % 360) - 180) * deg;

    auto a = std::chrono::steady_clock::now();
    build_batch_tiled(bond, val, dih.data(), n_tiles, out.data(), threads);
    auto b = std::chrono::steady_clock::now();
    const double tt = std::chrono::duration<double>(b - a).count();
    const double rate = double(n) * double(n_tiles) * W / tt / 1e6;
    std::printf("  %-8s n_res=%-5zu conf=%-6zu threads=%-3s %6.3f s  %8.1f Matom/s   %5.2fx\n",
                label, n_res, n_tiles * W,
                threads ? std::to_string(threads).c_str() : "auto", tt, rate,
                rate / baseline);
    if (out[out.size()-1] == T(12345.6789)) std::printf("");
}

int main(int argc, char** argv) {
    std::size_t n_res = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 300;
    std::size_t runs = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 100000;
    std::printf("spinor backbone construction, N->C\n");
    std::printf("hardware_concurrency = %u\n\n", std::thread::hardware_concurrency());

    std::printf("single chain, one conformation at a time:\n");
    const double base_d = run<double>("double", n_res, runs);
    const double base_f = run<float>("float", n_res, runs);

    std::printf("\nbatched over conformations (AoSoA: %d lanes f64, %d f32),\n"
                "speedup relative to the scalar path measured just above:\n",
                gapdb::batch_width<double>::value,
                gapdb::batch_width<float>::value);
    // Baseline for the speedup column: the scalar path measured above, as
    // Matom/s including its per-conformation trigonometry.
    // conf chosen so the batch does comparable total work to the loop above,
    // otherwise the measurement is too short to be meaningful.
    const std::size_t conf = runs;
    for (unsigned th : {1u, 2u, 4u, 0u})
        run_batch<double>("double", n_res, conf, th, base_d);
    std::printf("\n");
    for (unsigned th : {1u, 2u, 4u, 0u})
        run_batch<float>("float", n_res, conf, th, base_f);

    std::printf("\nsame, but with lane-contiguous input (no transpose):\n");
    for (unsigned th : {1u, 0u}) run_tiled<double>("double", n_res, conf, th, base_d);
    for (unsigned th : {1u, 0u}) run_tiled<float>("float", n_res, conf, th, base_f);
    return 0;
}
