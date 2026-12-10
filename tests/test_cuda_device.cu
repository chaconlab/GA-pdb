// SPDX-License-Identifier: MIT
//
// End-to-end check of the CUDA backend on a real device.
//
// Built only with -DGAPDB_ENABLE_CUDA=ON. Closes the gap left by host-shim
// and mock-runtime tests: exercises real allocations, H2D/D2H transfers,
// kernel launches, warp divergence, bidirectional blending under quantisation,
// launch configurations, error cleanup, and real protein backbones on a GPU.
//
// Run it with:
//   cmake -B build -DGAPDB_ENABLE_CUDA=ON && cmake --build build
//   ctest --test-dir build --output-on-failure

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/codec.hpp"
#include "gapdb/internal.hpp"
#ifdef GAPDB_HAVE_GEMMI
#include "gapdb/io.hpp"
#endif
#include "../src/backbone_cuda.cu"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-50s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

// Host reference matching decode_blocks() semantics: build_fwd, plus build_bwd
// linearly blended when can_blend[k] && len >= 8. Also reports the largest
// disagreement between forward and backward passes so tests can confirm that
// blending was non-trivial.
static void host_decode_blocks(const std::vector<std::uint32_t>& starts,
                               const ICPrepared<double>& p,
                               const std::vector<double>& spos,
                               const std::vector<double>& srot,
                               const std::vector<std::uint8_t>& can_blend,
                               std::vector<double>& out,
                               double* max_fb_diff = nullptr) {
    const std::size_t nblk = can_blend.size();
    const std::size_t n = p.n_atoms();
    out.assign(3 * n, 0.0);
    double fb_worst = 0.0;
    std::vector<double> fx, fy, fz, bx, by, bz;
    for (std::size_t k = 0; k < nblk; ++k) {
        const std::size_t s = starts[k], e = starts[k + 1];
        const std::size_t len = e - s;
        if (len == 0) continue;
        fx.resize(len); fy.resize(len); fz.resize(len);
        const Spinor<double> B0{srot[4 * k], srot[4 * k + 1],
                                srot[4 * k + 2], srot[4 * k + 3]};
        build_fwd(p, s, e, spos[3 * k], spos[3 * k + 1], spos[3 * k + 2], B0,
                  fx.data(), fy.data(), fz.data());
        if (can_blend[k] && len >= 8) {
            bx.resize(len); by.resize(len); bz.resize(len);
            const Spinor<double> B1{srot[4 * (k + 1)], srot[4 * (k + 1) + 1],
                                    srot[4 * (k + 1) + 2], srot[4 * (k + 1) + 3]};
            build_bwd(p, s, e, spos[3 * (k + 1)], spos[3 * (k + 1) + 1],
                      spos[3 * (k + 1) + 2], B1, bx.data(), by.data(), bz.data());
            const double inv = 1.0 / double(len - 1);
            for (std::size_t j = 0; j < len; ++j) {
                fb_worst = std::max({fb_worst, std::fabs(fx[j] - bx[j]),
                                     std::fabs(fy[j] - by[j]),
                                     std::fabs(fz[j] - bz[j])});
                const double w = double(j) * inv;
                out[3 * (s + j)] = (1.0 - w) * fx[j] + w * bx[j];
                out[3 * (s + j) + 1] = (1.0 - w) * fy[j] + w * by[j];
                out[3 * (s + j) + 2] = (1.0 - w) * fz[j] + w * bz[j];
            }
        } else {
            for (std::size_t j = 0; j < len; ++j) {
                out[3 * (s + j)] = fx[j];
                out[3 * (s + j) + 1] = fy[j];
                out[3 * (s + j) + 2] = fz[j];
            }
        }
    }
    if (max_fb_diff) *max_fb_diff = fb_worst;
}

static void flatten_rotors(const ICPrepared<double>& p,
                           std::vector<double>& rdih,
                           std::vector<double>& rval) {
    const std::size_t n = p.n_atoms();
    rdih.resize(2 * n);
    rval.resize(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        rdih[2 * i] = p.rdih[i].c; rdih[2 * i + 1] = p.rdih[i].s;
        rval[2 * i] = p.rval[i].c; rval[2 * i + 1] = p.rval[i].s;
    }
}

static double max_abs_diff(const std::vector<double>& a,
                           const std::vector<double>& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

static double rmsd_of(const std::vector<double>& a,
                      const std::vector<double>& b) {
    double s = 0.0;
    const std::size_t n = a.size() / 3;
    for (std::size_t i = 0; i < n; ++i) {
        for (int c = 0; c < 3; ++c) {
            const double d = a[3 * i + c] - b[3 * i + c];
            s += d * d;
        }
    }
    return n ? std::sqrt(s / double(n)) : 0.0;
}

// Quantise an ICChain the way codec.hpp does: per-class mean covalent bond
// lengths, 10-bit valence angles, 11-bit torsions.
static ICChain<double> quantise_ic(const ICChain<double>& ic,
                                   unsigned v_bits = 10, unsigned t_bits = 11) {
    const std::size_t n = ic.n_atoms();
    double mean[3] = {0, 0, 0};
    std::size_t cnt[3] = {0, 0, 0};
    for (std::size_t i = 1; i < n; ++i) {
        if (ic.bond[i] < kCNMin || ic.bond[i] > 2.0) continue;
        mean[i % 3] += ic.bond[i];
        ++cnt[i % 3];
    }
    for (int c = 0; c < 3; ++c) mean[c] = cnt[c] ? mean[c] / double(cnt[c]) : 1.4;
    ICChain<double> q;
    q.resize(n);
    // Preserve frame-setting head angles (val[1], dih[1], dih[2]); to_internal()
    // sets them to 0, while synthetic chains may set them non-zero.
    if (n > 1) { q.val[1] = ic.val[1]; q.dih[1] = ic.dih[1]; }
    if (n > 2) { q.dih[2] = ic.dih[2]; }
    for (std::size_t i = 1; i < n; ++i) q.bond[i] = mean[i % 3];
    for (std::size_t i = 2; i < n; ++i)
        q.val[i] = detail::quant(ic.val[i], 0.0, M_PI, v_bits);
    for (std::size_t i = 3; i < n; ++i)
        q.dih[i] = detail::quant(ic.dih[i], -M_PI, M_PI, t_bits);
    return q;
}

// Load a gzipped PDB or mmCIF backbone via C++ gemmi when enabled.
static bool load_pdb_backbone(const char* path, std::vector<double>& xyz) {
#ifdef GAPDB_HAVE_GEMMI
    try {
        const Structure st = read_structure(path);
        xyz = st.backbone;
        return xyz.size() >= 9;
    } catch (...) {
        return false;
    }
#else
    (void)path;
    (void)xyz;
    return false;
#endif
}

// Realistic synthetic protein backbone (canonical N-CA / CA-C / C-N bond
// lengths with ~0.006 A thermal sd, canonical valence angles, trans omega,
// random phi/psi), suitable for testing codec quantisation.
static ICChain<double> make_protein_ic(std::size_t n_res, unsigned seed) {
    constexpr double deg = M_PI / 180.0;
    const std::size_t n = 3 * n_res;
    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> phi(-180.0 * deg, 180.0 * deg);
    std::normal_distribution<double> bj(0.0, 0.006);
    std::normal_distribution<double> vj(0.0, 1.5 * deg);
    for (std::size_t r = 0; r < n_res; ++r) {
        if (3 * r + 1 < n) {
            ic.bond[3 * r + 1] = 1.458 + bj(g);
            ic.val[3 * r + 1] = (r > 0) ? (M_PI - (121.7 * deg + vj(g))) : 0.0;
            ic.dih[3 * r + 1] = (r > 0) ? (180.0 * deg) : 0.0;
        }
        if (3 * r + 2 < n) {
            ic.bond[3 * r + 2] = 1.523 + bj(g);
            ic.val[3 * r + 2] = M_PI - (111.2 * deg + vj(g));
            ic.dih[3 * r + 2] = (r > 0) ? phi(g) : 0.0;
        }
        if (3 * r + 3 < n) {
            ic.bond[3 * r + 3] = 1.328 + bj(g);
            ic.val[3 * r + 3] = M_PI - (117.2 * deg + vj(g));
            ic.dih[3 * r + 3] = phi(g);
        }
    }
    return ic;
}

static ICChain<double> make_synthetic_ic(std::size_t n, unsigned seed) {
    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(seed);
    std::uniform_real_distribution<double> u(-M_PI, M_PI);
    for (std::size_t i = 1; i < n; ++i) {
        ic.bond[i] = 1.3 + 0.2 * ((i % 7) / 7.0);
        ic.val[i] = 0.5 + 1.0 * ((i % 5) / 5.0);
        ic.dih[i] = u(g);
    }
    return ic;
}

int main() {
    char buf[256];
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no CUDA device visible");
        return 0;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device: %s, cc %d.%d, SMs %d, maxThreadsPerBlock %d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.maxThreadsPerBlock);

    // ------------------------------------------------------------------------
    // 1. Continuous exact chains across grid sizes (including non-multiples
    //    of blockDim.x and large multi-SM grids).
    // ------------------------------------------------------------------------
    std::puts("\n== 1. exact continuous chains across grid sizes ==");
    for (std::size_t nblk : {1u, 50u, 129u, 1000u, 10000u}) {
        const std::size_t len = 30, n = nblk * len;
        ICChain<double> ic = make_synthetic_ic(n, 7 + unsigned(nblk));
        ICPrepared<double> p;
        prepare(ic, p);

        std::vector<double> ref(3 * n);
        {
            std::vector<double> x(n), y(n), z(n);
            build_fwd(p, 0, n, 0.0, 0.0, 0.0, identity<double>(), x.data(),
                      y.data(), z.data());
            for (std::size_t i = 0; i < n; ++i) {
                ref[3 * i] = x[i]; ref[3 * i + 1] = y[i]; ref[3 * i + 2] = z[i];
            }
        }
        std::vector<std::uint32_t> starts(nblk + 1);
        std::vector<double> spos(3 * (nblk + 1)), srot(4 * (nblk + 1));
        std::vector<std::uint8_t> can_blend(nblk, 0);
        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k <= nblk; ++k) {
            const std::size_t s = std::min(k * len, n - 1);
            starts[k] = std::uint32_t(k == nblk ? n : s);
            spos[3*k] = cx; spos[3*k+1] = cy; spos[3*k+2] = cz;
            srot[4*k] = B.a; srot[4*k+1] = B.x; srot[4*k+2] = B.y; srot[4*k+3] = B.z;
            if (k < nblk) {
                const std::size_t e = std::min((k + 1) * len, n - 1);
                B = advance_state(p, s, e, B, cx, cy, cz);
            }
        }
        starts[nblk] = std::uint32_t(n);
        for (std::size_t k = 0; k + 1 < nblk; ++k) can_blend[k] = 1;

        std::vector<double> rdih, rval;
        flatten_rotors(p, rdih, rval);

        std::vector<double> out(3 * n, 0.0);
        const cudaError_t err = gapdb::cuda::decode_blocks_device(
            starts.data(), p.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, out.data());
        if (err != cudaSuccess) {
            std::snprintf(buf, sizeof buf, "%s", cudaGetErrorString(err));
            check(false, "device decode returns success", buf);
            continue;
        }
        const double worst = max_abs_diff(out, ref);
        std::snprintf(buf, sizeof buf, "%zu blocks, %zu atoms, max %.2e A",
                      nblk, n, worst);
        // Device and host may contract FMAs differently, as the NEON path
        // does, so this is a tolerance rather than a bitwise comparison.
        check(worst < 1e-9, "device matches host on exact chain", buf);
    }

    // ------------------------------------------------------------------------
    // 2. Bidirectional blending with quantised ICs (where forward and backward
    //    passes genuinely disagree, discriminating retreat() and blend weights).
    // ------------------------------------------------------------------------
    std::puts("\n== 2. bidirectional blending with quantised ICs ==");
    {
        const std::size_t nblk = 200, len = 30, n = nblk * len;
        ICChain<double> exact_ic = make_protein_ic(n / 3, 99);
        ICPrepared<double> ep;
        prepare(exact_ic, ep);

        // True boundary states from the exact chain.
        std::vector<std::uint32_t> starts(nblk + 1);
        std::vector<double> spos(3 * (nblk + 1)), srot(4 * (nblk + 1));
        std::vector<std::uint8_t> can_blend(nblk, 0);
        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k <= nblk; ++k) {
            const std::size_t s = std::min(k * len, n - 1);
            starts[k] = std::uint32_t(k == nblk ? n : s);
            spos[3*k] = cx; spos[3*k+1] = cy; spos[3*k+2] = cz;
            srot[4*k] = B.a; srot[4*k+1] = B.x; srot[4*k+2] = B.y; srot[4*k+3] = B.z;
            if (k < nblk) {
                const std::size_t e = std::min((k + 1) * len, n - 1);
                B = advance_state(ep, s, e, B, cx, cy, cz);
            }
        }
        starts[nblk] = std::uint32_t(n);
        for (std::size_t k = 0; k + 1 < nblk; ++k) can_blend[k] = 1;

        // Quantise ICs so forward and backward diverge inside each block.
        ICChain<double> qic = quantise_ic(exact_ic, 10, 11);
        ICPrepared<double> qp;
        prepare(qic, qp);

        double fb_diff = 0.0;
        std::vector<double> ref;
        host_decode_blocks(starts, qp, spos, srot, can_blend, ref, &fb_diff);

        std::vector<double> rdih, rval;
        flatten_rotors(qp, rdih, rval);
        std::vector<double> out(3 * n, 0.0);
        const cudaError_t err = gapdb::cuda::decode_blocks_device(
            starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, out.data());

        const double worst = max_abs_diff(out, ref);
        std::snprintf(buf, sizeof buf, "max |fwd - bwd| = %.3f A (non-trivial)",
                      fb_diff);
        check(fb_diff > 1e-2, "quantisation creates real fwd/bwd disagreement", buf);
        std::snprintf(buf, sizeof buf, "max |gpu - host| = %.2e A", worst);
        check(err == cudaSuccess && worst < 1e-11,
              "GPU blended reconstruction matches host", buf);
    }

    // ------------------------------------------------------------------------
    // 3. Warp divergence: mixed block lengths (0, 1, 2, 3, 7, 8, 9, 12, 30,
    //    60, 150) and chain breaks (can_blend=0 with jumps & rotations) inside
    //    the same warp.
    // ------------------------------------------------------------------------
    std::puts("\n== 3. warp divergence: mixed lengths & chain breaks ==");
    {
        const std::vector<std::size_t> pattern = {
            0, 1, 2, 3, 7, 8, 9, 12, 30, 60, 150, 7, 8, 30, 0, 1,
            15, 30, 45, 7, 8, 24, 30, 3, 2, 1, 0, 90, 30, 8, 7, 30
        };
        // Repeat 5 times -> 160 blocks (5 warps, every warp strongly divergent).
        std::vector<std::size_t> lens;
        for (int rep = 0; rep < 5; ++rep)
            lens.insert(lens.end(), pattern.begin(), pattern.end());
        const std::size_t nblk = lens.size();

        std::vector<std::uint32_t> starts(nblk + 1, 0);
        for (std::size_t k = 0; k < nblk; ++k)
            starts[k + 1] = starts[k] + std::uint32_t(lens[k]);
        const std::size_t n = starts[nblk];

        ICChain<double> exact_ic = make_protein_ic((n + 2) / 3, 31415);
        exact_ic.bond.resize(n); exact_ic.val.resize(n); exact_ic.dih.resize(n);
        ICPrepared<double> ep;
        prepare(exact_ic, ep);

        std::mt19937 g(2718);
        std::normal_distribution<double> nd(0.0, 1.0);
        std::vector<double> spos(3 * (nblk + 1), 0.0), srot(4 * (nblk + 1), 0.0);
        std::vector<std::uint8_t> can_blend(nblk, 0);

        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k < nblk; ++k) {
            // Insert chain breaks at every 5th block and around empty blocks.
            const bool is_break = (k > 0) &&
                                  ((k % 5 == 0) || lens[k - 1] == 0 || lens[k] == 0);
            if (is_break) {
                cx += 15.0; cy -= 8.0; cz += 6.0;
                B = Spinor<double>{nd(g), nd(g), nd(g), nd(g)};
                normalize(B);
            }
            spos[3 * k] = cx; spos[3 * k + 1] = cy; spos[3 * k + 2] = cz;
            srot[4 * k] = B.a; srot[4 * k + 1] = B.x;
            srot[4 * k + 2] = B.y; srot[4 * k + 3] = B.z;

            if (lens[k] > 0 && k + 1 < nblk) {
                const bool next_break = ((k + 1) % 5 == 0) || lens[k + 1] == 0;
                if (!next_break && starts[k + 1] < n) {
                    B = advance_state(ep, starts[k], starts[k + 1], B, cx, cy, cz);
                    can_blend[k] = 1;
                }
            }
        }
        spos[3 * nblk] = cx; spos[3 * nblk + 1] = cy; spos[3 * nblk + 2] = cz;
        srot[4 * nblk] = B.a; srot[4 * nblk + 1] = B.x;
        srot[4 * nblk + 2] = B.y; srot[4 * nblk + 3] = B.z;

        ICChain<double> qic = quantise_ic(exact_ic, 10, 11);
        ICPrepared<double> qp;
        prepare(qic, qp);

        double fb_diff = 0.0;
        std::vector<double> ref;
        host_decode_blocks(starts, qp, spos, srot, can_blend, ref, &fb_diff);

        std::vector<double> rdih, rval;
        flatten_rotors(qp, rdih, rval);
        std::vector<double> out(3 * n, -999.0);
        const cudaError_t err = gapdb::cuda::decode_blocks_device(
            starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, out.data(), 64);

        const double worst = max_abs_diff(out, ref);
        std::snprintf(buf, sizeof buf,
                      "%zu divergent blocks, %zu atoms, fb %.3f A, max %.2e A",
                      nblk, n, fb_diff, worst);
        check(err == cudaSuccess && fb_diff > 1e-2 && worst < 1e-11,
              "divergent warps match host across all branches", buf);
    }

    // ------------------------------------------------------------------------
    // 4. Launch configurations, empty input, and error cleanup on real driver.
    // ------------------------------------------------------------------------
    std::puts("\n== 4. launch configurations & error paths ==");
    {
        const std::size_t nblk = 137, len = 30, n = nblk * len;
        ICChain<double> exact_ic = make_synthetic_ic(n, 555);
        ICPrepared<double> ep;
        prepare(exact_ic, ep);
        std::vector<std::uint32_t> starts(nblk + 1);
        std::vector<double> spos(3 * (nblk + 1)), srot(4 * (nblk + 1));
        std::vector<std::uint8_t> can_blend(nblk, 0);
        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k <= nblk; ++k) {
            const std::size_t s = std::min(k * len, n - 1);
            starts[k] = std::uint32_t(k == nblk ? n : s);
            spos[3*k] = cx; spos[3*k+1] = cy; spos[3*k+2] = cz;
            srot[4*k] = B.a; srot[4*k+1] = B.x; srot[4*k+2] = B.y; srot[4*k+3] = B.z;
            if (k < nblk) {
                const std::size_t e = std::min((k + 1) * len, n - 1);
                B = advance_state(ep, s, e, B, cx, cy, cz);
            }
        }
        starts[nblk] = std::uint32_t(n);
        for (std::size_t k = 0; k + 1 < nblk; ++k) can_blend[k] = 1;

        ICChain<double> qic = quantise_ic(exact_ic, 10, 11);
        ICPrepared<double> qp;
        prepare(qic, qp);
        std::vector<double> ref;
        host_decode_blocks(starts, qp, spos, srot, can_blend, ref);
        std::vector<double> rdih, rval;
        flatten_rotors(qp, rdih, rval);

        bool all_tpb_ok = true;
        double worst_tpb = 0.0;
        for (int tpb : {1, 31, 32, 64, 128, 256, 512, 1024, 0, -16}) {
            if (tpb > prop.maxThreadsPerBlock) continue;
            std::vector<double> out(3 * n, 0.0);
            const cudaError_t err = gapdb::cuda::decode_blocks_device(
                starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), can_blend.data(), nblk, n, out.data(),
                tpb);
            if (err != cudaSuccess) { all_tpb_ok = false; break; }
            worst_tpb = std::max(worst_tpb, max_abs_diff(out, ref));
        }
        std::snprintf(buf, sizeof buf, "tpb in {1..1024,0,-16}, max %.2e A",
                      worst_tpb);
        check(all_tpb_ok && worst_tpb < 1e-11,
              "all valid threads_per_block configs match host", buf);

        // Empty input must succeed cleanly without launching a 0-block grid.
        const cudaError_t zerr = gapdb::cuda::decode_blocks_device(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0, 0, nullptr, 128);
        check(zerr == cudaSuccess, "empty input (n_blocks=0) succeeds cleanly",
              cudaGetErrorString(zerr));

        // Invalid block size (> maxThreadsPerBlock) must return an error and
        // leave the device healthy (buffers freed, subsequent call succeeds).
        std::vector<double> out(3 * n, 0.0);
        const cudaError_t bad_err = gapdb::cuda::decode_blocks_device(
            starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, out.data(),
            prop.maxThreadsPerBlock * 4);
        const cudaError_t after_err = gapdb::cuda::decode_blocks_device(
            starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, out.data(),
            128);
        std::snprintf(buf, sizeof buf, "invalid -> %s; recovery -> %s",
                      cudaGetErrorString(bad_err), cudaGetErrorString(after_err));
        check(bad_err != cudaSuccess && after_err == cudaSuccess &&
                  max_abs_diff(out, ref) < 1e-11,
              "invalid launch reports error and recovers cleanly", buf);
    }

    // ------------------------------------------------------------------------
    // 5. Real protein backbones (PDB, continuous & broken gzipped mmCIF when
    //    gemmi is enabled, and large AFDB mTOR).
    // ------------------------------------------------------------------------
    std::puts("\n== 5. real protein structures on GPU ==");
    for (const char* path : {
             "data/pdb_continuous100/1FUA.cif.gz",
             "data/pdb_continuous100/135L.cif.gz",
             "data/pdb_broken50/10AK.cif.gz",
             "data/afdb/AF-P42345.pdb.gz"}) {
        std::vector<double> pdb_xyz;
        if (!load_pdb_backbone(path, pdb_xyz)) {
            std::printf(" skip %-50s (file not found)\n", path);
            continue;
        }
        const std::size_t n = pdb_xyz.size() / 3;
        std::vector<double> x(n), y(n), z(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = pdb_xyz[3 * i]; y[i] = pdb_xyz[3 * i + 1]; z[i] = pdb_xyz[3 * i + 2];
        }
        // Segment at real chain breaks + 10-residue blocks (codec default).
        const auto seg_only = block_starts(pdb_xyz.data(), n, 0);
        const auto bstarts = block_starts(pdb_xyz.data(), n, 10);
        std::vector<std::uint8_t> is_break(n, 0);
        for (std::size_t s : seg_only) is_break[s] = 1;

        // Compute internal coordinates per continuous segment so no angle
        // spans a chain break.
        ICChain<double> exact_ic;
        exact_ic.resize(n);
        for (std::size_t si = 0; si < seg_only.size(); ++si) {
            const std::size_t ss = seg_only[si];
            const std::size_t se = (si + 1 < seg_only.size()) ? seg_only[si + 1] : n;
            ICChain<double> seg_ic;
            to_internal(x.data() + ss, y.data() + ss, z.data() + ss, se - ss, seg_ic);
            for (std::size_t j = 0; j < se - ss; ++j) {
                exact_ic.bond[ss + j] = seg_ic.bond[j];
                exact_ic.val[ss + j] = seg_ic.val[j];
                exact_ic.dih[ss + j] = seg_ic.dih[j];
            }
        }
        ICPrepared<double> ep;
        prepare(exact_ic, ep);

        const std::size_t nblk = bstarts.size();
        std::vector<std::uint32_t> starts(nblk + 1);
        for (std::size_t k = 0; k < nblk; ++k) starts[k] = std::uint32_t(bstarts[k]);
        starts[nblk] = std::uint32_t(n);

        // Exact reference and boundary states for each block.
        std::vector<double> ref_exact(3 * n, 0.0);
        std::vector<double> spos(3 * (nblk + 1), 0.0), srot(4 * (nblk + 1), 0.0);
        std::vector<std::uint8_t> can_blend(nblk, 0);
        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k < nblk; ++k) {
            const std::size_t s = starts[k], e = starts[k + 1];
            if (is_break[s]) {
                cx = pdb_xyz[3 * s]; cy = pdb_xyz[3 * s + 1]; cz = pdb_xyz[3 * s + 2];
                B = identity<double>();
            }
            spos[3*k] = cx; spos[3*k+1] = cy; spos[3*k+2] = cz;
            srot[4*k] = B.a; srot[4*k+1] = B.x; srot[4*k+2] = B.y; srot[4*k+3] = B.z;

            std::vector<double> ex(e - s), ey(e - s), ez(e - s);
            build_fwd(ep, s, e, cx, cy, cz, B, ex.data(), ey.data(), ez.data());
            for (std::size_t j = 0; j < e - s; ++j) {
                ref_exact[3 * (s + j)] = ex[j];
                ref_exact[3 * (s + j) + 1] = ey[j];
                ref_exact[3 * (s + j) + 2] = ez[j];
            }
            if (k + 1 < nblk && !is_break[starts[k + 1]]) {
                B = advance_state(ep, s, e, B, cx, cy, cz);
                can_blend[k] = 1;
            }
        }
        spos[3*nblk] = cx; spos[3*nblk+1] = cy; spos[3*nblk+2] = cz;
        srot[4*nblk] = B.a; srot[4*nblk+1] = B.x; srot[4*nblk+2] = B.y; srot[4*nblk+3] = B.z;

        ICChain<double> qic = quantise_ic(exact_ic, 10, 11);
        ICPrepared<double> qp;
        prepare(qic, qp);

        double fb_diff = 0.0;
        std::vector<double> ref_blend;
        host_decode_blocks(starts, qp, spos, srot, can_blend, ref_blend, &fb_diff);

        std::vector<double> rdih, rval;
        flatten_rotors(qp, rdih, rval);
        std::vector<double> out(3 * n, 0.0);
        const cudaError_t err = gapdb::cuda::decode_blocks_device(
            starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, out.data());

        const double worst = max_abs_diff(out, ref_blend);
        const double rm = rmsd_of(out, ref_exact);
        std::snprintf(buf, sizeof buf,
                      "%zu atoms, %zu blocks (%zu segs), |gpu-host| %.2e A, RMSD %.4f A",
                      n, nblk, seg_only.size(), worst, rm);
        check(err == cudaSuccess && worst < 1e-11 && rm < 0.1, path, buf);
    }

    // ------------------------------------------------------------------------
    // 6. Full-chain bidirectional reconstruction (no intermediate anchors):
    //    exact chains up to 30,000 atoms, C->N congruence via reverse_ic,
    //    quantised real & synthetic full chains (bidir vs fwd-only), and a
    //    parallel batch of 256 full chains.
    // ------------------------------------------------------------------------
    std::puts("\n== 6. full-chain bidirectional (no intermediate anchors) ==");
    {
        // 6a. Exact full chains (synthetic 13..30000 atoms AND real proteins):
        //     N->C vs C->N on GPU with NO quantisation and NO intermediate
        //     anchors -- |gpu_fwd - gpu_bwd| must be pure machine round-off.
        auto run_exact_full_chain = [&](const char* label,
                                        const ICChain<double>& ic) {
            const std::size_t n = ic.n_atoms();
            ICPrepared<double> p;
            prepare(ic, p);

            std::vector<double> fx(n), fy(n), fz(n);
            build_fwd(p, 0, n, 0.0, 0.0, 0.0, identity<double>(),
                      fx.data(), fy.data(), fz.data());

            double cx = 0.0, cy = 0.0, cz = 0.0;
            Spinor<double> Bend =
                advance_state(p, 0, n - 1, identity<double>(), cx, cy, cz);

            const std::vector<std::uint32_t> starts = {
                0u, std::uint32_t(n - 1), std::uint32_t(n)};
            const std::vector<double> spos = {
                0.0, 0.0, 0.0,  cx, cy, cz,  cx, cy, cz};
            const std::vector<double> srot = {
                1.0, 0.0, 0.0, 0.0,
                Bend.a, Bend.x, Bend.y, Bend.z,
                Bend.a, Bend.x, Bend.y, Bend.z};
            const std::vector<std::uint8_t> bidir = {1, 0};
            const std::vector<std::uint8_t> fwd_only = {0, 0};

            std::vector<double> host_bidir;
            double fb_host = 0.0;
            host_decode_blocks(starts, p, spos, srot, bidir, host_bidir,
                               &fb_host);

            std::vector<double> rdih, rval;
            flatten_rotors(p, rdih, rval);
            std::vector<double> gpu_bi(3 * n, 0.0), gpu_fw(3 * n, 0.0);
            const cudaError_t e1 = gapdb::cuda::decode_blocks_device(
                starts.data(), p.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), bidir.data(), 2, n, gpu_bi.data());
            const cudaError_t e2 = gapdb::cuda::decode_blocks_device(
                starts.data(), p.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), fwd_only.data(), 2, n, gpu_fw.data());

            // Recover pure GPU backward coordinates from the blend:
            // gpu_bi[j] = (1 - w) * gpu_fw[j] + w * gpu_bw[j]  for j in [1, n-2].
            double fb_gpu = 0.0;
            const double inv = 1.0 / double(n - 2);
            for (std::size_t j = 1; j + 1 < n; ++j) {
                const double w = double(j) * inv;
                for (int c = 0; c < 3; ++c) {
                    const double b_val =
                        (gpu_bi[3 * j + c] - (1.0 - w) * gpu_fw[3 * j + c]) / w;
                    fb_gpu = std::max(fb_gpu, std::fabs(gpu_fw[3 * j + c] - b_val));
                }
            }
            const double w_bi = max_abs_diff(gpu_bi, host_bidir);

            // Round-trip back to internal coordinates to verify no twist/mirror.
            std::vector<double> gx(n), gy(n), gz(n);
            for (std::size_t i = 0; i < n; ++i) {
                gx[i] = gpu_bi[3 * i];
                gy[i] = gpu_bi[3 * i + 1];
                gz[i] = gpu_bi[3 * i + 2];
            }
            ICChain<double> back;
            to_internal(gx.data(), gy.data(), gz.data(), n, back);
            double db = 0.0, dv = 0.0, dd = 0.0;
            for (std::size_t i = 4; i < n; ++i) {
                db = std::max(db, std::fabs(back.bond[i] - ic.bond[i]));
                dv = std::max(dv, std::fabs(back.val[i] - ic.val[i]));
                double d = std::fabs(back.dih[i] - ic.dih[i]);
                if (d > M_PI) d = std::fabs(d - 2.0 * M_PI);
                dd = std::max(dd, d);
            }

            // Unrenormalised spinor drift is O(n * eps) in bond length and
            // integrates to O(n^2 * eps) in Cartesian coordinates over n steps.
            const double tol_pos = 1e-12 + 2e-16 * double(n) * double(n);
            std::snprintf(buf, sizeof buf,
                          "n=%-5zu |gpu_fwd-bwd| %.2e |gpu-host| %.2e db %.1e dd %.1e",
                          n, fb_gpu, w_bi, db, dd);
            check(e1 == cudaSuccess && e2 == cudaSuccess &&
                      fb_gpu < tol_pos && w_bi < tol_pos &&
                      db < 1e-10 && dv < 1e-8 && dd < 1e-8,
                  label, buf);
        };

        for (std::size_t n : {13u, 61u, 301u, 1000u, 3000u, 10000u, 30000u}) {
            run_exact_full_chain("exact full-chain GPU fwd vs bwd",
                                 make_synthetic_ic(n, 1000 + unsigned(n)));
        }
        for (const char* path : {
                 "data/pdb_continuous100/1FUA.cif.gz",
                 "data/pdb_continuous100/135L.cif.gz",
                 "data/afdb/AF-P42345.pdb.gz"}) {
            std::vector<double> pdb_xyz;
            if (!load_pdb_backbone(path, pdb_xyz)) continue;
            const std::size_t n = pdb_xyz.size() / 3;
            std::vector<double> x(n), y(n), z(n);
            for (std::size_t i = 0; i < n; ++i) {
                x[i] = pdb_xyz[3 * i]; y[i] = pdb_xyz[3 * i + 1]; z[i] = pdb_xyz[3 * i + 2];
            }
            ICChain<double> ic;
            to_internal(x.data(), y.data(), z.data(), n, ic);
            std::string lbl = std::string("exact full-chain GPU (") + path + ")";
            run_exact_full_chain(lbl.c_str(), ic);
        }

        // 6b. GPU C->N via reverse_ic() vs GPU N->C congruence (signed dihedrals).
        for (std::size_t n : {61u, 301u, 3000u}) {
            ICChain<double> ic = make_synthetic_ic(n, 2000 + unsigned(n));
            ICChain<double> ric = reverse_ic(ic);
            ICPrepared<double> pf, pr;
            prepare(ic, pf);
            prepare(ric, pr);

            const std::vector<std::uint32_t> starts = {0u, std::uint32_t(n)};
            const std::vector<double> spos(6, 0.0);
            const std::vector<double> srot = {1, 0, 0, 0,  1, 0, 0, 0};
            const std::vector<std::uint8_t> no_blend = {0};

            std::vector<double> fd, fv, rd, rv;
            flatten_rotors(pf, fd, fv);
            flatten_rotors(pr, rd, rv);
            std::vector<double> out_f(3 * n, 0.0), out_r(3 * n, 0.0);
            const cudaError_t e1 = gapdb::cuda::decode_blocks_device(
                starts.data(), pf.two_l.data(), fd.data(), fv.data(),
                spos.data(), srot.data(), no_blend.data(), 1, n, out_f.data());
            const cudaError_t e2 = gapdb::cuda::decode_blocks_device(
                starts.data(), pr.two_l.data(), rd.data(), rv.data(),
                spos.data(), srot.data(), no_blend.data(), 1, n, out_r.data());

            std::vector<double> fx(n), fy(n), fz(n), rx(n), ry(n), rz(n);
            for (std::size_t i = 0; i < n; ++i) {
                fx[i] = out_f[3 * i]; fy[i] = out_f[3 * i + 1]; fz[i] = out_f[3 * i + 2];
                const std::size_t j = n - 1 - i;
                rx[i] = out_r[3 * j]; ry[i] = out_r[3 * j + 1]; rz[i] = out_r[3 * j + 2];
            }
            ICChain<double> fi, ri;
            to_internal(fx.data(), fy.data(), fz.data(), n, fi);
            to_internal(rx.data(), ry.data(), rz.data(), n, ri);
            double db = 0.0, dv = 0.0, dd = 0.0;
            for (std::size_t i = 4; i < n; ++i) {
                db = std::max(db, std::fabs(fi.bond[i] - ri.bond[i]));
                dv = std::max(dv, std::fabs(fi.val[i] - ri.val[i]));
                double d = std::fabs(fi.dih[i] - ri.dih[i]);
                if (d > M_PI) d = std::fabs(d - 2.0 * M_PI);
                dd = std::max(dd, d);
            }
            std::snprintf(buf, sizeof buf,
                          "n=%-5zu dbond %.2e dval %.2e ddih %.2e",
                          n, db, dv, dd);
            check(e1 == cudaSuccess && e2 == cudaSuccess &&
                      db < 1e-11 && dv < 1e-9 && dd < 1e-9,
                  "GPU reverse_ic C->N congruent to GPU N->C", buf);
        }

        // 6c. Full-chain quantised bidirectional vs forward-only on real
        //     proteins (1FUA.cif.gz, AF-P42345.pdb.gz) and synthetic chains.
        auto run_quant_full_chain = [&](const char* label,
                                        const ICChain<double>& exact_ic) {
            const std::size_t n = exact_ic.n_atoms();
            ICPrepared<double> ep;
            prepare(exact_ic, ep);

            std::vector<double> ref_exact(3 * n);
            {
                std::vector<double> x(n), y(n), z(n);
                build_fwd(ep, 0, n, 0.0, 0.0, 0.0, identity<double>(),
                          x.data(), y.data(), z.data());
                for (std::size_t i = 0; i < n; ++i) {
                    ref_exact[3 * i] = x[i];
                    ref_exact[3 * i + 1] = y[i];
                    ref_exact[3 * i + 2] = z[i];
                }
            }
            double cx = 0.0, cy = 0.0, cz = 0.0;
            Spinor<double> Bend =
                advance_state(ep, 0, n - 1, identity<double>(), cx, cy, cz);

            ICChain<double> qic = quantise_ic(exact_ic, 10, 11);
            ICPrepared<double> qp;
            prepare(qic, qp);

            const std::vector<std::uint32_t> starts = {
                0u, std::uint32_t(n - 1), std::uint32_t(n)};
            const std::vector<double> spos = {
                0.0, 0.0, 0.0,  cx, cy, cz,  cx, cy, cz};
            const std::vector<double> srot = {
                1.0, 0.0, 0.0, 0.0,
                Bend.a, Bend.x, Bend.y, Bend.z,
                Bend.a, Bend.x, Bend.y, Bend.z};
            const std::vector<std::uint8_t> bidir = {1, 0};
            const std::vector<std::uint8_t> fwd_only = {0, 0};

            double fb_diff = 0.0;
            std::vector<double> host_bidir;
            host_decode_blocks(starts, qp, spos, srot, bidir, host_bidir, &fb_diff);

            std::vector<double> rdih, rval;
            flatten_rotors(qp, rdih, rval);
            std::vector<double> gpu_bidir(3 * n, 0.0), gpu_fwd(3 * n, 0.0);
            const cudaError_t eb = gapdb::cuda::decode_blocks_device(
                starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), bidir.data(), 2, n, gpu_bidir.data());
            const cudaError_t ef = gapdb::cuda::decode_blocks_device(
                starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), fwd_only.data(), 2, n, gpu_fwd.data());

            const double diff = max_abs_diff(gpu_bidir, host_bidir);
            const double rmsd_bi = rmsd_of(gpu_bidir, ref_exact);
            const double rmsd_fw = rmsd_of(gpu_fwd, ref_exact);
            const double tol = 1e-11 * std::sqrt(double(n));
            std::snprintf(buf, sizeof buf,
                          "n=%-4zu |gpu-host| %.2e |fwd-bwd| %.2f A  RMSD bi %.3f vs fwd %.3f A",
                          n, diff, fb_diff, rmsd_bi, rmsd_fw);
            check(eb == cudaSuccess && ef == cudaSuccess &&
                      diff < tol && fb_diff > 1e-2 && rmsd_bi < rmsd_fw,
                  label, buf);
        };

        run_quant_full_chain("full-chain quant bidir (protein 100 res)",
                             make_protein_ic(100, 3030));
        run_quant_full_chain("full-chain quant bidir (protein 500 res)",
                             make_protein_ic(500, 4040));
        for (const char* path : {"data/pdb_continuous100/1FUA.cif.gz",
                                 "data/afdb/AF-P42345.pdb.gz"}) {
            std::vector<double> pdb_xyz;
            if (!load_pdb_backbone(path, pdb_xyz)) continue;
            const std::size_t n = pdb_xyz.size() / 3;
            std::vector<double> x(n), y(n), z(n);
            for (std::size_t i = 0; i < n; ++i) {
                x[i] = pdb_xyz[3 * i]; y[i] = pdb_xyz[3 * i + 1]; z[i] = pdb_xyz[3 * i + 2];
            }
            ICChain<double> ic;
            to_internal(x.data(), y.data(), z.data(), n, ic);
            std::string lbl = std::string("full-chain quant bidir (") + path + ")";
            run_quant_full_chain(lbl.c_str(), ic);
        }

        // 6d. Parallel batch of 256 independent full protein chains (100 res /
        //     300 atoms each), each reconstructed bidirectionally in its own thread.
        {
            const std::size_t n_chains = 256, clen = 300, n = n_chains * clen;
            const std::size_t nblk = 2 * n_chains;
            ICChain<double> exact_ic = make_protein_ic(n_chains * (clen / 3), 8888);
            ICPrepared<double> ep;
            prepare(exact_ic, ep);

            std::vector<std::uint32_t> starts(nblk + 1, 0);
            std::vector<double> spos(3 * (nblk + 1), 0.0), srot(4 * (nblk + 1), 0.0);
            std::vector<std::uint8_t> can_blend(nblk, 0);
            for (std::size_t c = 0; c < n_chains; ++c) {
                const std::size_t s = c * clen;
                const std::size_t e = s + clen - 1;
                const std::size_t k0 = 2 * c, k1 = 2 * c + 1;
                starts[k0] = std::uint32_t(s);
                starts[k1] = std::uint32_t(e);
                starts[k1 + 1] = std::uint32_t(s + clen);
                double cx = double(c) * 10.0, cy = 0.0, cz = 0.0;
                Spinor<double> B = identity<double>();
                spos[3 * k0] = cx; spos[3 * k0 + 1] = cy; spos[3 * k0 + 2] = cz;
                srot[4 * k0] = B.a; srot[4 * k0 + 1] = B.x;
                srot[4 * k0 + 2] = B.y; srot[4 * k0 + 3] = B.z;
                B = advance_state(ep, s, e, B, cx, cy, cz);
                spos[3 * k1] = cx; spos[3 * k1 + 1] = cy; spos[3 * k1 + 2] = cz;
                srot[4 * k1] = B.a; srot[4 * k1 + 1] = B.x;
                srot[4 * k1 + 2] = B.y; srot[4 * k1 + 3] = B.z;
                can_blend[k0] = 1;
                can_blend[k1] = 0;
            }
            srot[4 * nblk] = 1.0;

            ICChain<double> qic = quantise_ic(exact_ic, 10, 11);
            ICPrepared<double> qp;
            prepare(qic, qp);

            double fb_diff = 0.0;
            std::vector<double> host_out;
            host_decode_blocks(starts, qp, spos, srot, can_blend, host_out, &fb_diff);
            std::vector<double> rdih, rval;
            flatten_rotors(qp, rdih, rval);
            std::vector<double> gpu_out(3 * n, 0.0);
            const cudaError_t err = gapdb::cuda::decode_blocks_device(
                starts.data(), qp.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), can_blend.data(), nblk, n, gpu_out.data());
            const double diff = max_abs_diff(gpu_out, host_out);
            std::snprintf(buf, sizeof buf,
                          "%zu chains x %zu atoms, |fwd-bwd| %.2f A, |gpu-host| %.2e A",
                          n_chains, clen, fb_diff, diff);
            check(err == cudaSuccess && fb_diff > 1e-1 && diff < 1e-10,
                  "batch of 256 full chains bidir in parallel", buf);
        }
    }

    // ------------------------------------------------------------------------
    // 7. Throughput check (informational): host scalar vs GPU kernel & e2e.
    // ------------------------------------------------------------------------
    std::puts("\n== 7. throughput sanity (host scalar vs GPU) ==");
    for (std::size_t nblk : {1000u, 10000u}) {
        const std::size_t len = 30, n = nblk * len;
        ICChain<double> ic = make_synthetic_ic(n, 777 + unsigned(nblk));
        ICPrepared<double> p;
        prepare(ic, p);
        std::vector<std::uint32_t> starts(nblk + 1);
        std::vector<double> spos(3 * (nblk + 1)), srot(4 * (nblk + 1));
        std::vector<std::uint8_t> can_blend(nblk, 0);
        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k <= nblk; ++k) {
            const std::size_t s = std::min(k * len, n - 1);
            starts[k] = std::uint32_t(k == nblk ? n : s);
            spos[3*k] = cx; spos[3*k+1] = cy; spos[3*k+2] = cz;
            srot[4*k] = B.a; srot[4*k+1] = B.x; srot[4*k+2] = B.y; srot[4*k+3] = B.z;
            if (k < nblk) {
                const std::size_t e = std::min((k + 1) * len, n - 1);
                B = advance_state(p, s, e, B, cx, cy, cz);
            }
        }
        starts[nblk] = std::uint32_t(n);
        for (std::size_t k = 0; k + 1 < nblk; ++k) can_blend[k] = 1;

        std::vector<double> rdih, rval;
        flatten_rotors(p, rdih, rval);
        std::vector<double> host_out, gpu_out(3 * n, 0.0);

        const int iters = 10;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
            host_decode_blocks(starts, p, spos, srot, can_blend, host_out);
        const auto t1 = std::chrono::steady_clock::now();
        const double host_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

        // Warmup + e2e (includes cudaMalloc/H2D/kernel/D2H/cudaFree).
        gapdb::cuda::decode_blocks_device(
            starts.data(), p.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n, gpu_out.data());
        const auto g0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            gapdb::cuda::decode_blocks_device(
                starts.data(), p.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), can_blend.data(), nblk, n,
                gpu_out.data());
        }
        const auto g1 = std::chrono::steady_clock::now();
        const double e2e_ms =
            std::chrono::duration<double, std::milli>(g1 - g0).count() / iters;

        // Persistent workspace: no per-call malloc/free.
        gapdb::cuda::DecodeWorkspace ws;
        std::vector<double> ws_out(3 * n, 0.0);
        ws.decode(starts.data(), p.two_l.data(), rdih.data(), rval.data(),
                  spos.data(), srot.data(), can_blend.data(), nblk, n,
                  ws_out.data());
        const auto w0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
            ws.decode(starts.data(), p.two_l.data(), rdih.data(), rval.data(),
                      spos.data(), srot.data(), can_blend.data(), nblk, n,
                      ws_out.data());
        const auto w1 = std::chrono::steady_clock::now();
        const double ws_ms =
            std::chrono::duration<double, std::milli>(w1 - w0).count() / iters;
        check(max_abs_diff(ws_out, gpu_out) == 0.0,
              "workspace decode == one-shot decode (bit-exact)");

        // Kernel-only timing with pre-allocated device buffers.
        gapdb::cuda::DeviceBuffers d;
        cudaMalloc((void**)&d.starts, (nblk + 1) * sizeof(std::uint32_t));
        cudaMalloc((void**)&d.two_l, n * sizeof(double));
        cudaMalloc((void**)&d.rdih, 2 * n * sizeof(double));
        cudaMalloc((void**)&d.rval, 2 * n * sizeof(double));
        cudaMalloc((void**)&d.state_pos, 3 * (nblk + 1) * sizeof(double));
        cudaMalloc((void**)&d.state_rot, 4 * (nblk + 1) * sizeof(double));
        cudaMalloc((void**)&d.can_blend, nblk * sizeof(std::uint8_t));
        cudaMalloc((void**)&d.out, 3 * n * sizeof(double));
        cudaMemcpy(d.starts, starts.data(), (nblk + 1) * sizeof(std::uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d.two_l, p.two_l.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d.rdih, rdih.data(), 2 * n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d.rval, rval.data(), 2 * n * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d.state_pos, spos.data(), 3 * (nblk + 1) * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d.state_rot, srot.data(), 4 * (nblk + 1) * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d.can_blend, can_blend.data(), nblk * sizeof(std::uint8_t), cudaMemcpyHostToDevice);

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        const unsigned tpb = 128, grid = unsigned((nblk + tpb - 1) / tpb);
        cudaEventRecord(ev0);
        for (int it = 0; it < iters; ++it) {
            gapdb::cuda::decode_blocks<<<grid, tpb>>>(
                d.starts, d.two_l, d.rdih, d.rval, d.state_pos, d.state_rot,
                d.can_blend, nblk, d.out);
        }
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float kern_total_ms = 0.0f;
        cudaEventElapsedTime(&kern_total_ms, ev0, ev1);
        const double kern_ms = double(kern_total_ms) / iters;
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        gapdb::cuda::free_buffers(d);

        std::printf(" info %6zu blocks (%6zu atoms): host %.3f ms | "
                    "GPU kernel %.3f ms (%.1fx) | GPU e2e %.3f ms (%.2fx) | "
                    "workspace e2e %.3f ms (%.2fx)\n",
                    nblk, n, host_ms, kern_ms, host_ms / kern_ms, e2e_ms,
                    host_ms / e2e_ms, ws_ms, host_ms / ws_ms);
    }

    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
