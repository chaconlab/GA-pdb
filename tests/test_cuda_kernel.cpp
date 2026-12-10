// SPDX-License-Identifier: MIT
//
// Runs the CUDA kernel source on the host and checks it against the scalar
// reconstruction. There is no NVIDIA hardware here, so this cannot exercise
// launch configuration, memory transfers or warp divergence -- but it does
// exercise the kernel's arithmetic and indexing on every block, which is
// where the bugs that matter live.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "cuda_host_shim.hpp"
#include "cuda_mock_runtime.hpp"
#include "gapdb/backbone.hpp"

// The kernel source itself, compiled as host code by the shim above. The mock
// runtime brings the host launcher with it, so decode_blocks_device() is
// exercised too -- its allocation, grid arithmetic and error paths, though
// not the driver underneath them.
#define GAPDB_CUDA_MOCK 1
#include "../src/backbone_cuda.cu"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char* what, const char* detail = "") {
    if (!ok) ++failures;
    std::printf("%s %-48s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

int main() {
    char buf[200];
    const std::size_t nblk = 50, len = 30, n = nblk * len;

    ICChain<double> ic;
    ic.resize(n);
    std::mt19937 g(4242);
    std::uniform_real_distribution<double> u(-M_PI, M_PI);
    for (std::size_t i = 1; i < n; ++i) {
        ic.bond[i] = 1.3 + 0.2 * ((i % 7) / 7.0);
        ic.val[i] = 0.5 + 1.0 * ((i % 5) / 5.0);
        ic.dih[i] = u(g);
    }
    ICPrepared<double> p;
    prepare(ic, p);

    // One continuous chain, then the per-boundary states a decoder would hold.
    std::vector<double> ref(3 * n);
    {
        std::vector<double> x(n), y(n), z(n);
        build_fwd(p, 0, n, 0.0, 0.0, 0.0, identity<double>(), x.data(), y.data(),
                  z.data());
        for (std::size_t i = 0; i < n; ++i) {
            ref[3 * i] = x[i]; ref[3 * i + 1] = y[i]; ref[3 * i + 2] = z[i];
        }
    }
    std::vector<std::uint32_t> starts(nblk + 1);
    std::vector<double> spos(3 * (nblk + 1)), srot(4 * (nblk + 1));
    std::vector<std::uint8_t> can_blend(nblk, 0);
    {
        double cx = 0, cy = 0, cz = 0;
        Spinor<double> B = identity<double>();
        for (std::size_t k = 0; k <= nblk; ++k) {
            const std::size_t s = std::min(k * len, n - 1);
            starts[k] = std::uint32_t(k == nblk ? n : s);
            spos[3 * k] = cx; spos[3 * k + 1] = cy; spos[3 * k + 2] = cz;
            srot[4 * k] = B.a; srot[4 * k + 1] = B.x;
            srot[4 * k + 2] = B.y; srot[4 * k + 3] = B.z;
            if (k < nblk) {
                const std::size_t e = std::min((k + 1) * len, n - 1);
                B = advance_state(p, s, e, B, cx, cy, cz);
            }
        }
        starts[nblk] = std::uint32_t(n);
        for (std::size_t k = 0; k + 1 < nblk; ++k) can_blend[k] = 1;
    }

    // Flatten the rotor pairs the way the kernel expects.
    std::vector<double> rdih(2 * n), rval(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        rdih[2 * i] = p.rdih[i].c; rdih[2 * i + 1] = p.rdih[i].s;
        rval[2 * i] = p.rval[i].c; rval[2 * i + 1] = p.rval[i].s;
    }

    // Drive it the way a launch would: one "thread" per block.
    std::vector<double> out(3 * n, 0.0);
    blockDim.x = 64;
    for (std::size_t k = 0; k < nblk; ++k) {
        blockIdx.x = unsigned(k / blockDim.x);
        threadIdx.x = unsigned(k % blockDim.x);
        gapdb::cuda::decode_blocks(starts.data(), p.two_l.data(), rdih.data(),
                                   rval.data(), spos.data(), srot.data(),
                                   can_blend.data(), nblk, out.data());
    }

    double worst = 0;
    for (std::size_t i = 0; i < 3 * n; ++i)
        worst = std::max(worst, std::fabs(out[i] - ref[i]));
    std::snprintf(buf, sizeof buf, "%zu blocks, %zu atoms, max %.2e A", nblk, n,
                  worst);
    check(worst < 1e-9, "kernel reproduces the scalar reconstruction", buf);

    // Out-of-range threads must do nothing, since a launch rounds up.
    const std::vector<double> before = out;
    blockIdx.x = 100;
    threadIdx.x = 7;
    gapdb::cuda::decode_blocks(starts.data(), p.two_l.data(), rdih.data(),
                               rval.data(), spos.data(), srot.data(),
                               can_blend.data(), nblk, out.data());
    check(out == before, "threads past the last block write nothing", "");

    std::puts("\n== host launcher, against a mock runtime ==");
    {
        std::vector<double> dev_out(3 * n, 0.0);
        mock::reset();
        cudaError_t err = gapdb::cuda::decode_blocks_device(
            starts.data(), p.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n,
            dev_out.data(), 128);
        const auto& m = mock::state();
        std::size_t leaked = 0;
        for (void* q : m.live) if (q) ++leaked;
        std::snprintf(buf, sizeof buf,
                      "%zu allocs, %zu frees, %zu H2D, %zu D2H, leaked %zu",
                      m.allocs, m.frees, m.h2d, m.d2h, leaked);
        check(err == cudaSuccess && leaked == 0, "allocates and frees everything",
              buf);

        const unsigned want_grid = unsigned((nblk + 127) / 128);
        std::snprintf(buf, sizeof buf, "grid %u x %u for %zu blocks",
                      m.last_grid, m.last_block, nblk);
        check(m.launches == 1 && m.last_grid == want_grid && m.last_block == 128,
              "grid rounds up to cover every block", buf);

        double worst_dev = 0;
        for (std::size_t i = 0; i < 3 * n; ++i)
            worst_dev = std::max(worst_dev, std::fabs(dev_out[i] - ref[i]));
        std::snprintf(buf, sizeof buf, "max %.2e A", worst_dev);
        check(worst_dev < 1e-9, "result survives the copy in and out", buf);

        // Failure part-way through must still free what was taken.
        bool clean_on_failure = true;
        for (std::size_t nth = 1; nth <= 8; ++nth) {
            mock::reset();
            mock::state().fail_alloc_at = nth;
            const cudaError_t e = gapdb::cuda::decode_blocks_device(
                starts.data(), p.two_l.data(), rdih.data(), rval.data(),
                spos.data(), srot.data(), can_blend.data(), nblk, n,
                dev_out.data(), 128);
            std::size_t live = 0;
            for (void* q : mock::state().live) if (q) ++live;
            if (e != cudaErrorMemoryAllocation || live != 0 ||
                mock::state().launches != 0)
                clean_on_failure = false;
        }
        check(clean_on_failure,
              "a failed alloc frees the rest and never launches",
              "tried failing each of the 8 allocations");

        mock::reset();
        const cudaError_t ze = gapdb::cuda::decode_blocks_device(
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            0, 0, nullptr, 128);
        check(ze == cudaSuccess && mock::state().allocs == 0 &&
                  mock::state().launches == 0,
              "empty input returns success without launching", "");

        mock::reset();
        mock::state().fail_launch = true;
        const cudaError_t le = gapdb::cuda::decode_blocks_device(
            starts.data(), p.two_l.data(), rdih.data(), rval.data(),
            spos.data(), srot.data(), can_blend.data(), nblk, n,
            dev_out.data(), 128);
        std::size_t live2 = 0;
        for (void* q : mock::state().live) if (q) ++live2;
        check(le == cudaErrorLaunchFailure && live2 == 0,
              "a failed launch is reported and still frees", "");
    }

    std::printf("\nNOTE: the kernel source and the launcher's logic run here,\n"
                "but on a mock runtime. Real driver behaviour -- memory\n"
                "transfers, divergence, occupancy -- needs a GPU.\n");
    std::printf("\n%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED",
                failures);
    return failures ? 1 : 0;
}
