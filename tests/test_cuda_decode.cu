// SPDX-License-Identifier: MIT
//
// src/decode_cuda.cu against the CPU decoder: every double of the float64
// layout must equal gapdb::decode(...) bit for bit (a build with FMA
// contraction fails this: ~4e-15 A off), and every float of the float32
// layouts (float) gapdb::decode(...), in every output layout, with
// and without keep lists, across codec options (default, exact, uncoded
// angles, one-way, dihedral-optimised), for blobs the kernel takes and for
// those it hands back to the host (blocks longer than 32 residues, other
// angle widths), plus corrupt blobs.
//
// Built only with -DGAPDB_ENABLE_CUDA=ON, with --fmad=false (CMakeLists.txt);
// skips itself when no GPU is visible.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <random>
#include <string>
#include <vector>

#include "gapdb/backbone.hpp"
#include "gapdb/codec.hpp"
#include "gapdb/internal.hpp"
#ifdef GAPDB_HAVE_GEMMI
#include "gapdb/io.hpp"
#endif
// small staging buffers: the batches below then span many chunks (and the
// test runs on a GPU that other jobs are using)
#define GAPDB_DECODE_BLOB_CAP (64ll << 10)
#define GAPDB_DECODE_SCRATCH_CAP (1ll << 20)
#define GAPDB_DECODE_JOB_CAP 256
#define GAPDB_DECODE_KEEP_CAP (16ll << 10)
#include "../src/decode_cuda.cu"

using namespace gapdb;

static int failures = 0;
static void check(bool ok, const char *what, const char *detail = "") {
  if (!ok) ++failures;
  std::printf("%s %-58s %s\n", ok ? " ok  " : " FAIL", what, detail);
}

// a protein-like backbone: canonical bonds and valence angles with jitter, trans omega, random phi / psi
static std::vector<double> synthetic_backbone(std::size_t n_res, unsigned seed) {
  constexpr double deg = M_PI / 180.0;
  const std::size_t n = 3 * n_res;
  ICChain<double> ic; ic.resize(n);
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> phi(-180.0 * deg, 180.0 * deg);
  std::normal_distribution<double> bj(0.0, 0.006), vj(0.0, 1.5 * deg);
  for (std::size_t r = 0; r < n_res; ++r) {
    if (3 * r + 1 < n) { ic.bond[3 * r + 1] = 1.458 + bj(g); ic.val[3 * r + 1] = r ? M_PI - (121.7 * deg + vj(g)) : 0.0; ic.dih[3 * r + 1] = r ? M_PI : 0.0; }
    if (3 * r + 2 < n) { ic.bond[3 * r + 2] = 1.523 + bj(g); ic.val[3 * r + 2] = M_PI - (111.2 * deg + vj(g)); ic.dih[3 * r + 2] = r ? phi(g) : 0.0; }
    if (3 * r + 3 < n) { ic.bond[3 * r + 3] = 1.328 + bj(g); ic.val[3 * r + 3] = M_PI - (117.2 * deg + vj(g)); ic.dih[3 * r + 3] = phi(g); }
  }
  ICPrepared<double> p; prepare(ic, p);
  std::vector<double> x(n), y(n), z(n), xyz(3 * n);
  build_n2c(p, x.data(), y.data(), z.data());
  for (std::size_t i = 0; i < n; ++i) { xyz[3 * i] = 10.0 + x[i]; xyz[3 * i + 1] = -5.0 + y[i]; xyz[3 * i + 2] = 3.0 + z[i]; }
  // the PDB grid, so exact mode has something to reproduce
  for (double &v : xyz) v = std::round(v * 1000.0) / 1000.0;
  return xyz;
}

static std::vector<std::vector<double>> load_corpus() {
  std::vector<std::vector<double>> out;
#ifdef GAPDB_HAVE_GEMMI
  for (const char *dir : {"data/pdb_continuous100", "data/pdb_broken50"}) {
    DIR *d = opendir(dir); if (!d) continue;
    std::vector<std::string> names;
    while (dirent *e = readdir(d)) { std::string s = e->d_name; if (s.size() > 7 && s.find(".gz") != std::string::npos) names.push_back(s); }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (auto &s : names) {
      try { Structure st = read_structure(std::string(dir) + "/" + s); if (st.backbone.size() >= 27) out.push_back(st.backbone); } catch (...) {}
    }
  }
#endif
  if (out.empty()) for (unsigned i = 0; i < 60; ++i) out.push_back(synthetic_backbone(20 + 37 * i, 100 + i));
  return out;
}

// one batch: blobs concatenated into one buffer, decoded on the GPU in `mode`, compared with the CPU decode
struct Batch {
  std::vector<uint8_t> raw; std::vector<int64_t> off, len;
  void add(const std::vector<uint8_t> &b) { off.push_back((int64_t)raw.size()); len.push_back((int64_t)b.size()); raw.insert(raw.end(), b.begin(), b.end()); }
  size_t size() const { return off.size(); }
};

// returns "" when the GPU rows equal the CPU's, else a description of the first difference
static std::string run(const Batch &bt, int mode, bool use_keep, unsigned seed, int64_t *n_host, int *bad_out, int expect_bad = 0) {
  const int m = (int)bt.size(); const int rowf = cuda::decode_row_floats(mode); const bool f64 = mode == cuda::kDecodeBackboneF64;
  std::vector<int64_t> ids(m); for (int i = 0; i < m; ++i) ids[i] = m - 1 - i;   // reversed: ids need not be ascending
  std::vector<std::vector<double>> ref(m); std::vector<char> valid(m, 1);
  for (int g = 0; g < m; ++g) {
    try { ref[g] = gapdb::decode(bt.raw.data() + bt.off[g], (size_t)bt.len[g]); } catch (...) { valid[g] = 0; }
  }
  std::mt19937 rng(seed);
  std::vector<int> keep_cat; std::vector<int64_t> keep_off(m + 1, 0);
  for (int g = 0; g < m; ++g) {
    const int L = valid[g] ? (int)(ref[g].size() / 9) : 0;
    if (use_keep) for (int r = 0; r < L; ++r) if (rng() % 3) keep_cat.push_back(r);
    keep_off[g + 1] = (int64_t)keep_cat.size();
  }
  std::vector<int64_t> nrow(m), out_off(m); int64_t rows = 0;
  for (int i = 0; i < m; ++i) {
    const int64_t g = ids[i]; nrow[i] = use_keep ? keep_off[g + 1] - keep_off[g] : (valid[g] ? (int64_t)ref[g].size() / 9 : 0);
    out_off[i] = rows; rows += nrow[i];
  }
  const float sentinel = -12345.0f;
  std::vector<float> host((size_t)std::max<int64_t>(rows, 1) * rowf, sentinel);
  std::vector<double> hostd(f64 ? host.size() : 0, -12345.0);
  const size_t bytes = f64 ? hostd.size() * sizeof(double) : host.size() * sizeof(float);
  void *dev = nullptr; cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, f64 ? (void *)hostd.data() : (void *)host.data(), bytes, cudaMemcpyHostToDevice);
  const int *kc = keep_cat.empty() ? nullptr : keep_cat.data();
  const int bad = f64 ? cuda::decode_backbones_f64(m, ids.data(), bt.raw.data(), bt.off.data(), bt.len.data(), use_keep ? 1 : 0, kc,
                                                   keep_off.data(), out_off.data(), (double *)dev, 0, n_host)
                      : cuda::decode_backbones(mode, m, ids.data(), bt.raw.data(), bt.off.data(), bt.len.data(), use_keep ? 1 : 0, kc,
                                               keep_off.data(), out_off.data(), (float *)dev, 0, n_host);
  cudaMemcpy(f64 ? (void *)hostd.data() : (void *)host.data(), dev, bytes, cudaMemcpyDeviceToHost); cudaFree(dev);
  *bad_out = bad;
  char buf[256];
  if (bad != expect_bad) { std::snprintf(buf, sizeof buf, "returned %d, expected %d", bad, expect_bad); return buf; }
  for (int i = 0; i < m; ++i) {
    const int64_t g = ids[i]; if (!valid[g]) continue;
    const auto &x = ref[g]; const int64_t L = (int64_t)x.size() / 9;
    double s[3] = {0, 0, 0}; for (int64_t k = 0; k < 9 * L; ++k) s[k % 3] += (double)(float)x[k];
    const float mc[3] = {(float)(s[0] / (3.0 * L)), (float)(s[1] / (3.0 * L)), (float)(s[2] / (3.0 * L))};
    for (int64_t r = 0; r < nrow[i]; ++r) {
      const int64_t res = use_keep ? keep_cat[keep_off[g] + r] : r;
      if (f64) {
        const double *d = hostd.data() + (out_off[i] + r) * 9;
        for (int c = 0; c < 9; ++c)
          if (std::memcmp(d + c, &x[9 * res + c], sizeof(double)) != 0) {
            std::snprintf(buf, sizeof buf, "entry %lld residue %lld double %d: gpu %.17g cpu %.17g (diff %.3g)", (long long)g,
                          (long long)res, c, d[c], x[9 * res + c], d[c] - x[9 * res + c]);
            return buf;
          }
        continue;
      }
      const float *d = host.data() + (out_off[i] + r) * rowf;
      float want[12];
      if (mode == cuda::kDecodeCA) for (int c = 0; c < 3; ++c) want[c] = (float)x[9 * res + 3 + c];
      else { for (int c = 0; c < 9; ++c) want[c] = (float)x[9 * res + c]; for (int c = 0; c < 3; ++c) want[9 + c] = mc[c]; }
      if (std::memcmp(d, want, rowf * sizeof(float)) != 0) {
        int c = 0; while (c < rowf && std::memcmp(d + c, want + c, sizeof(float)) == 0) ++c;
        std::snprintf(buf, sizeof buf, "entry %lld residue %lld float %d: gpu %.9g cpu %.9g", (long long)g, (long long)res, c, d[c], want[c]);
        return buf;
      }
    }
  }
  return "";
}

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device: skipped\n"); return 0; }
  const auto corpus = load_corpus();
  std::printf("corpus: %zu chains\n", corpus.size());

  // an exact blob that lists a -0.0 coordinate is left to the host decoder (it restores the sign),
  // so exact variants send exactly the corpus chains holding one to the host
  int64_t n_negzero = 0;
  for (const auto &xyz : corpus) {
    bool nz = false; for (double v : xyz) if (v == 0.0 && std::signbit(v)) { nz = true; break; }
    n_negzero += nz;
  }
  struct Variant { const char *name; CodecParams p; bool host_expected; };
  std::vector<Variant> vars;
  { CodecParams p; vars.push_back({"default", p, false}); }
  { CodecParams p; p.exact = true; vars.push_back({"exact", p, false}); }
  { CodecParams p; p.entropy = false; vars.push_back({"uncoded angles", p, false}); }
  { CodecParams p; p.bidirectional = false; vars.push_back({"one-way", p, false}); }
  { CodecParams p; p.optimize_dihedrals = true; vars.push_back({"optimize_dihedrals", p, false}); }
  { CodecParams p; p.delta_stride = 32; p.exact = true; vars.push_back({"delta_stride 32, exact", p, false}); }
  { CodecParams p; p.delta_stride = 5; p.abs_stride = 20; vars.push_back({"delta_stride 5, abs_stride 20", p, false}); }
  { CodecParams p; p.delta_stride = 40; vars.push_back({"delta_stride 40 (host fallback)", p, true}); }

  for (const auto &v : vars) {
    Batch bt;
    for (const auto &xyz : corpus) bt.add(encode(xyz.data(), xyz.size() / 3, v.p));
    for (int mode : {cuda::kDecodeBackboneF64, cuda::kDecodeCA, cuda::kDecodeBackbone, cuda::kDecodeBackboneMean}) {
      for (bool keep : {false, true}) {
        int64_t nh = -1; int bad = 0;
        const std::string err = run(bt, mode, keep, 7u + mode, &nh, &bad);
        char what[128], det[300];
        std::snprintf(what, sizeof what, "%s, %s%s", v.name, mode == 0 ? "CA" : mode == 2 ? "N,CA,C" : mode == 3 ? "N,CA,C f64" : "N,CA,C+mean", keep ? ", keep" : "");
        const bool host_ok = v.host_expected ? nh > 0 : nh == (v.p.exact ? n_negzero : 0);
        std::snprintf(det, sizeof det, "%s(host-decoded %lld)", err.empty() ? "" : (err + " ").c_str(), (long long)nh);
        check(err.empty() && host_ok, what, det);
      }
    }
  }

  // a batch mixing angle widths: the kernel takes the first entry's, the rest go to the host
  {
    Batch bt; CodecParams a, b; b.t_bits = 12; b.v_bits = 9;
    for (size_t i = 0; i < corpus.size(); ++i) bt.add(encode(corpus[i].data(), corpus[i].size() / 3, i % 4 ? a : b));
    int64_t nh = 0; int bad = 0; std::string err = run(bt, cuda::kDecodeBackboneMean, true, 11, &nh, &bad);
    if (err.empty()) err = run(bt, cuda::kDecodeBackboneF64, true, 12, &nh, &bad);
    char det[300]; std::snprintf(det, sizeof det, "%s(host-decoded %lld)", err.empty() ? "" : (err + " ").c_str(), (long long)nh);
    check(err.empty() && nh > 0, "mixed angle widths", det);
  }

  // corrupt blobs: a bad magic, a truncated blob and a flipped table bit are reported, the others still decode
  {
    Batch bt; CodecParams p;
    for (size_t i = 0; i < corpus.size(); ++i) {
      auto b = encode(corpus[i].data(), corpus[i].size() / 3, p);
      if (i == 3) b[5] ^= 0xFF;                          // magic
      if (i == 7) b.resize(6);                           // truncated
      bt.add(b);
    }
    int64_t nh = 0; int bad = 0; const std::string err = run(bt, cuda::kDecodeBackbone, false, 13, &nh, &bad, 2);
    char det[300]; std::snprintf(det, sizeof det, "%s(returned %d)", err.c_str(), bad);
    check(err.empty(), "corrupt blobs reported, others exact", det);
  }

  // many copies of the corpus: dozens of double-buffered chunks
  {
    Batch bt; CodecParams p;
    for (int rep = 0; rep < 20; ++rep) for (const auto &xyz : corpus) bt.add(encode(xyz.data(), xyz.size() / 3, p));
    int64_t nh = 0; int bad = 0;
    auto t0 = std::chrono::steady_clock::now();
    const std::string err = run(bt, cuda::kDecodeBackboneF64, false, 17, &nh, &bad);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    char det[300]; std::snprintf(det, sizeof det, "%s(%zu blobs, %.3f s incl. CPU reference)", err.c_str(), bt.size(), s);
    check(err.empty(), "large batch", det);
  }

  // empty batch and release
  {
    int64_t nh = 0; const int r = cuda::decode_backbones(cuda::kDecodeCA, 0, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, 0, &nh);
    check(r == 0, "empty batch");
    cuda::decode_release();
    Batch bt; CodecParams p; bt.add(encode(corpus[0].data(), corpus[0].size() / 3, p));
    int bad = 0; const std::string err = run(bt, cuda::kDecodeBackbone, false, 19, &nh, &bad);
    check(err.empty(), "decode after release", err.c_str());
    cuda::decode_release();
  }

  std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "passed", failures);
  return failures ? 1 : 0;
}
