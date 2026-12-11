// SPDX-License-Identifier: MIT
//
// CUDA backend for gapdb::decode: whole backbone blobs decoded on the GPU,
// one thread per blob, for database-scale batches.
//
// Unlike backbone_cuda.cu (the block pass only, anchors decoded on the host),
// this runs all of decode() on the device -- header, block table, range-coded
// angles, anchors, terminal anchors, bidirectional blend and the exact-mode
// residual -- operation for operation as include/gapdb/codec.hpp,
// spinor.hpp, rangecoder.hpp and bitstream.hpp do it.
//
// Bit-exact with the CPU decoder. Compile this translation unit with
// `nvcc --fmad=false` (and the host side with -ffp-contract=off): with no FMA
// contraction the only arithmetic is +, -, *, /, sqrt and llround, all
// correctly rounded in IEEE double on both sides, and the half-angle rotors
// of the quantised ticks are the host's own tables
// (gapdb::detail::tick_rotors), copied to the device. tests/test_cuda_decode.cu
// checks every output float against the CPU decode.
//
// Output, written straight into device memory as float32 rows (one per
// residue, or per kept residue when a keep list is given):
//   kDecodeCA            [*, 3]     C-alpha
//   kDecodeBackbone      [*, 3, 3]  N, CA, C
//   kDecodeBackboneMean  [*, 4, 3]  N, CA, C, then the chain's mean of all
//                                   N, CA, C atoms (the same in every row)
// or, through decode_backbones_f64(), as float64 rows:
//   kDecodeBackboneF64   [*, 3, 3]  N, CA, C, exactly what gapdb::decode returns
//
// Blobs the kernel does not take -- other angle widths than the batch's,
// blocks longer than 32 residues (CodecParams::delta_stride <= 32 covers
// every default stream), or blobs too large for the staging buffers -- are
// decoded by gapdb::decode on the host and copied into place, so every valid
// blob decodes.
//
// Large batches are cut into chunks, double-buffered from pinned memory: the
// host packs chunk c + 1 while the GPU decodes chunk c. The staging buffers
// (about 2 GiB of device memory by default; see GAPDB_DECODE_*_CAP below)
// are kept between calls; release them with decode_release(). Calls are
// serialised by a mutex.
//
// Include this file directly (like backbone_cuda.cu and sidechain_cuda.cu);
// it compiles with nvcc. Built as gapdb::cuda_decode by CMake.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "gapdb/codec.hpp"

namespace gapdb {
namespace cuda {

// Output layouts of decode_backbones().
enum : int { kDecodeCA = 0, kDecodeBackboneMean = 1, kDecodeBackbone = 2, kDecodeBackboneF64 = 3 };

// Values (float, or double for kDecodeBackboneF64) per output row for a layout.
inline int decode_row_floats(int mode) { return mode == kDecodeCA ? 3 : mode == kDecodeBackboneMean ? 12 : 9; }
inline size_t decode_value_bytes(int mode) { return mode == kDecodeBackboneF64 ? sizeof(double) : sizeof(float); }

namespace dec {

constexpr int kMaxAtoms = 3 * 32 + 3;       // longest build: a block of delta_stride <= 32 residues plus 3 atoms
constexpr int kAlpha = 64, kG = 8, kNG = 8;  // AdaptiveModel<64>, groups of 8

struct HR { double c, s; };
struct SP { double a, x, y, z; };
static_assert(sizeof(HR) == sizeof(HalfRot<double>), "tick rotor tables are copied as is");

__device__ __forceinline__ SP mul_x(const SP &t, const HR &r) {
  return {t.a * r.c - t.x * r.s, t.x * r.c + t.a * r.s, t.y * r.c + t.z * r.s, t.z * r.c - t.y * r.s};
}
__device__ __forceinline__ SP mul_z(const SP &t, const HR &r) {
  return {t.a * r.c - t.z * r.s, t.x * r.c + t.y * r.s, t.y * r.c - t.x * r.s, t.z * r.c + t.a * r.s};
}
__device__ __forceinline__ SP advance(const SP &t, const HR &dih, const HR &val) { return mul_z(mul_x(t, dih), val); }
__device__ __forceinline__ SP advance_from_identity(const HR &dih, const HR &val) {
  return {dih.c * val.c, dih.s * val.c, -dih.s * val.s, dih.c * val.s};
}
__device__ __forceinline__ void bond_vector(const SP &s, double two_l, double &bx, double &by, double &bz) {
  bx = two_l * (s.x * s.x + s.a * s.a - 0.5);
  by = two_l * (s.x * s.y + s.a * s.z);
  bz = two_l * (s.x * s.z - s.a * s.y);
}

struct Frame { double o[3]; double e[3][3]; };

// detail::frame_of
__device__ inline Frame frame_of(const double *p) {
  const double *N = p, *CA = p + 3, *C = p + 6; Frame f;
  for (int k = 0; k < 3; ++k) f.o[k] = CA[k];
  double a[3], b[3];
  for (int k = 0; k < 3; ++k) { a[k] = C[k] - CA[k]; b[k] = N[k] - CA[k]; }
  double na = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  if (na < 1e-12) na = 1.0;
  for (int k = 0; k < 3; ++k) f.e[0][k] = a[k] / na;
  const double d = b[0] * f.e[0][0] + b[1] * f.e[0][1] + b[2] * f.e[0][2];
  for (int k = 0; k < 3; ++k) b[k] -= d * f.e[0][k];
  double nb = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  if (nb < 1e-12) {
    b[0] = f.e[0][1]; b[1] = -f.e[0][0]; b[2] = 0.0;
    nb = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    if (nb < 1e-12) { b[0] = 0; b[1] = 1; b[2] = 0; nb = 1; }
  }
  for (int k = 0; k < 3; ++k) f.e[1][k] = b[k] / nb;
  f.e[2][0] = f.e[0][1] * f.e[1][2] - f.e[0][2] * f.e[1][1];
  f.e[2][1] = f.e[0][2] * f.e[1][0] - f.e[0][0] * f.e[1][2];
  f.e[2][2] = f.e[0][0] * f.e[1][1] - f.e[0][1] * f.e[1][0];
  return f;
}

__device__ inline void reframe(const Frame &from, const Frame &to, double *io, int n_pts) {
  for (int i = 0; i < n_pts; ++i) {
    double loc[3] = {0, 0, 0};
    const double r[3] = {io[3 * i] - from.o[0], io[3 * i + 1] - from.o[1], io[3 * i + 2] - from.o[2]};
    for (int a = 0; a < 3; ++a) loc[a] = from.e[a][0] * r[0] + from.e[a][1] * r[1] + from.e[a][2] * r[2];
    for (int k = 0; k < 3; ++k) io[3 * i + k] = to.o[k] + loc[0] * to.e[0][k] + loc[1] * to.e[1][k] + loc[2] * to.e[2][k];
  }
}

// BitReader, with a sticky error flag instead of exceptions
struct BitR {
  const uint8_t *d; uint64_t size, pos; bool err;
  __device__ uint64_t get(unsigned bits) {
    uint64_t v = 0;
    for (unsigned i = 0; i < bits; ++i) {
      const uint64_t byte = pos >> 3;
      if (byte >= size) { err = true; return 0; }
      v |= uint64_t((d[byte] >> (pos & 7)) & 1) << i; ++pos;
    }
    return v;
  }
  __device__ int64_t get_signed(unsigned bits) {
    const uint64_t raw = get(bits);
    if (bits < 64 && ((raw >> (bits - 1)) & 1)) return (int64_t)(raw | ~((uint64_t(1) << bits) - 1));
    return (int64_t)raw;
  }
};

// RangeDecoder
struct RangeDec {
  const uint8_t *d; uint64_t size, pos; uint32_t low, range, code;
  __device__ void init(const uint8_t *p, uint64_t n) {
    d = p; size = n; pos = 0; low = 0; range = 0xFFFFFFFFu; code = 0;
    for (int i = 0; i < 4; ++i) code = (code << 8) | next();
  }
  __device__ uint8_t next() { return pos < size ? d[pos++] : 0; }
  __device__ void normalize() {
    while ((low ^ (low + range)) < (1u << 24) || (range < (1u << 16) && ((range = (~low + 1) & ((1u << 16) - 1)), true))) {
      code = (code << 8) | next(); low <<= 8; range <<= 8;
    }
  }
  __device__ uint32_t decode_target(uint32_t total) {
    range /= total; const uint32_t t = (code - low) / range; return t >= total ? total - 1 : t;
  }
  __device__ uint32_t decode_bits(unsigned n) {
    range >>= n; uint32_t t = (code - low) / range; const uint32_t top = (1u << n) - 1u;
    if (t > top) t = top;
    low += t * range; normalize(); return t;
  }
  __device__ void decode_update(uint32_t cum, uint32_t freq) { low += cum * range; range *= freq; normalize(); }
};

// AdaptiveModel<64>
struct Model {
  uint16_t freq[kAlpha]; uint32_t grp[kNG]; uint32_t total;
  __device__ void reset() {
    for (int i = 0; i < kAlpha; ++i) freq[i] = 1;
    total = kAlpha; regroup();
  }
  __device__ void regroup() {
    for (int g = 0; g < kNG; ++g) grp[g] = 0;
    for (int i = 0; i < kAlpha; ++i) grp[i / kG] += freq[i];
  }
  __device__ unsigned symbol_for(uint32_t target, uint32_t &cum, uint32_t &f) const {
    uint32_t c = 0; unsigned g = 0;
    while (g < kNG && c + grp[g] <= target) c += grp[g++];
    const unsigned end = g < kNG ? min((g + 1) * kG, (unsigned)kAlpha) : kAlpha;
    for (unsigned i = g * kG; i < end; ++i) {
      if (c + freq[i] > target) { cum = c; f = freq[i]; return i; }
      c += freq[i];
    }
    cum = c - freq[kAlpha - 1]; f = freq[kAlpha - 1]; return kAlpha - 1;
  }
  __device__ void update(unsigned s) {
    freq[s] += 32; grp[s / kG] += 32; total += 32;
    if (total >= (1u << 13)) {
      total = 0;
      for (int i = 0; i < kAlpha; ++i) { freq[i] = (uint16_t)((freq[i] + 1) >> 1); if (freq[i] == 0) freq[i] = 1; total += freq[i]; }
      regroup();
    }
  }
};

__device__ __forceinline__ double dequant_i(uint64_t q, double lo, double hi, unsigned bits) {
  const double levels = double((uint64_t(1) << bits) - 1);
  return lo + double(q) * (hi - lo) / levels;
}

// per-chain state the builds read: bond lengths (0 for atom 0, the mean bond of class i % 3 otherwise) and the tick rotors
struct Chain {
  const uint16_t *qv, *qd; const HR *vtab, *dtab; double mean[3];
  __device__ __forceinline__ double bond(int64_t i) const { return i == 0 ? 0.0 : mean[i % 3]; }
  __device__ __forceinline__ HR rv(int64_t i) const { return i >= 2 ? vtab[qv[i]] : HR{1.0, 0.0}; }
  __device__ __forceinline__ HR rd(int64_t i) const { return i >= 3 ? dtab[qd[i]] : HR{1.0, 0.0}; }
};

// build_block_fwd_core over global atoms [s, s + len), anchored on anchor3
__device__ inline void build_fwd(const Chain &ch, int64_t s, int len, const double *anchor3, double *o) {
  if (len == 0) return;
  o[0] = o[1] = o[2] = 0.0;
  if (len > 1) {
    SP B = advance_from_identity(ch.rd(s + 1), ch.rv(s + 1));
    double bx, by, bz; bond_vector(B, 2.0 * ch.bond(s + 1), bx, by, bz);
    o[3] = o[0] + bx; o[4] = o[1] + by; o[5] = o[2] + bz;
    for (int i = 2; i < len; ++i) {
      B = advance(B, ch.rd(s + i), ch.rv(s + i));
      bond_vector(B, 2.0 * ch.bond(s + i), bx, by, bz);
      o[3 * i] = o[3 * i - 3] + bx; o[3 * i + 1] = o[3 * i - 2] + by; o[3 * i + 2] = o[3 * i - 1] + bz;
    }
  }
  if (len < 3) return;
  const Frame from = frame_of(o), to = frame_of(anchor3);
  reframe(from, to, o, len);
}

// build_block_rev_core over global atoms [s, s + len), anchored on the last three at end_anchor3 (walk stored reversed in place)
__device__ inline void build_rev(const Chain &ch, int64_t s, int len, const double *end_anchor3, double *o) {
  if (len == 0) return;
  const HR id{1.0, 0.0};
  double *q0 = o + 3 * (len - 1);
  q0[0] = q0[1] = q0[2] = 0.0;
  if (len > 1) {
    auto val_at = [&](int k) { return k >= 2 ? ch.rv(s + len - k + 1) : id; };
    auto dih_at = [&](int k) { return k >= 3 ? ch.rd(s + len - k + 2) : id; };
    SP B = advance_from_identity(dih_at(1), val_at(1));
    double bx, by, bz; bond_vector(B, 2.0 * ch.bond(s + len - 1), bx, by, bz);
    double *q1 = o + 3 * (len - 2);
    q1[0] = q0[0] + bx; q1[1] = q0[1] + by; q1[2] = q0[2] + bz;
    for (int k = 2; k < len; ++k) {
      B = advance(B, dih_at(k), val_at(k));
      bond_vector(B, 2.0 * ch.bond(s + len - k), bx, by, bz);
      double *qk = o + 3 * (len - 1 - k), *qp = qk + 3;
      qk[0] = qp[0] + bx; qk[1] = qp[1] + by; qk[2] = qp[2] + bz;
    }
  }
  if (len < 3) return;
  const Frame from = frame_of(o + 3 * (len - 3)), to = frame_of(end_anchor3);
  reframe(from, to, o, len);
}

struct Job {             // per entry of a chunk
  int64_t blob_off, blob_len;   // in the chunk's packed blobs
  int64_t n, nb;                // atoms, blocks (from the header)
  int64_t scr_off;              // byte offset of its scratch
  int64_t out_off;              // first output row
  int64_t keep_off, nk;         // its kept residue indices in the chunk's packed keep list (nk rows written)
};

// status per job: 0 decoded, 1 corrupt blob, 2 not for the kernel (decoded on the host), 3 never launched (host)
#ifndef GAPDB_DECODE_MINB
#define GAPDB_DECODE_MINB 1
#endif
__global__ void __launch_bounds__(128, GAPDB_DECODE_MINB)
decode_kernel(int m, const int *order, const Job *jobs, const uint8_t *blobs, uint8_t *scratch, const HR *vtab, const HR *dtab,
              unsigned vbits, unsigned tbits, int use_keep, const int *keep, int mode, void *out, uint8_t *status) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= m) return;
  const int ji = order[t]; const Job J = jobs[ji]; status[ji] = 0;
  const uint8_t *data = blobs + J.blob_off; const uint64_t size = (uint64_t)J.blob_len;
  auto fail = [&](uint8_t c) { status[ji] = c; };
  if (size < 8) return fail(1);
  uint32_t head = 0; for (int i = 0; i < 4; ++i) head |= uint32_t(data[i]) << (8 * i);
  if (uint64_t(head) + 4 > size) return fail(1);
  BitR r{data + 4, head, 0, false};
  if (r.get(32) != 0x42504147u || r.get(8) != 1) return fail(1);
  const unsigned flags = (unsigned)r.get(8); const bool bidir = flags & 1u, exact = flags & 2u;
  if (flags & 4u) return fail(2);   // exact blob listing -0.0 coordinates: the host decoder restores them
  const unsigned t_bits = (unsigned)r.get(8), v_bits = (unsigned)r.get(8);
  const unsigned delta_stride = (unsigned)r.get(16); r.get(16);
  const unsigned delta_bits = (unsigned)r.get(8), abs_bits = (unsigned)r.get(8);
  const double dq = 1.0 / double(r.get(32)); const uint64_t aq_inv = r.get(32); const int64_t n = (int64_t)r.get(32);
  if (t_bits != tbits || v_bits != vbits || n != J.n) return fail(2);
  Chain ch;
  for (int k = 0; k < 3; ++k) { const uint32_t b = (uint32_t)r.get(32); float f; memcpy(&f, &b, 4); ch.mean[k] = (double)f; }
  double lo[3];
  for (int k = 0; k < 3; ++k) { const uint32_t b = (uint32_t)r.get(32); float f; memcpy(&f, &b, 4); lo[k] = f; }
  double extent; { const uint32_t b = (uint32_t)r.get(32); float f; memcpy(&f, &b, 4); extent = f; }
  unsigned len_bits = 1; while (len_bits < 64 && (uint64_t(1) << len_bits) <= delta_stride) ++len_bits;   // bits_for
  const int64_t nb = (int64_t)r.get(32); if (nb != J.nb) return fail(2);
  // block table: fixed-width records (length, absolute, continues, has_term), read again on the fly in the single pass below
  const uint64_t tbl = r.pos;
  int64_t anchor_bits = 0, nterm = 0;
  {
    int64_t at = 0, prev = 0;
    for (int64_t k = 0; k < nb; ++k) {
      const int64_t len = 3 * (int64_t)r.get(len_bits); const unsigned a = (unsigned)r.get(1); r.get(1); const unsigned h = (unsigned)r.get(1);
      if (k == 0 && !a) return fail(1);
      if (len + 3 > kMaxAtoms || (k > 0 && !a && prev + 3 > kMaxAtoms)) return fail(2);
      anchor_bits += 9 * (int64_t)(a ? abs_bits : delta_bits); nterm += h; at += len; prev = len;
    }
    if (at != n) return fail(1);
  }
  uint16_t *qv = (uint16_t *)(scratch + J.scr_off), *qd = qv + n;
  ch.qv = qv; ch.qd = qd; ch.vtab = vtab; ch.dtab = dtab;
  const bool entropy = r.get(1) != 0; const uint64_t angle_len = r.get(32);
  if (r.err) return fail(1);
  if (entropy) {
    if (4 + uint64_t(head) + angle_len > size) return fail(1);
    Model mod[6]; for (int i = 0; i < 6; ++i) mod[i].reset();
    const unsigned vsuf = v_bits - (v_bits < 6 ? v_bits : 6), tsuf = t_bits - (t_bits < 6 ? t_bits : 6);
    RangeDec dec; dec.init(data + 4 + head, angle_len);
    auto get_sym = [&](Model &md, unsigned suf) -> uint64_t {
      uint32_t c, f; const unsigned pfx = md.symbol_for(dec.decode_target(md.total), c, f);
      dec.decode_update(c, f); md.update(pfx);
      uint64_t q = uint64_t(pfx) << suf;
      if (suf) q |= dec.decode_bits(suf);
      return q;
    };
    for (int64_t i = 2; i < n; ++i) qv[i] = (uint16_t)get_sym(mod[3 + i % 3], vsuf);
    for (int64_t i = 3; i < n; ++i) qd[i] = (uint16_t)get_sym(mod[i % 3], tsuf);
  } else {
    for (int64_t i = 2; i < n; ++i) qv[i] = (uint16_t)r.get(v_bits);
    for (int64_t i = 3; i < n; ++i) qd[i] = (uint16_t)r.get(t_bits);
  }
  if (r.err) return fail(1);
  // stream layout after the angles (all fixed widths): the anchors of every block, the terminal anchors, then (exact) the residual
  // width and one residual per coordinate -- so every read below has a known bit position, and one pass over the blocks builds each
  // block forward once: its predicted next anchor (delta), its terminal anchor and its output come from that same build, which is
  // what decode()'s anchor, terminal and block passes compute separately (the same calls on the same inputs, hence the same values)
  const uint64_t a0 = r.pos, t0 = a0 + (uint64_t)anchor_bits, r0 = t0 + (uint64_t)nterm * 9 * delta_bits;
  unsigned rb = 0; double g = 0.0;
  if (exact) { BitR rr{data + 4, head, r0, false}; rb = (unsigned)rr.get(8); g = double(aq_inv); if (rr.err) return fail(1); }
  BitR tb{data + 4, head, tbl, false}, ab{data + 4, head, a0, false}, tr{data + 4, head, t0, false};
  auto read_rec = [&](int64_t &len, unsigned &abs, unsigned &cont, unsigned &term) {
    len = 3 * (int64_t)tb.get(len_bits); abs = (unsigned)tb.get(1); cont = (unsigned)tb.get(1); term = (unsigned)tb.get(1);
  };
  double tmp[3 * kMaxAtoms], rev[3 * kMaxAtoms], anc[9], nxt[9], term[9];
  int64_t len, nlen = 0; unsigned abs_, cont, has_t, nabs = 0, ncont = 0, nterm_ = 0;
  read_rec(len, abs_, cont, has_t);
  for (int j = 0; j < 9; ++j) anc[j] = dequant_i(ab.get(abs_bits), lo[j % 3], lo[j % 3] + extent, abs_bits);
  const int64_t L = n / 3; int64_t kp = 0; double sum[3] = {0, 0, 0};
  const int *kept = use_keep ? keep + J.keep_off : nullptr;
  const int rowf = mode == kDecodeCA ? 3 : mode == kDecodeBackboneMean ? 12 : 9;
  float *ob = (float *)out + J.out_off * rowf; double *obd = (double *)out + J.out_off * 9;
  int64_t s = 0;
  for (int64_t k = 0; k < nb; ++k) {
    const int64_t e = s + len; const bool more = k + 1 < nb;
    if (more) read_rec(nlen, nabs, ncont, nterm_);
    const bool ext = more && !nabs;                        // the next anchor is a delta on this block's build extended by 3 atoms
    const int blen = (int)(ext ? (e + 3 < n ? e + 3 : n) - s : len);
    build_fwd(ch, s, blen, anc, tmp);
    if (more) {
      if (nabs) for (int j = 0; j < 9; ++j) nxt[j] = dequant_i(ab.get(abs_bits), lo[j % 3], lo[j % 3] + extent, abs_bits);
      else { const int off = 3 * blen - 9; for (int j = 0; j < 9; ++j) { const int64_t res = ab.get_signed(delta_bits); nxt[j] = tmp[off + j] + double(res) * dq; } }
    }
    if (has_t) { const int off = 3 * (int)len - 9; for (int j = 0; j < 9; ++j) term[j] = tmp[off + j] + double(tr.get_signed(delta_bits)) * dq; }
    const bool rev_ok = bidir && len >= 8 && ((cont && e + 3 <= n) || has_t);
    if (rev_ok) {
      if (has_t) build_rev(ch, s, (int)len, term, rev);
      else build_rev(ch, s, (int)len + 3, nxt, rev);
      for (int i = 0; i < len; ++i) {
        const double w = double(i) / double(len - 1);
        for (int c = 0; c < 3; ++c) tmp[3 * i + c] = (1.0 - w) * tmp[3 * i + c] + w * rev[3 * i + c];
      }
    }
    for (int i = 0; i < len; ++i) {
      const int64_t a = s + i, res = a / 3; const int at = (int)(a % 3);
      if (mode == kDecodeCA && at != 1) continue;
      float v[3]; double vd[3];
      for (int c = 0; c < 3; ++c) {
        double x = tmp[3 * i + c];
        if (exact) {
          BitR rr{data + 4, head, r0 + 8 + (uint64_t)(3 * a + c) * rb, false}; const int64_t rs = rr.get_signed(rb);
          if (rr.err) return fail(1);
          x = double(llround(x * g) + rs) / g;
        }
        vd[c] = x; v[c] = (float)x; if (mode == kDecodeBackboneMean) sum[c] += (double)v[c];
      }
      int64_t row;
      if (kept) { while (kp < J.nk && kept[kp] < res) kp++; if (kp >= J.nk || kept[kp] != res) continue; row = kp; }
      else { if (res >= J.nk) continue; row = res; }
      if (mode == kDecodeBackboneF64) { double *d = obd + 9 * row + 3 * at; d[0] = vd[0]; d[1] = vd[1]; d[2] = vd[2]; continue; }
      float *d = mode == kDecodeCA ? ob + 3 * row : ob + rowf * row + 3 * at;
      d[0] = v[0]; d[1] = v[1]; d[2] = v[2];
    }
    if (more) { for (int j = 0; j < 9; ++j) anc[j] = nxt[j]; len = nlen; abs_ = nabs; cont = ncont; has_t = nterm_; }
    s = e;
  }
  if (tb.err || ab.err || tr.err) return fail(1);
  if (mode == kDecodeBackboneMean && L > 0) {
    const float mc[3] = {(float)(sum[0] / (3.0 * L)), (float)(sum[1] / (3.0 * L)), (float)(sum[2] / (3.0 * L))};
    for (int64_t q = 0; q < J.nk; q++) { float *d = ob + 12 * q + 9; d[0] = mc[0]; d[1] = mc[1]; d[2] = mc[2]; }
  }
}

// header fields the jobs need: atoms, blocks, torsion / valence widths. false for a blob without a valid header.
inline bool peek_header(const uint8_t *b, int64_t size, int64_t &n, int64_t &nb, unsigned &tb, unsigned &vb) {
  if (size < 8) return false;
  uint32_t head = 0; for (int i = 0; i < 4; ++i) head |= uint32_t(b[i]) << (8 * i);
  if (int64_t(head) + 4 > size) return false;
  try {
    BitReader r(b + 4, head);
    if (r.get(32) != 0x42504147u || r.get(8) != 1) return false;
    r.get(8); tb = (unsigned)r.get(8); vb = (unsigned)r.get(8); r.get(16); r.get(16); r.get(8); r.get(8); r.get(32); r.get(32);
    n = (int64_t)r.get(32); for (int k = 0; k < 7; k++) r.get(32); nb = (int64_t)r.get(32); return true;
  } catch (...) { return false; }
}

// the host rows of one entry, for entries the kernel leaves out: the same layout the kernel writes
inline bool host_rows(int mode, const uint8_t *b, int64_t size, const int *kp, int64_t nk, void *out) {
  std::vector<double> x; try { x = gapdb::decode(b, (size_t)size); } catch (...) { return false; }
  const int64_t L = (int64_t)(x.size() / 9); if (L == 0) return true;
  for (int64_t r = 0; r < nk; r++) if ((kp ? kp[r] : r) < 0 || (kp ? kp[r] : r) >= L) return false;
  if (mode == kDecodeBackboneF64) {
    double *rd = (double *)out;
    for (int64_t r = 0; r < nk; r++) memcpy(rd + 9 * r, x.data() + 9 * (kp ? kp[r] : r), 9 * sizeof(double));
    return true;
  }
  float *rows = (float *)out;
  if (mode == kDecodeCA) { for (int64_t r = 0; r < nk; r++) { int64_t k = kp ? kp[r] : r; for (int c = 0; c < 3; c++) rows[3 * r + c] = (float)x[9 * k + 3 + c]; } return true; }
  std::vector<float> xf(9 * L); double s[3] = {0, 0, 0};
  for (int64_t k = 0; k < 9 * L; k++) { xf[k] = (float)x[k]; s[k % 3] += (double)xf[k]; }
  const int rowf = decode_row_floats(mode);
  const float mc[3] = {(float)(s[0] / (3.0 * L)), (float)(s[1] / (3.0 * L)), (float)(s[2] / (3.0 * L))};
  for (int64_t r = 0; r < nk; r++) {
    int64_t k = kp ? kp[r] : r; float *d = rows + rowf * r; memcpy(d, xf.data() + 9 * k, 9 * sizeof(float));
    if (mode == kDecodeBackboneMean) { d[9] = mc[0]; d[10] = mc[1]; d[11] = mc[2]; }
  }
  return true;
}

// device state kept between calls: the tick rotor tables and two pinned / device staging buffers
// chunk limits, overridable at compile time: blob bytes, angle scratch bytes (4 per atom), entries, kept residues
#ifndef GAPDB_DECODE_BLOB_CAP
#define GAPDB_DECODE_BLOB_CAP (256ll << 20)
#endif
#ifndef GAPDB_DECODE_SCRATCH_CAP
#define GAPDB_DECODE_SCRATCH_CAP (1ll << 30)
#endif
#ifndef GAPDB_DECODE_JOB_CAP
#define GAPDB_DECODE_JOB_CAP (1 << 18)
#endif
#ifndef GAPDB_DECODE_KEEP_CAP
#define GAPDB_DECODE_KEEP_CAP (64ll << 20)
#endif
constexpr int64_t kBlobCap = GAPDB_DECODE_BLOB_CAP, kScrCap = GAPDB_DECODE_SCRATCH_CAP, kKeepCap = GAPDB_DECODE_KEEP_CAP;
constexpr int kJobCap = GAPDB_DECODE_JOB_CAP;
struct Buf {
  uint8_t *h_blob, *d_blob, *h_status, *d_status; int *h_keep, *d_keep, *h_ord, *d_ord; Job *h_job, *d_job;
  cudaEvent_t done; int a, cm, gm; bool busy;
};
struct State {
  std::mutex mu;
  int device = -1;
  HR *d_vt = nullptr, *d_dt = nullptr; unsigned tb = 0, vb = 0;
  uint8_t *d_scr = nullptr;          // shared by both buffers: chunks run in stream order, never concurrently
  Buf B[2] = {};
  cudaStream_t st = nullptr;
  void release() {
    if (st) {
      cudaStreamSynchronize(st);
      for (auto &x : B) {
        cudaFreeHost(x.h_blob); cudaFree(x.d_blob); cudaFreeHost(x.h_keep); cudaFree(x.d_keep); cudaFreeHost(x.h_job);
        cudaFree(x.d_job); cudaFreeHost(x.h_ord); cudaFree(x.d_ord); cudaFreeHost(x.h_status); cudaFree(x.d_status);
        cudaEventDestroy(x.done); x = Buf{};
      }
      cudaFree(d_scr); d_scr = nullptr; cudaStreamDestroy(st); st = nullptr;
    }
    if (d_vt) { cudaFree(d_vt); cudaFree(d_dt); d_vt = d_dt = nullptr; }
    tb = vb = 0; device = -1;
  }
  bool alloc() {
    bool ok = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess && cudaMalloc(&d_scr, kScrCap) == cudaSuccess;
    for (auto &x : B) {
      if (!ok) break;
      ok = cudaMallocHost(&x.h_blob, kBlobCap) == cudaSuccess && cudaMalloc(&x.d_blob, kBlobCap) == cudaSuccess &&
           cudaMallocHost(&x.h_keep, kKeepCap * sizeof(int)) == cudaSuccess && cudaMalloc(&x.d_keep, kKeepCap * sizeof(int)) == cudaSuccess &&
           cudaMallocHost(&x.h_job, kJobCap * sizeof(Job)) == cudaSuccess && cudaMalloc(&x.d_job, kJobCap * sizeof(Job)) == cudaSuccess &&
           cudaMallocHost(&x.h_ord, kJobCap * sizeof(int)) == cudaSuccess && cudaMalloc(&x.d_ord, kJobCap * sizeof(int)) == cudaSuccess &&
           cudaMallocHost(&x.h_status, kJobCap) == cudaSuccess && cudaMalloc(&x.d_status, kJobCap) == cudaSuccess &&
           cudaEventCreateWithFlags(&x.done, cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) { release(); cudaGetLastError(); }
    return ok;
  }
};
inline State &state() { static State s; return s; }

}  // namespace dec

// Free the device and pinned buffers decode_backbones() keeps between calls.
inline void decode_release() {
  dec::State &S = dec::state(); std::lock_guard<std::mutex> l(S.mu);
  if (S.device >= 0) cudaSetDevice(S.device);
  S.release();
}

// the driver of both entry points below
namespace dec {
inline int decode_impl(int mode, int m, const int64_t *ids, const uint8_t *raw, const int64_t *rec_off, const int64_t *rec_len,
                       int use_keep, const int *keep_cat, const int64_t *keep_off, const int64_t *out_off, void *out_dev,
                       int device, int64_t *n_host) {
  using dec::Job; using dec::HR; using dec::Buf;
  using dec::kBlobCap; using dec::kScrCap; using dec::kJobCap; using dec::kKeepCap;
  int64_t n_host_local = 0; if (!n_host) n_host = &n_host_local;
  *n_host = 0;
  if (mode != kDecodeCA && mode != kDecodeBackbone && mode != kDecodeBackboneMean && mode != kDecodeBackboneF64) return -1;
  if (cudaSetDevice(device) != cudaSuccess) { cudaGetLastError(); return -1; }
  if (m == 0) return 0;
  const size_t row_bytes = decode_row_floats(mode) * decode_value_bytes(mode);
  const bool prof = getenv("GAPDB_DECODE_PROF") != nullptr; double t_peek = 0, t_pack = 0, t_kern = 0;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto sec = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
  auto T0 = now();
  std::vector<int64_t> N(m), NB(m); std::vector<unsigned> TB(m), VB(m); std::vector<uint8_t> ok(m);
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < m; i++) { int64_t g = ids[i]; ok[i] = dec::peek_header(raw + rec_off[g], rec_len[g], N[i], NB[i], TB[i], VB[i]); }
  t_peek = sec(T0, now());
  // the kernel takes the angle widths of the first valid entry; entries with others are flagged and decoded on the host
  unsigned tb = 0, vb = 0; for (int i = 0; i < m; i++) if (ok[i]) { tb = TB[i]; vb = VB[i]; break; }
  if (tb == 0) return m;                                    // no valid blob at all
  if (tb > 16 || vb == 0 || vb > 16) return -1;

  dec::State &S = dec::state(); std::lock_guard<std::mutex> lock(S.mu);
  if (S.device != device) { if (S.device >= 0) { cudaSetDevice(S.device); S.release(); cudaSetDevice(device); } }
  if (!S.st) { if (!S.alloc()) return -1; S.device = device; }
  // tick rotor tables: the host's own (gapdb::detail::tick_rotors), so the device builds use the same doubles
  if (S.tb != tb || S.vb != vb) {
    if (S.d_vt) { cudaFree(S.d_vt); cudaFree(S.d_dt); S.d_vt = S.d_dt = nullptr; }
    const auto *vt = detail::tick_rotors(0.0, M_PI, vb); const auto *dt = detail::tick_rotors(-M_PI, M_PI, tb);
    if (cudaMalloc(&S.d_vt, sizeof(HR) << vb) != cudaSuccess || cudaMalloc(&S.d_dt, sizeof(HR) << tb) != cudaSuccess) {
      cudaGetLastError(); S.release(); return -1;
    }
    cudaMemcpy(S.d_vt, vt, sizeof(HR) << vb, cudaMemcpyHostToDevice); cudaMemcpy(S.d_dt, dt, sizeof(HR) << tb, cudaMemcpyHostToDevice);
    S.tb = tb; S.vb = vb;
  }
  Buf *B = S.B;
  for (int i = 0; i < 2; i++) B[i].busy = false;
  auto nk_of = [&](int idx) -> int64_t { const int64_t g = ids[idx]; return use_keep ? keep_off[g + 1] - keep_off[g] : N[idx] / 3; };
  auto scr_bytes = [&](int i) { int64_t b = 4 * N[i]; return (b + 15) & ~int64_t(15); };   // qv, qd
  auto fits = [&](int idx) {
    return ok[idx] && rec_len[ids[idx]] <= kBlobCap && scr_bytes(idx) <= kScrCap && (!use_keep || nk_of(idx) <= kKeepCap);
  };
  int bad = 0;
  // finish a chunk: wait for it, then decode on the host the entries the kernel did not take (status 2, or never launched: 3)
  auto finish = [&](Buf &x) -> bool {
    if (!x.busy) return true;
    auto T = now(); if (cudaEventSynchronize(x.done) != cudaSuccess) return false; t_kern += sec(T, now()); x.busy = false;
    for (int i = 0; i < x.cm; i++) {
      if (x.h_status[i] == 1) { bad++; continue; }
      if (x.h_status[i] < 2) continue;
      const int idx = x.a + i; const int64_t g = ids[idx]; const int64_t nk = nk_of(idx);
      if (!ok[idx]) { bad++; continue; }
      std::vector<uint8_t> rows((size_t)nk * row_bytes);
      if (!dec::host_rows(mode, raw + rec_off[g], rec_len[g], use_keep ? keep_cat + keep_off[g] : nullptr, nk, rows.data())) { bad++; continue; }
      if (!rows.empty() && cudaMemcpy((uint8_t *)out_dev + out_off[idx] * row_bytes, rows.data(), rows.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
      (*n_host)++;
    }
    return true;
  };
  int a = 0, c = 0;
  while (a < m) {
    Buf &x = B[c & 1]; if (!finish(x)) return -1;          // its previous chunk (c - 2) is done: buffers free
    int b = a; int64_t bl = 0, sc = 0, kc = 0;
    while (b < m && b - a < kJobCap) {
      const bool f = fits(b);
      const int64_t nbl = f ? rec_len[ids[b]] : 0, nsc = f ? scr_bytes(b) : 0, nk = use_keep && f ? nk_of(b) : 0;
      if (b > a && (bl + nbl > kBlobCap || sc + nsc > kScrCap || kc + nk > kKeepCap)) break;
      bl += nbl; sc += nsc; kc += nk; b++;
    }
    const int cm = b - a; auto T1 = now();
    std::vector<int64_t> boff(cm + 1, 0), soff(cm + 1, 0), koff(cm + 1, 0);
    for (int i = 0; i < cm; i++) {
      const int idx = a + i; const bool f = fits(idx);
      boff[i + 1] = boff[i] + (f ? rec_len[ids[idx]] : 0); soff[i + 1] = soff[i] + (f ? scr_bytes(idx) : 0);
      koff[i + 1] = koff[i] + (use_keep && f ? nk_of(idx) : 0);
    }
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < cm; i++) {
      const int idx = a + i; const int64_t g = ids[idx]; Job &J = x.h_job[i];
      J.blob_off = boff[i]; J.blob_len = boff[i + 1] - boff[i]; J.n = N[idx]; J.nb = NB[idx]; J.scr_off = soff[i]; J.out_off = out_off[idx];
      J.keep_off = koff[i]; J.nk = nk_of(idx);
      if (J.blob_len) memcpy(x.h_blob + boff[i], raw + rec_off[g], (size_t)J.blob_len);
      if (koff[i + 1] > koff[i]) memcpy(x.h_keep + koff[i], keep_cat + keep_off[g], sizeof(int) * (size_t)(koff[i + 1] - koff[i]));
    }
    int gm = 0; for (int i = 0; i < cm; i++) if (x.h_job[i].blob_len) x.h_ord[gm++] = i;
    std::sort(x.h_ord, x.h_ord + gm, [&](int p, int q) { return x.h_job[p].n > x.h_job[q].n; });   // similar lengths share a warp
    t_pack += sec(T1, now());
    // copies, kernel and status read-back in stream order
    cudaMemcpyAsync(x.d_blob, x.h_blob, (size_t)boff[cm], cudaMemcpyHostToDevice, S.st);
    if (koff[cm]) cudaMemcpyAsync(x.d_keep, x.h_keep, sizeof(int) * (size_t)koff[cm], cudaMemcpyHostToDevice, S.st);
    cudaMemcpyAsync(x.d_job, x.h_job, sizeof(Job) * cm, cudaMemcpyHostToDevice, S.st);
    if (gm) cudaMemcpyAsync(x.d_ord, x.h_ord, sizeof(int) * gm, cudaMemcpyHostToDevice, S.st);
    cudaMemsetAsync(x.d_status, 3, cm, S.st);
    if (gm) dec::decode_kernel<<<(gm + 127) / 128, 128, 0, S.st>>>(gm, x.d_ord, x.d_job, x.d_blob, S.d_scr, S.d_vt, S.d_dt, vb, tb,
                                                                     use_keep, x.d_keep, mode, out_dev, x.d_status);
    cudaMemcpyAsync(x.h_status, x.d_status, cm, cudaMemcpyDeviceToHost, S.st); cudaEventRecord(x.done, S.st);
    x.a = a; x.cm = cm; x.gm = gm; x.busy = true; a = b; c++;
  }
  if (!finish(B[c & 1]) || !finish(B[(c + 1) & 1])) return -1;
  if (cudaStreamSynchronize(S.st) != cudaSuccess || cudaGetLastError() != cudaSuccess) return -1;
  if (prof) std::fprintf(stderr, "gapdb::cuda::decode_backbones: %d entries, peek %.3f s, pack %.3f s, wait %.3f s, total %.3f s\n", m,
                         t_peek, t_pack, t_kern, sec(T0, now()));
  return bad;
}
}  // namespace dec

// Decode m backbone blobs on GPU `device` into out_dev (device memory, float32).
//
// The blobs live in one host buffer: entry g is raw[rec_off[g], rec_off[g] + rec_len[g]), and ids[0..m) names the entries to decode.
// Entry ids[idx] writes its rows at row out_off[idx] of out_dev, in the layout of `mode` (kDecodeCA, kDecodeBackbone,
// kDecodeBackboneMean; decode_row_floats(mode) floats per row). With use_keep, it writes one row per kept residue,
// keep_cat[keep_off[g] .. keep_off[g + 1]) (ascending residue indices), else one per residue.
//
// Returns the number of entries that did not decode (corrupt blobs; their rows are left as they were), or -1 when the GPU cannot be
// used (no device, allocation failure, or a CUDA error). *n_host, if given, receives the number of entries decoded on the host
// instead (see the top of this file).
inline int decode_backbones(int mode, int m, const int64_t *ids, const uint8_t *raw, const int64_t *rec_off, const int64_t *rec_len,
                            int use_keep, const int *keep_cat, const int64_t *keep_off, const int64_t *out_off, float *out_dev,
                            int device = 0, int64_t *n_host = nullptr) {
  if (mode == kDecodeBackboneF64) return -1;
  return dec::decode_impl(mode, m, ids, raw, rec_off, rec_len, use_keep, keep_cat, keep_off, out_off, out_dev, device, n_host);
}

// The same, rows [*, 3, 3] of float64 N, CA, C: bit for bit what gapdb::decode returns.
inline int decode_backbones_f64(int m, const int64_t *ids, const uint8_t *raw, const int64_t *rec_off, const int64_t *rec_len,
                                int use_keep, const int *keep_cat, const int64_t *keep_off, const int64_t *out_off, double *out_dev,
                                int device = 0, int64_t *n_host = nullptr) {
  return dec::decode_impl(kDecodeBackboneF64, m, ids, raw, rec_off, rec_len, use_keep, keep_cat, keep_off, out_off, out_dev, device,
                          n_host);
}

}  // namespace cuda
}  // namespace gapdb
