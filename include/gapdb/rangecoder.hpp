// SPDX-License-Identifier: MIT
//
// Carryless range coder with an adaptive order-0 model.
//
// WHY THIS AND NOT rANS, AND WHY ADAPTIVE
// ---------------------------------------
// Measured on real X-ray structures: transmitting a static
// frequency table costs 10.98 B/res against 7.84 raw -- it is worse than not
// coding at all. A protein of 170 residues gives ~510 symbols per stream over
// an alphabet of 2048, so the table dwarfs what it saves; for the near-uniform
// psi stream it costs 23 bits per symbol against 11 raw.
//
// An adaptive model carries no table. rANS would be the faster choice but it
// encodes in reverse, which means replaying model state backwards; a range
// coder encodes forward and adapts naturally. At these sizes the coder is not
// the bottleneck.
//
// The alphabet is also split: only the top 6 bits of each quantised angle are
// modelled and the remaining bits are emitted raw. That is where the
// structure lives -- a 6-bit prefix measured 5.53 B/res against 5.90 at 4 bits
// and 5.79 at 8, with the free-model lower bound at 5.19.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gapdb {

// Only the top kPrefixBits of each quantised angle are modelled; the rest go
// out raw. Measured optimum over 100 structures: 6 bits gives 5.53 B/res of
// angles, against 5.90 at 4 bits, 5.79 at 8, and a free-model bound of 5.19.
// Per-stream tuning was worth only 0.04 B/res more and is not worth the
// format complexity. Side-chain torsions reuse the same split.
inline constexpr unsigned kPrefixBits = 6;

namespace rc {
inline constexpr std::uint32_t kTop = 1u << 24;
inline constexpr std::uint32_t kBot = 1u << 16;
}  // namespace rc

class RangeEncoder {
  public:
    explicit RangeEncoder(std::vector<std::uint8_t>& out) : out_(out) {}

    void encode(std::uint32_t cum, std::uint32_t freq, std::uint32_t total) {
        range_ /= total;
        low_ += cum * range_;
        range_ *= freq;
        normalize();
    }

    void flush() {
        for (int i = 0; i < 4; ++i) {
            out_.push_back(std::uint8_t(low_ >> 24));
            low_ <<= 8;
        }
    }

  private:
    void normalize() {
        while ((low_ ^ (low_ + range_)) < rc::kTop ||
               (range_ < rc::kBot &&
                ((range_ = (~low_ + 1) & (rc::kBot - 1)), true))) {
            out_.push_back(std::uint8_t(low_ >> 24));
            low_ <<= 8;
            range_ <<= 8;
        }
    }

    std::vector<std::uint8_t>& out_;
    std::uint32_t low_ = 0;
    std::uint32_t range_ = 0xFFFFFFFFu;
};

class RangeDecoder {
  public:
    RangeDecoder(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size) {
        for (int i = 0; i < 4; ++i) code_ = (code_ << 8) | next();
    }

    std::uint32_t decode_target(std::uint32_t total) {
        range_ /= total;
        const std::uint32_t t = (code_ - low_) / range_;
        return t >= total ? total - 1 : t;
    }

    // n raw bits, uniform: exactly decode_target(1 << n) followed by
    // decode_update(t, 1), with the first division a shift.
    std::uint32_t decode_bits(unsigned n) {
        range_ >>= n;
        std::uint32_t t = (code_ - low_) / range_;
        const std::uint32_t top = (1u << n) - 1u;
        if (t > top) t = top;
        low_ += t * range_;
        normalize();
        return t;
    }

    void decode_update(std::uint32_t cum, std::uint32_t freq) {
        low_ += cum * range_;
        range_ *= freq;
        normalize();
    }

    std::size_t bytes_read() const { return pos_; }

  private:
    std::uint8_t next() { return pos_ < size_ ? data_[pos_++] : 0; }

    void normalize() {
        while ((low_ ^ (low_ + range_)) < rc::kTop ||
               (range_ < rc::kBot &&
                ((range_ = (~low_ + 1) & (rc::kBot - 1)), true))) {
            code_ = (code_ << 8) | next();
            low_ <<= 8;
            range_ <<= 8;
        }
    }

    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    std::uint32_t low_ = 0;
    std::uint32_t range_ = 0xFFFFFFFFu;
    std::uint32_t code_ = 0;
};

// Adaptive order-0 model. The alphabet is small enough (64 by default) that a
// tree structure does not pay, but a flat scan of up to 63 frequencies per
// symbol was ~15% of a backbone encode. Keeping the sums of groups of 8
// alongside bounds it to 8 group sums plus 7 frequencies. All of it is
// integer arithmetic, so cumulative counts -- and the stream -- are exactly
// those of the flat scan.
template <unsigned N = 64>
class AdaptiveModel {
  public:
    static constexpr unsigned kAlphabet = N;
    // Increment 32 and a 2^13 ceiling were chosen together: large enough to
    // track a protein's distribution within a few hundred symbols, small
    // enough that rescaling stays rare.
    static constexpr std::uint32_t kInc = 32;
    static constexpr std::uint32_t kMax = 1u << 13;

    AdaptiveModel() { reset(); }

    void reset() {
        for (unsigned i = 0; i < N; ++i) freq_[i] = 1;
        total_ = N;
        regroup();
    }

    std::uint32_t total() const { return total_; }

    void range_of(unsigned s, std::uint32_t& cum, std::uint32_t& freq) const {
        std::uint32_t c = 0;
        const unsigned g0 = s / kG;
        for (unsigned g = 0; g < g0; ++g) c += grp_[g];
        for (unsigned i = g0 * kG; i < s; ++i) c += freq_[i];
        cum = c;
        freq = freq_[s];
    }

    unsigned symbol_for(std::uint32_t target, std::uint32_t& cum,
                        std::uint32_t& freq) const {
        std::uint32_t c = 0;
        unsigned g = 0;
        while (g < kNG && c + grp_[g] <= target) c += grp_[g++];
        const unsigned end = g < kNG ? std::min((g + 1) * kG, N) : N;
        for (unsigned i = g * kG; i < end; ++i) {
            if (c + freq_[i] > target) {
                cum = c;
                freq = freq_[i];
                return i;
            }
            c += freq_[i];
        }
        cum = c - freq_[N - 1];
        freq = freq_[N - 1];
        return N - 1;
    }

    void update(unsigned s) {
        freq_[s] += kInc;
        grp_[s / kG] += kInc;
        total_ += kInc;
        if (total_ >= kMax) rescale();
    }

  private:
    static constexpr unsigned kG = 8;                 // symbols per group
    static constexpr unsigned kNG = (N + kG - 1) / kG;

    void regroup() {
        for (unsigned g = 0; g < kNG; ++g) grp_[g] = 0;
        for (unsigned i = 0; i < N; ++i) grp_[i / kG] += freq_[i];
    }

    void rescale() {
        total_ = 0;
        for (unsigned i = 0; i < N; ++i) {
            freq_[i] = std::uint16_t((freq_[i] + 1) >> 1);
            if (freq_[i] == 0) freq_[i] = 1;
            total_ += freq_[i];
        }
        regroup();
    }

    std::uint16_t freq_[N];
    std::uint32_t grp_[kNG];
    std::uint32_t total_;
};

}  // namespace gapdb
