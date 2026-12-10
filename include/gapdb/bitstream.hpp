// SPDX-License-Identifier: MIT
//
// Minimal LSB-first bit packer. Fields are written and read in the same order
// with the same widths; there is no self-description, so the header fixes
// every width before any payload is touched.
//
// Deliberately not an entropy coder. The measured headroom is ~34% on the angle
// streams, most of it in the valence angles; Rangecoder handles entropy coding
// on top of the same quantised fields.

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace gapdb {

class BitWriter {
  public:
    void put(std::uint64_t value, unsigned bits) {
        if (bits == 0) return;
        if (bits > 64) throw std::invalid_argument("BitWriter: bits > 64");
        if (bits < 64) value &= (std::uint64_t(1) << bits) - 1;
        acc_ |= value << used_;
        if (used_ + bits >= 64) {
            flush_word();
            const unsigned spill = used_ + bits - 64;
            // Shifting by 64 is undefined, so guard the exact-fit case.
            acc_ = spill ? (value >> (bits - spill)) : 0;
            used_ = spill;
        } else {
            used_ += bits;
        }
    }

    void put_signed(std::int64_t v, unsigned bits) {
        put(static_cast<std::uint64_t>(v), bits);
    }

    std::vector<std::uint8_t> finish() {
        while (used_ > 0) {
            out_.push_back(static_cast<std::uint8_t>(acc_ & 0xff));
            acc_ >>= 8;
            used_ = used_ > 8 ? used_ - 8 : 0;
        }
        acc_ = 0;
        return std::move(out_);
    }

    std::size_t bits_written() const { return 8 * out_.size() + used_; }

  private:
    void flush_word() {
        for (int i = 0; i < 8; ++i)
            out_.push_back(static_cast<std::uint8_t>((acc_ >> (8 * i)) & 0xff));
        acc_ = 0;
    }

    std::vector<std::uint8_t> out_;
    std::uint64_t acc_ = 0;
    unsigned used_ = 0;
};

class BitReader {
  public:
    BitReader(const std::uint8_t* data, std::size_t size)
        : data_(data), size_(size) {}

    std::uint64_t get(unsigned bits) {
        if (bits == 0) return 0;
        if (bits > 64) throw std::invalid_argument("BitReader: bits > 64");
        std::uint64_t v = 0;
        for (unsigned i = 0; i < bits; ++i) {
            const std::size_t byte = pos_ >> 3;
            if (byte >= size_) throw std::runtime_error("BitReader: overrun");
            const std::uint64_t bit = (data_[byte] >> (pos_ & 7)) & 1;
            v |= bit << i;
            ++pos_;
        }
        return v;
    }

    std::int64_t get_signed(unsigned bits) {
        const std::uint64_t raw = get(bits);
        // Sign-extend from `bits` wide.
        if (bits < 64 && (raw >> (bits - 1)) & 1)
            return static_cast<std::int64_t>(raw |
                                             ~((std::uint64_t(1) << bits) - 1));
        return static_cast<std::int64_t>(raw);
    }

    std::size_t bits_read() const { return pos_; }

  private:
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
};

}  // namespace gapdb
