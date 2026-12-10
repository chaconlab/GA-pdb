// SPDX-License-Identifier: MIT
//
// B-factors and pLDDT.
//
// Both live in the same PDB column and compress the same way: they vary
// smoothly along a chain, so the difference between neighbouring atoms is
// small and cheap, while the absolute value is not. Measured over 51129
// backbone atoms, at 0.1 resolution, order-0 entropy:
//
//     absolute   8.43 bits/atom   3.16 B/res
//     delta      6.12 bits/atom   2.29 B/res
//
// so the stream is one absolute value followed by deltas.
//
// Resolution is a parameter because the right answer differs. A PDB writes
// two decimals, but a B-factor of 17.80 against 17.85 is noise; pLDDT is a
// percentage where 0.1 is already finer than the quantity means. Exactness
// against the file needs quantum = 0.01, which costs about 2 B/res more.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gapdb/rangecoder.hpp"

namespace gapdb {

struct BFactorStats {
    std::size_t bytes = 0;
    std::size_t n = 0;
    double max_error = 0.0;
};

// Encode `n` values. `quantum` is the resolution in B-factor units.
inline std::vector<std::uint8_t> encode_bfactors(const double* b, std::size_t n,
                                                 double quantum = 0.1,
                                                 BFactorStats* st = nullptr) {
    if (quantum <= 0) throw std::invalid_argument("bfactor: quantum must be > 0");
    std::vector<std::uint8_t> out;
    const std::uint32_t qinv = std::uint32_t(std::llround(1.0 / quantum));
    out.push_back(std::uint8_t(qinv & 0xff));
    out.push_back(std::uint8_t((qinv >> 8) & 0xff));
    out.push_back(std::uint8_t((qinv >> 16) & 0xff));
    out.push_back(std::uint8_t((qinv >> 24) & 0xff));
    for (int i = 0; i < 4; ++i) out.push_back(std::uint8_t((n >> (8 * i)) & 0xff));
    if (n == 0) {
        if (st) { st->bytes = out.size(); }
        return out;
    }

    RangeEncoder enc(out);
    AdaptiveModel<1u << kPrefixBits> m_first, m_delta;
    const unsigned wfirst = 20;   // the opening absolute value
    const unsigned wdelta = 20;   // escape width for a jump

    // Model the value's BIT LENGTH, then send the remaining bits raw.
    //
    // Two earlier designs failed here, in opposite directions. A fixed-width
    // suffix spends its bits whatever the data does, so a constant stream and
    // a sawtooth came out the same size. Modelling small values directly with
    // an escape fixed that, but collapsed as soon as the quantum was fine:
    // pLDDT deltas at q=0.01 run to hundreds of units, so nearly everything
    // escaped and paid the full width.
    //
    // A length symbol is scale-free. Zero costs one cheap symbol, a delta of
    // 700 costs a symbol plus nine bits, and the model learns whichever
    // lengths this stream actually uses.
    auto put = [&](AdaptiveModel<1u << kPrefixBits>& m, std::uint64_t v,
                   unsigned wide) {
        unsigned len = 0;
        while ((v >> len) != 0 && len < wide) ++len;      // bits needed
        std::uint32_t c, f;
        m.range_of(len, c, f);
        enc.encode(c, f, m.total());
        m.update(len);
        if (len <= 1) return;                              // 0 and 1 are implicit
        // The top bit is known to be set, so only len-1 bits are left; split
        // to stay inside the coder's range limit.
        const unsigned rest = len - 1;
        const std::uint64_t payload = v & ((std::uint64_t(1) << rest) - 1);
        const unsigned half = rest > 15 ? rest / 2 : rest;
        if (half < rest)
            enc.encode(std::uint32_t(payload >> half), 1, 1u << (rest - half));
        enc.encode(std::uint32_t(payload & ((std::uint64_t(1) << half) - 1)), 1,
                   1u << half);
    };

    std::int64_t prev = 0;
    double worst = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::int64_t q = std::llround(b[i] / quantum);
        if (q < 0) q = 0;
        const std::int64_t cap_first = (std::int64_t(1) << wfirst) - 1;
        if (q > cap_first) q = cap_first;
        worst = std::max(worst, std::fabs(b[i] - double(q) * quantum));
        if (i == 0) {
            put(m_first, std::uint64_t(q), wfirst);
        } else {
            const std::int64_t d = q - prev;
            std::uint64_t z = d < 0 ? std::uint64_t(-2 * d - 1) : std::uint64_t(2 * d);
            const std::uint64_t cap = (std::uint64_t(1) << wdelta) - 1;
            if (z > cap) z = cap;          // a jump that wide is already noise
            put(m_delta, z, wdelta);
            // Track what the decoder will actually hold, so later deltas are
            // measured against it rather than against the ideal.
            const std::int64_t dd = (z & 1) ? -std::int64_t((z + 1) >> 1)
                                            : std::int64_t(z >> 1);
            q = prev + dd;
        }
        prev = q;
    }
    enc.flush();
    if (st) { st->bytes = out.size(); st->n = n; st->max_error = worst; }
    return out;
}

inline std::vector<double> decode_bfactors(const std::uint8_t* data,
                                           std::size_t size) {
    if (size < 8) throw std::runtime_error("bfactor: truncated");
    std::uint32_t qinv = 0;
    for (int i = 0; i < 4; ++i) qinv |= std::uint32_t(data[i]) << (8 * i);
    std::size_t n = 0;
    for (int i = 0; i < 4; ++i) n |= std::size_t(data[4 + i]) << (8 * i);
    std::vector<double> out;
    out.reserve(n);
    if (n == 0) return out;

    const double quantum = 1.0 / double(qinv);
    RangeDecoder dec(data + 8, size - 8);
    AdaptiveModel<1u << kPrefixBits> m_first, m_delta;
    const unsigned wfirst = 20, wdelta = 20;
    auto get = [&](AdaptiveModel<1u << kPrefixBits>& m, unsigned wide) {
        (void)wide;
        std::uint32_t c, f;
        const unsigned len = m.symbol_for(dec.decode_target(m.total()), c, f);
        dec.decode_update(c, f);
        m.update(len);
        if (len == 0) return std::uint64_t(0);
        if (len == 1) return std::uint64_t(1);
        const unsigned rest = len - 1;
        const unsigned half = rest > 15 ? rest / 2 : rest;
        std::uint64_t payload = 0;
        if (half < rest) {
            const std::uint32_t hi = dec.decode_bits(rest - half);
            payload = std::uint64_t(hi) << half;
        }
        const std::uint32_t lo = dec.decode_bits(half);
        payload |= lo;
        return (std::uint64_t(1) << rest) | payload;
    };

    std::int64_t prev = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == 0) {
            prev = std::int64_t(get(m_first, wfirst));
        } else {
            const std::uint64_t z = get(m_delta, wdelta);
            const std::int64_t d = (z & 1) ? -std::int64_t((z + 1) >> 1)
                                           : std::int64_t(z >> 1);
            prev += d;
        }
        out.push_back(double(prev) * quantum);
    }
    return out;
}

}  // namespace gapdb
