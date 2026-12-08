// SFNN2 network and its canonical, unpadded parameter format.
#pragma once

#include "../nnue_common.h"
#include "../nnz_helper.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(USE_AVX2) || defined(USE_AVX512)
#include <immintrin.h>
#endif

namespace YaneuraOu::Eval::NNUE {

#if defined(USE_AVX2) && !defined(USE_AVX512)
// Stockfish's signed high-half multiply permits the second lower clamp to be
// deferred to the unsigned saturating pack.
inline __m256i sfnn2_transform32(const i16* x, const i16* y) {
    const auto zero = _mm256_setzero_si256(), cap = _mm256_set1_epi16(255);
    auto product = [&](int offset) {
        const auto a = _mm256_min_epi16(cap, _mm256_max_epi16(zero,
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + offset))));
        const auto b = _mm256_min_epi16(cap,
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + offset)));
        return _mm256_mulhi_epi16(_mm256_slli_epi16(a, 7), b);
    };
    return _mm256_packus_epi16(product(0), product(16));
}

// The 128-bit pack lanes exchange the middle two eight-byte groups.
constexpr IndexType sfnn2_avx2_block(IndexType block) {
    const auto qword = (block % 8) / 2;
    return (block / 8) * 8 + ((qword % 2) * 2 + qword / 2) * 2 + block % 2;
}
#endif

#if defined(USE_AVX512)
// Multiply clipped accumulator halves in the native per-128-bit pack order.
inline __m512i sfnn2_transform64(const i16* x, const i16* y) {
    const auto zero = _mm512_setzero_si512(), cap = _mm512_set1_epi16(255);
    auto product = [&](int offset) {
        const auto a = _mm512_min_epi16(cap, _mm512_max_epi16(zero, _mm512_loadu_si512(x + offset)));
        const auto b = _mm512_min_epi16(cap, _mm512_loadu_si512(y + offset));
        return _mm512_mulhi_epi16(_mm512_slli_epi16(a, 7), b);
    };
    return _mm512_packus_epi16(product(0), product(32));
}

// Map a four-byte block in pack order to its canonical input position.
constexpr IndexType sfnn2_canonical_block(IndexType block) {
    const auto qword = (block % 16) / 2;
    return (block / 16) * 16 + ((qword % 2) * 4 + qword / 2) * 2 + block % 2;
}

constexpr IndexType sfnn2_packed_block(IndexType block) {
    const auto qword = (block % 16) / 2;
    return (block / 16) * 16 + ((qword % 4) * 2 + qword / 4) * 2 + block % 2;
}

#endif
#if defined(USE_AVX512) || defined(USE_AVX2)
using Sfnn2Nnz = NNZInfo<1024>;
#endif

template<IndexType InputDims, IndexType Hidden1Dims, IndexType Hidden2Dims,
         IndexType CommonDims = 0, IndexType ShardDims = 0, IndexType GroupCount = 1>
struct Sfnn2Network {
    static_assert(InputDims > 0 && InputDims % 2 == 0 && Hidden1Dims >= 2 && Hidden2Dims > 0);
    static_assert(GroupCount == 1 || (ShardDims > 0 && CommonDims + ShardDims * GroupCount == InputDims
                                    && Hidden1Dims % GroupCount == 0));
    using OutputType = i32;
    static constexpr IndexType OutputDimensions = 1;
    struct Buffer {
        i32 output;
        i32 h1[Hidden1Dims];
        i32 h2[Hidden2Dims];
        u8 a1[Hidden1Dims * 2];
        u8 a2[Hidden2Dims * 2];
    };
    static constexpr usize BufferSize = sizeof(Buffer);
    static constexpr u32 get_hash_value() { return 0x32534e4eu; }
#if defined(USE_AVX512) || defined(USE_AVX2)
    static constexpr bool SupportsNnz = InputDims == 1024 && Hidden1Dims == 16 && GroupCount == 1;
#endif

    bool read_parameters(std::istream& stream) {
        read_little_endian(stream, b1.data(), b1.size());
        stream.read(reinterpret_cast<char*>(w1.data()), w1.size());
        read_little_endian(stream, b2.data(), b2.size());
        stream.read(reinterpret_cast<char*>(w2.data()), w2.size());
        read_little_endian(stream, &b3, 1);
        stream.read(reinterpret_cast<char*>(w3.data()), w3.size());
        const auto invalid_bias = std::numeric_limits<i32>::min();
        const auto invalid_weight = std::numeric_limits<i8>::min();
        const bool valid = bool(stream) && b3 != invalid_bias
            && std::find(b1.begin(), b1.end(), invalid_bias) == b1.end()
            && std::find(b2.begin(), b2.end(), invalid_bias) == b2.end()
            && std::find(w1.begin(), w1.end(), invalid_weight) == w1.end()
            && std::find(w2.begin(), w2.end(), invalid_weight) == w2.end()
            && std::find(w3.begin(), w3.end(), invalid_weight) == w3.end();
#if defined(USE_AVX512)
        // Repack only the common 1024-16 layout; the file remains row-major.
        if constexpr (InputDims == 1024 && Hidden1Dims == 16 && GroupCount == 1)
            if (valid) {
                for (IndexType block = 0; block < InputDims / 4; ++block)
                    for (IndexType row = 0; row < Hidden1Dims; ++row)
                        std::copy_n(w1.data() + row * InputDims + sfnn2_canonical_block(block) * 4, 4,
                                    packedW1.data() + block * 64 + row * 4);
                // fc_1 uses the same four-input interleave; the on-disk layout is unchanged.
                if constexpr (Hidden2Dims == 32) {
                    for (IndexType block = 0; block < Hidden1Dims / 2; ++block)
                        for (IndexType row = 0; row < Hidden2Dims; ++row)
                            std::copy_n(w2.data() + row * Hidden1Dims * 2 + block * 4, 4,
                                        packedW2.data() + block * 128 + row * 4);
                    std::copy_n(w3.data(), 32, packedW3.data());
                    // packs_epi32 interleaves four-value lanes of the two input vectors.
                    for (IndexType half = 0; half < 2; ++half)
                        for (IndexType i = 0; i < 32; ++i) {
                            const auto canonical = ((i / 4) % 2) * 16 + (i / 8) * 4 + i % 4;
                            packedW3[32 + half * 32 + i] = w3[32 + half * 32 + canonical];
                        }
                }
            }
#elif defined(USE_AVX2)
        // Interleave four input weights for eight output lanes, as in the
        // Stockfish sparse affine layer. The file remains row-major.
        if constexpr (InputDims == 1024 && Hidden1Dims == 16 && GroupCount == 1)
            if (valid) {
                for (IndexType block = 0; block < InputDims / 4; ++block)
                    for (IndexType row = 0; row < Hidden1Dims; ++row)
                        std::copy_n(w1.data() + row * InputDims + sfnn2_avx2_block(block) * 4, 4,
                                    packedW1.data() + block * 64 + row * 4);
                if constexpr (Hidden2Dims == 32) {
                    for (IndexType block = 0; block < Hidden1Dims / 2; ++block)
                        for (IndexType row = 0; row < Hidden2Dims; ++row)
                            std::copy_n(w2.data() + row * Hidden1Dims * 2 + block * 4, 4,
                                        packedW2.data() + block * 128 + row * 4);
                    std::copy_n(w3.data(), 32, packedW3.data());
                    for (IndexType half = 0; half < 2; ++half)
                        for (IndexType i = 0; i < 32; ++i) {
                            const auto canonical = ((i / 4) % 4) * 8 + (i / 16) * 4 + i % 4;
                            packedW3[32 + half * 32 + i] = w3[32 + half * 32 + canonical];
                        }
                }
            }
#endif
        return valid;
    }

    bool write_parameters(std::ostream& stream) const {
        write_little_endian(stream, b1.data(), b1.size());
        stream.write(reinterpret_cast<const char*>(w1.data()), w1.size());
        write_little_endian(stream, b2.data(), b2.size());
        stream.write(reinterpret_cast<const char*>(w2.data()), w2.size());
        write_little_endian(stream, b3);
        stream.write(reinterpret_cast<const char*>(w3.data()), w3.size());
        return bool(stream);
    }

    const OutputType* propagate(const TransformedFeatureType* input, char* buffer
#if defined(USE_AVX512) || defined(USE_AVX2)
                                , const Sfnn2Nnz* nnz = nullptr
#endif
                                ) const {
        auto& b = *reinterpret_cast<Buffer*>(buffer);
#if defined(USE_AVX512)
        if constexpr (InputDims == 1024 && Hidden1Dims == 16 && GroupCount == 1)
            if (nnz) propagate_first_avx512_nnz(input, b.h1, *nnz);
            else propagate_first_avx512(input, b.h1);
        else
#elif defined(USE_AVX2)
        if constexpr (InputDims == 1024 && Hidden1Dims == 16 && GroupCount == 1)
            propagate_first_avx2(input, b.h1, nnz);
        else
#endif
        for (IndexType i = 0; i < Hidden1Dims; ++i) {
            const auto* row = w1.data() + usize(i) * InputDims;
            i64 value = b1[i];
            if constexpr (GroupCount == 1)
                value += dot(row, input, InputDims);
            else {
                const IndexType group = i / (Hidden1Dims / GroupCount);
                const IndexType start = CommonDims + group * ShardDims;
                value += dot(row, input, CommonDims) + dot(row + start, input + start, ShardDims);
            }
            b.h1[i] = checked(value);
        }
        activate<7>(b.h1, b.a1, Hidden1Dims);
#if defined(USE_AVX512)
        if constexpr (SupportsNnz && Hidden2Dims == 32)
            propagate_second_avx512(b.a1, b.h2);
        else
#elif defined(USE_AVX2)
        if constexpr (SupportsNnz && Hidden2Dims == 32)
            propagate_second_avx2(b.a1, b.h2);
        else
#endif
        for (IndexType i = 0; i < Hidden2Dims; ++i)
            b.h2[i] = checked(i64(b2[i]) + dot(w2.data() + usize(i) * Hidden1Dims * 2, b.a1, Hidden1Dims * 2));
#if defined(USE_AVX512)
        if constexpr (SupportsNnz && Hidden2Dims == 32)
            activate_second_avx512(b.h2, b.a2);
        else
#elif defined(USE_AVX2)
        if constexpr (SupportsNnz && Hidden2Dims == 32)
            activate_second_avx2(b.h2, b.a2);
        else
#endif
            activate<6>(b.h2, b.a2, Hidden2Dims);
        i64 output;
#if defined(USE_AVX512)
        if constexpr (SupportsNnz && Hidden2Dims == 32)
            output = i64(b3) + output_dot_avx512(b.a1, b.a2);
        else
#elif defined(USE_AVX2)
        if constexpr (SupportsNnz && Hidden2Dims == 32)
            output = i64(b3) + dot(packedW3.data(), b.a1, 32) + dot(packedW3.data() + 32, b.a2, 64);
        else
#endif
            output = i64(b3) + dot(w3.data(), b.a1, Hidden1Dims * 2)
                   + dot(w3.data() + Hidden1Dims * 2, b.a2, Hidden2Dims * 2);
        checked(output);
        b.output = checked(output + i64(b.h1[Hidden1Dims - 2]) - b.h1[Hidden1Dims - 1]);
        return &b.output;
    }

  private:
#if defined(USE_AVX2) && !defined(USE_AVX512)
    static void activate_second_avx2(const i32* values, u8* output) {
        const auto a = _mm256_packs_epi32(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values)),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + 8)));
        const auto b = _mm256_packs_epi32(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + 16)),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + 24)));
        const auto squareA = _mm256_srli_epi16(_mm256_mulhi_epi16(a, a), 3);
        const auto squareB = _mm256_srli_epi16(_mm256_mulhi_epi16(b, b), 3);
        const auto zero = _mm256_setzero_si256();
        const auto linearA = _mm256_srli_epi16(_mm256_max_epi16(a, zero), 6);
        const auto linearB = _mm256_srli_epi16(_mm256_max_epi16(b, zero), 6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output), _mm256_packs_epi16(squareA, squareB));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 32), _mm256_packs_epi16(linearA, linearB));
    }

    void propagate_second_avx2(const u8* input, i32* output) const {
        __m256i sums[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                           _mm256_setzero_si256(), _mm256_setzero_si256()};
        const auto ones = _mm256_set1_epi16(1);
        for (unsigned block = 0; block < 8; ++block) {
            u32 four;
            std::memcpy(&four, input + block * 4, sizeof(four));
            const auto x = _mm256_set1_epi32(static_cast<int>(four));
            for (unsigned group = 0; group < 4; ++group) {
                const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                  packedW2.data() + block * 128 + group * 32));
                sums[group] = _mm256_add_epi32(sums[group],
                  _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones));
            }
        }
        alignas(32) i32 lanes[32];
        for (unsigned group = 0; group < 4; ++group)
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + group * 8), sums[group]);
        for (int i = 0; i < 32; ++i) output[i] = checked(i64(b2[i]) + lanes[i]);
    }

    void propagate_first_avx2(const u8* input, i32* output, const Sfnn2Nnz* nnz) const {
        const auto zero = _mm256_setzero_si256();
        auto lo = zero, hi = zero;
        const auto ones = _mm256_set1_epi16(1);
        auto add = [&](unsigned block, unsigned weightBlock) {
            u32 four;
            std::memcpy(&four, input + block * 4, sizeof(four));
            const auto x = _mm256_set1_epi32(static_cast<int>(four));
            const auto w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packedW1.data() + weightBlock * 64));
            const auto w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packedW1.data() + weightBlock * 64 + 32));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
        };
        if (nnz) {
            for (unsigned base = 0; base < InputDims / 4; base += 64) {
                u64 bits;
                std::memcpy(&bits, nnz->bitset + base / 8, sizeof(bits));
                while (bits) {
                    const auto block = unsigned(base + LSB64(bits));
                    add(block, block);
                    bits &= bits - 1;
                }
            }
        } else {
            u16 indices[InputDims / 4 + 8];
            unsigned count = 0;
            for (unsigned block = 0; block < InputDims / 4; block += 8) {
                const auto values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + block * 4));
                const auto mask = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(values, zero))));
                const auto offsets = _mm_load_si128(reinterpret_cast<const __m128i*>(lookup_indices[mask].data()));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(indices + count),
                                 _mm_add_epi16(offsets, _mm_set1_epi16(block)));
                count += POPCNT32(mask);
            }
            for (unsigned i = 0; i < count; ++i) add(indices[i], sfnn2_avx2_block(indices[i]));
        }
        alignas(32) i32 lanes[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), lo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes + 8), hi);
        for (int i = 0; i < 16; ++i) output[i] = checked(i64(b1[i]) + lanes[i]);
    }
#endif
#if defined(USE_AVX512)
    static void activate_second_avx512(const i32* values, u8* output) {
        const auto words = _mm512_packs_epi32(_mm512_loadu_si512(values),
                                               _mm512_loadu_si512(values + 16));
        const auto square = _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), 3);
        const auto linear = _mm512_srli_epi16(_mm512_max_epi16(words, _mm512_setzero_si512()), 6);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output), _mm512_cvtsepi16_epi8(square));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + 32), _mm512_cvtsepi16_epi8(linear));
    }

    // Stockfish uses 256-bit dot products for the output layer, including on
    // AVX512. On c8a (EPYC 9R45), that approach was about 0.9% slower than
    // this 512-bit path in bench 1024 1 with the 4sb 1024-16-32 network
    // (2026-12-08, GCC 15.2, AVX512VNNI; first pair discarded, then AB/BA),
    // so it was not adopted. Reconsider if the CPU, network, or compiler changes.
    // StockfishはAVX512でも出力層に256bit積和を使う。c8aでの上記計測では
    // この512bit経路より約0.9%遅かったため不採用とした。
    i32 output_dot_avx512(const u8* first, const u8* second) const {
        const auto x1 = _mm512_maskz_loadu_epi32(0xff, first);
        const auto w1 = _mm512_maskz_loadu_epi32(0xff, packedW3.data());
        const auto x2 = _mm512_loadu_si512(second);
        const auto w2 = _mm512_loadu_si512(packedW3.data() + 32);
#if defined(USE_VNNI)
        auto sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x1, w1);
        sum = _mm512_dpbusd_epi32(sum, x2, w2);
#else
        const auto ones = _mm512_set1_epi16(1);
        auto sum = _mm512_madd_epi16(_mm512_maddubs_epi16(x1, w1), ones);
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(x2, w2), ones));
#endif
        // 96 products of values in [-127,127] and [0,127] fit in i32.
        return _mm512_reduce_add_epi32(sum);
    }

    static void checked_add_store(__m512i sums, const i32* biases, i32* output) {
        const auto bias = _mm512_loadu_si512(biases);
        const auto result = _mm512_add_epi32(sums, bias);
        const auto overflow = _mm512_and_si512(_mm512_xor_si512(result, sums),
                                                _mm512_xor_si512(result, bias));
        if (_mm512_movepi32_mask(overflow)) {
            std::fputs("SFNN2 network accumulator overflow\n", stderr);
            std::abort();
        }
        _mm512_storeu_si512(output, result);
    }

    void propagate_second_avx512(const u8* input, i32* output) const {
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, b0 = a0, b1v = a0;
#if !defined(USE_VNNI)
        const auto ones = _mm512_set1_epi16(1);
#endif
        auto add = [&](unsigned block, __m512i& lo, __m512i& hi) {
            u32 four;
            std::memcpy(&four, input + block * 4, sizeof(four));
            const auto x = _mm512_set1_epi32(static_cast<int>(four));
            const auto w0 = _mm512_loadu_si512(packedW2.data() + block * 128);
            const auto w1v = _mm512_loadu_si512(packedW2.data() + block * 128 + 64);
#if defined(USE_VNNI)
            lo = _mm512_dpbusd_epi32(lo, x, w0);
            hi = _mm512_dpbusd_epi32(hi, x, w1v);
#else
            lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_maddubs_epi16(x, w0), ones));
            hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_maddubs_epi16(x, w1v), ones));
#endif
        };
        for (unsigned i = 0; i < 8; i += 2) {
            add(i, a0, b0);
            add(i + 1, a1, b1v);
        }
        checked_add_store(_mm512_add_epi32(a0, a1), b2.data(), output);
        checked_add_store(_mm512_add_epi32(b0, b1v), b2.data() + 16, output + 16);
    }

    void propagate_first_avx512_nnz(const u8* input, i32* output, const Sfnn2Nnz& nnz) const {
        __m512i a = _mm512_setzero_si512(), b = a, c = a;
#if !defined(USE_VNNI)
        const auto ones = _mm512_set1_epi16(1);
#endif
        auto add = [&](unsigned index, __m512i& sum) {
            u32 four;
            std::memcpy(&four, input + index * 4, sizeof(four));
            const auto x = _mm512_set1_epi32(static_cast<int>(four));
            const auto w = _mm512_loadu_si512(packedW1.data() + index * 64);
#if defined(USE_VNNI)
            sum = _mm512_dpbusd_epi32(sum, x, w);
#else
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(x, w), ones));
#endif
        };
        unsigned i = 0;
        for (; i + 3 <= nnz.count; i += 3) {
            add(nnz.nnz[i], a);
            add(nnz.nnz[i + 1], b);
            add(nnz.nnz[i + 2], c);
        }
        for (; i < nnz.count; ++i) add(nnz.nnz[i], a);
        const auto sum = _mm512_add_epi32(_mm512_add_epi32(a, b), c);
        checked_add_store(sum, b1.data(), output);
    }

    // Four input bytes times 16 rows per block.  A zero block contributes
    // nothing to any output, so sparse transformed features are skipped once.
    void propagate_first_avx512(const u8* input, i32* output) const {
        __m512i sums[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(),
                           _mm512_setzero_si512(), _mm512_setzero_si512()};
#if !defined(USE_VNNI)
        const auto ones = _mm512_set1_epi16(1);
#endif
        for (IndexType base = 0; base < InputDims / 4; base += 16) {
            const auto chunk = _mm512_loadu_si512(input + base * 4);
            u32 mask = _mm512_test_epi32_mask(chunk, chunk);
            auto apply_block = [&](IndexType block) {
                u32 four;
                std::memcpy(&four, input + block * 4, sizeof(four));
                const auto x = _mm512_set1_epi32(static_cast<int>(four));
                const auto w = _mm512_loadu_si512(packedW1.data() + sfnn2_packed_block(block) * 64);
#if defined(USE_VNNI)
                sums[block % 4] = _mm512_dpbusd_epi32(sums[block % 4], x, w);
#else
                sums[block % 4] = _mm512_add_epi32(sums[block % 4],
                    _mm512_madd_epi16(_mm512_maddubs_epi16(x, w), ones));
#endif
            };
            if (mask == 0xffff) {
                for (IndexType block = base; block < base + 16; ++block)
                    apply_block(block);
            } else while (mask) {
                const IndexType block = base + LSB32(mask);
                mask &= mask - 1;
                apply_block(block);
            }
        }
        const auto sum = _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]),
                                          _mm512_add_epi32(sums[2], sums[3]));
        checked_add_store(sum, b1.data(), output);
    }
#endif
    static i32 checked(i64 value) {
        if (value < std::numeric_limits<i32>::min() || value > std::numeric_limits<i32>::max()) {
            std::fputs("SFNN2 network accumulator overflow\n", stderr);
            std::abort();
        }
        return static_cast<i32>(value);
    }

    static i64 dot(const i8* weights, const u8* input, IndexType count) {
#if defined(USE_AVX2) || defined(USE_AVX512)
        i64 result = 0;
        IndexType i = 0;
#if defined(USE_AVX512)
#if !defined(USE_VNNI)
        const __m512i ones512 = _mm512_set1_epi16(1);
#endif
        while (count - i >= 64) {
            __m512i sum = _mm512_setzero_si512();
            const IndexType end = i + std::min<IndexType>(((count - i) / 64) * 64, 4096);
            for (; i < end; i += 64) {
                const auto x = _mm512_loadu_si512(input + i);
                if (_mm512_test_epi64_mask(x, x) == 0) continue;
                const auto w = _mm512_loadu_si512(weights + i);
#if defined(USE_VNNI)
                sum = _mm512_dpbusd_epi32(sum, x, w);
#else
                sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(x, w), ones512));
#endif
            }
            alignas(64) i32 lanes[16];
            _mm512_store_si512(lanes, sum);
            for (i32 lane : lanes) result += lane;
        }
#endif
        const __m256i ones = _mm256_set1_epi16(1);
        while (count - i >= 32) {
            __m256i sum = _mm256_setzero_si256();
            const IndexType end = i + std::min<IndexType>(((count - i) / 32) * 32, 4096);
            for (; i < end; i += 32) {
                const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
                if (_mm256_testz_si256(x, x)) continue;
                const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones));
            }
            alignas(32) i32 lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
            for (i32 lane : lanes) result += lane;
        }
        for (; i < count; ++i) result += int(weights[i]) * int(input[i]);
        return result;
#else
        i64 result = 0;
        for (IndexType i = 0; i < count; ++i)
            result += int(weights[i]) * int(input[i]);
        return result;
#endif
    }

    template<int Shift>
    static void activate(const i32* values, u8* output, int count) {
        int i = 0;
#if defined(USE_AVX512)
        const auto zero = _mm256_setzero_si256();
        for (; i + 16 <= count; i += 16) {
            const auto v = _mm512_loadu_si512(values + i);
            // Narrowing saturates only values whose squared and linear outputs already saturate.
            const auto words = _mm512_cvtsepi32_epi16(v);
            const auto square = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), 2 * Shift + 7 - 16);
            const auto linear = _mm256_srli_epi16(_mm256_max_epi16(words, zero), Shift);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output + i), _mm256_cvtsepi16_epi8(square));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output + count + i), _mm256_cvtsepi16_epi8(linear));
        }
#endif
        for (; i < count; ++i) {
            const i64 v = values[i];
            output[i] = static_cast<u8>(std::min<i64>(127, (v * v) >> (2 * Shift + 7)));
            output[count + i] = static_cast<u8>(std::clamp<i64>(v >> Shift, 0, 127));
        }
    }

    std::array<i32, Hidden1Dims> b1{};
    std::array<i8, usize(Hidden1Dims) * InputDims> w1{};
#if defined(USE_AVX512) || defined(USE_AVX2)
    std::array<i8, (InputDims == 1024 && Hidden1Dims == 16 && GroupCount == 1)
                       ? usize(Hidden1Dims) * InputDims : 0> packedW1{};
#endif
#if defined(USE_AVX512) || defined(USE_AVX2)
    std::array<i8, (InputDims == 1024 && Hidden1Dims == 16 && Hidden2Dims == 32 && GroupCount == 1)
                       ? usize(Hidden2Dims) * Hidden1Dims * 2 : 0> packedW2{};
#endif
#if defined(USE_AVX512) || defined(USE_AVX2)
    std::array<i8, (InputDims == 1024 && Hidden1Dims == 16 && Hidden2Dims == 32 && GroupCount == 1)
                       ? 96 : 0> packedW3{};
#endif
    std::array<i32, Hidden2Dims> b2{};
    std::array<i8, usize(Hidden2Dims) * Hidden1Dims * 2> w2{};
    i32 b3 = 0;
    std::array<i8, usize(Hidden1Dims + Hidden2Dims) * 2> w3{};
};

} // namespace YaneuraOu::Eval::NNUE
