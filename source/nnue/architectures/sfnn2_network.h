// SFNN2 network and its canonical, unpadded parameter format.
#pragma once

#include "../nnue_common.h"
#include "../nnz_helper.h"
#include "../sfnn2_feature_transform.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(USE_AVX2) || defined(USE_AVX512)
#include <immintrin.h>
#include "../../memory.h"
#endif

namespace YaneuraOu::Eval::NNUE {

#if defined(USE_AVX2) && !defined(USE_AVX512)
// The 128-bit pack lanes exchange the middle two eight-byte groups.
constexpr IndexType sfnn2_avx2_block(IndexType block) {
    const auto qword = (block % 8) / 2;
    return (block / 8) * 8 + ((qword % 2) * 2 + qword / 2) * 2 + block % 2;
}
#endif

#if defined(USE_AVX512)
constexpr IndexType sfnn2_packed_block(IndexType block) {
    const auto qword = (block % 16) / 2;
    return (block / 16) * 16 + ((qword % 4) * 2 + qword / 4) * 2 + block % 2;
}

#endif
template<IndexType InputDims, IndexType Hidden1Dims, IndexType Hidden2Dims,
         IndexType CommonDims = 0, IndexType ShardDims = 0, IndexType GroupCount = 1>
struct Sfnn2Network {
    static_assert(InputDims > 0 && InputDims % 2 == 0 && Hidden1Dims >= 2 && Hidden2Dims > 0);
    static_assert(GroupCount == 1 || (ShardDims > 0 && CommonDims + ShardDims * GroupCount == InputDims
                                    && Hidden1Dims % GroupCount == 0));
    using OutputType = i32;
    static constexpr IndexType OutputDimensions = 1;
    // Each packed affine block contains four inputs for every output.
    static constexpr IndexType AffineChunkSize = 4;
    static constexpr IndexType PackedFirstStride = Hidden1Dims * AffineChunkSize;
    static constexpr IndexType PackedSecondStride = Hidden2Dims * AffineChunkSize;
    struct Buffer {
#if defined(USE_AVX512) || defined(USE_AVXVNNI)
        static constexpr usize LayerAlignment = CacheLineSize;
#elif defined(USE_AVX2)
        // c8a, GCC 15.2, 4sb 1024-16-32 (2026-12-08): aligning layers reduced
        // bench 1024 1 from 1,150,112 to 1,137,765 NPS (five alternating pairs).
        static constexpr usize LayerAlignment = InputDims == 1536 ? CacheLineSize : alignof(i32);
#else
        static constexpr usize LayerAlignment = alignof(i32);
#endif
        i32 output;
        alignas(LayerAlignment) i32 h1[Hidden1Dims];
        alignas(LayerAlignment) i32 h2[Hidden2Dims];
        alignas(LayerAlignment) u8 concat[(Hidden1Dims + Hidden2Dims) * 2];
    };
    static constexpr usize BufferSize = sizeof(Buffer);
    static constexpr u32 get_hash_value() { return 0x32534e4eu; }
#if defined(USE_AVX512) || defined(USE_AVX2)
    static constexpr bool SupportsNnz = InputDims >= 1024 && InputDims <= 4096 && InputDims % 256 == 0
                                     && Hidden1Dims == 16 && GroupCount == 1;
#else
    static constexpr bool SupportsNnz = false;
#endif
    static constexpr usize NnzDimensions = SupportsNnz ? InputDims : 1024;
    static constexpr bool SupportsPackedLater = SupportsNnz && (Hidden2Dims == 32 || Hidden2Dims == 64);

#if defined(USE_AVX2) || defined(USE_AVX512)
    void prefetch_weights() const {
        if constexpr (SupportsNnz && InputDims == 2304 && Hidden2Dims == 64) {
            // FTの差分更新と第1層の先頭2 KiBの読み込みを重ねる。
            for (usize i = 0; i < 2048; i += 2 * CacheLineSize)
                _mm_prefetch(reinterpret_cast<const char*>(packedW1.data()) + i, _MM_HINT_T0);
#if defined(USE_AVX512) && defined(USE_VNNI)
            // 第2層の重みは合計2 KiB。AVX2では先読みの効果が見られなかった。
            for (usize i = 0; i < packedW2.size(); i += 2 * CacheLineSize)
                _mm_prefetch(reinterpret_cast<const char*>(packedW2.data()) + i, _MM_HINT_T0);
#endif
        }
    }
#endif

    bool read_parameters(std::istream& stream) {
        std::array<i8, SupportsNnz ? usize(Hidden1Dims) * InputDims : 0> firstScratch;
        std::array<i8, SupportsPackedLater ? usize(Hidden2Dims) * Hidden1Dims * 2 : 0> secondScratch;
        std::array<i8, SupportsPackedLater ? usize(Hidden1Dims + Hidden2Dims) * 2 : 0> outputScratch;
        i8* firstWeights = w1.data();
        i8* secondWeights = w2.data();
        i8* outputWeights = w3.data();
        if constexpr (SupportsNnz) firstWeights = firstScratch.data();
        if constexpr (SupportsPackedLater) {
            secondWeights = secondScratch.data();
            outputWeights = outputScratch.data();
        }
        read_little_endian(stream, b1.data(), b1.size());
        stream.read(reinterpret_cast<char*>(firstWeights), usize(Hidden1Dims) * InputDims);
        read_little_endian(stream, b2.data(), b2.size());
        stream.read(reinterpret_cast<char*>(secondWeights), usize(Hidden2Dims) * Hidden1Dims * 2);
        read_little_endian(stream, &b3, 1);
        stream.read(reinterpret_cast<char*>(outputWeights), usize(Hidden1Dims + Hidden2Dims) * 2);
        const auto invalid_bias = std::numeric_limits<i32>::min();
        const auto invalid_weight = std::numeric_limits<i8>::min();
        const bool valid = bool(stream) && b3 != invalid_bias
            && std::find(b1.begin(), b1.end(), invalid_bias) == b1.end()
            && std::find(b2.begin(), b2.end(), invalid_bias) == b2.end()
            && std::find(firstWeights, firstWeights + usize(Hidden1Dims) * InputDims, invalid_weight)
               == firstWeights + usize(Hidden1Dims) * InputDims
            && std::find(secondWeights, secondWeights + usize(Hidden2Dims) * Hidden1Dims * 2, invalid_weight)
               == secondWeights + usize(Hidden2Dims) * Hidden1Dims * 2
            && std::find(outputWeights, outputWeights + usize(Hidden1Dims + Hidden2Dims) * 2, invalid_weight)
               == outputWeights + usize(Hidden1Dims + Hidden2Dims) * 2;
#if defined(USE_AVX512) || defined(USE_AVX2)
        // Match Stockfish's four-input affine interleave at load time. File
        // writes restore canonical order; generic paths retain row-major weights.
        if constexpr (SupportsNnz)
            if (valid) {
#if !defined(USE_AVX512)
                safeFirstBias = biases_fit_avx2(b1, InputDims);
#endif
                for (IndexType i = 0; i < Hidden1Dims * InputDims; ++i)
                    packedW1[packed_first_weight_index(i)] = firstWeights[i];
                if constexpr (SupportsPackedLater) {
#if defined(USE_AVX2) && !defined(USE_AVX512)
                    safeSecondBias = biases_fit_avx2(b2, Hidden1Dims * 2);
#endif
                    for (IndexType block = 0; block < Hidden1Dims * 2 / AffineChunkSize; ++block)
                        for (IndexType row = 0; row < Hidden2Dims; ++row)
                            for (IndexType k = 0; k < AffineChunkSize; ++k) {
                                auto input = block * AffineChunkSize + k;
#if defined(USE_AVXVNNI) && !defined(USE_AVX512)
                                input = canonical_first_avx2(input);
#endif
                                packedW2[block * PackedSecondStride + row * AffineChunkSize + k] =
                                  secondWeights[row * Hidden1Dims * 2 + input];
                            }
                    for (IndexType i = 0; i < Hidden1Dims * 2; ++i) {
                        auto input = i;
#if defined(USE_AVXVNNI) && !defined(USE_AVX512)
                        input = canonical_first_avx2(input);
#endif
                        packedW3[i] = outputWeights[input];
                    }
                    for (IndexType half = 0; half < 2; ++half)
                        for (IndexType i = 0; i < Hidden2Dims; ++i) {
                            const auto canonical = canonical_activation_index(i);
                            packedW3[Hidden1Dims * 2 + half * Hidden2Dims + i] =
                              outputWeights[Hidden1Dims * 2 + half * Hidden2Dims + canonical];
                        }
                }
            }
#endif
        return valid;
    }

    bool write_parameters(std::ostream& stream) const {
        write_little_endian(stream, b1.data(), b1.size());
        if constexpr (SupportsNnz) {
#if defined(USE_AVX512) || defined(USE_AVX2)
            std::array<i8, usize(Hidden1Dims) * InputDims> firstScratch;
            for (IndexType i = 0; i < Hidden1Dims * InputDims; ++i)
                firstScratch[i] = packedW1[packed_first_weight_index(i)];
            stream.write(reinterpret_cast<const char*>(firstScratch.data()), firstScratch.size());
#endif
        } else
            stream.write(reinterpret_cast<const char*>(w1.data()), w1.size());
        write_little_endian(stream, b2.data(), b2.size());
        if constexpr (SupportsPackedLater) {
#if defined(USE_AVX512) || defined(USE_AVX2)
            std::array<i8, usize(Hidden2Dims) * Hidden1Dims * 2> secondScratch;
            for (IndexType block = 0; block < Hidden1Dims * 2 / AffineChunkSize; ++block)
                for (IndexType row = 0; row < Hidden2Dims; ++row)
                    for (IndexType k = 0; k < AffineChunkSize; ++k) {
                        auto input = block * AffineChunkSize + k;
#if defined(USE_AVXVNNI) && !defined(USE_AVX512)
                        input = canonical_first_avx2(input);
#endif
                        secondScratch[row * Hidden1Dims * 2 + input] =
                          packedW2[block * PackedSecondStride + row * AffineChunkSize + k];
                    }
            stream.write(reinterpret_cast<const char*>(secondScratch.data()), secondScratch.size());
#endif
        } else
            stream.write(reinterpret_cast<const char*>(w2.data()), w2.size());
        write_little_endian(stream, b3);
        if constexpr (SupportsPackedLater) {
#if defined(USE_AVX512) || defined(USE_AVX2)
            std::array<i8, usize(Hidden1Dims + Hidden2Dims) * 2> outputScratch;
            for (IndexType i = 0; i < Hidden1Dims * 2; ++i) {
                auto input = i;
#if defined(USE_AVXVNNI) && !defined(USE_AVX512)
                input = canonical_first_avx2(input);
#endif
                outputScratch[input] = packedW3[i];
            }
            for (IndexType half = 0; half < 2; ++half)
                for (IndexType i = 0; i < Hidden2Dims; ++i)
                    outputScratch[Hidden1Dims * 2 + half * Hidden2Dims + canonical_activation_index(i)] =
                      packedW3[Hidden1Dims * 2 + half * Hidden2Dims + i];
            stream.write(reinterpret_cast<const char*>(outputScratch.data()), outputScratch.size());
#endif
        } else
            stream.write(reinterpret_cast<const char*>(w3.data()), w3.size());
        return bool(stream);
    }

    const OutputType* propagate(const TransformedFeatureType* input, char* buffer
#if defined(USE_AVX512) || defined(USE_AVX2)
                                , const NNZInfo<NnzDimensions>* nnz = nullptr
#endif
                                ) const {
        auto& b = *reinterpret_cast<Buffer*>(buffer);

#if defined(USE_AVX512)
        if constexpr (SupportsNnz)
            if (nnz) propagate_first_avx512_nnz(input, b.h1, *nnz);
            else propagate_first_avx512(input, b.h1);
        else
#elif defined(USE_AVX2)
        if constexpr (SupportsNnz)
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
        return finish(b);
    }

#if defined(USE_AVX512) && defined(USE_VNNI)
    static constexpr bool SupportsDirectFT =
      SupportsNnz && (InputDims == 1536 || InputDims == 2304) && Hidden2Dims == 64;

    // FTの出力64バイトをレジスタに保ち、4バイトずつ第1層で消費する。
    // packedW1 は読み込み時に sfnn2_transform のレーン順に配置済み。
    const OutputType* propagate_direct(const i16* us, const i16* them, char* buffer) const {
        static_assert(SupportsDirectFT && PackedFirstStride == 64);
        auto& b = *reinterpret_cast<Buffer*>(buffer);
        __m512i sums[4]{};
#if defined(__clang__) && !defined(_MSC_VER) && defined(NNUE_CYF_SYMDEDUP)
        // Clang 19は一部の定数添字を2段のシャッフルに展開する。
        // FT2304では先頭以外の添字をレジスタに保持し、vpermd 1命令で複製する。
        __m512i indices[16];
        if constexpr (InputDims == 2304) {
            UNROLLED_FOR (int k = 0; k < 16; ++k) {
                indices[k] = _mm512_set1_epi32(k);
                if (k != 0) asm("" : "+v"(indices[k]));
            }
        }
#endif
        for (IndexType p = 0; p < 2; ++p) {
            const auto* a = p ? them : us;
            for (IndexType j = 0; j < InputDims / 2; j += 64) {
                const auto x = sfnn2_transform(a + j, a + j + InputDims / 2);
                const auto* weights = packedW1.data() + (p * InputDims / 2 + j) * Hidden1Dims;
                UNROLLED_FOR (int k = 0; k < 16; ++k) {
                    auto index = _mm512_set1_epi32(k);
#if defined(__clang__) && !defined(_MSC_VER) && defined(NNUE_CYF_SYMDEDUP)
                    if constexpr (InputDims == 2304) index = indices[k];
#endif
                    const auto v = _mm512_permutexvar_epi32(index, x);
                    const auto w = _mm512_loadu_si512(weights + PackedFirstStride * k);
                    SIMD::m512_add_dpbusd_epi32(sums[k % 4], v, w);
                }
            }
        }
        const auto sum = _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]),
                                         _mm512_add_epi32(sums[2], sums[3]));
        checked_add_store(sum, b1.data(), b.h1);
        return finish(b);
    }
#endif

  private:
    const OutputType* finish(Buffer& b) const {
        auto* a1 = b.concat;
        auto* a2 = b.concat + Hidden1Dims * 2;
        // On plain AVX2, retaining packed first-layer activations and
        // pre-permuting later weights averaged 1,140,874 versus 1,147,304
        // NPS on c8a (bench 1024 1, five alternating pairs after warmup,
        // GCC 15.2, 4sb 1024-16-32, 2026-12-08), so use the canonical order.
        // 通常AVX2で第1層の並び替えを重みに織り込む案は約0.56%遅く、見送った。
#if defined(USE_AVXVNNI) && !defined(USE_AVX512)
        if constexpr (SupportsPackedLater) activate_first_avx2(b.h1, a1);
        else
#endif
            activate<7>(b.h1, a1, Hidden1Dims);
#if defined(USE_AVX512) || defined(USE_AVX2)
        if constexpr (SupportsPackedLater) {
#if defined(USE_AVX512)
            propagate_second_avx512(a1, b.h2);
            for (IndexType i = 0; i < Hidden2Dims; i += 32)
                activate_second_avx512(b.h2 + i, a2 + i);
#else
            propagate_second_avx2(a1, b.h2);
            for (IndexType i = 0; i < Hidden2Dims; i += 32)
                activate_second_avx2(b.h2 + i, a2 + i);
#endif
        } else
#endif
        {
            for (IndexType i = 0; i < Hidden2Dims; ++i)
                b.h2[i] = checked(i64(b2[i]) + dot(w2.data() + usize(i) * Hidden1Dims * 2, a1, Hidden1Dims * 2));
            activate<6>(b.h2, a2, Hidden2Dims);
        }
        i64 output;
#if defined(USE_AVX512) || defined(USE_AVX2)
        if constexpr (SupportsPackedLater)
            output = i64(b3) + output_dot(a1);
        else
#endif
            output = i64(b3) + dot(w3.data(), a1, Hidden1Dims * 2)
                   + dot(w3.data() + Hidden1Dims * 2, a2, Hidden2Dims * 2);
        checked(output);
        b.output = checked(output + i64(b.h1[Hidden1Dims - 2]) - b.h1[Hidden1Dims - 1]);
        return &b.output;
    }

#if defined(USE_AVX512) || defined(USE_AVX2)
    // Map canonical row-major file indices to the packed four-input layout,
    // as in Stockfish's get_weight_index_scrambled().
    static constexpr IndexType packed_first_weight_index(IndexType i) {
        const IndexType row = i / InputDims;
        const IndexType input = i % InputDims;
        const IndexType block = input / AffineChunkSize;
#if defined(USE_AVX512)
        const IndexType packedBlock = sfnn2_packed_block(block);
#else
        const IndexType packedBlock = sfnn2_avx2_block(block);
#endif
        return packedBlock * PackedFirstStride + row * AffineChunkSize + input % AffineChunkSize;
    }

    // Packed networks have at most 160 products of magnitude <= 127 * 127.
    // Reduce once in i32, keeping the potentially large bias addition in i64.
    i32 output_dot(const u8* input) const {
        auto sum = _mm256_setzero_si256();
        for (unsigned i = 0; i < (Hidden1Dims + Hidden2Dims) * 2; i += 32) {
            const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
            const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packedW3.data() + i));
            SIMD::m256_add_dpbusd_epi32(sum, x, w);
        }
        return SIMD::m256_hadd(sum, 0);
    }

    static constexpr IndexType canonical_activation_index(IndexType i) {
        // SIMD packing permutes lanes independently within each 32-output tile.
        const auto base = i / 32 * 32;
        i %= 32;
#if defined(USE_AVX512)
        return base + ((i / 4) % 2) * 16 + (i / 8) * 4 + i % 4;
#else
        return base + ((i / 4) % 4) * 8 + (i / 16) * 4 + i % 4;
#endif
    }
#endif

#if defined(USE_AVX2) && !defined(USE_AVX512)
    // Activations are in [0,127] and -128 weights are rejected. Bound every
    // partial sum so we can start with the bias as in Stockfish.
    template<usize N>
    static bool biases_fit_avx2(const std::array<i32, N>& biases, i32 inputs) {
        const i32 margin = inputs * 127 * 127;
        return std::all_of(biases.begin(), biases.end(), [margin](i32 bias) {
            return bias >= std::numeric_limits<i32>::min() + margin
                && bias <= std::numeric_limits<i32>::max() - margin;
        });
    }

    // Undo the 128-bit lane order when packing subsequent layer weights.
    static constexpr IndexType canonical_first_avx2(IndexType i) {
        constexpr IndexType order[4] = {0, 2, 1, 3};
        return (i / 16) * 16 + order[(i % 16) / 4] * 4 + i % 4;
    }
    static __m256i load_layer_avx2(const void* p) {
        if constexpr (alignof(Buffer) >= 32)
            return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
        else
            return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    }
    static void store_layer_avx2(void* p, __m256i value) {
        if constexpr (alignof(Buffer) >= 32)
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), value);
        else
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), value);
    }
    static void checked_add_store_avx2(__m256i sums, const i32* biases, i32* output) {
        const auto bias = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(biases));
        const auto result = _mm256_add_epi32(sums, bias);
        const auto overflow = _mm256_and_si256(_mm256_xor_si256(result, sums),
                                                _mm256_xor_si256(result, bias));
        if (_mm256_movemask_ps(_mm256_castsi256_ps(overflow))) {
            std::fputs("SFNN2 network accumulator overflow\n", stderr);
            std::abort();
        }
        store_layer_avx2(output, result);
    }

    static void activate_first_avx2(const i32* values, u8* output) {
        const auto words = _mm256_packs_epi32(load_layer_avx2(values), load_layer_avx2(values + 8));
        const auto square = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), 5);
        const auto linear = _mm256_srli_epi16(_mm256_max_epi16(words, _mm256_setzero_si256()), 7);
        const auto pack = [](__m256i v) {
            return _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        };
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output), pack(square));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(output + 16), pack(linear));
    }

    static void activate_second_avx2(const i32* values, u8* output) {
        const auto a = _mm256_packs_epi32(
          load_layer_avx2(values),
          load_layer_avx2(values + 8));
        const auto b = _mm256_packs_epi32(
          load_layer_avx2(values + 16),
          load_layer_avx2(values + 24));
        const auto squareA = _mm256_srli_epi16(_mm256_mulhi_epi16(a, a), 3);
        const auto squareB = _mm256_srli_epi16(_mm256_mulhi_epi16(b, b), 3);
        const auto zero = _mm256_setzero_si256();
        const auto linearA = _mm256_srli_epi16(_mm256_max_epi16(a, zero), 6);
        const auto linearB = _mm256_srli_epi16(_mm256_max_epi16(b, zero), 6);
        store_layer_avx2(output, _mm256_packs_epi16(squareA, squareB));
        store_layer_avx2(output + Hidden2Dims, _mm256_packs_epi16(linearA, linearB));
    }

    // Stockfish splits VNNI sums into two dependency chains. On c8a with
    // GCC 15.2, AVXVNNI and the 4sb 1024-16-32 network, bench 1024 1
    // averaged 1,182,841 NPS here versus 1,169,042 with that split
    // (2026-12-08; one discarded pair, five alternating pairs). Keep the
    // single chain; remeasure if the CPU, compiler, or network changes.
    // c8aで2系統に分けた案は平均約1.17%遅く、現行方式を維持した。
    void propagate_second_avx2(const u8* input, i32* output) const {
        constexpr unsigned groups = Hidden2Dims / 8;
        __m256i sums[groups]{};
        if (safeSecondBias)
            for (unsigned group = 0; group < groups; ++group)
                sums[group] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b2.data() + group * 8));
        for (unsigned block = 0; block < 8; ++block) {
            u32 four;
            std::memcpy(&four, input + block * 4, sizeof(four));
            const auto x = _mm256_set1_epi32(static_cast<int>(four));
            for (unsigned group = 0; group < groups; ++group) {
                const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                  packedW2.data() + block * PackedSecondStride + group * sizeof(__m256i)));
                SIMD::m256_add_dpbusd_epi32(sums[group], x, w);
            }
        }
        if (safeSecondBias)
            for (unsigned group = 0; group < groups; ++group)
                store_layer_avx2(output + group * 8, sums[group]);
        else
            for (unsigned group = 0; group < groups; ++group)
                checked_add_store_avx2(sums[group], b2.data() + group * 8, output + group * 8);
    }

    void propagate_first_avx2(const u8* input, i32* output, const NNZInfo<NnzDimensions>* nnz) const {
        const auto zero = _mm256_setzero_si256();
        const auto biasLo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1.data()));
        const auto biasHi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1.data() + 8));
        auto lo = biasLo, hi = biasHi;
#if defined(USE_AVXVNNI)
        // Like Stockfish, split VNNI dot products into two dependency chains.
        auto lo2 = zero, hi2 = zero;
#endif
        auto add = [](const u8* inputAddr, const i8* weights, __m256i& sumLo, __m256i& sumHi) {
            i32 four;
            std::memcpy(&four, inputAddr, sizeof(four));
            const auto x = _mm256_set1_epi32(four);
            const auto* col = reinterpret_cast<const __m256i*>(weights);
            SIMD::m256_add_dpbusd_epi32(sumLo, x, _mm256_load_si256(col));
            SIMD::m256_add_dpbusd_epi32(sumHi, x, _mm256_load_si256(col + 1));
        };
        if (nnz) {
            static_assert(InputDims % 256 == 0);
            for (IndexType k = 0; k < InputDims / 256; ++k) {
                u64 bits = load_as<u64>(nnz->bitset + k * 8);
                const auto* baseAddr = input + k * 256;
                const auto* weightsBase = packedW1.data() + k * 64 * PackedFirstStride;
                while (bits) {
                    const auto i = LSB64(bits);
                    bits &= bits - 1;
                    add(baseAddr + i * sizeof(i32), weightsBase + i * PackedFirstStride, lo, hi);
#if defined(USE_AVXVNNI)
                    if (bits) {
                        const auto j = LSB64(bits);
                        bits &= bits - 1;
                        add(baseAddr + j * sizeof(i32), weightsBase + j * PackedFirstStride, lo2, hi2);
                    }
#endif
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
            for (unsigned i = 0; i < count; ++i)
                add(input + indices[i] * sizeof(i32),
                    packedW1.data() + sfnn2_avx2_block(indices[i]) * PackedFirstStride, lo, hi);
        }
#if defined(USE_AVXVNNI)
        lo = _mm256_add_epi32(lo, lo2);
        hi = _mm256_add_epi32(hi, hi2);
#endif
        if (safeFirstBias) {
            store_layer_avx2(output, lo);
            store_layer_avx2(output + 8, hi);
        } else {
            // SIMD addition wraps modulo 2^32. Subtract the bias to recover the
            // exact dot product before checking the final addition.
            checked_add_store_avx2(_mm256_sub_epi32(lo, biasLo), b1.data(), output);
            checked_add_store_avx2(_mm256_sub_epi32(hi, biasHi), b1.data() + 8, output + 8);
        }
    }
#endif
#if defined(USE_AVX512)
    static void activate_second_avx512(const i32* values, u8* output) {
        const auto words = _mm512_packs_epi32(_mm512_load_si512(values),
                                               _mm512_load_si512(values + 16));
        const auto square = _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), 3);
        const auto linear = _mm512_srli_epi16(_mm512_max_epi16(words, _mm512_setzero_si512()), 6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(output), _mm512_cvtsepi16_epi8(square));
        _mm256_store_si256(reinterpret_cast<__m256i*>(output + Hidden2Dims), _mm512_cvtsepi16_epi8(linear));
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
        _mm512_store_si512(output, result);
    }

    void propagate_second_avx512(const u8* input, i32* output) const {
        constexpr IndexType NumChunks = Hidden1Dims * 2 / AffineChunkSize;
        constexpr IndexType NumAccums = Hidden2Dims / (sizeof(__m512i) / sizeof(i32));
        static_assert(NumChunks % 2 == 0);
        // Stockfishと同様に隣接する2組を並行して積算する。
        // バイアスはオーバーフロー検査のため最後に加算する。
        __m512i acc[2 * NumAccums]{};
        for (IndexType i = 0; i < NumChunks; i += 2) {
            const auto in0 = _mm512_set1_epi32(load_as<i32>(input + i * sizeof(i32)));
            const auto in1 = _mm512_set1_epi32(load_as<i32>(input + (i + 1) * sizeof(i32)));
            const auto* col0 = packedW2.data() + i * PackedSecondStride;
            const auto* col1 = col0 + PackedSecondStride;
            UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k) {
                SIMD::m512_add_dpbusd_epi32(acc[k], in0, _mm512_loadu_si512(col0 + k * sizeof(__m512i)));
                SIMD::m512_add_dpbusd_epi32(acc[k + NumAccums], in1, _mm512_loadu_si512(col1 + k * sizeof(__m512i)));
            }
        }
        UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
            checked_add_store(_mm512_add_epi32(acc[k], acc[k + NumAccums]),
                              b2.data() + k * 16, output + k * 16);
    }

    void propagate_first_avx512_nnz(const u8* input, i32* output, const NNZInfo<NnzDimensions>& nnz) const {
        __m512i a = _mm512_setzero_si512(), b = a, c = a;
        if constexpr (NNZInfo<NnzDimensions>::PackValues) {
            // 入力値と重みのバイト位置を独立に取得する。
            static_assert(PackedFirstStride == NNZInfo<NnzDimensions>::IndexStride);
            auto accumulate = [&](unsigned k, __m512i& sum) {
                const auto x = _mm512_set1_epi32(static_cast<int>(nnz.values[k]));
                const auto w = _mm512_loadu_si512(packedW1.data() + nnz.nnz[k]);
                SIMD::m512_add_dpbusd_epi32(sum, x, w);
            };
            unsigned k = 0;
            for (; k + 2 < nnz.count; k += 3) {
                accumulate(k, a);
                accumulate(k + 1, b);
                accumulate(k + 2, c);
            }
            auto sum = _mm512_add_epi32(_mm512_add_epi32(a, b), c);
            for (; k < nnz.count; ++k) accumulate(k, sum);
            checked_add_store(sum, b1.data(), output);
            return;
        }
        auto add = [&](unsigned index, __m512i& sum) {
            u32 four;
            std::memcpy(&four, input + index * 4, sizeof(four));
            const auto x = _mm512_set1_epi32(static_cast<int>(four));
            const auto w = _mm512_loadu_si512(packedW1.data() + index * PackedFirstStride);
            SIMD::m512_add_dpbusd_epi32(sum, x, w);
        };
        // Packed inputs and weights share lane order. For dense inputs the
        // direct loop avoids index loads and permits sequential weight reads.
        if constexpr (InputDims == 1536) {
            if (nnz.count >= InputDims / 4 * 7 / 8) {
                // Spread the dense 1536-input dot product over eight independent VNNI chains.
                __m512i sums[8]{};
                for (unsigned j = 0; j < InputDims / 4; j += 8)
                    for (unsigned k = 0; k < 8; ++k)
                        add(j + k, sums[k]);
                for (unsigned k = 0; k < 4; ++k)
                    sums[k] = _mm512_add_epi32(sums[k], sums[k + 4]);
                const auto lo = _mm512_add_epi32(sums[0], sums[1]);
                const auto hi = _mm512_add_epi32(sums[2], sums[3]);
                checked_add_store(_mm512_add_epi32(lo, hi), b1.data(), output);
                return;
            }
        }
        // Stockfishと同様にVNNIの依存を3系列に分け、端数は合算後に処理する。
        const auto* start = nnz.nnz;
        const auto* end   = start + nnz.count;
        while (end - start >= 3) {
            const auto i0 = *start++;
            const auto i1 = *start++;
            const auto i2 = *start++;
            add(i0, a);
            add(i1, b);
            add(i2, c);
        }
        auto sum = _mm512_add_epi32(_mm512_add_epi32(a, b), c);
        while (start < end)
            add(*start++, sum);
        checked_add_store(sum, b1.data(), output);
    }

    // Four input bytes times 16 rows per block.  A zero block contributes
    // nothing to any output, so sparse transformed features are skipped once.
    void propagate_first_avx512(const u8* input, i32* output) const {
        __m512i sums[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(),
                           _mm512_setzero_si512(), _mm512_setzero_si512()};
        for (IndexType base = 0; base < InputDims / 4; base += 16) {
            const auto chunk = _mm512_loadu_si512(input + base * 4);
            u32 mask = _mm512_test_epi32_mask(chunk, chunk);
            auto apply_block = [&](IndexType block) {
                u32 four;
                std::memcpy(&four, input + block * 4, sizeof(four));
                const auto x = _mm512_set1_epi32(static_cast<int>(four));
                const auto w = _mm512_loadu_si512(packedW1.data() + sfnn2_packed_block(block) * PackedFirstStride);
                SIMD::m512_add_dpbusd_epi32(sums[block % 4], x, w);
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
        while (count - i >= 64) {
            __m512i sum = _mm512_setzero_si512();
            const IndexType end = i + std::min<IndexType>(((count - i) / 64) * 64, 4096);
            for (; i < end; i += 64) {
                const auto x = _mm512_loadu_si512(input + i);
                if (_mm512_test_epi64_mask(x, x) == 0) continue;
                const auto w = _mm512_loadu_si512(weights + i);
                SIMD::m512_add_dpbusd_epi32(sum, x, w);
            }
            alignas(64) i32 lanes[16];
            _mm512_store_si512(lanes, sum);
            for (i32 lane : lanes) result += lane;
        }
#endif
        while (count - i >= 32) {
            __m256i sum = _mm256_setzero_si256();
            const IndexType end = i + std::min<IndexType>(((count - i) / 32) * 32, 4096);
            for (; i < end; i += 32) {
                const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
                if (_mm256_testz_si256(x, x)) continue;
                const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i));
                SIMD::m256_add_dpbusd_epi32(sum, x, w);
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
#elif defined(USE_AVX2)
        // On c8a, enabling this for plain AVX2 reduced bench 1024 1 from
        // 1,194,354 to 1,187,471 NPS (five alternating pairs after warmup;
        // GCC 15.2, 4sb 1024-16-32, 2026-12-08). Keep scalar activation for 1024 inputs.
        // 通常AVX2では1024入力で約0.58%低下。1536-16-64では約0.65%向上した。
#if !defined(USE_AVXVNNI)
        if constexpr (InputDims == 1536 && SupportsPackedLater)
#endif
        {
            // The pack order is permuted in 128-bit lanes; restore canonical order.
            const auto zero = _mm256_setzero_si256();
            for (; i + 16 <= count; i += 16) {
                const auto v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + i));
                const auto v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + i + 8));
                const auto words = _mm256_packs_epi32(v0, v1);
                const auto square = _mm256_srli_epi16(_mm256_mulhi_epi16(words, words), 2 * Shift + 7 - 16);
                const auto linear = _mm256_srli_epi16(_mm256_max_epi16(words, zero), Shift);
                const auto pack = [](__m256i v) {
                    const auto bytes = _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                    return _mm_shuffle_epi32(bytes, 0xd8);
                };
                _mm_storeu_si128(reinterpret_cast<__m128i*>(output + i), pack(square));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(output + count + i), pack(linear));
            }
        }
#endif
        for (; i < count; ++i) {
            const i64 v = values[i];
            output[i] = static_cast<u8>(std::min<i64>(127, (v * v) >> (2 * Shift + 7)));
            output[count + i] = static_cast<u8>(std::clamp<i64>(v >> Shift, 0, 127));
        }
    }

    std::array<i32, Hidden1Dims> b1{};
    std::array<i8, SupportsNnz ? 0 : usize(Hidden1Dims) * InputDims> w1{};
#if defined(USE_AVX512) || defined(USE_AVX2)
#if !defined(USE_AVX512)
    bool safeFirstBias = false;
    bool safeSecondBias = false;
#endif
    // Align the packed rows as in Stockfish. The unused std::array<i8, 0>
    // above can otherwise misalign every 64-byte row by one byte.
    alignas(CacheLineSize)
    std::array<i8, SupportsNnz ? usize(Hidden1Dims) * InputDims : 0> packedW1{};
    std::array<i8, SupportsPackedLater ? usize(Hidden2Dims) * Hidden1Dims * 2 : 0> packedW2{};
    std::array<i8, SupportsPackedLater ? usize(Hidden1Dims + Hidden2Dims) * 2 : 0> packedW3{};
#endif
    std::array<i32, Hidden2Dims> b2{};
    std::array<i8, SupportsPackedLater ? 0 : usize(Hidden2Dims) * Hidden1Dims * 2> w2{};
    i32 b3 = 0;
    std::array<i8, SupportsPackedLater ? 0 : usize(Hidden1Dims + Hidden2Dims) * 2> w3{};
};

} // namespace YaneuraOu::Eval::NNUE
