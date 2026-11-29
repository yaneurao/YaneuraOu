// Definition of layer AffineTransform of NNUE evaluation function
// NNUE評価関数の層AffineTransformの定義

#ifndef NNUE_LAYERS_AFFINE_TRANSFORM_H_INCLUDED
#define NNUE_LAYERS_AFFINE_TRANSFORM_H_INCLUDED

#include <cstdint>
#include <iostream>

#include "../../config.h"

#if (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#if !STOCKFISH
#include <cstring>
#include <string>
#include <type_traits>
#endif

#if STOCKFISH
#include "../../memory.h"
#endif
#include "../nnue_common.h"
#include "../simd.h"

#if STOCKFISH
/*
  This file contains the definition for a fully connected layer (aka affine transform).

    - expected use-case is for when PaddedInputDimensions == 32 and InputDimensions <= 32.
      - that's why AVX512 is hard to implement
    - expected use-case is small layers
    - inputs are processed in chunks of 4, weights are respectively transposed
    - accumulation happens directly to int32s
*/
// Stockfishの全結合層はパディング後32要素・実入力32要素以下の小さい層を想定する。
// このサイズのため、AVX512の実装は難しい。入力は4要素ずつ処理する。
// 対応する重みを転置し、int32に直接累積する。
#endif

namespace YaneuraOu::Eval::NNUE::Layers {

#if STOCKFISH
#if defined(USE_SSSE3) || defined(USE_NEON_DOTPROD) || defined(USE_LSX) || defined(USE_LASX)
    #define ENABLE_SEQ_OPT
#endif
#endif

#if STOCKFISH
// Fallback implementation for older/other architectures.
// Requires the input to be padded to at least 16 values.
// 古い環境などで使うフォールバック実装。入力は少なくとも16要素までパディングする。
#if !defined(ENABLE_SEQ_OPT) && !defined(USE_RVV)

template<IndexType InputDimensions, IndexType PaddedInputDimensions, IndexType OutputDimensions>
static void
affine_transform_non_ssse3(i32* output, const i8* weights, const i32* biases, const u8* input) {
    #if defined(USE_SSE2) || defined(USE_NEON)
        #if defined(USE_SSE2)
    // At least a multiple of 16, with SSE2.
    // SSE2では少なくとも16の倍数。
    constexpr IndexType NumChunks   = ceil_to_multiple<IndexType>(InputDimensions, 16) / 16;
    const __m128i       Zeros       = _mm_setzero_si128();
    const auto          inputVector = reinterpret_cast<const __m128i*>(input);

        #elif defined(USE_NEON)
    constexpr IndexType NumChunks   = ceil_to_multiple<IndexType>(InputDimensions, 16) / 16;
    const auto          inputVector = reinterpret_cast<const int8x8_t*>(input);
        #endif

    for (IndexType i = 0; i < OutputDimensions; ++i)
    {
        const IndexType offset = i * PaddedInputDimensions;

        #if defined(USE_SSE2)
        __m128i    sumLo = _mm_cvtsi32_si128(biases[i]);
        __m128i    sumHi = Zeros;
        const auto row   = reinterpret_cast<const __m128i*>(&weights[offset]);
        for (IndexType j = 0; j < NumChunks; ++j)
        {
            __m128i row_j           = _mm_load_si128(&row[j]);
            __m128i input_j         = _mm_load_si128(&inputVector[j]);
            __m128i extendedRowLo   = _mm_srai_epi16(_mm_unpacklo_epi8(row_j, row_j), 8);
            __m128i extendedRowHi   = _mm_srai_epi16(_mm_unpackhi_epi8(row_j, row_j), 8);
            __m128i extendedInputLo = _mm_unpacklo_epi8(input_j, Zeros);
            __m128i extendedInputHi = _mm_unpackhi_epi8(input_j, Zeros);
            __m128i productLo       = _mm_madd_epi16(extendedRowLo, extendedInputLo);
            __m128i productHi       = _mm_madd_epi16(extendedRowHi, extendedInputHi);
            sumLo                   = _mm_add_epi32(sumLo, productLo);
            sumHi                   = _mm_add_epi32(sumHi, productHi);
        }
        __m128i sum           = _mm_add_epi32(sumLo, sumHi);
        __m128i sumHigh_64    = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
        sum                   = _mm_add_epi32(sum, sumHigh_64);
        __m128i sum_second_32 = _mm_shufflelo_epi16(sum, _MM_SHUFFLE(1, 0, 3, 2));
        sum                   = _mm_add_epi32(sum, sum_second_32);
        output[i]             = _mm_cvtsi128_si32(sum);

        #elif defined(USE_NEON)

        int32x4_t  sum = {biases[i]};
        const auto row = reinterpret_cast<const SIMD::vec_i8x8_t*>(&weights[offset]);
        for (IndexType j = 0; j < NumChunks; ++j)
        {
            int16x8_t product = vmull_s8(inputVector[j * 2], row[j * 2]);
            product           = vmlal_s8(product, inputVector[j * 2 + 1], row[j * 2 + 1]);
            sum               = vpadalq_s16(sum, product);
        }
        output[i] = SIMD::neon_m128_reduce_add_epi32(sum);

        #endif
    }
    #else
    std::memcpy(output, biases, sizeof(i32) * OutputDimensions);

    // Traverse weights in transpose order to take advantage of input sparsity
    // 入力の疎性を利用するため、重みを転置方向の順序で走査する。
    for (IndexType i = 0; i < InputDimensions; ++i)
        if (input[i])
        {
            const i8* w  = &weights[i];
            const int in = input[i];
            for (IndexType j = 0; j < OutputDimensions; ++j)
                output[j] += w[j * PaddedInputDimensions] * in;
        }
    #endif
}

#endif  // !ENABLE_SEQ_OPT

#endif

#if !STOCKFISH
// 旧NNUE・SFNNで共用する密な行列向けの実装。既存のSIMD経路を維持する。
// 関数名のunalignedは、入力アドレスのアラインメントが不要という意味ではない。
// SIMD経路ではアラインされたロードを使うため、呼び出し側は対応する配置を満たす。

template<IndexType InputDimensions, IndexType PaddedInputDimensions, IndexType OutputDimensions>
static void affine_transform_unaligned(i32*       output,
                                       const i8*  weights,
                                       const i32* biases,
                                       const u8* input) {
#if defined(USE_SSE2) || defined(USE_NEON)

#if defined(USE_AVX512)
	constexpr IndexType NumChunks  = ceil_to_multiple<IndexType>(InputDimensions, 64) / 64;
    const auto          inputVector = reinterpret_cast<const __m512i*>(input);
#elif defined(USE_AVX2)
	constexpr IndexType NumChunks  = ceil_to_multiple<IndexType>(InputDimensions, 32) / 32;
    const auto          inputVector = reinterpret_cast<const __m256i*>(input);
#elif defined(USE_SSE2)
    // At least a multiple of 16, with SSE2.
    // SSE2では入力を少なくとも16要素の倍数まで扱う。
    constexpr IndexType NumChunks  = ceil_to_multiple<IndexType>(InputDimensions, 16) / 16;
    const __m128i       Zeros      = _mm_setzero_si128();
    const auto          inputVector = reinterpret_cast<const __m128i*>(input);

#elif defined(USE_NEON)
    constexpr IndexType NumChunks  = ceil_to_multiple<IndexType>(InputDimensions, 16) / 16;
    const auto          inputVector = reinterpret_cast<const int8x8_t*>(input);
#endif

    for (IndexType i = 0; i < OutputDimensions; ++i)
    {
        const IndexType offset = i * PaddedInputDimensions;

#if defined(USE_AVX512)

        __m512i    sumLo = _mm512_castsi128_si512(_mm_cvtsi32_si128(biases[i]));
        __m512i    sumHi = _mm512_setzero_si512();
        const auto row   = reinterpret_cast<const __m512i*>(&weights[offset]);

        for (IndexType j = 0; j < NumChunks; ++j)
        {
            __m512i row_j           = _mm512_load_si512(&row[j]);
            __m512i input_j         = _mm512_load_si512(reinterpret_cast<const __m512i*>(&inputVector[j]));
            __m512i extendedRowLo   = _mm512_srai_epi16(_mm512_unpacklo_epi8(row_j, row_j), 8);
            __m512i extendedRowHi   = _mm512_srai_epi16(_mm512_unpackhi_epi8(row_j, row_j), 8);
            __m512i extendedInputLo = _mm512_unpacklo_epi8(input_j, _mm512_setzero_si512());
            __m512i extendedInputHi = _mm512_unpackhi_epi8(input_j, _mm512_setzero_si512());
            __m512i productLo       = _mm512_madd_epi16(extendedRowLo, extendedInputLo);
            __m512i productHi       = _mm512_madd_epi16(extendedRowHi, extendedInputHi);
            sumLo                   = _mm512_add_epi32(sumLo, productLo);
            sumHi                   = _mm512_add_epi32(sumHi, productHi);
        }

        __m512i sum       = _mm512_add_epi32(sumLo, sumHi);
        __m256i sumLow256 = _mm512_castsi512_si256(sum);
        __m256i sumHigh256 = _mm512_extracti64x4_epi64(sum, 1);
        __m256i finalSum256 = _mm256_add_epi32(sumLow256, sumHigh256);

        __m128i sumLow128  = _mm256_castsi256_si128(finalSum256);
        __m128i sumHigh128 = _mm256_extracti128_si256(finalSum256, 1);
        __m128i finalSum   = _mm_add_epi32(sumLow128, sumHigh128);

        __m128i sumHigh_64    = _mm_shuffle_epi32(finalSum, _MM_SHUFFLE(1, 0, 3, 2));
        finalSum              = _mm_add_epi32(finalSum, sumHigh_64);
        __m128i sum_second_32 = _mm_shufflelo_epi16(finalSum, _MM_SHUFFLE(1, 0, 3, 2));
        finalSum              = _mm_add_epi32(finalSum, sum_second_32);
        output[i]             = _mm_cvtsi128_si32(finalSum);

#elif defined(USE_AVX2)

        __m256i    sumLo = _mm256_castsi128_si256(_mm_cvtsi32_si128(biases[i]));
        __m256i    sumHi = _mm256_setzero_si256();
        const auto row   = reinterpret_cast<const __m256i*>(&weights[offset]);

        for (IndexType j = 0; j < NumChunks; ++j)
        {
            __m256i row_j           = _mm256_load_si256(&row[j]);
            __m256i input_j         = _mm256_load_si256(reinterpret_cast<const __m256i*>(&inputVector[j]));
            __m256i extendedRowLo   = _mm256_srai_epi16(_mm256_unpacklo_epi8(row_j, row_j), 8);
            __m256i extendedRowHi   = _mm256_srai_epi16(_mm256_unpackhi_epi8(row_j, row_j), 8);
            __m256i extendedInputLo = _mm256_unpacklo_epi8(input_j, _mm256_setzero_si256());
            __m256i extendedInputHi = _mm256_unpackhi_epi8(input_j, _mm256_setzero_si256());
            __m256i productLo       = _mm256_madd_epi16(extendedRowLo, extendedInputLo);
            __m256i productHi       = _mm256_madd_epi16(extendedRowHi, extendedInputHi);
            sumLo                   = _mm256_add_epi32(sumLo, productLo);
            sumHi                   = _mm256_add_epi32(sumHi, productHi);
        }

        __m256i sum           = _mm256_add_epi32(sumLo, sumHi);
        __m128i sumLow128     = _mm256_castsi256_si128(sum);
        __m128i sumHigh128    = _mm256_extracti128_si256(sum, 1);
        __m128i finalSum      = _mm_add_epi32(sumLow128, sumHigh128);
        __m128i sumHigh_64    = _mm_shuffle_epi32(finalSum, _MM_SHUFFLE(1, 0, 3, 2));
        finalSum              = _mm_add_epi32(finalSum, sumHigh_64);
        __m128i sum_second_32 = _mm_shufflelo_epi16(finalSum, _MM_SHUFFLE(1, 0, 3, 2));
        finalSum              = _mm_add_epi32(finalSum, sum_second_32);
        output[i]             = _mm_cvtsi128_si32(finalSum);

#elif defined(USE_SSE2)

        __m128i    sumLo = _mm_cvtsi32_si128(biases[i]);
        __m128i    sumHi = Zeros;
        const auto row   = reinterpret_cast<const __m128i*>(&weights[offset]);
        for (IndexType j = 0; j < NumChunks; ++j)
        {
            __m128i row_j           = _mm_load_si128(&row[j]);
            __m128i input_j         = _mm_load_si128(&inputVector[j]);
            __m128i extendedRowLo   = _mm_srai_epi16(_mm_unpacklo_epi8(row_j, row_j), 8);
            __m128i extendedRowHi   = _mm_srai_epi16(_mm_unpackhi_epi8(row_j, row_j), 8);
            __m128i extendedInputLo = _mm_unpacklo_epi8(input_j, Zeros);
            __m128i extendedInputHi = _mm_unpackhi_epi8(input_j, Zeros);
            __m128i productLo       = _mm_madd_epi16(extendedRowLo, extendedInputLo);
            __m128i productHi       = _mm_madd_epi16(extendedRowHi, extendedInputHi);
            sumLo                   = _mm_add_epi32(sumLo, productLo);
            sumHi                   = _mm_add_epi32(sumHi, productHi);
        }
        __m128i sum           = _mm_add_epi32(sumLo, sumHi);
        __m128i sumHigh_64    = _mm_shuffle_epi32(sum, _MM_SHUFFLE(1, 0, 3, 2));
        sum                   = _mm_add_epi32(sum, sumHigh_64);
        __m128i sum_second_32 = _mm_shufflelo_epi16(sum, _MM_SHUFFLE(1, 0, 3, 2));
        sum                   = _mm_add_epi32(sum, sum_second_32);
        output[i]             = _mm_cvtsi128_si32(sum);

#elif defined(USE_NEON)

        int32x4_t  sum = {biases[i]};
        const auto row = reinterpret_cast<const int8x8_t*>(&weights[offset]);
        for (IndexType j = 0; j < NumChunks; ++j)
        {
            int16x8_t product = vmull_s8(inputVector[j * 2], row[j * 2]);
            product           = vmlal_s8(product, inputVector[j * 2 + 1], row[j * 2 + 1]);
            sum               = vpadalq_s16(sum, product);
        }
		
        output[i] = sum[0] + sum[1] + sum[2] + sum[3];

#endif
    }
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
    // The input activations are in [0, 127], so signed widening is exact.
    // 入力の活性化値は0～127なので、符号付き拡張で正しく計算できる。
    for (IndexType i = 0; i < OutputDimensions; ++i) {
        vint32m1_t sum = __riscv_vmv_v_x_i32m1(biases[i], 1);
        const i8* row = weights + i * PaddedInputDimensions;
        for (IndexType j = 0; j < InputDimensions;) {
            const usize vl = __riscv_vsetvl_e8m1(InputDimensions - j);
            const vint8m1_t x = __riscv_vle8_v_i8m1(reinterpret_cast<const i8*>(input + j), vl);
            const vint8m1_t w = __riscv_vle8_v_i8m1(row + j, vl);
            const vint16m2_t products = __riscv_vwmul_vv_i16m2(x, w, vl);
            sum = __riscv_vwredsum_vs_i16m2_i32m1(products, sum, vl);
            j += vl;
        }
        output[i] = __riscv_vmv_x_s_i32m1_i32(sum);
    }
#elif defined(USE_LSX) || defined(USE_LASX)
    // Input activations are nonnegative signed bytes; multiply adjacent pairs
    // in 16 bits and accumulate their sums in 32 bits.
    // 入力は0～127。隣接する積を16bitで足し、その和を32bitで累積する。
    for (IndexType i = 0; i < OutputDimensions; ++i) {
        const i8* row = weights + i * PaddedInputDimensions;
        IndexType j = 0;
        i32 sum = biases[i];
#if defined(USE_LASX)
        __m256i accum = __lasx_xvldi(0);
        for (; j + 32 <= InputDimensions; j += 32) {
            const __m256i x = __lasx_xvld(input + j, 0), w = __lasx_xvld(row + j, 0);
            const __m256i pairs = __lasx_xvadd_h(__lasx_xvmulwev_h_b(x, w), __lasx_xvmulwod_h_b(x, w));
            accum = __lasx_xvadd_w(accum, __lasx_xvhaddw_w_h(pairs, pairs));
        }
        alignas(32) i32 partial[8];
        __lasx_xvst(accum, partial, 0);
#else
        __m128i accum = __lsx_vldi(0);
        for (; j + 16 <= InputDimensions; j += 16) {
            const __m128i x = __lsx_vld(input + j, 0), w = __lsx_vld(row + j, 0);
            const __m128i pairs = __lsx_vadd_h(__lsx_vmulwev_h_b(x, w), __lsx_vmulwod_h_b(x, w));
            accum = __lsx_vadd_w(accum, __lsx_vhaddw_w_h(pairs, pairs));
        }
        alignas(16) i32 partial[4];
        __lsx_vst(accum, partial, 0);
#endif
        for (const auto value : partial)
            sum += value;
        for (; j < InputDimensions; ++j)
            sum += int(input[j]) * int(row[j]);
        output[i] = sum;
    }
#else
    std::memcpy(output, biases, sizeof(i32) * OutputDimensions);

    // Traverse weights in transpose order to take advantage of input sparsity
    // 入力の疎性を利用するため、重みを転置方向の順序で走査する。
    for (IndexType i = 0; i < InputDimensions; ++i)
        if (input[i])
        {
            const i8* w  = &weights[i];
            const int          in = input[i];
            for (IndexType j = 0; j < OutputDimensions; ++j)
                output[j] += w[j * PaddedInputDimensions] * in;
        }
#endif
}

#if defined(USE_SSSE3) || defined(USE_NEON_DOTPROD)
// Shared final-layer dot product for SFNN and the recursive legacy NNUE layers.
// SFNNと再帰型の旧NNUEで共用する最終層の内積。SIMD幅と加算順序は従来どおり。
template<IndexType PaddedInputDimensions>
static inline void affine_transform_output(const u8* input, i32* output,
                                          const i8* weights, const i32* biases) {
    // Keep at most AVX2 here: legacy last layers can have only 32 padded inputs.
    // 旧NNUEの最終層は入力のパディングが32要素だけの場合もあるため、AVX2以下の幅を維持する。
#if defined(USE_AVX2)
    using vec_t = __m256i;
    vec_t sum0 = _mm256_setzero_si256();
#elif defined(USE_SSSE3)
    using vec_t = __m128i;
    vec_t sum0 = _mm_setzero_si128();
#elif defined(USE_NEON_DOTPROD)
    using vec_t = int32x4_t;
    vec_t sum0 = vdupq_n_s32(0);
#endif
    const auto inputVector = reinterpret_cast<const vec_t*>(input);
    static constexpr IndexType InputSimdWidth = sizeof(vec_t) / sizeof(u8);
    static_assert(PaddedInputDimensions % InputSimdWidth == 0);
    constexpr IndexType NumChunks = PaddedInputDimensions / InputSimdWidth;
    const auto row0 = reinterpret_cast<const vec_t*>(&weights[0]);

    for (int j = 0; j < int(NumChunks); ++j)
    {
        const vec_t in = inputVector[j];
#if defined(USE_AVX2)
        SIMD::m256_add_dpbusd_epi32(sum0, in, row0[j]);
#elif defined(USE_SSSE3)
        SIMD::m128_add_dpbusd_epi32(sum0, in, row0[j]);
#elif defined(USE_NEON_DOTPROD)
        SIMD::dotprod_m128_add_dpbusd_epi32(sum0, vreinterpretq_s8_s32(in),
                                         vreinterpretq_s8_s32(row0[j]));
#endif
    }
#if defined(USE_AVX2)
    output[0] = SIMD::m256_hadd(sum0, biases[0]);
#elif defined(USE_SSSE3)
    output[0] = SIMD::m128_hadd(sum0, biases[0]);
#elif defined(USE_NEON_DOTPROD)
    output[0] = SIMD::neon_m128_hadd(sum0, biases[0]);
#endif
}
#endif

#endif // !STOCKFISH

#if defined(EVAL_SFNN)
// Affine transformation layer
// 入力・出力の次元を直接指定するSFNN用レイヤー。
// Stockfishと同じAPIを使い、既存の重み配置・パディング・融合計算は維持する。
template<IndexType InDims, IndexType OutDims>
class AffineTransform {
#if !STOCKFISH
        template<IndexType, IndexType>
        friend class AffineTransform;
#endif

   public:
        // Input/output type
        // 入出力の型
        using InputType  = u8;
        using OutputType = i32;

        // Number of input/output dimensions
        // 入出力の次元数
        static constexpr IndexType InputDimensions  = InDims;
        static constexpr IndexType OutputDimensions = OutDims;
        static constexpr IndexType PaddedInputDimensions =
          ceil_to_multiple<IndexType>(InputDimensions, MaxSimdWidth);
        static constexpr IndexType PaddedOutputDimensions =
          ceil_to_multiple<IndexType>(OutputDimensions, MaxSimdWidth);
#if !STOCKFISH
        static constexpr bool kHasClippedReLUPackedWeights =
                InputDimensions == 64 && OutputDimensions == 1;
        static constexpr IndexType kClippedReLUPackedWeightDimensions =
                kHasClippedReLUPackedWeights ? PaddedInputDimensions : 1;
#endif

        using OutputBuffer = OutputType[PaddedOutputDimensions];

        // Hash value embedded in the evaluation file
        // 評価関数ファイルに埋め込むハッシュ値
        static constexpr u32 get_hash_value(u32 prevHash) {
                u32 hashValue = 0xCC03DAE4u;
                hashValue += OutputDimensions;
                hashValue ^= prevHash >> 1;
                hashValue ^= prevHash << 31;
                return hashValue;
        }

        static constexpr IndexType get_weight_index_scrambled(IndexType i) {
#if STOCKFISH
        IndexType inputIndex = i % PaddedInputDimensions;

#if defined(USE_PAIR_ACTIVATIONS) || defined(USE_LASX)
        // At load time, pre-permute the weights to match the per-128-bit-lane interleaving that
        // the previous layer produces, either via SqrClippedReLU::propagate_pair() or via the
        // separate SqrClippedReLU/ClippedReLU propagate() calls, so no shuffle is needed at runtime.
        // 読み込み時に前段の128bitレーン内の並びに合わせ、実行時のシャッフルを省く。
        const IndexType block = inputIndex / 32;
        const IndexType chunk = (inputIndex % 32) / 4;
    #if defined(USE_AVX512)
        inputIndex = block * 32 + ((chunk % 4) * 2 + chunk / 4) * 4 + inputIndex % 4;
    #else
        inputIndex = block * 32 + ((chunk % 2) * 4 + chunk / 2) * 4 + inputIndex % 4;
    #endif
#endif
        return inputIndex / 4 * OutputDimensions * 4 + i / PaddedInputDimensions * 4
             + inputIndex % 4;
#else
        return (i / 4) % (PaddedInputDimensions / 4) * OutputDimensions * 4
             + i / PaddedInputDimensions * 4 + i % 4;
#endif
    }

    // 将棋側は対応SIMDを使い、出力が4の倍数の場合だけ並べ替える。
    // Stockfishは対応SIMDで前段の出力配置に合わせた並べ替えも行う。
    static constexpr IndexType get_weight_index(IndexType i) {
#if STOCKFISH
#ifdef ENABLE_SEQ_OPT
        return get_weight_index_scrambled(i);
#else
        return i;
#endif
#else
#if defined(USE_SSSE3) || defined(USE_NEON_DOTPROD)
        return OutputDimensions % 4 == 0 ? get_weight_index_scrambled(i) : i;
#else
        return i;
#endif
#endif
    }

        // Read network parameters
        // パラメーターを読み込む。重みの並び替えと融合計算用の複製は従来どおり行う。
        bool read_parameters(std::istream& stream) {
#if STOCKFISH
        read_little_endian<BiasType>(stream, biases, OutputDimensions);
        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            weights[get_weight_index(i)] = read_little_endian<WeightType>(stream);

#else
                read_little_endian(stream, biases, OutputDimensions);
                for (usize i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
                        weights[get_weight_index(IndexType(i))] = read_little_endian<WeightType>(stream);
                if constexpr (kHasClippedReLUPackedWeights) {
                        constexpr IndexType kDwordCount = PaddedInputDimensions / 4;
                        constexpr IndexType kPerm[kDwordCount] = {
                                0, 4, 8, 12, 1, 5, 9, 13,
                                2, 6, 10, 14, 3, 7, 11, 15};
                        for (IndexType lane = 0; lane < kDwordCount; ++lane) {
                                const IndexType src_lane = kPerm[lane];
                                for (IndexType b = 0; b < 4; ++b) {
                                        weights_clipped_relu_packed_[src_lane * 4 + b] =
                                                weights[lane * 4 + b];
                                }
                        }
                }
#endif
                return !stream.fail();
        }

        // Write network parameters
        // パラメーターを書き込む。内部配置からファイル上の順序に戻す。
        bool write_parameters(std::ostream& stream) const {
#if STOCKFISH
        write_little_endian<BiasType>(stream, biases, OutputDimensions);

        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            write_little_endian<WeightType>(stream, weights[get_weight_index(i)]);

#else
                write_little_endian(stream, biases, OutputDimensions);
                for (usize i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
                        write_little_endian(stream, weights[get_weight_index(IndexType(i))]);
#endif
                return !stream.fail();
        }

#if STOCKFISH
        usize get_content_hash() const {
            usize h = 0;
            hash_combine(h, get_raw_data_hash(biases));
            hash_combine(h, get_raw_data_hash(weights));
            hash_combine(h, get_hash_value(0));
            return h;
        }
#endif

#if STOCKFISH
    // Forward propagation
    // 順伝播。
    void propagate(const InputType* input, OutputType* output) const {

#ifdef ENABLE_SEQ_OPT

        if constexpr (OutputDimensions > 1)
        {
    #if defined(USE_AVX512)
            using vec_t = __m512i;
        #define vec_set_32 _mm512_set1_epi32
        #define vec_add_32 _mm512_add_epi32
        #define vec_add_dpbusd_32 SIMD::m512_add_dpbusd_epi32
    #elif defined(USE_AVX2)
            using vec_t = __m256i;
        #define vec_set_32 _mm256_set1_epi32
        #define vec_add_32 _mm256_add_epi32
        #define vec_add_dpbusd_32 SIMD::m256_add_dpbusd_epi32
    #elif defined(USE_SSSE3)
            using vec_t = __m128i;
        #define vec_set_32 _mm_set1_epi32
        #define vec_add_dpbusd_32 SIMD::m128_add_dpbusd_epi32
    #elif defined(USE_NEON_DOTPROD)
            using vec_t = int32x4_t;
        #define vec_set_32 vdupq_n_s32
        #define vec_add_dpbusd_32(acc, a, b) \
            SIMD::dotprod_m128_add_dpbusd_epi32(acc, vreinterpretq_s8_s32(a), \
                                                vreinterpretq_s8_s32(b))
    #elif defined(USE_LASX)
            using vec_t = __m256i;
        #define vec_set_32 __lasx_xvreplgr2vr_w
        #define vec_add_32 __lasx_xvadd_w
        #define vec_add_dpbusd_32 SIMD::lasx_m256_add_dpbusd_epi32
    #elif defined(USE_LSX)
            using vec_t = __m128i;
        #define vec_set_32 __lsx_vreplgr2vr_w
        #define vec_add_32 __lsx_vadd_w
        #define vec_add_dpbusd_32 SIMD::lsx_m128_add_dpbusd_epi32
    #endif
    #if defined(USE_LASX)
        #define vec_load_32(a) __lasx_xvldrepl_w(reinterpret_cast<const void*>(a), 0)
    #elif defined(USE_LSX)
        #define vec_load_32(a) __lsx_vldrepl_w(reinterpret_cast<const void*>(a), 0)
    #else
        #define vec_load_32(a) vec_set_32(load_as<i32>(a))
    #endif

            static constexpr IndexType OutputSimdWidth = sizeof(vec_t) / sizeof(OutputType);

            static_assert(OutputDimensions % OutputSimdWidth == 0);

            constexpr IndexType NumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
            constexpr IndexType NumAccums = OutputDimensions / OutputSimdWidth;

    #if defined(USE_VNNI) || defined(USE_NEON_DOTPROD)
            constexpr IndexType NumRegs = 2 * NumAccums;
    #else
            constexpr IndexType NumRegs = NumAccums;
    #endif

            const vec_t* biasvec = reinterpret_cast<const vec_t*>(biases);
            vec_t        acc[NumRegs];
            UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
                acc[k] = biasvec[k];
            UNROLLED_FOR (IndexType k = NumAccums; k < NumRegs; ++k)
                acc[k] = vec_set_32(0);

            IndexType i = 0;
    #if defined(USE_VNNI) || defined(USE_NEON_DOTPROD)
            for (; i < NumChunks; i += 2)
            {
                const vec_t in0 = vec_load_32(input + i * sizeof(i32));
                const vec_t in1 = vec_load_32(input + (i + 1) * sizeof(i32));
                const auto  col0 =
                  reinterpret_cast<const vec_t*>(&weights[i * OutputDimensions * 4]);
                const auto col1 =
                  reinterpret_cast<const vec_t*>(&weights[(i + 1) * OutputDimensions * 4]);

                UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
                {
                    vec_add_dpbusd_32(acc[k], in0, col0[k]);
                    vec_add_dpbusd_32(acc[k + NumAccums], in1, col1[k]);
                }
            }

            UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
        #if defined(USE_NEON_DOTPROD)
                acc[k] = vaddq_s32(acc[k], acc[k + NumAccums]);
        #else
                acc[k] = vec_add_32(acc[k], acc[k + NumAccums]);
        #endif
    #endif
            for (; i < NumChunks; ++i)
            {
                const vec_t in0 = vec_load_32(input + i * sizeof(i32));
                const auto  col0 =
                  reinterpret_cast<const vec_t*>(&weights[i * OutputDimensions * 4]);

                UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
                    vec_add_dpbusd_32(acc[k], in0, col0[k]);
            }

            vec_t* outptr = reinterpret_cast<vec_t*>(output);
            UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
                outptr[k] = acc[k];

    #undef vec_set_32
    #undef vec_load_32
    #undef vec_add_dpbusd_32
        }
        else if constexpr (OutputDimensions == 1)
        {
    #if defined(USE_AVX2)
            using vec_t = __m256i;
        #define vec_setzero() _mm256_setzero_si256()
        #define vec_add_dpbusd_32 SIMD::m256_add_dpbusd_epi32
        #define vec_hadd SIMD::m256_hadd
    #elif defined(USE_SSSE3)
            using vec_t = __m128i;
        #define vec_setzero() _mm_setzero_si128()
        #define vec_add_dpbusd_32 SIMD::m128_add_dpbusd_epi32
        #define vec_hadd SIMD::m128_hadd
    #elif defined(USE_NEON_DOTPROD)
            using vec_t = int32x4_t;
        #define vec_setzero() vdupq_n_s32(0)
        #define vec_add_dpbusd_32(acc, a, b) \
            SIMD::dotprod_m128_add_dpbusd_epi32(acc, vreinterpretq_s8_s32(a), \
                                                vreinterpretq_s8_s32(b))
        #define vec_hadd SIMD::neon_m128_hadd
    #elif defined(USE_LASX)
            using vec_t = __m256i;
        #define vec_setzero() __lasx_xvldi(0)
        #define vec_add_dpbusd_32 SIMD::lasx_m256_add_dpbusd_epi32
        #define vec_hadd SIMD::lasx_m256_hadd
    #elif defined(USE_LSX)
            using vec_t = __m128i;
        #define vec_setzero() __lsx_vldi(0)
        #define vec_add_dpbusd_32 SIMD::lsx_m128_add_dpbusd_epi32
        #define vec_hadd SIMD::lsx_m128_hadd
    #endif

            const auto inputVector = reinterpret_cast<const vec_t*>(input);

            static constexpr IndexType InputSimdWidth = sizeof(vec_t) / sizeof(InputType);

            static_assert(PaddedInputDimensions % InputSimdWidth == 0);

            constexpr IndexType NumChunks = PaddedInputDimensions / InputSimdWidth;
            vec_t               sum0      = vec_setzero();
            const auto          row0      = reinterpret_cast<const vec_t*>(&weights[0]);

            for (int j = 0; j < int(NumChunks); ++j)
            {
                const vec_t in = inputVector[j];
                vec_add_dpbusd_32(sum0, in, row0[j]);
            }
            output[0] = vec_hadd(sum0, biases[0]);

    #undef vec_setzero
    #undef vec_add_dpbusd_32
    #undef vec_hadd
        }
#elif defined(USE_RVV)
        const i8* wIt = weights;

    #define RVV_PROPAGATE_SINGLE(m2, m1) \
        do \
        { \
            vint32m1_t     zero = __riscv_vmv_s_x_i32m1(0, 1); \
            usize          vl   = __riscv_vsetvl_e8##m1(InputDimensions); \
            vuint8##m1##_t in   = __riscv_vle8_v_u8##m1(input, vl); \
            for (IndexType i = 0; i < OutputDimensions; ++i, wIt += PaddedInputDimensions) \
            { \
                vint8##m1##_t  w    = __riscv_vle8_v_i8##m1(wIt, vl); \
                vint16##m2##_t prod = __riscv_vwmulsu(w, in, vl); \
                output[i]           = biases[i] + __riscv_vmv_x(__riscv_vwredsum(prod, zero, vl)); \
            } \
        } while (0)

        static usize VL1 = __riscv_vsetvlmax_e16m1();
        if (InputDimensions <= VL1)
            RVV_PROPAGATE_SINGLE(m1, mf2);
        else if (InputDimensions <= VL1 * 2)
            RVV_PROPAGATE_SINGLE(m2, m1);
        else if (InputDimensions <= VL1 * 4)
            RVV_PROPAGATE_SINGLE(m4, m2);
        else
        {
            for (IndexType i = 0; i < OutputDimensions; ++i, wIt += PaddedInputDimensions)
            {
                vint32m1_t sum = __riscv_vmv_s_x_i32m1(0, 1);
                for (IndexType vl, j = 0; j < InputDimensions; j += vl)
                {
                    vl              = __riscv_vsetvl_e8m2(InputDimensions - j);
                    vuint8m2_t in   = __riscv_vle8_v_u8m2(input + j, vl);
                    vint8m2_t  w    = __riscv_vle8_v_i8m2(wIt + j, vl);
                    vint16m4_t prod = __riscv_vwmulsu(w, in, vl);
                    sum             = __riscv_vwredsum(prod, sum, vl);
                }
                output[i] = biases[i] + __riscv_vmv_x(sum);
            }
        }

    #undef RVV_PROPAGATE_SINGLE
#else
        // Use old implementation for the other architectures.
        // それ以外のアーキテクチャでは従来の実装を使う。
        affine_transform_non_ssse3<InputDimensions, PaddedInputDimensions, OutputDimensions>(
          output, weights, biases, input);
#endif
    }

#else
        // Forward propagation
        // 順伝播
        void propagate(const InputType* input, OutputType* output) const {
#if defined(USE_WASM_SIMD)
                {
                        constexpr int n = InputDimensions;
                        constexpr int m = OutputDimensions;
                        constexpr int n_stride = PaddedInputDimensions;
                        auto A = *reinterpret_cast<const i8(*)[m][n_stride]>(weights);
                        auto x = *reinterpret_cast<const u8(*)[n]>(input);
                        auto b = *reinterpret_cast<const i32(*)[m]>(biases);
                        auto y = *reinterpret_cast<i32(*)[m]>(output);
                        emscripten_wasm_simd::affine<n, m, n_stride>(A, x, b, y);
                        return; // void return
                }
#endif

#if defined(USE_SSSE3) || defined(USE_NEON_DOTPROD)

                if constexpr (OutputDimensions > 1)
                {
#if defined(USE_AVX512)
                        if constexpr (OutputDimensions % 16 == 0)
                        {
                                constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
                                constexpr IndexType kNumRegs = OutputDimensions / 16;

                                constexpr IndexType kNumAccums = kNumRegs;
#if defined(USE_NNUE_VNNI)
                                constexpr IndexType kActualNumRegs = 2 * kNumAccums;
#else
                                constexpr IndexType kActualNumRegs = kNumAccums;
#endif

                                const auto   input32 = reinterpret_cast<const i32*>(input);
                                const __m512i* biasvec = reinterpret_cast<const __m512i*>(biases);
                                __m512i        acc[kActualNumRegs];

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        acc[k] = biasvec[k];
#if defined(USE_NNUE_VNNI)
                                for (IndexType k = kNumAccums; k < kActualNumRegs; ++k)
                                        acc[k] = _mm512_setzero_si512();
#endif

#if defined(USE_NNUE_VNNI)
                                IndexType i = 0;
                                for (; i + 1 < kNumChunks; i += 2)
                                {
                                        const __m512i in0 = _mm512_set1_epi32(input32[i]);
                                        const __m512i in1 = _mm512_set1_epi32(input32[i + 1]);
                                        const auto col0 = reinterpret_cast<const __m512i*>(&weights[i * OutputDimensions * 4]);
                                        const auto col1 = reinterpret_cast<const __m512i*>(&weights[(i + 1) * OutputDimensions * 4]);

                                        for (IndexType k = 0; k < kNumAccums; ++k) {
                                                SIMD::m512_add_dpbusd_epi32(acc[k], in0, col0[k]);
                                                SIMD::m512_add_dpbusd_epi32(acc[k + kNumAccums], in1, col1[k]);
                                        }
                                }

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        acc[k] = _mm512_add_epi32(acc[k], acc[k + kNumAccums]);

                                for (; i < kNumChunks; ++i)
#else
                                for (IndexType i = 0; i < kNumChunks; ++i)
#endif
                                {
                                        const __m512i in = _mm512_set1_epi32(input32[i]);
                                        const auto  col  = reinterpret_cast<const __m512i*>(&weights[i * OutputDimensions * 4]);

                                        for (IndexType k = 0; k < kNumAccums; ++k)
                                                SIMD::m512_add_dpbusd_epi32(acc[k], in, col[k]);
                                }

                                __m512i* outptr = reinterpret_cast<__m512i*>(output);

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        outptr[k] = acc[k];
                        }
                        else
#endif

#if defined(USE_AVX2)
                        if constexpr (OutputDimensions % 8 == 0)
                        {
                                constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
                                constexpr IndexType kNumRegs = OutputDimensions / 8;

                                constexpr IndexType kNumAccums = kNumRegs;
#if defined(USE_AVXVNNI)
                                constexpr IndexType kActualNumRegs = 2 * kNumAccums;
#else
                                constexpr IndexType kActualNumRegs = kNumAccums;
#endif

                                const auto   input32 = reinterpret_cast<const i32*>(input);
                                const __m256i* biasvec = reinterpret_cast<const __m256i*>(biases);
                                __m256i        acc[kActualNumRegs];

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        acc[k] = biasvec[k];
#if defined(USE_AVXVNNI)
                                for (IndexType k = kNumAccums; k < kActualNumRegs; ++k)
                                        acc[k] = _mm256_setzero_si256();
#endif

#if defined(USE_AVXVNNI)
                                IndexType i = 0;
                                for (; i + 1 < kNumChunks; i += 2)
                                {
                                        const __m256i in0 = _mm256_set1_epi32(input32[i]);
                                        const __m256i in1 = _mm256_set1_epi32(input32[i + 1]);
                                        const auto col0 = reinterpret_cast<const __m256i*>(&weights[i * OutputDimensions * 4]);
                                        const auto col1 = reinterpret_cast<const __m256i*>(&weights[(i + 1) * OutputDimensions * 4]);

                                        for (IndexType k = 0; k < kNumAccums; ++k) {
                                                SIMD::m256_add_dpbusd_epi32(acc[k], in0, col0[k]);
                                                SIMD::m256_add_dpbusd_epi32(acc[k + kNumAccums], in1, col1[k]);
                                        }
                                }

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        acc[k] = _mm256_add_epi32(acc[k], acc[k + kNumAccums]);

                                for (; i < kNumChunks; ++i)
#else
                                for (IndexType i = 0; i < kNumChunks; ++i)
#endif
                                {
                                        const __m256i in = _mm256_set1_epi32(input32[i]);
                                        const auto  col  = reinterpret_cast<const __m256i*>(&weights[i * OutputDimensions * 4]);

                                        for (IndexType k = 0; k < kNumAccums; ++k)
                                                SIMD::m256_add_dpbusd_epi32(acc[k], in, col[k]);
                                }

                                __m256i* outptr = reinterpret_cast<__m256i*>(output);

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        outptr[k] = acc[k];
                        }
                        else
#endif

#if defined(USE_SSSE3)
                        if constexpr (OutputDimensions % 4 == 0)
                        {
                                constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
                                constexpr IndexType kNumRegs = OutputDimensions / 4;

                                const auto   input32 = reinterpret_cast<const i32*>(input);
                                const __m128i* biasvec = reinterpret_cast<const __m128i*>(biases);
                                __m128i        acc[kNumRegs];

                                for (IndexType k = 0; k < kNumRegs; ++k)
                                        acc[k] = biasvec[k];

                                for (IndexType i = 0; i < kNumChunks; ++i)
                                {
                                        const __m128i in = _mm_set1_epi32(input32[i]);
                                        const auto  col = reinterpret_cast<const __m128i*>(&weights[i * OutputDimensions * 4]);

                                        for (IndexType k = 0; k < kNumRegs; ++k)
                                                SIMD::m128_add_dpbusd_epi32(acc[k], in, col[k]);
                                }

                                __m128i* outptr = reinterpret_cast<__m128i*>(output);

                                for (IndexType k = 0; k < kNumRegs; ++k)
                                        outptr[k] = acc[k];
                        }
                        else
#endif

#if defined(USE_NEON_DOTPROD)
                        if constexpr (OutputDimensions % (sizeof(int32x4_t) / sizeof(OutputType)) == 0)
                        {
                                constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
                                constexpr IndexType kOutputSimdWidth = sizeof(int32x4_t) / sizeof(OutputType);
                                constexpr IndexType kNumRegs = OutputDimensions / kOutputSimdWidth;

                                const auto       input32 = reinterpret_cast<const i32*>(input);
                                const int32x4_t* biasvec = reinterpret_cast<const int32x4_t*>(biases);
                                int32x4_t        acc[kNumRegs];

                                for (IndexType k = 0; k < kNumRegs; ++k)
                                        acc[k] = biasvec[k];

                                for (IndexType i = 0; i < kNumChunks; ++i)
                                {
                                        const int32x4_t in = vdupq_n_s32(input32[i]);
                                        const auto  col = reinterpret_cast<const int32x4_t*>(&weights[i * OutputDimensions * 4]);

                                        for (IndexType k = 0; k < kNumRegs; ++k)
                                                SIMD::dotprod_m128_add_dpbusd_epi32(acc[k], in, col[k]);
                                }

                                int32x4_t* outptr = reinterpret_cast<int32x4_t*>(output);

                                for (IndexType k = 0; k < kNumRegs; ++k)
                                        outptr[k] = acc[k];
                        }
                        else
#endif

                        affine_transform_unaligned<InputDimensions, PaddedInputDimensions, OutputDimensions>(
                          output, weights, biases, input);
                }
                else if constexpr (OutputDimensions == 1)
                {
            affine_transform_output<PaddedInputDimensions>(input, output, weights, biases);
        }

#else
        // Use dense implementation for the other architectures.
        affine_transform_unaligned<InputDimensions, PaddedInputDimensions, OutputDimensions>(
          output, weights, biases, input);
#endif
        }

#if defined(USE_AVX512)
        void propagate_clipped_relu_packed_to_output(
            const u32* input32,
            const AffineTransform<OutputDimensions, 1>& next_layer,
            OutputType* output) const {
                if constexpr (OutputDimensions == 64) {
                        constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
                        constexpr IndexType kNumRegs = OutputDimensions / 16;

                        constexpr IndexType kNumAccums = kNumRegs;
#if defined(USE_NNUE_VNNI)
                        constexpr IndexType kActualNumRegs = 2 * kNumAccums;
#else
                        constexpr IndexType kActualNumRegs = kNumAccums;
#endif

                        const auto biasvec = reinterpret_cast<const __m512i*>(biases);
                        __m512i acc[kActualNumRegs];

                        for (IndexType k = 0; k < kNumAccums; ++k)
                                acc[k] = biasvec[k];
#if defined(USE_NNUE_VNNI)
                        for (IndexType k = kNumAccums; k < kActualNumRegs; ++k)
                                acc[k] = _mm512_setzero_si512();
#endif

#if defined(USE_NNUE_VNNI)
                        IndexType i = 0;
                        for (; i + 1 < kNumChunks; i += 2) {
                                const __m512i in0 = _mm512_set1_epi32(static_cast<int>(input32[i]));
                                const __m512i in1 = _mm512_set1_epi32(static_cast<int>(input32[i + 1]));
                                const auto col0 = reinterpret_cast<const __m512i*>(
                                        &weights[i * OutputDimensions * 4]);
                                const auto col1 = reinterpret_cast<const __m512i*>(
                                        &weights[(i + 1) * OutputDimensions * 4]);

                                for (IndexType k = 0; k < kNumAccums; ++k) {
                                        SIMD::m512_add_dpbusd_epi32(acc[k], in0, col0[k]);
                                        SIMD::m512_add_dpbusd_epi32(acc[k + kNumAccums], in1, col1[k]);
                                }
                        }

                        for (IndexType k = 0; k < kNumAccums; ++k)
                                acc[k] = _mm512_add_epi32(acc[k], acc[k + kNumAccums]);

                        for (; i < kNumChunks; ++i) {
#else
                        for (IndexType i = 0; i < kNumChunks; ++i) {
#endif
                                const __m512i in = _mm512_set1_epi32(static_cast<int>(input32[i]));
                                const auto col = reinterpret_cast<const __m512i*>(
                                        &weights[i * OutputDimensions * 4]);

                                for (IndexType k = 0; k < kNumAccums; ++k)
                                        SIMD::m512_add_dpbusd_epi32(acc[k], in, col[k]);
                        }

                        const __m512i kZero = _mm512_setzero_si512();
                        const __m512i words0 = _mm512_srai_epi16(
                                _mm512_packs_epi32(acc[0], acc[1]), WeightScaleBits);
                        const __m512i words1 = _mm512_srai_epi16(
                                _mm512_packs_epi32(acc[2], acc[3]), WeightScaleBits);
                        const __m512i clipped =
                                _mm512_max_epi8(_mm512_packs_epi16(words0, words1), kZero);

                        __m512i sum = _mm512_setzero_si512();
                        const auto row0 =
                                reinterpret_cast<const __m512i*>(&next_layer.weights_clipped_relu_packed_[0]);
                        SIMD::m512_add_dpbusd_epi32(sum, clipped, row0[0]);
                        const __m256i sum_lo = _mm512_castsi512_si256(sum);
                        const __m256i sum_hi = _mm512_extracti64x4_epi64(sum, 1);
                        output[0] = SIMD::m256_hadd(_mm256_add_epi32(sum_lo, sum_hi),
                                                     next_layer.biases[0]);
                } else {
                        static_assert(OutputDimensions == 64,
                                "propagate_clipped_relu_packed_to_output currently supports 64 hidden units.");
                }
        }
#endif

#endif // STOCKFISH

   private:
        using BiasType   = OutputType;
        using WeightType = i8;

        alignas(CacheLineSize) BiasType biases[OutputDimensions];
        alignas(CacheLineSize) WeightType weights[OutputDimensions * PaddedInputDimensions];
#if !STOCKFISH
        alignas(CacheLineSize) WeightType
                weights_clipped_relu_packed_[kClippedReLUPackedWeightDimensions];
#endif
};
#else
#if !STOCKFISH
// 従来NNUEは前段レイヤーを所有するため、再帰型APIとバッファ配置を維持する。
// Affine transformation layer
// アフィン変換層
template <typename PreviousLayer, IndexType OutDims>
class AffineTransform {
   public:
	// Input/output type
	// 入出力の型
	using InputType  = typename PreviousLayer::OutputType;
	using OutputType = i32;
	static_assert(std::is_same_v<InputType, u8>, "");

	// Number of input/output dimensions
	// 入出力の次元数
	static constexpr IndexType InputDimensions       = PreviousLayer::OutputDimensions;
	static constexpr IndexType OutputDimensions      = OutDims;
	static constexpr IndexType PaddedInputDimensions = ceil_to_multiple<IndexType>(InputDimensions, MaxSimdWidth);

	// Size of forward propagation buffer used in this layer
	// この層で使用する順伝播用バッファのサイズ
	static constexpr usize SelfBufferSize =
	    ceil_to_multiple(OutputDimensions * sizeof(OutputType), CacheLineSize);

	// Size of the forward propagation buffer used from the input layer to this layer
	// 入力層からこの層までで使用する順伝播用バッファのサイズ
	static constexpr usize BufferSize = PreviousLayer::BufferSize + SelfBufferSize;

	// Hash value embedded in the evaluation file
	// 評価関数ファイルに埋め込むハッシュ値
	static constexpr u32 get_hash_value() {
		u32 hashValue = 0xCC03DAE4u;
		hashValue += OutputDimensions;
		hashValue ^= PreviousLayer::get_hash_value() >> 1;
		hashValue ^= PreviousLayer::get_hash_value() << 31;
		return hashValue;
	}

	// 入力層からこの層までの構造を表す文字列
	static std::string GetStructureString() {
		return "AffineTransform[" + std::to_string(OutputDimensions) + "<-" + std::to_string(InputDimensions) + "](" +
		       PreviousLayer::GetStructureString() + ")";
	}

	static constexpr IndexType get_weight_index_scrambled(IndexType i) {
        return (i / 4) % (PaddedInputDimensions / 4) * OutputDimensions * 4
             + i / PaddedInputDimensions * 4 + i % 4;
    }

    // 旧NNUEも、対応SIMDかつ出力が4の倍数の場合だけ並べ替える。
    static constexpr IndexType get_weight_index(IndexType i) {
#if defined(USE_SSSE3) || defined(USE_NEON_DOTPROD)
        return OutputDimensions % 4 == 0 ? get_weight_index_scrambled(i) : i;
#else
        return i;
#endif
    }

	// Read network parameters
	// パラメータを読み込む
	bool read_parameters(std::istream& stream) {
		if (!previous_layer_.read_parameters(stream)) return false;
		read_little_endian(stream, biases, OutputDimensions);
		for (usize i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
			weights[get_weight_index(IndexType(i))] = read_little_endian<WeightType>(stream);
		return !stream.fail();
	}

	// Write network parameters
	// 前段に続けて、この層のパラメータをファイル上の順序で書き込む。
	bool write_parameters(std::ostream& stream) const {
		if (!previous_layer_.write_parameters(stream))
			return false;
		// 実行環境によらずlittle-endianで書き込む。
		write_little_endian(stream, biases, OutputDimensions);
		for (usize i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
			write_little_endian(stream, weights[get_weight_index(IndexType(i))]);
		return !stream.fail();
	}

	// Forward propagation
	// 順伝播
	const OutputType* propagate(const TransformedFeatureType* transformed_features, char* buffer) const {
		const auto input = previous_layer_.propagate(transformed_features, buffer + SelfBufferSize);

#if defined(USE_WASM_SIMD)
		{
			// Simplify variable names (y = Ax + b)
			constexpr int n = InputDimensions;
			constexpr int m = OutputDimensions;
			constexpr int n_stride = PaddedInputDimensions;
			auto A = *reinterpret_cast<const i8(*)[m][n_stride]>(weights);
			auto x = *reinterpret_cast<const u8(*)[n]>(input);
			auto b = *reinterpret_cast<const i32(*)[m]>(biases);
			auto y = *reinterpret_cast<i32(*)[m]>(buffer);
			emscripten_wasm_simd::affine<n, m, n_stride>(A, x, b, y);
			return y;
		}
#endif
		const auto output = reinterpret_cast<OutputType*>(buffer);

#if defined(USE_SSSE3) || defined(USE_NEON_DOTPROD)

		if constexpr (OutputDimensions > 1)
		{
#if defined(USE_AVX512)
			if constexpr (OutputDimensions % 16 == 0)
			{
				constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
				constexpr IndexType kNumRegs = OutputDimensions / 16;

				const auto   input32 = reinterpret_cast<const i32*>(input);
				const __m512i* biasvec = reinterpret_cast<const __m512i*>(biases);
				__m512i        acc[kNumRegs];

				for (IndexType k = 0; k < kNumRegs; ++k)
					acc[k] = biasvec[k];
				
				for (IndexType i = 0; i < kNumChunks; ++i)
				{
					const __m512i in = _mm512_set1_epi32(input32[i]);
					const auto  col  = reinterpret_cast<const __m512i*>(&weights[i * OutputDimensions * 4]);

					for (IndexType k = 0; k < kNumRegs; ++k)
						SIMD::m512_add_dpbusd_epi32(acc[k], in, col[k]);
				}

				__m512i* outptr = reinterpret_cast<__m512i*>(output);
				
				for (IndexType k = 0; k < kNumRegs; ++k)
					outptr[k] = acc[k];
			}
			else
#endif

#if defined(USE_AVX2)
			if constexpr (OutputDimensions % 8 == 0)
			{
				constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
				constexpr IndexType kNumRegs = OutputDimensions / 8;

				const auto   input32 = reinterpret_cast<const i32*>(input);
				const __m256i* biasvec = reinterpret_cast<const __m256i*>(biases);
				__m256i        acc[kNumRegs];

				for (IndexType k = 0; k < kNumRegs; ++k)
					acc[k] = biasvec[k];
				
				for (IndexType i = 0; i < kNumChunks; ++i)
				{
					const __m256i in = _mm256_set1_epi32(input32[i]);
					const auto  col  = reinterpret_cast<const __m256i*>(&weights[i * OutputDimensions * 4]);

					for (IndexType k = 0; k < kNumRegs; ++k)
						SIMD::m256_add_dpbusd_epi32(acc[k], in, col[k]);
				}

				__m256i* outptr = reinterpret_cast<__m256i*>(output);
				
				for (IndexType k = 0; k < kNumRegs; ++k)
					outptr[k] = acc[k];
			}
			else
#endif

#if defined(USE_SSSE3)
			if constexpr (OutputDimensions % 4 == 0)
			{
				constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
				constexpr IndexType kNumRegs = OutputDimensions / 4;

				const auto   input32 = reinterpret_cast<const i32*>(input);
				const __m128i* biasvec = reinterpret_cast<const __m128i*>(biases);
				__m128i        acc[kNumRegs];

				for (IndexType k = 0; k < kNumRegs; ++k)
					acc[k] = biasvec[k];
				
				for (IndexType i = 0; i < kNumChunks; ++i)
				{
					const __m128i in = _mm_set1_epi32(input32[i]);
					const auto  col = reinterpret_cast<const __m128i*>(&weights[i * OutputDimensions * 4]);

					for (IndexType k = 0; k < kNumRegs; ++k)
						SIMD::m128_add_dpbusd_epi32(acc[k], in, col[k]);
				}

				__m128i* outptr = reinterpret_cast<__m128i*>(output);
				
				for (IndexType k = 0; k < kNumRegs; ++k)
					outptr[k] = acc[k];
			}
			else
#endif

#if defined(USE_NEON_DOTPROD)
			if constexpr (OutputDimensions % (sizeof(int32x4_t) / sizeof(OutputType)) == 0)
			{
				constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / 4;
				constexpr IndexType kOutputSimdWidth = sizeof(int32x4_t) / sizeof(OutputType);
				constexpr IndexType kNumRegs = OutputDimensions / kOutputSimdWidth;

				const auto       input32 = reinterpret_cast<const i32*>(input);
				const int32x4_t* biasvec = reinterpret_cast<const int32x4_t*>(biases);
				int32x4_t        acc[kNumRegs];

				for (IndexType k = 0; k < kNumRegs; ++k)
					acc[k] = biasvec[k];
				
				for (IndexType i = 0; i < kNumChunks; ++i)
				{
					const int32x4_t in = vdupq_n_s32(input32[i]);
					const auto  col = reinterpret_cast<const int32x4_t*>(&weights[i * OutputDimensions * 4]);

					for (IndexType k = 0; k < kNumRegs; ++k)
						SIMD::dotprod_m128_add_dpbusd_epi32(acc[k], in, col[k]);
				}

				int32x4_t* outptr = reinterpret_cast<int32x4_t*>(output);
				
				for (IndexType k = 0; k < kNumRegs; ++k)
					outptr[k] = acc[k];
			}
			else
#endif

				affine_transform_unaligned<InputDimensions, PaddedInputDimensions, OutputDimensions>(
				output, weights, biases, input);
		}
		else if constexpr (OutputDimensions == 1)
		{
            affine_transform_output<PaddedInputDimensions>(input, output, weights, biases);
        }

#else
        // Use dense implementation for the other architectures.
        affine_transform_unaligned<InputDimensions, PaddedInputDimensions, OutputDimensions>(
          output, weights, biases, input);
#endif

		return output;
	}

   private:
	// パラメータの型
	using BiasType   = OutputType;
	using WeightType = i8;

	// この層の直前の層
	PreviousLayer previous_layer_;

	// パラメータ
	alignas(CacheLineSize) BiasType biases[OutputDimensions];
	alignas(CacheLineSize) WeightType weights[OutputDimensions * PaddedInputDimensions];
};
#endif // !STOCKFISH
#endif

} // namespace YaneuraOu::Eval::NNUE::Layers

#endif  // (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#endif  // #ifndef NNUE_LAYERS_AFFINE_TRANSFORM_H_INCLUDED
