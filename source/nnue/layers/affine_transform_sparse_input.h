// Definition of layer AffineTransformSparseInput of NNUE evaluation function
// NNUE評価関数の層AffineTransformSparseInputの定義。入力をブロック単位の疎なデータとして扱う。

#ifndef NNUE_LAYERS_AFFINE_TRANSFORM_SPARSE_INPUT_H_INCLUDED
#define NNUE_LAYERS_AFFINE_TRANSFORM_SPARSE_INPUT_H_INCLUDED

#include "../../config.h"

#include <algorithm>
#if STOCKFISH
#include <cstddef>
#endif
#include <cstdint>
#if STOCKFISH
#include <cstring>
#endif
#include <iostream>

#if (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#if !STOCKFISH
#include <string>
#include <type_traits>
#endif

#if STOCKFISH
#include "../../bitboard.h"
#include "../../memory.h"
#endif
#include "../simd.h"
#include "../nnue_common.h"
#include "../nnz_helper.h"
#if !STOCKFISH
#include "affine_transform.h"
#endif

#if STOCKFISH
/*
  This file contains the definition for a fully connected layer (aka affine transform) with block sparse input.
*/
// ブロック単位の疎な入力を扱う全結合層（アフィン変換）の定義。
#endif

namespace YaneuraOu::Eval::NNUE::Layers {

#if !STOCKFISH
#if defined(USE_SSSE3)
// Shared 128-bit block-sparse kernel. Wider kernels retain each layer's accumulation strategy.
// 共通の128bitブロック疎行列計算。広いSIMD幅では各層の累積器の使い分けを維持する。
// VNNI系での複数累積器など、SFNN固有の演算順序を保つためAVX2/AVX512経路は各層に残す。
template<IndexType InputDimensions, IndexType OutputDimensions, IndexType ChunkSize>
static inline void sparse_affine_transform_ssse3(const u8* input, i32* output,
                                        const i8* weights, const i32* biases) {

    constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
    constexpr IndexType kNumRegs   = OutputDimensions / 4;
    u16       nnz[kNumChunks];
    IndexType           count;

    const auto input32 = reinterpret_cast<const i32*>(input);

    find_nnz<kNumChunks>(input32, nnz, count);

    const __m128i* biasvec = reinterpret_cast<const __m128i*>(biases);
    __m128i        acc[kNumRegs];

    for (IndexType k = 0; k < kNumRegs; ++k)
        acc[k] = biasvec[k];

    for (IndexType j = 0; j < count; ++j)
    {
        const auto    i  = nnz[j];
        const __m128i in = _mm_set1_epi32(input32[i]);
        const auto    col =
        reinterpret_cast<const __m128i*>(&weights[i * OutputDimensions * ChunkSize]);
        for (IndexType k = 0; k < kNumRegs; ++k)
            SIMD::m128_add_dpbusd_epi32(acc[k], in, col[k]);
    }

    __m128i* outptr = reinterpret_cast<__m128i*>(output);

    for (IndexType k = 0; k < kNumRegs; ++k)
        outptr[k] = acc[k];

}
#endif

#endif // !STOCKFISH

#if defined(EVAL_SFNN)
// Stockfishと同じ明示次元型のAPIを使う。非ゼロ抽出とFTからの直接計算は既存の最適化を維持する。
// Sparse input implementation
// 疎な入力を使う実装。
template<IndexType InDims, IndexType OutDims>
class AffineTransformSparseInput {
   public:
        // Input/output type
        // 入出力の型
        using InputType  = u8;
        using OutputType = i32;

        // Number of input/output dimensions
        // 入出力の次元数
        static constexpr IndexType InputDimensions  = InDims;
        static constexpr IndexType OutputDimensions = OutDims;
#if STOCKFISH
    static_assert(OutputDimensions % 16 == 0,
                  "Only implemented for OutputDimensions divisible by 16.");
#else
        // Stockfishの対応する層には OutputDimensions % 16 == 0 の制約がある。
        // やねうら王はH1=7のSFNNを現役で使っており、ショートカット込みのfc0は8出力になる。
        // 同じ制約を導入すると既存のH1=7構成をビルドできなくなるため、8出力の対応を維持する。
#endif
        static constexpr IndexType PaddedInputDimensions =
          ceil_to_multiple<IndexType>(InputDimensions, MaxSimdWidth);
        static constexpr IndexType PaddedOutputDimensions =
          ceil_to_multiple<IndexType>(OutputDimensions, MaxSimdWidth);

#if STOCKFISH
#if (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX) || (USE_NEON >= 8))
    static constexpr IndexType ChunkSize = 4;
#elif defined(USE_SSE2) && !defined(__VSX__)
    // The PowerPC VSX build also sets USE_SSE2 and uses the dense weight layout.
    // PowerPC VSXでもUSE_SSE2が設定されるが、重みには密な配置を使う。
    static constexpr IndexType ChunkSize = 2;
#else
    static constexpr IndexType ChunkSize = 1;
#endif
#else
#if defined(USE_SSSE3) || USE_NEON >= 8
    static constexpr IndexType ChunkSize = 4;
#else
    static constexpr IndexType ChunkSize = 1;
#endif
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
        return (i / ChunkSize) % (PaddedInputDimensions / ChunkSize) * OutputDimensions * ChunkSize
             + i / PaddedInputDimensions * ChunkSize + i % ChunkSize;
    }

    // 将棋側は対応SIMDを使い、出力が4の倍数の場合だけ並べ替える。
    // Stockfishとは対応するSIMD経路が異なり、重みの内部配置も異なる場合がある。
    static constexpr IndexType get_weight_index(IndexType i) {
#if STOCKFISH
#if (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX) || (USE_NEON >= 8) \
     || defined(USE_RVV) || (defined(USE_SSE2) && !defined(__VSX__)))
        return get_weight_index_scrambled(i);
#else
        return i;
#endif
#else
#if defined(USE_SSSE3) || USE_NEON >= 8
        return OutputDimensions % 4 == 0 ? get_weight_index_scrambled(i) : i;
#else
        return i;
#endif
#endif
    }

        // Read network parameters
        // パラメーターを読み込む。既存の重みの並び替えを維持する。
        bool read_parameters(std::istream& stream) {
#if STOCKFISH
        read_little_endian<BiasType>(stream, biases, OutputDimensions);
        for (IndexType i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
            weights[get_weight_index(i)] = read_little_endian<WeightType>(stream);

#else
                read_little_endian(stream, biases, OutputDimensions);
                for (usize i = 0; i < OutputDimensions * PaddedInputDimensions; ++i)
                        weights[get_weight_index(IndexType(i))] = read_little_endian<WeightType>(stream);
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

#if !STOCKFISH
#if defined(USE_AVX512)
        // Fused EWM + sparse affine for 16 outputs (H1=15 with shortcut or H1=16).
        // Keep the existing on-disk and in-memory weight ordering.
        // ファイル上・メモリ上の重み配置を保ち、EWMと疎なアフィン変換を融合して計算する。
        template <IndexType HalfDimensions, typename AccumulationType>
        void propagate_sfnn16_from_accumulator(const AccumulationType& accumulation,
                                            Color sideToMove, OutputType* output) const {
                static_assert(InputDimensions == HalfDimensions);
                static_assert(OutputDimensions == 16);
                static_assert((HalfDimensions / 2) % 64 == 0);
                constexpr IndexType chunks = (HalfDimensions / 2) / 64;
                constexpr int shift =
#if defined(USE_SSE2)
                    7;
#else
                    6;
#endif
                const __m512i zero = _mm512_setzero_si512();
                const __m512i one = _mm512_set1_epi16(254);
                __m512i sum0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(biases));
                __m512i sum1 = zero, sum2 = zero;
                const Color perspectives[2] = {sideToMove, ~sideToMove};
                alignas(CacheLineSize) u32 input32[16];
                for (IndexType p = 0; p < 2; ++p) {
                        const auto* in0 = reinterpret_cast<const __m512i*>(&accumulation[perspectives[p]][0][0]);
                        const auto* in1 = reinterpret_cast<const __m512i*>(&accumulation[perspectives[p]][0][HalfDimensions / 2]);
                        for (IndexType chunk = 0; chunk < chunks; ++chunk) {
                                const __m512i a = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(in0[chunk * 2], one), zero), shift);
                                const __m512i b = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(in0[chunk * 2 + 1], one), zero), shift);
                                const __m512i c = _mm512_min_epi16(in1[chunk * 2], one);
                                const __m512i d = _mm512_min_epi16(in1[chunk * 2 + 1], one);
                                const __m512i transformed = _mm512_packus_epi16(_mm512_mulhi_epi16(a, c), _mm512_mulhi_epi16(b, d));
                                unsigned bits = _mm512_cmpneq_epi32_mask(transformed, zero);
                                if (!bits) continue;
                                _mm512_store_si512(reinterpret_cast<__m512i*>(input32), transformed);
                                const IndexType base = (p * chunks + chunk) * 16;
                                auto add = [&](__m512i& sum) {
                                        const IndexType bit = pop_lsb(bits);
                                        const __m512i input = _mm512_set1_epi32(static_cast<int>(input32[bit]));
                                        const auto* column = reinterpret_cast<const __m512i*>(
                                            &weights[(base + bit) * OutputDimensions * ChunkSize]);
                                        SIMD::m512_add_dpbusd_epi32(sum, input, column[0]);
                                };
                                while (bits) {
                                        // Three independent VNNI chains hide dot-product latency.
                                        add(sum0);
                                        if (!bits) break;
                                        add(sum1);
                                        if (!bits) break;
                                        add(sum2);
                                }
                        }
                }
                const __m512i result = _mm512_add_epi32(_mm512_add_epi32(sum0, sum1), sum2);
                _mm512_store_si512(reinterpret_cast<__m512i*>(output), result);
                for (IndexType out = OutputDimensions; out < PaddedOutputDimensions; ++out)
                        output[out] = OutputType{};
        }

        // SFNNのEWM transform()で一度 u8 配列を作らず、accumulatorからfc_0へ直接流す。
        // 現状は kHidden1Dims + 1 == 8 のSFNNで使う。
        template <IndexType HalfDimensions, typename AccumulationType>
        void propagate_sfnn_from_accumulator(const AccumulationType& accumulation,
                                          Color sideToMove,
                                          OutputType* output) const {
                static_assert(InputDimensions == HalfDimensions);
                static_assert(OutputDimensions == 8);
                static_assert((HalfDimensions / 2) % 64 == 0);

                constexpr IndexType kChunksPerPerspective = (HalfDimensions / 2) / 64;
                constexpr IndexType kInput32PerVector = 16;
                constexpr int shift =
#if defined(USE_SSE2)
                    7;
#else
                    6;
#endif

                const __m512i zero = _mm512_setzero_si512();
                const __m512i one = _mm512_set1_epi16(127 * 2);
                const Color perspectives[2] = { sideToMove, ~sideToMove };

                const auto biasvec = reinterpret_cast<const __m256i*>(biases);
#if defined(USE_NNUE_VNNI)
                // Stockfishと同じ方針で、VNNIの高レイテンシなdot productを
                // 複数の依存チェーンに分け、最後にmergeする。
                __m256i out_acc0 = _mm256_load_si256(biasvec);
                __m256i out_acc1 = _mm256_setzero_si256();
                __m256i out_acc2 = _mm256_setzero_si256();
#else
                __m256i acc = _mm256_load_si256(biasvec);
#endif
                alignas(CacheLineSize) u32 input32[kInput32PerVector];

                for (IndexType p = 0; p < 2; ++p) {
                        const auto perspective = perspectives[p];
                        const auto acc0 = reinterpret_cast<const __m512i*>(&accumulation[perspective][0][0]);
                        const auto acc1 = reinterpret_cast<const __m512i*>(&accumulation[perspective][0][HalfDimensions / 2]);

                        for (IndexType chunk = 0; chunk < kChunksPerPerspective; ++chunk) {
                                const __m512i sum0a =
                                    _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(acc0[chunk * 2 + 0], one), zero), shift);
                                const __m512i sum0b =
                                    _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(acc0[chunk * 2 + 1], one), zero), shift);
                                const __m512i sum1a = _mm512_min_epi16(acc1[chunk * 2 + 0], one);
                                const __m512i sum1b = _mm512_min_epi16(acc1[chunk * 2 + 1], one);
                                const __m512i pa = _mm512_mulhi_epi16(sum0a, sum1a);
                                const __m512i pb = _mm512_mulhi_epi16(sum0b, sum1b);
                                const __m512i transformed = _mm512_packus_epi16(pa, pb);

                                unsigned nnz = _mm512_cmpneq_epi32_mask(transformed, zero);
                                if (!nnz)
                                        continue;

                                _mm512_store_si512(reinterpret_cast<__m512i*>(input32), transformed);
                                const IndexType base = (p * kChunksPerPerspective + chunk) * kInput32PerVector;

#if defined(USE_NNUE_VNNI)
                                unsigned bits = nnz;
                                while (bits) {
                                        const IndexType bit0 = pop_lsb(bits);
                                        const IndexType i0 = base + bit0;
                                        const __m256i in0 = _mm256_set1_epi32(static_cast<int>(input32[bit0]));
                                        const auto col0 =
                                            reinterpret_cast<const __m256i*>(&weights[i0 * OutputDimensions * ChunkSize]);
                                        SIMD::m256_add_dpbusd_epi32(out_acc0, in0, col0[0]);

                                        if (!bits)
                                                break;
                                        const IndexType bit1 = pop_lsb(bits);
                                        const IndexType i1 = base + bit1;
                                        const __m256i in1 = _mm256_set1_epi32(static_cast<int>(input32[bit1]));
                                        const auto col1 =
                                            reinterpret_cast<const __m256i*>(&weights[i1 * OutputDimensions * ChunkSize]);
                                        SIMD::m256_add_dpbusd_epi32(out_acc1, in1, col1[0]);

                                        if (!bits)
                                                break;
                                        const IndexType bit2 = pop_lsb(bits);
                                        const IndexType i2 = base + bit2;
                                        const __m256i in2 = _mm256_set1_epi32(static_cast<int>(input32[bit2]));
                                        const auto col2 =
                                            reinterpret_cast<const __m256i*>(&weights[i2 * OutputDimensions * ChunkSize]);
                                        SIMD::m256_add_dpbusd_epi32(out_acc2, in2, col2[0]);
                                }
#else
                                for (IndexType half = 0; half < 2; ++half) {
                                        const unsigned lookup = (nnz >> (half * 8)) & 0xff;
                                        const auto& offsets = lookup_indices[lookup];
                                        const IndexType offset_base = half * 8;
                                        const IndexType count = POPCNT32(lookup);

                                        for (IndexType j = 0; j < count; ++j) {
                                                const IndexType bit = offset_base + offsets[j];
                                                const IndexType i = base + bit;
                                                const __m256i in = _mm256_set1_epi32(static_cast<int>(input32[bit]));
                                                const auto col =
                                                    reinterpret_cast<const __m256i*>(&weights[i * OutputDimensions * ChunkSize]);
                                                SIMD::m256_add_dpbusd_epi32(acc, in, col[0]);
                                        }
                                }
#endif
                        }
                }

#if defined(USE_NNUE_VNNI)
                const __m256i acc = _mm256_add_epi32(_mm256_add_epi32(out_acc0, out_acc1), out_acc2);
#endif
                _mm256_store_si256(reinterpret_cast<__m256i*>(output), acc);
                for (IndexType out = OutputDimensions; out < PaddedOutputDimensions; ++out)
                        output[out] = OutputType{};
        }
#endif

#endif // !STOCKFISH

#if STOCKFISH
    // Forward propagation
    // 順伝播。
    void propagate(const InputType*                        input,
                   OutputType*                             output,
                   [[maybe_unused]] const NNZInfo<InDims>& nnzInfo) const {

#if (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX) || (USE_NEON >= 8))
    #if defined(USE_AVX512)
        using invec_t  = __m512i;
        using outvec_t = __m512i;
        #define vec_add_32 _mm512_add_epi32
        #define vec_set_32 _mm512_set1_epi32
        #define vec_add_dpbusd_32 SIMD::m512_add_dpbusd_epi32
    #elif defined(USE_AVX2)
        using invec_t  = __m256i;
        using outvec_t = __m256i;
        #define vec_add_32 _mm256_add_epi32
        #define vec_set_32 _mm256_set1_epi32
        #define vec_add_dpbusd_32 SIMD::m256_add_dpbusd_epi32
    #elif defined(USE_SSSE3)
        using invec_t  = __m128i;
        using outvec_t = __m128i;
        #define vec_set_32 _mm_set1_epi32
        #define vec_add_dpbusd_32 SIMD::m128_add_dpbusd_epi32
    #elif defined(USE_NEON_DOTPROD)
        using invec_t  = int8x16_t;
        using outvec_t = int32x4_t;
        #define vec_set_32(a) vreinterpretq_s8_u32(vdupq_n_u32(a))
        #define vec_add_dpbusd_32 SIMD::dotprod_m128_add_dpbusd_epi32
    #elif defined(USE_NEON)
        using invec_t  = int8x16_t;
        using outvec_t = int32x4_t;
        #define vec_set_32(a) vreinterpretq_s8_u32(vdupq_n_u32(a))
        #define vec_add_dpbusd_32 SIMD::neon_m128_add_dpbusd_epi32
    #elif defined(USE_LASX)
        using invec_t  = __m256i;
        using outvec_t = __m256i;
        #define vec_add_32 __lasx_xvadd_w
        #define vec_set_32 __lasx_xvreplgr2vr_w
        #define vec_add_dpbusd_32 SIMD::lasx_m256_add_dpbusd_epi32
    #elif defined(USE_LSX)
        using invec_t  = __m128i;
        using outvec_t = __m128i;
        #define vec_add_32 __lsx_vadd_w
        #define vec_set_32 __lsx_vreplgr2vr_w
        #define vec_add_dpbusd_32 SIMD::lsx_m128_add_dpbusd_epi32
    #endif
    #if defined(USE_LASX)
        #define vec_load_32(a) __lasx_xvldrepl_w(reinterpret_cast<const void*>(a), 0)
    #elif defined(USE_LSX)
        #define vec_load_32(a) __lsx_vldrepl_w(reinterpret_cast<const void*>(a), 0)
    #else
        #define vec_load_32(a) vec_set_32(load_as<i32>(a))
    #endif
        constexpr IndexType OutputSimdWidth = sizeof(outvec_t) / sizeof(OutputType);
        constexpr IndexType NumAccums       = OutputDimensions / OutputSimdWidth;
        // If we're using high-latency dot product instructions, split the accumulators
        // into separate dependency chains and merge at the end
        // レイテンシーの高い内積命令では累積器の依存を分け、最後に統合する。
        constexpr IndexType NumRegs =
    #if (defined(USE_VNNI) && defined(USE_AVX512)) || defined(USE_NEON_DOTPROD)
          3 * NumAccums;
    #elif defined(USE_AVXVNNI)
          2 * NumAccums;
    #else
          NumAccums;
    #endif

        const outvec_t* biasvec = reinterpret_cast<const outvec_t*>(biases);
        outvec_t        acc[NumRegs];
        UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
            acc[k] = biasvec[k];

    #if defined(USE_AVXVNNI)
        UNROLLED_FOR (IndexType k = NumAccums; k < NumRegs; ++k)
            acc[k] = vec_set_32(0);
    #elif defined(USE_NEON_DOTPROD)
        UNROLLED_FOR (IndexType k = NumAccums; k < NumRegs; ++k)
            acc[k] = vdupq_n_s32(0);
    #endif

        // convince GCC to not do weird pointer arithmetic in the following loops
        // 以下のループでGCCが不必要なポインター演算を行わないようにする。
        const i8* weights_cp = weights;

    #if defined(USE_AVX512)
        const auto* start = nnzInfo.nnz;
        const auto* end   = nnzInfo.nnz + nnzInfo.count;

        for (IndexType k = NumAccums; k < NumRegs; ++k)
            acc[k] = vec_zero();
        #if defined(USE_VNNI)
        while (start < end - 2)
        {
            const isize   i0  = *start++;
            const isize   i1  = *start++;
            const isize   i2  = *start++;
            const invec_t in0 = vec_load_32(input + i0 * sizeof(i32));
            const invec_t in1 = vec_load_32(input + i1 * sizeof(i32));
            const invec_t in2 = vec_load_32(input + i2 * sizeof(i32));
            const auto    col0 =
              reinterpret_cast<const invec_t*>(&weights_cp[i0 * OutputDimensions * ChunkSize]);
            const auto col1 =
              reinterpret_cast<const invec_t*>(&weights_cp[i1 * OutputDimensions * ChunkSize]);
            const auto col2 =
              reinterpret_cast<const invec_t*>(&weights_cp[i2 * OutputDimensions * ChunkSize]);
            UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
            {
                vec_add_dpbusd_32(acc[k], in0, col0[k]);
                vec_add_dpbusd_32(acc[k + NumAccums], in1, col1[k]);
                vec_add_dpbusd_32(acc[k + 2 * NumAccums], in2, col2[k]);
            }
        }

        for (IndexType k = 0; k < NumAccums; ++k)
            acc[k] = vec_add_32(vec_add_32(acc[k], acc[k + NumAccums]), acc[k + 2 * NumAccums]);
        #endif

        while (start < end)
        {
            const isize   i  = *start++;
            const invec_t in = vec_load_32(input + i * sizeof(i32));
            const auto    col =
              reinterpret_cast<const invec_t*>(&weights_cp[i * OutputDimensions * ChunkSize]);
            UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
                vec_add_dpbusd_32(acc[k], in, col[k]);
        }
    #else
        static_assert(InputDimensions % 256 == 0);

        for (IndexType k = 0; k < InputDimensions / 256; ++k)
        {
            u64   bits = load_as<u64>(nnzInfo.bitset + k * 8);
            isize base = k * 64;

            auto* base_addr    = input + base * sizeof(i32);
            auto* weights_base = &weights_cp[base * OutputDimensions * ChunkSize];

        #if defined(USE_NEON_DOTPROD) && defined(__GNUC__) && !defined(__clang__)
            // GCC 15 pessimizes the following code on ARM64 by eliding the intermediate
            // computation of key pointers (base_addr, weights_base, col, input_addr), leading
            // to a lot of redundant indexing arithmetic in the while (bits) loop. The
            // optimization barriers force these pointers to be calculated and used.
            // GCC 15のARM64でポインター計算が省かれ、重複演算が増えるのを抑止する。
            #if __GNUC__ >= 15
                #define FIX_GCC15_MISOPTIMIZATION
            #endif
        #endif

        #ifdef FIX_GCC15_MISOPTIMIZATION
            asm("" : "+r"(base_addr), "+r"(weights_base));  // opt barrier
        #endif

        #if defined(USE_AVXVNNI)
            while (bits)
            {
                const isize   i0   = pop_lsb(bits);
                const invec_t in0  = vec_load_32(base_addr + i0 * sizeof(i32));
                const auto    col0 = reinterpret_cast<const invec_t*>(
                  &weights_base[i0 * OutputDimensions * ChunkSize]);

                if (!bits)
                {
                    for (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    break;
                }

                const isize   i1   = pop_lsb(bits);
                const invec_t in1  = vec_load_32(base_addr + i1 * sizeof(i32));
                const auto    col1 = reinterpret_cast<const invec_t*>(
                  &weights_base[i1 * OutputDimensions * ChunkSize]);

                UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
                {
                    vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    vec_add_dpbusd_32(acc[l + NumAccums], in1, col1[l]);
                }
            }
        #elif defined(USE_NEON_DOTPROD)
            while (bits)
            {
                const isize i0 = pop_lsb(bits);
                if (!bits)
                {
                    const invec_t in0  = vec_load_32(base_addr + i0 * sizeof(i32));
                    const auto    col0 = reinterpret_cast<const invec_t*>(
                      &weights_base[i0 * OutputDimensions * ChunkSize]);
                    UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    break;
                }

                const isize i1 = pop_lsb(bits);
                if (!bits)
                {
                    const invec_t in0  = vec_load_32(base_addr + i0 * sizeof(i32));
                    const invec_t in1  = vec_load_32(base_addr + i1 * sizeof(i32));
                    const auto    col0 = reinterpret_cast<const invec_t*>(
                      &weights_base[i0 * OutputDimensions * ChunkSize]);
                    const auto col1 = reinterpret_cast<const invec_t*>(
                      &weights_base[i1 * OutputDimensions * ChunkSize]);
                    UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
                    {
                        vec_add_dpbusd_32(acc[l], in0, col0[l]);
                        vec_add_dpbusd_32(acc[l + NumAccums], in1, col1[l]);
                    }
                    break;
                }

                const isize   i2   = pop_lsb(bits);
                const invec_t in0  = vec_load_32(base_addr + i0 * sizeof(i32));
                const invec_t in1  = vec_load_32(base_addr + i1 * sizeof(i32));
                const invec_t in2  = vec_load_32(base_addr + i2 * sizeof(i32));
                const auto    col0 = reinterpret_cast<const invec_t*>(
                  &weights_base[i0 * OutputDimensions * ChunkSize]);
                const auto col1 = reinterpret_cast<const invec_t*>(
                  &weights_base[i1 * OutputDimensions * ChunkSize]);
                const auto col2 = reinterpret_cast<const invec_t*>(
                  &weights_base[i2 * OutputDimensions * ChunkSize]);
                UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
                {
                    vec_add_dpbusd_32(acc[l], in0, col0[l]);
                    vec_add_dpbusd_32(acc[l + NumAccums], in1, col1[l]);
                    vec_add_dpbusd_32(acc[l + 2 * NumAccums], in2, col2[l]);
                }
            }
        #else
            while (bits)
            {
                isize       i          = pop_lsb(bits);
                const auto* input_addr = base_addr + i * sizeof(i32);
                auto        col =
                  reinterpret_cast<const invec_t*>(&weights_base[i * OutputDimensions * ChunkSize]);

            #ifdef FIX_GCC15_MISOPTIMIZATION
                asm("" : "+r"(col), "+r"(input_addr));
                #undef FIX_GCC15_MISOPTIMIZATION
            #endif

                const invec_t in = vec_load_32(input_addr);
                UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
                    vec_add_dpbusd_32(acc[l], in, col[l]);
            }
        #endif
        }

        #if defined(USE_AVXVNNI)
        UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
            acc[l] = vec_add_32(acc[l], acc[l + NumAccums]);
        #elif defined(USE_NEON_DOTPROD)
        UNROLLED_FOR (IndexType l = 0; l < NumAccums; ++l)
            acc[l] = vaddq_s32(vaddq_s32(acc[l], acc[l + NumAccums]), acc[l + 2 * NumAccums]);
        #endif
    #endif
        outvec_t* outptr = reinterpret_cast<outvec_t*>(output);
        UNROLLED_FOR (IndexType k = 0; k < NumAccums; ++k)
            outptr[k] = acc[k];

    #undef vec_set_32
    #undef vec_load_32
    #undef vec_add_dpbusd_32
    #ifdef vec_add_32
        #undef vec_add_32
    #endif
#elif defined(USE_SSE2) && !defined(__VSX__)
        // Both input bytes are at most 127, so packing a pair as a signed word
        // keeps it positive if either input is nonzero.
        // 入力はともに127以下なので、どちらかが非ゼロならパック後の符号付き値も正になる。
        static_assert(InputDimensions % 32 == 0);
        const __m128i zero = _mm_setzero_si128();
        __m128i       acc[OutputDimensions / 4];
        for (IndexType o = 0; o < OutputDimensions / 4; ++o)
            acc[o] = _mm_load_si128(reinterpret_cast<const __m128i*>(biases) + o);

        for (IndexType base = 0; base < InputDimensions; base += 32)
        {
            const auto* x     = reinterpret_cast<const __m128i*>(input + base);
            const auto  pairs = _mm_packs_epi16(_mm_load_si128(x), _mm_load_si128(x + 1));
            u64         bits  = u16(~_mm_movemask_epi8(_mm_cmpeq_epi8(pairs, zero)));
            while (bits)
            {
                const IndexType i    = base + 2 * pop_lsb(bits);
                const u32       pair = load_as<u16>(input + i);
                const auto      in   = _mm_set1_epi32((pair & 0xff) | ((pair & 0xff00) << 8));
                const auto* row = reinterpret_cast<const __m128i*>(&weights[i * OutputDimensions]);
                UNROLLED_FOR (IndexType o = 0; o < OutputDimensions / 8; ++o)
                {
                    const auto w     = _mm_load_si128(row + o);
                    const auto signs = _mm_cmpgt_epi8(zero, w);
                    acc[2 * o] =
                      _mm_add_epi32(acc[2 * o], _mm_madd_epi16(in, _mm_unpacklo_epi8(w, signs)));
                    acc[2 * o + 1] = _mm_add_epi32(acc[2 * o + 1],
                                                   _mm_madd_epi16(in, _mm_unpackhi_epi8(w, signs)));
                }
            }
        }
        for (IndexType o = 0; o < OutputDimensions / 4; ++o)
            _mm_store_si128(reinterpret_cast<__m128i*>(output) + o, acc[o]);
#elif defined(USE_RVV)
        // we don't support larger for now
        // 現状、これより大きいサイズはサポートしない。
        static_assert(OutputDimensions <= 128 * 8 / 32);

    #define RVV_SPARSE_PROPAGATE(m1, m2, m4) \
        do \
        { \
            usize          vl  = OutputDimensions; \
            vint32##m4##_t acc = __riscv_vle32_v_i32##m4(biases, vl); \
            IndexType      i   = 0; \
            for (; i + 2 <= nnzInfo.count; i += 2) \
            { \
                usize         idx0 = nnzInfo.nnz[i + 0]; \
                usize         idx1 = nnzInfo.nnz[i + 1]; \
                uint8_t       in0  = input[idx0]; \
                uint8_t       in1  = input[idx1]; \
                vint8##m1##_t w0   = __riscv_vle8_v_i8##m1(&weights[idx0 * OutputDimensions], vl); \
                vint8##m1##_t w1   = __riscv_vle8_v_i8##m1(&weights[idx1 * OutputDimensions], vl); \
                /* input is in [0:127], weights is in [-128:127], \
                 * so it's safe to accumulate into 16-bit twice */ \
                vint16##m2##_t prod = __riscv_vwmulsu(w0, in0, vl); \
                prod                = __riscv_vwmaccus(prod, in1, w1, vl); \
                acc                 = __riscv_vwadd_wv(acc, prod, vl); \
            } \
            if (i < nnzInfo.count) \
            { \
                usize          idx  = nnzInfo.nnz[i]; \
                uint8_t        in   = input[idx]; \
                vint8##m1##_t  w    = __riscv_vle8_v_i8##m1(&weights[idx * OutputDimensions], vl); \
                vint16##m2##_t prod = __riscv_vwmulsu(w, in, vl); \
                acc                 = __riscv_vwadd_wv(acc, prod, vl); \
            } \
            __riscv_vse32(output, acc, vl); \
        } while (0)

        // Select LMUL
        // LMULを選択する。
        const usize VL1 = __riscv_vsetvlmax_e32m1();
        if (VL1 >= OutputDimensions)
            RVV_SPARSE_PROPAGATE(mf4, mf2, m1);
        else if (VL1 * 2 >= OutputDimensions)
            RVV_SPARSE_PROPAGATE(mf2, m1, m2);
        else if (VL1 * 4 >= OutputDimensions)
            RVV_SPARSE_PROPAGATE(m1, m2, m4);
        else
            RVV_SPARSE_PROPAGATE(m2, m4, m8);

    #undef RVV_SPARSE_PROPAGATE
#else
        // Use dense implementation for the other architectures.
        // その他のアーキテクチャでは密な入力用の実装を使う。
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

#if defined(USE_SSSE3) || USE_NEON >= 8

#if defined(USE_AVX512)
        if constexpr (OutputDimensions % 16 == 0)
        {
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kNumRegs   = OutputDimensions / 16;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            find_nnz<kNumChunks>(input32, nnz, count);

            constexpr IndexType kNumAccums = kNumRegs;
#if defined(USE_NNUE_VNNI)
            constexpr IndexType kActualNumRegs = 3 * kNumAccums;
#else
            constexpr IndexType kActualNumRegs = kNumAccums;
#endif

            const __m512i* biasvec = reinterpret_cast<const __m512i*>(biases);
            __m512i        acc[kActualNumRegs];

            for (IndexType k = 0; k < kNumAccums; ++k)
                acc[k] = biasvec[k];
#if defined(USE_NNUE_VNNI)
            for (IndexType k = kNumAccums; k < kActualNumRegs; ++k)
                acc[k] = _mm512_setzero_si512();
#endif

#if defined(USE_NNUE_VNNI)
            IndexType j = 0;
            for (; j + 2 < count; j += 3)
            {
                const auto i0 = nnz[j + 0];
                const auto i1 = nnz[j + 1];
                const auto i2 = nnz[j + 2];
                const __m512i in0 = _mm512_set1_epi32(input32[i0]);
                const __m512i in1 = _mm512_set1_epi32(input32[i1]);
                const __m512i in2 = _mm512_set1_epi32(input32[i2]);
                const auto col0 =
                    reinterpret_cast<const __m512i*>(&weights[i0 * OutputDimensions * ChunkSize]);
                const auto col1 =
                    reinterpret_cast<const __m512i*>(&weights[i1 * OutputDimensions * ChunkSize]);
                const auto col2 =
                    reinterpret_cast<const __m512i*>(&weights[i2 * OutputDimensions * ChunkSize]);

                for (IndexType k = 0; k < kNumAccums; ++k) {
                    SIMD::m512_add_dpbusd_epi32(acc[k], in0, col0[k]);
                    SIMD::m512_add_dpbusd_epi32(acc[k + kNumAccums], in1, col1[k]);
                    SIMD::m512_add_dpbusd_epi32(acc[k + 2 * kNumAccums], in2, col2[k]);
                }
            }

            for (IndexType k = 0; k < kNumAccums; ++k)
                acc[k] = _mm512_add_epi32(_mm512_add_epi32(acc[k], acc[k + kNumAccums]), acc[k + 2 * kNumAccums]);

            for (; j < count; ++j)
#else
            for (IndexType j = 0; j < count; ++j)
#endif
            {
                const auto    i  = nnz[j];
                const __m512i in = _mm512_set1_epi32(input32[i]);
                const auto    col =
                    reinterpret_cast<const __m512i*>(&weights[i * OutputDimensions * ChunkSize]);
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
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kNumRegs   = OutputDimensions / 8;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            find_nnz<kNumChunks>(input32, nnz, count);

            constexpr IndexType kNumAccums = kNumRegs;
#if defined(USE_AVXVNNI)
            constexpr IndexType kActualNumRegs = 2 * kNumAccums;
#else
            constexpr IndexType kActualNumRegs = kNumAccums;
#endif

            const __m256i* biasvec = reinterpret_cast<const __m256i*>(biases);
            __m256i        acc[kActualNumRegs];

            for (IndexType k = 0; k < kNumAccums; ++k)
                acc[k] = biasvec[k];
#if defined(USE_AVXVNNI)
            for (IndexType k = kNumAccums; k < kActualNumRegs; ++k)
                acc[k] = _mm256_setzero_si256();
#endif

#if defined(USE_AVXVNNI)
            IndexType j = 0;
            for (; j + 1 < count; j += 2)
            {
                const auto i0 = nnz[j + 0];
                const auto i1 = nnz[j + 1];
                const __m256i in0 = _mm256_set1_epi32(input32[i0]);
                const __m256i in1 = _mm256_set1_epi32(input32[i1]);
                const auto col0 =
                    reinterpret_cast<const __m256i*>(&weights[i0 * OutputDimensions * ChunkSize]);
                const auto col1 =
                    reinterpret_cast<const __m256i*>(&weights[i1 * OutputDimensions * ChunkSize]);

                for (IndexType k = 0; k < kNumAccums; ++k) {
                    SIMD::m256_add_dpbusd_epi32(acc[k], in0, col0[k]);
                    SIMD::m256_add_dpbusd_epi32(acc[k + kNumAccums], in1, col1[k]);
                }
            }

            for (IndexType k = 0; k < kNumAccums; ++k)
                acc[k] = _mm256_add_epi32(acc[k], acc[k + kNumAccums]);

            for (; j < count; ++j)
#else
            for (IndexType j = 0; j < count; ++j)
#endif
            {
                const auto    i  = nnz[j];
                const __m256i in = _mm256_set1_epi32(input32[i]);
                const auto    col =
                    reinterpret_cast<const __m256i*>(&weights[i * OutputDimensions * ChunkSize]);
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
            sparse_affine_transform_ssse3<InputDimensions, OutputDimensions, ChunkSize>(
              input, output, weights, biases);
        }
        else
#endif

#if defined(USE_NEON_DOTPROD)
        if constexpr (OutputDimensions % (sizeof(int32x4_t) / sizeof(OutputType)) == 0)
        {
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kOutputSimdWidth = sizeof(int32x4_t) / sizeof(OutputType);
            constexpr IndexType kNumRegs   = OutputDimensions / kOutputSimdWidth;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            find_nnz<kNumChunks>(input32, nnz, count);

            const int32x4_t* biasvec = reinterpret_cast<const int32x4_t*>(biases);
            int32x4_t        acc[kNumRegs];

            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            for (IndexType j = 0; j < count; ++j)
            {
                const auto      i  = nnz[j];
                const int8x16_t in = vreinterpretq_s8_u32(vdupq_n_u32(input32[i]));
                const auto     col =
                reinterpret_cast<const int8x16_t*>(&weights[i * OutputDimensions * ChunkSize]);
                for (IndexType k = 0; k < kNumRegs; ++k)
                    SIMD::dotprod_m128_add_dpbusd_epi32(acc[k], in, col[k]);
            }

            int32x4_t* outptr = reinterpret_cast<int32x4_t*>(output);

            for (IndexType k = 0; k < kNumRegs; ++k)
                outptr[k] = acc[k];
        }
        else
#endif

#if defined(USE_NEON) && !defined(USE_NEON_DOTPROD)
        if constexpr (OutputDimensions % (sizeof(int32x4_t) / sizeof(OutputType)) == 0)
        {
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kOutputSimdWidth = sizeof(int32x4_t) / sizeof(OutputType);
            constexpr IndexType kNumRegs   = OutputDimensions / kOutputSimdWidth;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            find_nnz<kNumChunks>(input32, nnz, count);

            const int32x4_t* biasvec = reinterpret_cast<const int32x4_t*>(biases);
            int32x4_t        acc[kNumRegs];

            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            for (IndexType j = 0; j < count; ++j)
            {
                const auto      i  = nnz[j];
                const int8x16_t in = vreinterpretq_s8_u32(vdupq_n_u32(input32[i]));
                const auto     col =
                reinterpret_cast<const int8x16_t*>(&weights[i * OutputDimensions * ChunkSize]);
                for (IndexType k = 0; k < kNumRegs; ++k)
                    SIMD::neon_m128_add_dpbusd_epi32(acc[k], in, col[k]);
            }

            int32x4_t* outptr = reinterpret_cast<int32x4_t*>(output);

            for (IndexType k = 0; k < kNumRegs; ++k)
                outptr[k] = acc[k];
        }
        else
#endif
            affine_transform_unaligned<InputDimensions, PaddedInputDimensions, OutputDimensions>(
              output, weights, biases, input);


#else
        // Use dense implementation for the other architectures.
        // その他のアーキテクチャでは密な行列向けの実装を使う。
        affine_transform_unaligned<InputDimensions, PaddedInputDimensions, OutputDimensions>(
          output, weights, biases, input);
#endif
        }

#endif // STOCKFISH

   private:
        using BiasType   = OutputType;
        using WeightType = i8;

        alignas(CacheLineSize) BiasType biases[OutputDimensions];
        alignas(CacheLineSize) WeightType weights[OutputDimensions * PaddedInputDimensions];
};

#else
#if !STOCKFISH
// 従来NNUEでは前段レイヤーを所有するため、現行Stockfishの明示次元型とはAPIが異なる。
// SFNNの明示次元型とは分岐を分け、従来の再帰型APIとバッファ配置を維持する。

// AffineTransform layer that takes block-sparse input
// ブロック疎な入力を受け取るアフィン変換層
template <typename PreviousLayer, IndexType OutDims>
class AffineTransformSparseInput {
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

#if defined(USE_SSSE3) || USE_NEON >= 8
    static constexpr IndexType ChunkSize = 4;
#else
    static constexpr IndexType ChunkSize = 1;
#endif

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
		return "AffineTransformSparseInput[" + std::to_string(OutputDimensions) + "<-" + std::to_string(InputDimensions) + "](" +
		       PreviousLayer::GetStructureString() + ")";
	}

	static constexpr IndexType get_weight_index_scrambled(IndexType i) {
        return (i / ChunkSize) % (PaddedInputDimensions / ChunkSize) * OutputDimensions * ChunkSize
             + i / PaddedInputDimensions * ChunkSize + i % ChunkSize;
    }

    // 旧NNUEも、対応SIMDかつ出力が4の倍数の場合だけ並べ替える。
    static constexpr IndexType get_weight_index(IndexType i) {
#if defined(USE_SSSE3) || USE_NEON >= 8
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
		const auto output = reinterpret_cast<OutputType*>(buffer);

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

#if defined(USE_SSSE3) || USE_NEON >= 8

#if defined(USE_AVX512)
        if constexpr (OutputDimensions % 16 == 0)
        {
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kNumRegs   = OutputDimensions / 16;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            // Find indices of nonzero 32-bit blocks
            find_nnz<kNumChunks>(input32, nnz, count);

            const __m512i* biasvec = reinterpret_cast<const __m512i*>(biases);
            __m512i        acc[kNumRegs];

            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            for (IndexType j = 0; j < count; ++j)
            {
                const auto    i  = nnz[j];
                const __m512i in = _mm512_set1_epi32(input32[i]);
                const auto    col =
                reinterpret_cast<const __m512i*>(&weights[i * OutputDimensions * ChunkSize]);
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
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kNumRegs   = OutputDimensions / 8;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            // Find indices of nonzero 32-bit blocks
            find_nnz<kNumChunks>(input32, nnz, count);

            const __m256i* biasvec = reinterpret_cast<const __m256i*>(biases);
            __m256i        acc[kNumRegs];

            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            for (IndexType j = 0; j < count; ++j)
            {
                const auto    i  = nnz[j];
                const __m256i in = _mm256_set1_epi32(input32[i]);
                const auto    col =
                reinterpret_cast<const __m256i*>(&weights[i * OutputDimensions * ChunkSize]);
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
            sparse_affine_transform_ssse3<InputDimensions, OutputDimensions, ChunkSize>(
              input, output, weights, biases);
        }
        else
#endif

#if defined(USE_NEON_DOTPROD)
        if constexpr (OutputDimensions % (sizeof(int32x4_t) / sizeof(OutputType)) == 0)
        {
            constexpr IndexType kNumChunks = ceil_to_multiple<IndexType>(InputDimensions, 8) / ChunkSize;
            constexpr IndexType kOutputSimdWidth = sizeof(int32x4_t) / sizeof(OutputType);
            constexpr IndexType kNumRegs   = OutputDimensions / kOutputSimdWidth;
            u16       nnz[kNumChunks];
            IndexType           count;

            const auto input32 = reinterpret_cast<const i32*>(input);

            // Find indices of nonzero 32-bit blocks
            find_nnz<kNumChunks>(input32, nnz, count);

            const int32x4_t* biasvec = reinterpret_cast<const int32x4_t*>(biases);
            int32x4_t        acc[kNumRegs];

            for (IndexType k = 0; k < kNumRegs; ++k)
                acc[k] = biasvec[k];

            for (IndexType j = 0; j < count; ++j)
            {
                const auto      i  = nnz[j];
                const int8x16_t in = vreinterpretq_s8_u32(vdupq_n_u32(input32[i]));
                const auto     col =
                reinterpret_cast<const int8x16_t*>(&weights[i * OutputDimensions * ChunkSize]);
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


#else
        // Use dense implementation for the other architectures.
        // その他のアーキテクチャでは密な行列向けの実装を使う。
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

#endif  // ifndef NNUE_LAYERS_AFFINE_TRANSFORM_SPARSE_INPUT_H_INCLUDED
