// Definition of layer SqrClippedReLU of NNUE evaluation function
// NNUE評価関数の層SqrClippedReLUの定義

#if STOCKFISH
// Definition of layer ClippedReLU of NNUE evaluation function
// Stockfish原文の層名はClippedReLUだが、このファイルはSqrClippedReLUを定義する。
#endif
#ifndef NNUE_LAYERS_SQR_CLIPPED_RELU_H_INCLUDED
#define NNUE_LAYERS_SQR_CLIPPED_RELU_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <iosfwd>

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include "../nnue_common.h"
#if STOCKFISH
#include "../simd.h"
#endif

namespace YaneuraOu::Eval::NNUE::Layers {

// SqrClippedReLUレイヤー。
// StockfishはWeightScaleBitsLocalをテンプレート引数で指定できるが、
// やねうら王では共通のWeightScaleBitsを使う。
#if STOCKFISH
template<IndexType InDims, int WeightScaleBitsLocal = WeightScaleBits>
#else
template<IndexType InDims>
#endif
class SqrClippedReLU {
   public:
    // Input/output type
    // 入出力の型
    using InputType  = i32;
    using OutputType = u8;

    // Number of input/output dimensions
    // 入出力の次元数
    static constexpr IndexType InputDimensions  = InDims;
    static constexpr IndexType OutputDimensions = InputDimensions;
    static constexpr IndexType PaddedOutputDimensions =
      ceil_to_multiple<IndexType>(OutputDimensions, 32);

    using OutputBuffer = OutputType[PaddedOutputDimensions];

    // Hash value embedded in the evaluation file
    // 評価関数ファイルに埋め込むハッシュ値
    static constexpr u32 get_hash_value(u32 prevHash) {
        u32 hashValue = 0x538D24C7u;
        hashValue += prevHash;
#if STOCKFISH
        // TODO: consider including WeightScaleBitsLocal in the hash value.
        // For now omitted on purpose because not written by trainer (yet)
        // WeightScaleBitsLocalをハッシュに含めることを検討する。
        // 現時点では学習器が書き出していないため、意図的に含めていない。
#endif
        return hashValue;
    }

    // Read network parameters
    // パラメータを読み込む。この層には読み込む値がない。
    bool read_parameters(std::istream&) { return true; }

    // Write network parameters
    // パラメータを書き込む。この層には書き出す値がない。
    bool write_parameters(std::ostream&) const { return true; }

#if STOCKFISH
    usize get_content_hash() const {
        usize h = 0;
        hash_combine(h, get_hash_value(0));
        return h;
    }
#endif

#if STOCKFISH
#if defined(USE_PAIR_ACTIVATIONS)
    // Produce the squared and linear clipped activations together, sharing the input loads and
    // the initial signed 32-to-16-bit saturating narrowing. No shuffle is needed to fix up the
    // pack lane order because the next layer's weights were already reverse pre-permuted to match
    // by AffineTransform::get_weight_index_scrambled().
    // 二乗と線形の活性化で読み込みと32bitから16bitへの飽和変換を共有する。
    // 次の層の重みは逆順列を適用済みなので、パック後のシャッフルは不要。
    void propagate_pair(const InputType* input, OutputType* squared, OutputType* clipped) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        static_assert(InputDimensions % 32 == 0,
                      "propagate_pair() needs a tail path if L2/L3 change to multiple of 16");

        constexpr IndexType NumChunks       = InputDimensions / 32;
        constexpr int       SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_AVX512)
        const auto in      = reinterpret_cast<const __m512i*>(input);
        auto       sqrOut  = reinterpret_cast<__m256i*>(squared);
        auto       clipOut = reinterpret_cast<__m256i*>(clipped);

        const __m512i zero = _mm512_setzero_si512();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m512i words = _mm512_packs_epi32(_mm512_load_si512(&in[i * 2 + 0]),
                                                     _mm512_load_si512(&in[i * 2 + 1]));
            const __m512i sqrWords =
              _mm512_srli_epi16(_mm512_mulhi_epi16(words, words), SimdShiftAmount);
            _mm256_store_si256(&sqrOut[i], _mm512_cvtsepi16_epi8(sqrWords));

            const __m512i clipWords =
              _mm512_srli_epi16(_mm512_max_epi16(words, zero), WeightScaleBitsLocal);
            _mm256_store_si256(&clipOut[i], _mm512_cvtsepi16_epi8(clipWords));
        }

    #elif defined(USE_AVX2)
        const auto in      = reinterpret_cast<const __m256i*>(input);
        auto       sqrOut  = reinterpret_cast<__m256i*>(squared);
        auto       clipOut = reinterpret_cast<__m256i*>(clipped);

        const __m256i zero = _mm256_setzero_si256();

        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i words0 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 0]),
                                                      _mm256_load_si256(&in[i * 4 + 1]));
            const __m256i words1 = _mm256_packs_epi32(_mm256_load_si256(&in[i * 4 + 2]),
                                                      _mm256_load_si256(&in[i * 4 + 3]));

            const __m256i sqr0 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words0, words0), SimdShiftAmount);
            const __m256i sqr1 =
              _mm256_srli_epi16(_mm256_mulhi_epi16(words1, words1), SimdShiftAmount);
            const __m256i sqrPacked = _mm256_packs_epi16(sqr0, sqr1);
            _mm256_store_si256(&sqrOut[i], sqrPacked);

            const __m256i clip0 =
              _mm256_srli_epi16(_mm256_max_epi16(words0, zero), WeightScaleBitsLocal);
            const __m256i clip1 =
              _mm256_srli_epi16(_mm256_max_epi16(words1, zero), WeightScaleBitsLocal);
            const __m256i clipPacked = _mm256_packs_epi16(clip0, clip1);
            _mm256_store_si256(&clipOut[i], clipPacked);
        }
    #else
        #error "propagate_pair() requires AVX2 or AVX512"
    #endif
    }
#endif

#if !defined(USE_PAIR_ACTIVATIONS)
    // Forward propagation
    // 順伝播。
    void propagate(const InputType* input, OutputType* output) const {
        static_assert(WeightScaleBitsLocal >= 5 && WeightScaleBitsLocal <= 8,
                      "SqrClippedReLU only support WeightScaleBitsLocal between 5 and 8");
        // After squaring we need to shift by WeightScaleBitsLocal * 2 + 7
        // MulHi strips the lower 16 bits (i.e. shift by 16) so we need to shift out the remaining.
        // 二乗後はWeightScaleBitsLocal * 2 + 7だけ右へずらす。
        // MulHiで下位16bitが除かれるので、残りの分だけ右へずらす。
        [[maybe_unused]] constexpr int SimdShiftAmount = WeightScaleBitsLocal * 2 + 7 - 16;

    #if defined(USE_SSE2)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const __m128i*>(input);
        const auto          out       = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            __m128i words0 =
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 0]), _mm_load_si128(&in[i * 4 + 1]));
            __m128i words1 =
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 2]), _mm_load_si128(&in[i * 4 + 3]));

            words0 = _mm_srli_epi16(_mm_mulhi_epi16(words0, words0), SimdShiftAmount);
            words1 = _mm_srli_epi16(_mm_mulhi_epi16(words1, words1), SimdShiftAmount);

            _mm_store_si128(&out[i], _mm_packs_epi16(words0, words1));
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_LASX)
        constexpr IndexType NumChunks = InputDimensions / 32;
        const auto          in        = reinterpret_cast<const __m256i*>(input);
        const auto          out       = reinterpret_cast<__m256i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i words0 = __lasx_xvssrani_h_w(in[i * 4 + 1], in[i * 4 + 0], 0);
            const __m256i words1 = __lasx_xvssrani_h_w(in[i * 4 + 3], in[i * 4 + 2], 0);
            const __m256i sqr0   = __lasx_xvmuh_h(words0, words0);
            const __m256i sqr1   = __lasx_xvmuh_h(words1, words1);
            const __m256i packed = __lasx_xvssrlni_b_h(sqr1, sqr0, SimdShiftAmount);
            __lasx_xvst(packed, out + i, 0);
        }
        constexpr IndexType Start = NumChunks * 32;

    #elif defined(USE_LSX)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const __m128i*>(input);
        const auto          out       = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m128i words0 = __lsx_vssrani_h_w(in[i * 4 + 1], in[i * 4 + 0], 0);
            const __m128i words1 = __lsx_vssrani_h_w(in[i * 4 + 3], in[i * 4 + 2], 0);
            const __m128i sqr0   = __lsx_vmuh_h(words0, words0);
            const __m128i sqr1   = __lsx_vmuh_h(words1, words1);
            out[i]               = __lsx_vssrlni_b_h(sqr1, sqr0, SimdShiftAmount);
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_NEON)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const int32x4_t*>(input);
        const auto          out       = reinterpret_cast<int8x16_t*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const int16x8_t words0 =
              vcombine_s16(vqmovn_s32(in[i * 4 + 0]), vqmovn_s32(in[i * 4 + 1]));
            const int16x8_t words1 =
              vcombine_s16(vqmovn_s32(in[i * 4 + 2]), vqmovn_s32(in[i * 4 + 3]));
            // Neon needs to shift by one more since the used simd instruction does
            // `Saturating Doubling Multiply High` (doubling before shift by 16).
            // NEONの命令は積を2倍にしてから上位を取るため、さらに1bit右へずらす。
            const int16x8_t r0 = vshrq_n_s16(vqdmulhq_s16(words0, words0), SimdShiftAmount + 1);
            const int16x8_t r1 = vshrq_n_s16(vqdmulhq_s16(words1, words1), SimdShiftAmount + 1);

            out[i] = vcombine_s8(vqmovn_s16(r0), vqmovn_s16(r1));
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_RVV)

        for (usize j = 0; j < InputDimensions;)
        {
            usize      vl = __riscv_vsetvl_e32m4(InputDimensions - j);
            vint32m4_t in = __riscv_vle32_v_i32m4(&input[j], vl);

            vint16m2_t words   = __riscv_vnclip_wx_i16m2(in, 0, __RISCV_VXRM_RDN, vl);
            vint16m2_t sqr     = __riscv_vmulh_vv_i16m2(words, words, vl);
            vint8m1_t narrowed = __riscv_vnclip_wx_i8m1(sqr, SimdShiftAmount, __RISCV_VXRM_RDN, vl);

            __riscv_vse8_v_u8m1(&output[j], __riscv_vreinterpret_v_i8m1_u8m1(narrowed), vl);
            j += vl;
        }
        constexpr IndexType Start = InputDimensions;

    #else
        constexpr IndexType Start = 0;
    #endif

        for (IndexType i = Start; i < InputDimensions; ++i)
        {
            output[i] = static_cast<OutputType>(
              // Really should be /127 but we need to make it fast so we right-shift
              // by an extra 7 bits instead. Needs to be accounted for in the trainer.
              // 本来は127で割るが、速度のため7bit右シフトする。学習器側で考慮する。
              std::min(127ll,
                       ((long long) (input[i]) * input[i]) >> (2 * WeightScaleBitsLocal + 7)));
        }
    }
#endif
#else
		// Forward propagation
		// 順伝播
		void propagate(const InputType* input, OutputType* output) const {

#if defined(USE_SSE2)
			constexpr IndexType NumChunks = InputDimensions / 16;
			static_assert(WeightScaleBits == 6);

			const auto in = reinterpret_cast<const __m128i*>(input);
			const auto out = reinterpret_cast<__m128i*>(output);
			for (IndexType i = 0; i < NumChunks; ++i)
			{
				__m128i words0 =
					_mm_packs_epi32(_mm_load_si128(&in[i * 4 + 0]), _mm_load_si128(&in[i * 4 + 1]));
				__m128i words1 =
					_mm_packs_epi32(_mm_load_si128(&in[i * 4 + 2]), _mm_load_si128(&in[i * 4 + 3]));

				// We shift by WeightScaleBits * 2 = 12 and divide by 128
				// which is an additional shift-right of 7, meaning 19 in total.
				// MulHi strips the lower 16 bits so we need to shift out 3 more to match.
				// 合計19bit右へずらす。MulHiで下位16bitが除かれるため、さらに3bit右へずらす。
				words0 = _mm_srli_epi16(_mm_mulhi_epi16(words0, words0), 3);
				words1 = _mm_srli_epi16(_mm_mulhi_epi16(words1, words1), 3);

				_mm_store_si128(&out[i], _mm_packs_epi16(words0, words1));
			}
			constexpr IndexType Start = NumChunks * 16;
#else
			constexpr IndexType Start = 0;
#endif

			for (IndexType i = Start; i < InputDimensions; ++i) {
				output[i] = static_cast<OutputType>(
					std::min(127ll, ((long long)(input[i]) * input[i]) >> (2 * WeightScaleBits + 7)));
			}
			if constexpr (PaddedOutputDimensions > OutputDimensions) {
				std::fill(output + OutputDimensions, output + PaddedOutputDimensions, OutputType{0});
			}
		}

		// SqrClippedReLUとClippedReLUをまとめて計算する。
		// 入力の先頭InputDimensions要素について、sqrとclipの両方の出力を作る。
		// SFNNでは、これらを順に連結して後段への入力にする。
		// Stockfishの現行実装とは出力配置が異なるため、連結配置と重なりを許す書き込み順を維持する。
		void propagate_pair(const InputType* input, OutputType* sqrOut, OutputType* clipOut) const {
			static_assert(WeightScaleBits == 6);
			[[maybe_unused]] constexpr int SimdShiftAmount = 2 * WeightScaleBits + 7 - 16;

#if defined(USE_AVX512)
			if constexpr (InputDimensions == 16)
			{
				const __m512i x = _mm512_load_si512(reinterpret_cast<const __m512i*>(input));
				const __m256i w = _mm512_cvtsepi32_epi16(x);

				const __m256i sq = _mm256_srli_epi16(_mm256_mulhi_epi16(w, w), SimdShiftAmount);
				_mm_storeu_si128(reinterpret_cast<__m128i*>(sqrOut), _mm256_cvtsepi16_epi8(sq));

				const __m256i cl = _mm256_srli_epi16(
					_mm256_max_epi16(w, _mm256_setzero_si256()), WeightScaleBits);
				_mm_storeu_si128(reinterpret_cast<__m128i*>(clipOut), _mm256_cvtsepi16_epi8(cl));
				return;
			}
#endif
#if defined(USE_AVX2)
			if constexpr (InputDimensions == 16)
			{
				const auto in = reinterpret_cast<const __m256i*>(input);
				__m256i w = _mm256_packs_epi32(_mm256_load_si256(&in[0]), _mm256_load_si256(&in[1]));
				w         = _mm256_permute4x64_epi64(w, 0b11011000);

				const __m256i sq = _mm256_srli_epi16(_mm256_mulhi_epi16(w, w), SimdShiftAmount);
				_mm_storeu_si128(reinterpret_cast<__m128i*>(sqrOut),
				                 _mm_packs_epi16(_mm256_castsi256_si128(sq),
				                                 _mm256_extracti128_si256(sq, 1)));

				const __m256i cl = _mm256_srli_epi16(
					_mm256_max_epi16(w, _mm256_setzero_si256()), WeightScaleBits);
				_mm_storeu_si128(reinterpret_cast<__m128i*>(clipOut),
				                 _mm_packs_epi16(_mm256_castsi256_si128(cl),
				                                 _mm256_extracti128_si256(cl, 1)));
				return;
			}
#endif
#if defined(USE_SSE2)
			if constexpr (InputDimensions % 8 == 0)
			{
				constexpr IndexType NumChunks = InputDimensions / 8;
				const auto in = reinterpret_cast<const __m128i*>(input);

				// 出力領域は重なりうるので、sqr側をすべて書いてからclip側を書く。
				for (IndexType i = 0; i < NumChunks; ++i)
				{
					const __m128i w = _mm_packs_epi32(_mm_load_si128(&in[i * 2 + 0]),
					                                  _mm_load_si128(&in[i * 2 + 1]));
					const __m128i sq = _mm_srli_epi16(_mm_mulhi_epi16(w, w), SimdShiftAmount);
					_mm_storel_epi64(reinterpret_cast<__m128i*>(sqrOut + i * 8),
					                 _mm_packs_epi16(sq, sq));
				}
				for (IndexType i = 0; i < NumChunks; ++i)
				{
					const __m128i w = _mm_packs_epi32(_mm_load_si128(&in[i * 2 + 0]),
					                                  _mm_load_si128(&in[i * 2 + 1]));
					const __m128i cl = _mm_srli_epi16(_mm_max_epi16(w, _mm_setzero_si128()),
					                                  WeightScaleBits);
					_mm_storel_epi64(reinterpret_cast<__m128i*>(clipOut + i * 8),
					                 _mm_packs_epi16(cl, cl));
				}
				return;
			}
#endif
			for (IndexType i = 0; i < InputDimensions; ++i)
				sqrOut[i] = static_cast<OutputType>(
					std::min(127ll, ((long long)(input[i]) * input[i]) >> (2 * WeightScaleBits + 7)));
			for (IndexType i = 0; i < InputDimensions; ++i)
				clipOut[i] = static_cast<OutputType>(
					std::clamp(input[i] >> WeightScaleBits, 0, 127));
		}

#endif // STOCKFISH

	};

} // namespace YaneuraOu::Eval::NNUE::Layers

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // NNUE_LAYERS_SQR_CLIPPED_RELU_H_INCLUDED
