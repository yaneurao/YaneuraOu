// Definition of layer ClippedReLU of NNUE evaluation function
// NNUE評価関数の層ClippedReLUの定義

#ifndef NNUE_LAYERS_CLIPPED_RELU_H_INCLUDED
#define NNUE_LAYERS_CLIPPED_RELU_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <iosfwd>

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#if !STOCKFISH
#include <string>
#include <type_traits>
#endif
#include "../nnue_common.h"

namespace YaneuraOu::Eval::NNUE::Layers {

#if !STOCKFISH
// 旧NNUEとSFNNで共通のClippedReLU計算本体。
// SIMD幅の選択・出力順序・末尾のゼロ埋めは従来の両実装と同じ。
template<IndexType InputDimensions>
static inline void clipped_relu(const i32* input, u8* output) {
  using OutputType = u8;
  constexpr IndexType OutputDimensions = InputDimensions;
  constexpr IndexType PaddedOutputDimensions = ceil_to_multiple<IndexType>(OutputDimensions, 32);
  // 端数が生じないように、適切なSIMD幅を選択する。

  #if defined(USE_AVX512)
    if constexpr (InputDimensions % 64 == 0)
    {
      constexpr IndexType NumChunks = InputDimensions / 64;
      const __m512i Zero = _mm512_setzero_si512();
      const __m512i Offsets = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
      const auto in = reinterpret_cast<const __m512i*>(input);
      const auto out = reinterpret_cast<__m512i*>(output);
      for (IndexType i = 0; i < NumChunks; ++i) {
        const __m512i words0 = _mm512_srai_epi16(_mm512_packs_epi32(
              _mm512_load_si512(&in[i * 4 + 0]),
              _mm512_load_si512(&in[i * 4 + 1])), WeightScaleBits);
        const __m512i words1 = _mm512_srai_epi16(_mm512_packs_epi32(
              _mm512_load_si512(&in[i * 4 + 2]),
              _mm512_load_si512(&in[i * 4 + 3])), WeightScaleBits);
          _mm512_store_si512(&out[i], _mm512_permutexvar_epi32(Offsets, _mm512_max_epi8(
            _mm512_packs_epi16(words0, words1), Zero)));
      }
    }
    else

  #endif

  #if defined(USE_AVX2)
    if constexpr (InputDimensions % 32 == 0)
    {
      constexpr IndexType NumChunks = InputDimensions / 32;
      const __m256i Zero = _mm256_setzero_si256();
      const __m256i Offsets = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
      const auto in = reinterpret_cast<const __m256i*>(input);
      const auto out = reinterpret_cast<__m256i*>(output);
      for (IndexType i = 0; i < NumChunks; ++i) {
        const __m256i words0 = _mm256_srai_epi16(_mm256_packs_epi32(
              _mm256_load_si256(&in[i * 4 + 0]),
              _mm256_load_si256(&in[i * 4 + 1])), WeightScaleBits);
        const __m256i words1 = _mm256_srai_epi16(_mm256_packs_epi32(
              _mm256_load_si256(&in[i * 4 + 2]),
              _mm256_load_si256(&in[i * 4 + 3])), WeightScaleBits);
          _mm256_store_si256(&out[i], _mm256_permutevar8x32_epi32(_mm256_max_epi8(
            _mm256_packs_epi16(words0, words1), Zero), Offsets));
      }
    }
    else

  #endif

  #if defined(USE_SSE2)
    if constexpr (InputDimensions % 16 == 0)
    {
      constexpr IndexType NumChunks = InputDimensions / 16;

  #ifdef USE_SSE41
      const __m128i Zero = _mm_setzero_si128();
  #else
      const __m128i k0x80s = _mm_set1_epi8(-128);
  #endif
      const auto in = reinterpret_cast<const __m128i*>(input);
      const auto out = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i) {
          const __m128i words0 = _mm_srai_epi16(_mm_packs_epi32(
              _mm_load_si128(&in[i * 4 + 0]),
              _mm_load_si128(&in[i * 4 + 1])), WeightScaleBits);
          const __m128i words1 = _mm_srai_epi16(_mm_packs_epi32(
              _mm_load_si128(&in[i * 4 + 2]),
              _mm_load_si128(&in[i * 4 + 3])), WeightScaleBits);
          const __m128i packedbytes = _mm_packs_epi16(words0, words1);
          _mm_store_si128(&out[i],
  #if defined(USE_SSE41)
              _mm_max_epi8(packedbytes, Zero)
  #else // SSE4.1を使わないSSE2経路
              _mm_subs_epi8(_mm_adds_epi8(packedbytes, k0x80s), k0x80s)
  #endif
          );
      }
    }
    else

  #endif

  #if defined(USE_NEON)
    if constexpr (InputDimensions % 8 == 0)
    {
      constexpr IndexType NumChunks = InputDimensions / 8;
      const int8x8_t Zero = {0};
      const auto in = reinterpret_cast<const int32x4_t*>(input);
      const auto out = reinterpret_cast<int8x8_t*>(output);
      for (IndexType i = 0; i < NumChunks; ++i) {
        int16x8_t shifted;
        const auto pack = reinterpret_cast<int16x4_t*>(&shifted);
        pack[0] = vqshrn_n_s32(in[i * 2 + 0], WeightScaleBits);
        pack[1] = vqshrn_n_s32(in[i * 2 + 1], WeightScaleBits);
        out[i] = vmax_s8(vqmovn_s16(shifted), Zero);
      }
    }
    else

  #endif

    for (IndexType i = 0; i < InputDimensions; ++i) {
      output[i] = static_cast<OutputType>(
          std::clamp(input[i] >> WeightScaleBits, 0, 127));
    }
    if constexpr (PaddedOutputDimensions > OutputDimensions) {
      std::fill(output + OutputDimensions, output + PaddedOutputDimensions, OutputType{0});
    }
  }

// StockfishはWeightScaleBitsLocalをテンプレート引数で指定できるが、
// やねうら王では共通のWeightScaleBitsを使う。
#endif // !STOCKFISH

#if defined(EVAL_SFNN)
// Clipped ReLU
// 入力次元を直接指定するSFNN用のレイヤー。既存のSIMD経路とパディングを維持する。
#if STOCKFISH
template<IndexType InDims, int WeightScaleBitsLocal = WeightScaleBits>
#else
template<IndexType InDims>
#endif
class ClippedReLU {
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
    // パラメーターを読み込む。この層自身は重みを持たない。
    bool read_parameters(std::istream&) { return true; }

    // Write network parameters
    // パラメーターを書き込む。この層自身は重みを持たない。
    bool write_parameters(std::ostream&) const { return true; }

#if STOCKFISH
    usize get_content_hash() const {
        usize h = 0;
        hash_combine(h, get_hash_value(0));
        return h;
    }
#endif

    // Forward propagation
    // 順伝播。
#if STOCKFISH
#if !defined(USE_PAIR_ACTIVATIONS)
    // Forward propagation
    void propagate(const InputType* input, OutputType* output) const {

    #if defined(USE_SSE2)
        constexpr IndexType NumChunks = InputDimensions / 16;

        #ifndef USE_SSE41
        const __m128i k0x80s = _mm_set1_epi8(-128);
        #endif

        const auto in  = reinterpret_cast<const __m128i*>(input);
        const auto out = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
        #if defined(USE_SSE41)
            const __m128i words0 = _mm_srli_epi16(
              _mm_packus_epi32(_mm_load_si128(&in[i * 4 + 0]), _mm_load_si128(&in[i * 4 + 1])),
              WeightScaleBitsLocal);
            const __m128i words1 = _mm_srli_epi16(
              _mm_packus_epi32(_mm_load_si128(&in[i * 4 + 2]), _mm_load_si128(&in[i * 4 + 3])),
              WeightScaleBitsLocal);
            _mm_store_si128(&out[i], _mm_packs_epi16(words0, words1));
        #else
            const __m128i words0 = _mm_srai_epi16(
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 0]), _mm_load_si128(&in[i * 4 + 1])),
              WeightScaleBitsLocal);
            const __m128i words1 = _mm_srai_epi16(
              _mm_packs_epi32(_mm_load_si128(&in[i * 4 + 2]), _mm_load_si128(&in[i * 4 + 3])),
              WeightScaleBitsLocal);
            const __m128i packedbytes = _mm_packs_epi16(words0, words1);
            _mm_store_si128(&out[i], _mm_subs_epi8(_mm_adds_epi8(packedbytes, k0x80s), k0x80s));
        #endif
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_NEON)
        constexpr IndexType    NumChunks = InputDimensions / 8;
        const SIMD::vec_i8x8_t Zero      = {0};
        const auto             in        = reinterpret_cast<const SIMD::vec_i32x4_t*>(input);
        const auto             out       = reinterpret_cast<SIMD::vec_i8x8_t*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            int16x8_t  shifted;
            const auto pack = reinterpret_cast<int16x4_t*>(&shifted);
            pack[0]         = vqshrn_n_s32(in[i * 2 + 0], WeightScaleBitsLocal);
            pack[1]         = vqshrn_n_s32(in[i * 2 + 1], WeightScaleBitsLocal);
            out[i]          = vmax_s8(vqmovn_s16(shifted), Zero);
        }
        constexpr IndexType Start = NumChunks * 8;

    #elif defined(USE_LASX)
        constexpr IndexType NumChunks = InputDimensions / 32;
        const auto          in        = reinterpret_cast<const __m256i*>(input);
        const auto          out       = reinterpret_cast<__m256i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m256i packed0 = SIMD::lasx_packus_32(in[i * 4 + 0], in[i * 4 + 1]);
            const __m256i packed1 = SIMD::lasx_packus_32(in[i * 4 + 2], in[i * 4 + 3]);
            const __m256i packed  = __lasx_xvssrlni_b_h(packed1, packed0, WeightScaleBitsLocal);
            __lasx_xvst(packed, out + i, 0);
        }
        constexpr IndexType Start = NumChunks * 32;

    #elif defined(USE_LSX)
        constexpr IndexType NumChunks = InputDimensions / 16;
        const auto          in        = reinterpret_cast<const __m128i*>(input);
        const auto          out       = reinterpret_cast<__m128i*>(output);
        for (IndexType i = 0; i < NumChunks; ++i)
        {
            const __m128i packed0 = SIMD::lsx_packus_32(in[i * 4 + 0], in[i * 4 + 1]);
            const __m128i packed1 = SIMD::lsx_packus_32(in[i * 4 + 2], in[i * 4 + 3]);
            out[i]                = __lsx_vssrlni_b_h(packed1, packed0, WeightScaleBitsLocal);
        }
        constexpr IndexType Start = NumChunks * 16;

    #elif defined(USE_RVV)

        for (usize j = 0; j < InputDimensions;)
        {
            usize vl = __riscv_vsetvl_e32m4(InputDimensions - j);

            vint32m4_t in = __riscv_vle32_v_i32m4(&input[j], vl);
            in            = __riscv_vmax_vx_i32m4(in, 0, vl);

            vint16m2_t words =
              __riscv_vnclip_wx_i16m2(in, WeightScaleBitsLocal, __RISCV_VXRM_RDN, vl);
            vint8m1_t narrowed = __riscv_vnclip_wx_i8m1(words, 0, __RISCV_VXRM_RDN, vl);

            __riscv_vse8_v_u8m1(&output[j], __riscv_vreinterpret_v_i8m1_u8m1(narrowed), vl);
            j += vl;
        }
        constexpr IndexType Start = InputDimensions;

    #else
        constexpr IndexType Start = 0;
    #endif

        for (IndexType i = Start; i < InputDimensions; ++i)
        {
            output[i] =
              static_cast<OutputType>(std::clamp(input[i] >> WeightScaleBitsLocal, 0, 127));
        }
    }
#endif
#else
    void propagate(const InputType* input, OutputType* output) const {
        clipped_relu<InputDimensions>(input, output);
    }
#endif
};
#else // defined(EVAL_SFNN)
#if !STOCKFISH
// 従来NNUEは前段レイヤーを所有し、順伝播・読み込みを前段へ再帰させる。
// 明示次元型のStockfish/SFNNとはAPIが異なるため、従来の型とバッファ配置を残す。
// Clipped ReLU
template <typename PreviousLayer>
class ClippedReLU {
 public:
  // Input/output type
  // 入出力の型
  using InputType = typename PreviousLayer::OutputType;
  using OutputType = u8;
  static_assert(std::is_same_v<InputType, i32>, "");

  // Number of input/output dimensions
  // 入出力の次元数
  static constexpr IndexType InputDimensions =
      PreviousLayer::OutputDimensions;
  static constexpr IndexType OutputDimensions = InputDimensions;

  // Size of forward propagation buffer used in this layer
  // この層で使用する順伝播用バッファのサイズ
  static constexpr usize SelfBufferSize =
      ceil_to_multiple(OutputDimensions * sizeof(OutputType), CacheLineSize);

  // Size of the forward propagation buffer used from the input layer to this layer
  // 入力層からこの層までで使用する順伝播用バッファのサイズ
  static constexpr usize BufferSize =
      PreviousLayer::BufferSize + SelfBufferSize;

  // Hash value embedded in the evaluation file
  // 評価関数ファイルに埋め込むハッシュ値
  static constexpr u32 get_hash_value() {
    u32 hashValue = 0x538D24C7u;
    hashValue += PreviousLayer::get_hash_value();
    return hashValue;
  }

  // 入力層からこの層までの構造を表す文字列
  static std::string GetStructureString() {
    return "ClippedReLU[" +
        std::to_string(OutputDimensions) + "](" +
        PreviousLayer::GetStructureString() + ")";
  }

  // Read network parameters
  // この層にはパラメータがないため、前段に読み込みを委譲する。
  bool read_parameters(std::istream& stream) {
    return previous_layer_.read_parameters(stream);
  }

  // Write network parameters
  // この層にはパラメータがないため、前段に書き出しを委譲する。
  bool write_parameters(std::ostream& stream) const {
    return previous_layer_.write_parameters(stream);
  }

  // Forward propagation
  // 順伝播
  const OutputType* propagate(
      const TransformedFeatureType* transformed_features, char* buffer) const {
    const auto input = previous_layer_.propagate(
        transformed_features, buffer + SelfBufferSize);
    const auto output = reinterpret_cast<OutputType*>(buffer);

    clipped_relu<InputDimensions>(input, output);
    return output;
  }

 private:
   // この層の直前の層
   PreviousLayer previous_layer_;
};
#endif // !STOCKFISH
#endif // defined(EVAL_SFNN)

} // namespace YaneuraOu::Eval::NNUE::Layers
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // NNUE_LAYERS_CLIPPED_RELU_H_INCLUDED
