// Helpers for nonzero NNUE input chunks.
// NNUE入力の非ゼロチャンクを扱う補助処理。

#ifndef NNZ_HELPER_H_INCLUDED
#define NNZ_HELPER_H_INCLUDED

#include "../config.h"

#if STOCKFISH
#include <utility>
#else
#include <algorithm>
#include <array>
#include <type_traits>
#endif

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#include "nnue_common.h"
#include "simd.h"

namespace YaneuraOu::Eval::NNUE {

#if !STOCKFISH && defined(USE_AVX512)
inline int popcount(unsigned mask) { return POPCNT32(mask); }
#endif

template<usize Dimensions>
struct NNZInfo {

#if defined(USE_AVX512)
#if defined(NNUE_CYF_SYMDEDUP) && defined(USE_VNNI) && !defined(USE_AVX512ICL)
    static constexpr bool PackValues = Dimensions == 2304;
#else
    static constexpr bool PackValues = false;
#endif

    unsigned count = 0;
    // indices of non-zero chunks
    // FT2304のPackValues時は第1層の重みのバイト位置を32bitのまま保存し、
    // 格納時の16bit変換と内積ループ内の列番号のシフトを省く。
    static constexpr unsigned IndexStride = PackValues ? 64 : 1;
    using ChunkIndex = std::conditional_t<PackValues, u32, u16>;
    ChunkIndex nnz[Dimensions / 4];
#if defined(NNUE_CYF_SYMDEDUP) && defined(USE_VNNI) && !defined(USE_AVX512ICL)
    u32 values[PackValues ? Dimensions / 4 : 1];
#endif

    #ifdef USE_AVX512ICL
    alignas(64) static constexpr auto Indices = []() {
        std::array<std::array<u16, 32>, 2> indices{};
        for (int i = 0; i < 2; ++i)
        {
            indices[i] = {0, 1, 2,  3,  16, 17, 18, 19, 4,  5,  6,  7,  20, 21, 22, 23,
                          8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31};
            for (u16& m : indices[i])
                m += u16(i * Dimensions / 8);
        }
        return indices;
    }();
    #else
    alignas(64) static constexpr auto Indices = []() {
        std::array<std::array<u32, 16>, 2> indices{};
        for (int i = 0; i < 2; ++i)
        {
            indices[i] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
            for (u32& m : indices[i])
                m = u32((m + i * Dimensions / 8) * IndexStride);
        }
        return indices;
    }();
    #endif

    struct NNZCursor {
        NNZInfo& info;
        __m512i  indices;
        unsigned count;

        NNZCursor(NNZInfo& info_, bool perspective, unsigned count_) :
            info(info_),
            count(count_) {
            indices = _mm512_load_si512(&Indices[perspective]);
        }

        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {
    #if defined(USE_AVX512ICL)
            const __m512i increment = _mm512_set1_epi16(32);

            // Get a bitmask and gather non zero indices
            // ビットマスクから非ゼロ要素のインデックスを集める。
            const __m512i   inputV01 = _mm512_packs_epi32(neurons1, neurons2);
            const __mmask32 nnzMask  = _mm512_test_epi16_mask(inputV01, inputV01);

            // Avoid _mm512_mask_compressstoreu_epi16() as it's 256 uOps on Zen4
            // Zen 4では256 uOpsになるためcompressstoreを使わない。
            __m512i nnzIndices = _mm512_maskz_compress_epi16(nnzMask, indices);
            _mm512_storeu_si512(info.nnz + count, nnzIndices);

            count += popcount(nnzMask);
            indices = _mm512_add_epi16(indices, increment);
    #else
            const __m512i increment = _mm512_set1_epi32(16 * IndexStride);

            for (auto neurons : {neurons1, neurons2})
            {
                // Get a bitmask and gather non zero indices
                // ビットマスクから非ゼロ要素のインデックスを集める。
                const __mmask16 nnzMask = _mm512_test_epi32_mask(neurons, neurons);
                const __m512i   nnzV    = _mm512_maskz_compress_epi32(nnzMask, indices);
        #if defined(NNUE_CYF_SYMDEDUP) && defined(USE_VNNI)
                // values がない構成では Clang が if constexpr の破棄側でも名前解決するため、参照を除く。
                if constexpr (PackValues)
                {
                    _mm512_storeu_si512(info.nnz + count, nnzV);
                    _mm512_storeu_si512(info.values + count, _mm512_maskz_compress_epi32(nnzMask, neurons));
                }
                else
        #endif
                    _mm512_mask_cvtepi32_storeu_epi16(info.nnz + count, 0xFFFF, nnzV);
                count += popcount(nnzMask);
                indices = _mm512_add_epi32(indices, increment);
            }
    #endif
        }

        ~NNZCursor() { info.count = count; }
    };

    NNZCursor make_cursor(bool perspective) { return {*this, perspective, count}; }
#elif defined(USE_RVV)
    usize count = 0;
    u16   nnz[Dimensions];  // indices of non-zero chunks
                            // 非ゼロチャンクのインデックス。
#else
    // Each 8-bit chunk
    // 8bitチャンクごとに記録する。
    alignas(8) u8 bitset[(Dimensions + 31) / 32];

    struct NNZCursor {
        u8* out;

        NNZCursor(NNZInfo& info, bool perspective) {
            out = info.bitset + perspective * Dimensions / 64;
        }

    #if (defined(USE_SSSE3) || defined(USE_LSX) || defined(USE_LASX) || (USE_NEON >= 8))
        void record2(SIMD::vec_t neurons1, SIMD::vec_t neurons2) {
            using namespace SIMD;

        #ifdef USE_NEON
            alignas(16) static constexpr u16 Mask8[8] = {1, 16, 2, 32, 4, 64, 8, 128};

            uint32x4_t n1 = vreinterpretq_u32_s16(neurons1);
            uint32x4_t n2 = vreinterpretq_u32_s16(neurons2);

            const uint32x4_t t1 = vtstq_u32(n1, n1);
            const uint32x4_t t2 = vtstq_u32(n2, n2);

            const uint16x8_t packed =
              vtrn1q_u16(vreinterpretq_u16_u32(t1), vreinterpretq_u16_u32(t2));
            const uint16x8_t bits = vandq_u16(packed, vld1q_u16(Mask8));

            *out++ = vaddvq_u16(bits);
        #elif defined(__wasm__)
            __m128i packed = _mm_packus_epi32(neurons1, neurons2);
            packed         = _mm_packs_epi16(packed, packed);
            *out++         = ~_mm_movemask_epi8(_mm_cmpeq_epi8(packed, _mm_setzero_si128()));
        #else
            auto m1 = vec_nnz(neurons1);
            auto m2 = vec_nnz(neurons2);

            if (sizeof(neurons1) == 16)
            {
                *out++ = m1 + (m2 << 4);
            }
            else
            {
                usize bytes = sizeof(neurons1) / 32;
                memcpy(out, &m1, bytes);
                out += bytes;
                memcpy(out, &m2, bytes);
                out += bytes;
            }
        #endif
        }
    #elif defined(VECTOR)
        void record2(SIMD::vec_t, SIMD::vec_t) {}
    #endif
    };

    NNZCursor make_cursor(bool perspective) { return {*this, perspective}; }
#endif
};

#if !STOCKFISH

// Stockfishのnnz_helper.hと同じく、非ゼロ入力の列挙をAffine層から分離する。
// 現行StockfishはFT変換中にNNZInfoへ非ゼロ位置を記録し、Affine層で再利用する。
// SFNN2のAVX2・AVX512経路は上のNNZInfoを共用する。
// 以下のfind_nnz()は旧NNUEとSFNNの変換後に走査する経路で使う。
// 入力は各バイトが0～127の活性化値で、i32単位の比較でも非ゼロなら正になる。

#if defined(USE_SSSE3) || USE_NEON >= 8

// For each 8-bit mask, list the set bits in increasing order.
// 8bitマスクの立っているビットを昇順に並べる。
alignas(CacheLineSize) inline constexpr
  std::array<std::array<u16, 8>, 256> lookup_indices = []() {
      std::array<std::array<u16, 8>, 256> v{};
      for (unsigned i = 0; i < 256; ++i)
      {
          unsigned count = 0;
          for (u16 bit = 0; bit < 8; ++bit)
              if (i & (1u << bit))
                  v[i][count++] = bit;
      }
      return v;
  }();

// Find nonzero i32 chunks containing 0..127 activation bytes.
// 各バイトが0～127の活性化値であるi32チャンクの非ゼロ要素を列挙する。
template<IndexType InputDimensions>
inline void find_nnz(const i32* input, u16* out, IndexType& count_out) {
    using SIMD::vec_t;
    constexpr IndexType kInputSimdWidth = sizeof(vec_t) / sizeof(i32);
    // Inputs are processed kInputSimdWidth at a time and outputs are processed 8 at a time.
    // 入力SIMD幅と8要素の出力単位の両方を満たす大きさで処理する。
    constexpr IndexType ChunkSize       = std::max<IndexType>(kInputSimdWidth, 8);
    constexpr IndexType kNumChunks       = InputDimensions / ChunkSize;
    constexpr IndexType kInputsPerChunk  = ChunkSize / kInputSimdWidth;
    constexpr IndexType kOutputsPerChunk = ChunkSize / 8;

    const auto     inputVector = reinterpret_cast<const vec_t*>(input);
    IndexType      count       = 0;
#if defined(USE_SSSE3)
    __m128i base = _mm_setzero_si128();
    const __m128i increment = _mm_set1_epi16(8);
#elif defined(USE_NEON)
    uint16x8_t base = vdupq_n_u16(0);
    const uint16x8_t increment = vdupq_n_u16(8);
#endif
    for (IndexType i = 0; i < kNumChunks; ++i)
    {
        // Bitmask of nonzero values in this chunk
        // このチャンクにある非ゼロ要素のビットマスク。
        unsigned nnz = 0;
        for (IndexType j = 0; j < kInputsPerChunk; ++j)
        {
            const vec_t inputChunk = inputVector[i * kInputsPerChunk + j];
            nnz |= unsigned(vec_nnz(inputChunk)) << (j * kInputSimdWidth);
        }
        for (IndexType j = 0; j < kOutputsPerChunk; ++j)
        {
            const auto lookup = (nnz >> (j * 8)) & 0xFF;
#if defined(USE_SSSE3)
            const auto offsets = _mm_load_si128(
              reinterpret_cast<const __m128i*>(&lookup_indices[lookup]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + count), _mm_add_epi16(base, offsets));
#else
            const auto offsets = vld1q_u16(reinterpret_cast<const u16*>(&lookup_indices[lookup]));
            vst1q_u16(out + count, vaddq_u16(base, offsets));
#endif
            count += POPCNT32(lookup);
#if defined(USE_SSSE3)
            base = _mm_add_epi16(base, increment);
#else
            base = vaddq_u16(base, increment);
#endif
        }
    }
    // Complete a partial SIMD group without reading or writing past its end.
    // SIMDの処理単位に満たない末尾も、範囲外へアクセスせず列挙する。
    for (IndexType i = kNumChunks * ChunkSize; i < InputDimensions; ++i)
        if (input[i] > 0)
            out[count++] = u16(i);

    count_out = count;
}

#endif

#endif // !STOCKFISH

}  // namespace YaneuraOu::Eval::NNUE
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif  // NNZ_HELPER_H_INCLUDED
