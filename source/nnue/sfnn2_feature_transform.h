// SFNN2 feature-transform arithmetic shared by the transformer and its tests.
#pragma once

#include "nnue_common.h"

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
#endif

} // namespace YaneuraOu::Eval::NNUE
