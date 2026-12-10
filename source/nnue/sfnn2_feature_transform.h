// SFNN2 feature-transform arithmetic shared by the transformer and its tests.
#pragma once

#include "simd.h"

#include <cstring>

namespace YaneuraOu::Eval::NNUE {

#if defined(USE_AVX2) || defined(USE_AVX512)
// Stockfish's signed high-half multiply permits the second lower clamp to be
// deferred to the unsigned saturating pack.
inline SIMD::vec_t sfnn2_transform(const i16* x, const i16* y) {
    using namespace SIMD;
    constexpr int lanes = sizeof(vec_t) / sizeof(i16);
    const auto zero = vec_zero(), cap = vec_set_16(255);
    auto product = [&](int offset) {
        vec_t x0, y0;
        std::memcpy(&x0, x + offset, sizeof(x0));
        std::memcpy(&y0, y + offset, sizeof(y0));
        const auto a = vec_slli_16(vec_max_16(vec_min_16(x0, cap), zero), 7);
        const auto b = vec_min_16(y0, cap);
        return vec_mulhi_16(a, b);
    };
    return vec_packus_16(product(0), product(lanes));
}
#endif

} // namespace YaneuraOu::Eval::NNUE
