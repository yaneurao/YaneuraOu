#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace YaneuraOu::Mate::GpsDfpn {
// Toki v0.2.0 proof_numbers.hpp (CC0). 攻方の未確定の王手だけを集計。
// 反証数 d のうち証明数 p に応じた分だけを加算し、残りは最大値を一度だけ加える。
// これにより王手が1つなら元の d に一致する。
struct SmoothDisproof {
    using U = std::uint32_t;
    using W = std::uint64_t;
    W costs = 0;
    U residual = 0;

    static U cost(U d, U p) {
        if (d <= 1) return d;
        // 分子が分母より小さい王手は寄与が1と確定し、整数除算を省ける。
        const W numerator = W(d)*d - 1;
        const W denominator = 2*(d + W(p)*3);
        return numerator < denominator ? 1 : U(numerator / denominator + 1);
    }
    void add(U d, U p) {
        const U c = cost(d, p);
        costs += c;
        residual = std::max(residual, d - c);
    }
    W total() const { return costs + residual; }

    // 他の子の値を固定し、合計が limit に届く最小の d を求める。
    // 選択した子が残差の最大値を更新する場合は cap、それ以外は
    // x² > 2(quota - 1)(x + 3p) の解。丸め誤差は整数比較で補正する。
    U bound(U limit, U d, U p) const {
        const U quota = U(limit - total()) + cost(d, p);
        const U cap = residual + quota;
        const W r = W(p)*3, t = W(quota - 1)*2;
        auto meets = [&](U x) { return W(x)*x > t*(x+r); };
        if (cap == d+1 || t >= cap || !meets(cap)) return cap;
        U x = U((t + std::sqrt(double(t)*(t + 4.0*r)))*0.5) + 1;
        if (meets(x-1)) --x;
        if (!meets(x)) ++x;
        return std::min(x, cap);
    }
};
}
