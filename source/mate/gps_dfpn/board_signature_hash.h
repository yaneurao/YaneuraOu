// GPS df-pn の盤面表・経路表で使うハッシュ署名。
#ifndef GPS_DFPN_BOARD_SIGNATURE_HASH_H_INCLUDED
#define GPS_DFPN_BOARD_SIGNATURE_HASH_H_INCLUDED

#include <cstddef>
#include <cstdint>
#include "../../extra/key128.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 本家と同じ32bit署名を表のハッシュ値に使う。盤面の等価判定は
// HASH_KEY全体で行い、署名が一致しただけでは同一局面としない。
// 本家のハッシュ関数と同様にnoexceptを付けない。libstdc++では
// これによりノードにハッシュ値を保持するが、他の実装では異なり得る。
struct BoardSignatureHash {
    std::size_t operator()(const HASH_KEY& key) const {
        return static_cast<std::uint32_t>(static_cast<u64>(key));
    }
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
