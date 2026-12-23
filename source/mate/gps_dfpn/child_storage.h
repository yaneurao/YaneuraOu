// Fixed child arrays shared by attack and defense nodes, like OSL's Dfpn::Node.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_STORAGE_H_INCLUDED
#define GPS_DFPN_CHILD_STORAGE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <type_traits>

#include "child_key_probe.h"
#include "path_record.h"

namespace YaneuraOu::Mate::GpsDfpn {

inline constexpr std::size_t ChildFixedCapacity = 150;

// Additional state retained by the current YaneuraOu search. OSL's Node does
// not have these fields; attack and defense use the same storage layout here.
struct ChildPayload {
    bool pawn_foul = false;
    bool skipped = false;
    bool history_blocked = false;
    unsigned working = 0;
};

struct ChildStorage {
    ChildStorage() = default;
    ChildStorage(const ChildStorage&) = delete;
    ChildStorage& operator=(const ChildStorage&) = delete;
    // Trivial slots are written before use, as in OSL's fixed-capacity vectors.
    std::array<Move, ChildFixedCapacity> moves;
    std::array<std::aligned_storage_t<sizeof(Record), alignof(Record)>, ChildFixedCapacity> records;
    std::size_t live_records = 0;
    Record& record(std::size_t i) { return *std::launder(reinterpret_cast<Record*>(&records[i])); }
    const Record& record(std::size_t i) const { return *std::launder(reinterpret_cast<const Record*>(&records[i])); }
    // OSL の FixedCapacityVector::clear() と同じく、使用数は一度だけ
    // リセットし、構築済みの Record だけを破棄する。
    void clear_records() {
        const auto count = live_records;
        live_records = 0;
        for (std::size_t i = 0; i < count; ++i)
            record(i).~Record();
    }
    ~ChildStorage() { clear_records(); }
    std::array<const PathRecord*, ChildFixedCapacity> paths;
    // 経路表の回収後は、使用中の参照だけを連続領域でまとめて消す。
    void clear_paths() { std::fill_n(paths.begin(), live_records, nullptr); }
    std::array<std::optional<ChildPositionKey>, ChildFixedCapacity> keys{};
    std::array<std::uint8_t, ChildFixedCapacity> proof_costs;
    std::array<ChildPayload, ChildFixedCapacity> payloads{};
    // 攻方の合流元追跡でのみ参照する。候補選択で使う印と分け、
    // 受方の展開では書き込まない。攻方は子を追加するたびに上書きする。
    std::array<std::optional<ProofDisproof>, ChildFixedCapacity> before_loop{};
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
