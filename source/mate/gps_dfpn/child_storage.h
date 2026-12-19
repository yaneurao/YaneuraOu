// Fixed child arrays shared by attack and defense nodes, like OSL's Dfpn::Node.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_STORAGE_H_INCLUDED
#define GPS_DFPN_CHILD_STORAGE_H_INCLUDED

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
    unsigned working = 0;
    std::optional<ProofDisproof> before_loop;
    bool skipped = false;
    bool history_blocked = false;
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
    ~ChildStorage() { while (live_records) record(--live_records).~Record(); }
    std::array<const PathRecord*, ChildFixedCapacity> paths;
    std::array<std::optional<ChildPositionKey>, ChildFixedCapacity> keys{};
    std::array<std::uint8_t, ChildFixedCapacity> proof_costs;
    std::array<ChildPayload, ChildFixedCapacity> payloads{};
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
