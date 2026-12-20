// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnVisitLock and setLoopDetection.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_NODE_VISIT_H_INCLUDED
#define GPS_DFPN_NODE_VISIT_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <optional>

#include "path_table.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class NodeVisitStatus { Ready, DominanceLoop, AlreadyVisiting, AllocationFailed };

// 現在の局面の手順記録を探索中として保持する。表のclearは生存中に行わない。
// 既に同じ局面を訪問中なら二重にロックせず、呼び出し側に循環を返す。
class NodeVisit {
   public:
    NodeVisit(PathTable& table, const HASH_KEY& board, Hand black, int distance,
              std::size_t limit = 0) : table_(table) {
        LoopToDominance loop;
        record_ = table.try_allocate(board, black, distance, loop, limit);
        if (!record_)
        {
            status_ = NodeVisitStatus::AllocationFailed;
            return;
        }
        if (record_->visiting)
        {
            status_ = NodeVisitStatus::AlreadyVisiting;
            return;
        }
        lock_.emplace(*record_);
        status_ = loop == LoopToDominance::BadAttackLoop ? NodeVisitStatus::DominanceLoop
                                                        : NodeVisitStatus::Ready;
    }
    NodeVisit(const NodeVisit&) = delete;
    NodeVisit& operator=(const NodeVisit&) = delete;

    NodeVisitStatus status() const { return status_; }
    const PathRecord& path_record() const { return *record_; }
    // 局面を別経路から再訪すると距離が短縮され得るため、探索の深さとは区別する。
    int child_distance() const { return record_->distance + 1; }

    // 子の探索距離から、合流判定に使う親の距離を更新する。
    void update_distance(int max_child_distance) {
        assert(lock_);
        if (record_->distance >= max_child_distance)
            record_->distance = max_child_distance - 1;
    }

    // 回収の優先度に使う探索量。二重訪問側は元の記録を変更しない。
    void set_node_count(std::size_t count) {
        assert(lock_);
        record_->node_count = count;
    }

    // 同一手順は追加領域を要しない。上限0は無制限。
    bool has_room_for_loop(const PathEncoding& path, std::size_t limit, std::size_t total_limit = 0) const {
        if (!limit && !total_limit)
            return true;
        if (record_->twins.contains(path))
            return true;
        return (!limit || record_->twins.size() < limit)
            && (!total_limit || table_.twin_count() < total_limit);
    }

    // OSLのsetLoopDetectionと同様、局面値は(1,1)に戻し、手順側に循環を保存。
    // すでに確定した詰み・不詰は変更せず、二重訪問側からも記録しない。
    bool remember_loop(const PathEncoding& path, Record& node, bool* memory_exhausted = nullptr) {
        if (memory_exhausted)
            *memory_exhausted = false;
        if (!lock_ || (node.proof_disproof.is_final() && !node.proof_disproof.is_loop_detection()))
            return false;
        if (!record_->twins.contains(path) && !table_.add_twin(*record_, path))
        {
            if (memory_exhausted)
                *memory_exhausted = true;
            return false;
        }
        node.proof_disproof = ProofDisproof::unknown();
        return true;
    }

   private:
    PathTable& table_;
    PathRecord* record_ = nullptr;
    std::optional<VisitLock> lock_;
    NodeVisitStatus status_ = NodeVisitStatus::Ready;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_NODE_VISIT_H_INCLUDED
