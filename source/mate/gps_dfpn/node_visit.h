// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnVisitLock and setLoopDetection.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_NODE_VISIT_H_INCLUDED
#define GPS_DFPN_NODE_VISIT_H_INCLUDED

#include <cassert>
#include <optional>

#include "path_table.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class NodeVisitStatus { Ready, DominanceLoop, AlreadyVisiting };

// 現在の局面の手順記録を探索中として保持する。表のclearは生存中に行わない。
// 既に同じ局面を訪問中なら二重にロックせず、呼び出し側に循環を返す。
class NodeVisit {
   public:
    NodeVisit(PathTable& table, const HASH_KEY& board, Hand black, int distance) {
        LoopToDominance loop;
        record_ = &table.allocate(board, black, distance, loop);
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

    // 回収の優先度に使う探索量。二重訪問側は元の記録を変更しない。
    void set_node_count(std::size_t count) {
        assert(lock_);
        record_->node_count = count;
    }

    // OSLのsetLoopDetectionと同様、局面値は(1,1)に戻し、手順側に循環を保存。
    // すでに確定した詰み・不詰は変更せず、二重訪問側からも記録しない。
    bool remember_loop(const PathEncoding& path, Record& node) {
        if (!lock_ || (node.proof_disproof.is_final() && !node.proof_disproof.is_loop_detection()))
            return false;
        node.proof_disproof = ProofDisproof::unknown();
        record_->twins.push_front(path);
        return true;
    }

   private:
    PathRecord* record_ = nullptr;
    std::optional<VisitLock> lock_;
    NodeVisitStatus status_ = NodeVisitStatus::Ready;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_NODE_VISIT_H_INCLUDED
