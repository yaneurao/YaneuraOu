// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnTable.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_RECORD_TABLE_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <unordered_map>

#include "../../extra/key128.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 攻方と駒の総数が同じ探索に使う。盤面キーは手番を含み、手駒を含まない。
// 同期や並列探索時の記録の統合は未実装であり、単一スレッド専用。
class RecordTable {
   public:
    explicit RecordTable(Color attack, BoundedArena* record_arena = nullptr) : attack_(attack), record_arena_(record_arena) {
        assert(attack == BLACK || attack == WHITE);
    }

    bool store(const HASH_KEY& board, const Record& record) {
        // 手順依存の循環は局面表には保存しない。空のリストも作らない。
        if (record.proof_disproof.is_loop_detection())
            return false;
        auto& list = table_[board];
        const auto before = list.size();
        const bool stored = list.store(record, record_arena_);
        size_ += list.size() - before;
        if (!stored && !list.size())
            table_.erase(board);
        return stored;
    }

    Record probe(const HASH_KEY& board, Hand black, Hand white) const {
        const auto it = table_.find(board);
        return it == table_.end() ? Record(black, white)
                                  : it->second.probe(attack_, black, white);
    }

    bool contains(const HASH_KEY& board, Hand black) const {
        const auto it = table_.find(board);
        return it != table_.end() && it->second.contains(black);
    }

    Record find_proof_oracle(const HASH_KEY& board, Hand black, Hand white, Move last_move) const {
        const auto it = table_.find(board);
        return it == table_.end() ? Record(black, white)
                                  : it->second.find_proof_oracle(attack_, black, white, last_move);
    }

    std::size_t estimate_node_count(const HASH_KEY& board, Hand black,
                                    bool dominance_max = false) const {
        const auto it = table_.find(board);
        return it == table_.end() ? 0 : it->second.estimate_node_count(black, dominance_max);
    }

    std::size_t collect(std::size_t threshold) {
        std::size_t removed = 0;
        for (auto it = table_.begin(); it != table_.end();)
        {
            removed += it->second.collect(threshold);
            if (it->second.size() == 0)
                it = table_.erase(it);
            else
                ++it;
        }
        assert(removed <= size_);
        size_ -= removed;
        return removed;
    }

    std::size_t size() const { return size_; }
    void reserve(std::size_t count) { table_.reserve(count); }
    void clear() { table_.clear(); size_ = 0; }

   private:
    Color attack_;
    BoundedArena* record_arena_;
    std::unordered_map<HASH_KEY, RecordList> table_;
    std::size_t size_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_TABLE_H_INCLUDED
