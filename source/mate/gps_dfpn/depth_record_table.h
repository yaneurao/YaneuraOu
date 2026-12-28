// Bounded position records for a search with a remaining-ply limit.
#ifndef GPS_DFPN_DEPTH_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_DEPTH_RECORD_TABLE_H_INCLUDED

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>

#include "bounded_board_map.h"
#include "record_list.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 盤面の全キーと残り手数を別々に比較する。手番は盤面キーに含まれる。
// 攻方はRecordTableと同様に表ごとに固定する。
struct DepthBoardKey {
    HASH_KEY board;
    int remaining;
    bool operator==(const DepthBoardKey& other) const {
        return board == other.board && remaining == other.remaining;
    }
};

struct DepthBoardKeyHash {
    std::size_t operator()(const DepthBoardKey& key) const {
        const auto board_hash = std::hash<HASH_KEY>{}(key.board);
        const auto depth_hash = std::hash<int>{}(key.remaining);
        return board_hash ^ (depth_hash + std::size_t(0x9e3779b9U) + (board_hash << 6) + (board_hash >> 2));
    }
};

// 呼び出し元が同期する。記録と索引は同じarenaに収め、表より長くarenaを保持する。
// 手数が異なる記録を、確定値・未確定値・担当・持駒優越のいずれにも流用しない。
class DepthRecordTable {
   public:
    DepthRecordTable(Color attack, BoundedArena& arena, std::size_t initial_bucket_limit = 4096)
        : attack_(attack), arena_(arena), records_(&arena, initial_bucket_limit, true) {
        assert(attack == BLACK || attack == WHITE);
    }

    bool has_index() const { return records_.has_index(); }

    bool store(const HASH_KEY& board, int remaining, const Record& value) {
        if (remaining < 0 || value.proof_disproof.is_loop_detection()) return false;
        const DepthBoardKey key{board, remaining};
        auto* list = records_.get_or_create(key);
        if (!list) return false;
        bool inserted = false;
        const bool stored = list->store(value, &arena_, &inserted);
        size_ += inserted;
        if (!stored && list->empty()) records_.erase(key);
        return stored;
    }

    bool store_merged(const HASH_KEY& board, int remaining, const Record& value, bool parallel,
                      std::uint32_t leaving, Record* output, bool* inserted) {
        if (inserted) *inserted = false;
        if (remaining < 0 || value.proof_disproof.is_loop_detection()) return false;
        const DepthBoardKey key{board, remaining};
        auto* list = records_.get_or_create(key);
        if (!list) return false;
        bool added = false;
        const bool stored = list->store_merged(value, parallel, leaving, output, &arena_, &added);
        size_ += added;
        if (inserted) *inserted = added;
        if (!stored && list->empty()) records_.erase(key);
        return stored;
    }

    bool set_working(const HASH_KEY& board, int remaining, Hand black, Hand white, std::uint32_t bit,
                     bool working, const Record* initial, bool* inserted) {
        if (inserted) *inserted = false;
        if (remaining < 0) return false;
        const DepthBoardKey key{board, remaining};
        auto* list = working ? records_.get_or_create(key) : records_.find(key);
        if (!list) return false;
        bool added = false;
        const bool success = list->set_working(black, white, bit, working, initial, &arena_, &added);
        size_ += added;
        if (inserted) *inserted = added;
        if (!success && list->empty()) records_.erase(key);
        return success;
    }

    Record probe(const HASH_KEY& board, int remaining, Hand black, Hand white,
                 bool* dominance_hit = nullptr) const {
        if (dominance_hit) *dominance_hit = false;
        const auto* list = remaining < 0 ? nullptr : records_.find({board, remaining});
        return list ? list->probe(attack_, black, white, dominance_hit) : Record(black, white);
    }

    bool probe_exact(const HASH_KEY& board, int remaining, Hand black, Hand white, Record& result) const {
        const auto* list = remaining < 0 ? nullptr : records_.find({board, remaining});
        return list && list->probe_exact(black, white, result);
    }

    bool contains(const HASH_KEY& board, int remaining, Hand black) const {
        const auto* list = remaining < 0 ? nullptr : records_.find({board, remaining});
        return list && list->contains(black);
    }

    bool update_predecessor(const HASH_KEY& board, int remaining, Hand black, Move move,
                            Piece captured, bool dag_terminal) {
        auto* list = remaining < 0 ? nullptr : records_.find({board, remaining});
        return list && list->update_predecessor(black, move, captured, dag_terminal);
    }

    Record find_proof_oracle(const HASH_KEY& board, int remaining, Hand black, Hand white,
                             Move last_move, Piece last_captured = PIECE_NB) const {
        const auto* list = remaining < 0 ? nullptr : records_.find({board, remaining});
        return list ? list->find_proof_oracle(attack_, black, white, last_move, last_captured)
                    : Record(black, white);
    }

    std::size_t estimate_node_count(const HASH_KEY& board, int remaining, Hand black,
                                    bool dominance_max = false) const {
        const auto* list = remaining < 0 ? nullptr : records_.find({board, remaining});
        return list ? list->estimate_node_count(black, dominance_max) : 0;
    }

    std::size_t collect(std::size_t threshold) {
        std::size_t removed = 0;
        records_.erase_if([&](RecordList& list) {
            removed += list.collect(threshold);
            return list.empty();
        });
        assert(removed <= size_);
        size_ -= removed;
        return removed;
    }

    std::size_t size() const { return size_; }
    bool has_working() const { return records_.any_of([](const RecordList& list) { return list.has_working(); }); }
    void clear() { records_.clear(); size_ = 0; }

   private:
    Color attack_;
    BoundedArena& arena_;
    BoundedBoardMap<RecordList, DepthBoardKey, DepthBoardKeyHash> records_;
    std::size_t size_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_DEPTH_RECORD_TABLE_H_INCLUDED
