// Bounded, search-local path-presence information for GPS experiments.
#ifndef GPS_DFPN_STUDY_PATH_PRESENCE_H_INCLUDED
#define GPS_DFPN_STUDY_PATH_PRESENCE_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

#include "path_table.h"
#include "study_dag_masks.h"
#include "study_frontier_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 訪問記録の有無だけを保存する研究用の表。循環判定や詰み・不詰の記録ではない。
// 盤面キーには手番を含め、攻方と駒の総数は表の寿命中一定とする。
// 登録に失敗しても既存の記録は保持する。未登録は未訪問の証明ではない。
// 単一スレッド所有。表とarenaを含むオブジェクト自体のサイズは指定容量の外。
class StudyPathPresence {
   public:
    explicit StudyPathPresence(Color attacker, std::size_t bytes, bool frontier = false, bool dominance = false,
                               bool mate_hints = false) :
        arena_(bytes), paths_(attacker, nullptr, &arena_, false), masks_(arena_) {
        if (frontier) frontier_.emplace(arena_);
        if (dominance) dominance_.emplace(arena_);
        if (mate_hints) mate_hints_.emplace(&arena_);
    }

    // 同一局面への入れ子訪問も許容する。Visitは再帰と同じ順に破棄し、nodes参照は生存させる。
    // 最初の訪問だけがvisitingを戻す。
    // ノード数は手順記録GCの保持判断に使う近似であり、局面の証明数ではない。
    class Visit {
       public:
        Visit(StudyPathPresence& owner, const HASH_KEY& board, Hand black, const std::uint64_t& nodes) :
            owner_(owner), nodes_(nodes), start_(nodes) {
            LoopToDominance ignored;
            record_ = owner_.paths_.try_allocate(board, black, 0, ignored);
            if (!record_) {
                // 印と未確定の初期値は研究用ヒントであり、探索中の手順記録より先に破棄できる。
                owner_.masks_.clear();
                if (owner_.frontier_) owner_.frontier_->clear();
                if (owner_.dominance_) owner_.dominance_->clear();
                if (owner_.mate_hints_) owner_.mate_hints_->clear();
                ++owner_.collections_;
                owner_.collected_ += owner_.paths_.collect();
                record_ = owner_.paths_.try_allocate(board, black, 0, ignored);
            }
            if (record_) {
                owns_pin_ = !record_->visiting;
                record_->visiting = true;
                ++owner_.active_;
            }
        }
        ~Visit() {
            if (!record_) return;
            const std::uint64_t delta = nodes_ >= start_ ? nodes_ - start_ : 0;
            const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(delta, std::numeric_limits<std::size_t>::max()));
            record_->node_count = std::max(record_->node_count, count);
            if (owns_pin_) record_->visiting = false;
            --owner_.active_;
        }
        Visit(const Visit&) = delete;
        Visit& operator=(const Visit&) = delete;
        bool entered() const { return record_ != nullptr; }

       private:
        StudyPathPresence& owner_;
        const std::uint64_t& nodes_;
        std::uint64_t start_;
        PathRecord* record_ = nullptr;
        bool owns_pin_ = false;
    };

    bool observe(const HASH_KEY& board, Hand black) {
        LoopToDominance ignored;
        return paths_.try_allocate(board, black, 0, ignored) != nullptr;
    }
    bool contains(const HASH_KEY& board, Hand black) const { return paths_.probe(board, black) != nullptr; }
    // Visit生存中に明示的なclearはできない。
    void clear() { assert(active_ == 0); if (frontier_) frontier_->clear(); if (dominance_) dominance_->clear(); if (mate_hints_) mate_hints_->clear(); masks_.clear(); paths_.clear(); }
    bool store_dag(const StudyDagContext& context, const ChildMask& mask) { return masks_.store(context, mask); }
    bool probe_dag(const StudyDagContext& context, ChildMask& mask) const { return masks_.probe(context, mask); }
    bool store_frontier(const HASH_KEY& key, Color attacker, int remaining, ProofDisproof value) {
        return frontier_ && frontier_->store(key, attacker, remaining, value);
    }
    bool probe_frontier(const HASH_KEY& key, Color attacker, int remaining, ProofDisproof& value) const {
        return frontier_ && frontier_->probe(key, attacker, remaining, value);
    }
    bool store_dominance(const HASH_KEY& board, Color attacker, Hand hand, int remaining, ProofDisproof value) {
        return dominance_ && dominance_->store(board, attacker, hand, remaining, value);
    }
    bool probe_dominance(const HASH_KEY& board, Color attacker, Hand hand, ProofDisproof& value) const {
        return dominance_ && dominance_->probe(board, attacker, hand, value);
    }
    bool store_mate_hint(const HASH_KEY& key) { return mate_hints_ && mate_hints_->get_or_create(key); }
    bool has_mate_hint(const HASH_KEY& key) const { return mate_hints_ && mate_hints_->find(key); }
    std::size_t size() const { return paths_.size(); }
    std::size_t capacity_bytes() const { return arena_.capacity(); }
    std::size_t used_bytes() const { return arena_.used(); }
    std::uint64_t generation() const { return paths_.generation(); }
    std::size_t collections() const { return collections_; }
    std::size_t collected() const { return collected_; }

   private:
    BoundedArena arena_;
    PathTable paths_;
    StudyDagMasks masks_;
    std::optional<StudyFrontierTable> frontier_;
    std::optional<StudyDominanceTable> dominance_;
    std::optional<BoundedBoardMap<std::uint8_t>> mate_hints_;
    std::size_t active_ = 0, collections_ = 0, collected_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_STUDY_PATH_PRESENCE_H_INCLUDED
