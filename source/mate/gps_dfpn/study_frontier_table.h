// Bounded, nonterminal estimates for experimental GPS transposition studies.
#ifndef GPS_DFPN_STUDY_FRONTIER_TABLE_H_INCLUDED
#define GPS_DFPN_STUDY_FRONTIER_TABLE_H_INCLUDED

#include "bounded_board_map.h"
#include "proof_disproof.h"
#include <array>

namespace YaneuraOu::Mate::GpsDfpn {

// 同じ局面・攻方・残り手数の正の有限値だけを保存する研究用キャッシュ。
// 履歴を照合しないため、値は証明済みの境界ではなく未確定子の初期値である。
// 初期値はdf-pnの集計・閾値にも影響するため、この研究経路の正しさは別途検証が必要。
// 確定結果、循環、指し手、解決済みの印は保存しない。
class StudyFrontierTable {
    struct Slot {
        ProofDisproof value;
        int remaining = -1;
        Color attacker = BLACK;
        bool valid = false;
    };
   public:
    explicit StudyFrontierTable(BoundedArena& arena) : slots_(&arena) {}

    bool store(const HASH_KEY& key, Color attacker, int remaining, ProofDisproof value) {
        if ((attacker != BLACK && attacker != WHITE) || remaining < 0 || value.is_final() || value == ProofDisproof::unknown()
            || !value.proof() || !value.disproof() || value.proof() >= ProofDisproof::PROOF_LIMIT
            || value.disproof() >= ProofDisproof::DISPROOF_LIMIT)
            return false;
        auto* slot = slots_.get_or_create(key);
        if (!slot) return false;
        slot->value = value;
        slot->remaining = remaining;
        slot->attacker = attacker;
        slot->valid = true;
        return true;
    }

    bool probe(const HASH_KEY& key, Color attacker, int remaining, ProofDisproof& value) const {
        const auto* slot = slots_.find(key);
        if (!slot || !slot->valid || slot->attacker != attacker || slot->remaining != remaining) return false;
        value = slot->value;
        return true;
    }
    void clear() { slots_.clear(); }

   private:
    BoundedBoardMap<Slot> slots_;
};

// 同一探索内・同一盤面の異なる持駒から未確定の初期値を試す。値は証明ではない。
// 残り手数や履歴が違っても使う実験であり、一般的な正しさは未検証。
// 駒の総数は、この表の寿命中に変わらないことを呼び出し側が保証する。
class StudyDominanceTable {
    struct Entry {
        Hand hand = HAND_ZERO;
        ProofDisproof value;
        int remaining = -1;
        Color attacker = BLACK;
        bool valid = false;
    };
    struct Slot { std::array<Entry, 4> entries{}; std::size_t next = 0; };
   public:
    explicit StudyDominanceTable(BoundedArena& arena) : slots_(&arena) {}
    bool store(const HASH_KEY& board, Color attacker, Hand hand, int remaining, ProofDisproof value) {
        if ((attacker != BLACK && attacker != WHITE) || remaining < 0 || value.is_final()
            || value == ProofDisproof::unknown() || !value.proof() || !value.disproof()
            || value.proof() >= ProofDisproof::PROOF_LIMIT || value.disproof() >= ProofDisproof::DISPROOF_LIMIT)
            return false;
        auto* slot = slots_.get_or_create(board);
        if (!slot) return false;
        for (auto& entry : slot->entries)
            if (entry.valid && entry.attacker == attacker && entry.hand == hand && entry.remaining == remaining) {
                entry.value = value;
                return true;
            }
        slot->entries[slot->next] = {hand, value, remaining, attacker, true};
        slot->next = (slot->next + 1) % slot->entries.size();
        return true;
    }
    bool probe(const HASH_KEY& board, Color attacker, Hand hand, ProofDisproof& value) const {
        const auto* slot = slots_.find(board);
        if (!slot || (attacker != BLACK && attacker != WHITE)) return false;
        std::uint32_t proof = 1, disproof = 1;
        for (const auto& entry : slot->entries) {
            if (!entry.valid || entry.attacker != attacker || entry.hand == hand) continue;
            if (hand_is_equal_or_superior(entry.hand, hand)) proof = std::max(proof, entry.value.proof());
            else if (hand_is_equal_or_superior(hand, entry.hand)) disproof = std::max(disproof, entry.value.disproof());
        }
        value = ProofDisproof(std::min(proof, 35u), std::min(disproof, 110u));
        return value != ProofDisproof::unknown();
    }
    void clear() { slots_.clear(); }
   private:
    BoundedBoardMap<Slot> slots_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_STUDY_FRONTIER_TABLE_H_INCLUDED
