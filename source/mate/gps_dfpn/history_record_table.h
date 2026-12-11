// Experimental, single-search record table keyed by complete, validated history.
#ifndef GPS_DFPN_HISTORY_RECORD_TABLE_H_INCLUDED
#define GPS_DFPN_HISTORY_RECORD_TABLE_H_INCLUDED

#include <cstddef>
#include <vector>

#include "exact_repetition_history.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 経路全体の128-bit識別値。通常の局面hashと同様、衝突確率はゼロではない。
struct HistoryDigest {
    u64 first = 0x243f6a8885a308d3ULL;
    u64 second = 0x13198a2e03707344ULL;
    bool operator==(const HistoryDigest& other) const { return first == other.first && second == other.second; }
};

// 同じ探索設定・同じ根からの1探索に限る。呼び出し側が合法な履歴を保証する。
// 盤面・双方の手駒・手番・王手状態を全履歴で照合し、ハッシュ一致だけでは共有しない。
// 持駒の優越、別経路、異なる攻方・残り手数や直前手の間では共有しない。
// 容量は記録数と履歴長の上限であり、実メモリのバイト数の上限ではない。
class HistoryRecordTable {
   public:
    struct Context {
        const std::vector<ExactHistoryPosition>& history;
        Color attacker;
        int remaining;
        int game_ply;
        Move last_move;
        Piece captured;
        const HistoryDigest* digest = nullptr;
    };

    HistoryRecordTable(std::size_t max_entries, std::size_t max_history)
        : max_entries_(max_entries), max_history_(max_history) {}

    bool store(const Context& context, const Record& record) {
        if (!valid(context) || record.proof_disproof.is_loop_detection() || record.working_threads
            || record.stands[BLACK] != context.history.back().black
            || record.stands[WHITE] != context.history.back().white)
            return false;
        for (auto& entry : entries_)
            if (matches(entry, context))
            {
                entry.record = record;
                return true;
            }
        if (entries_.size() >= max_entries_) return false;
        entries_.push_back({context.history, context.attacker, context.remaining, context.game_ply,
                            context.last_move, context.captured, record});
        return true;
    }

    // 不在の場合は出力を変更しない。取得結果は表の外で変更できる独立したコピー。
    bool probe(const Context& context, Record& output) const {
        if (!valid(context)) return false;
        for (const auto& entry : entries_)
            if (matches(entry, context))
            {
                output = entry.record;
                return true;
            }
        return false;
    }

    std::size_t size() const { return entries_.size(); }
    void clear() { entries_.clear(); }

   private:
    struct Entry {
        std::vector<ExactHistoryPosition> history;
        Color attacker;
        int remaining, game_ply;
        Move last_move;
        Piece captured;
        Record record;
    };

    bool valid(const Context& context) const {
        return !context.history.empty() && context.history.size() <= max_history_
            && (context.attacker == BLACK || context.attacker == WHITE)
            && context.remaining >= 0 && context.game_ply >= 0;
    }
    static bool matches(const Entry& entry, const Context& context) {
        return entry.attacker == context.attacker && entry.remaining == context.remaining
            && entry.game_ply == context.game_ply && entry.last_move == context.last_move
            && entry.captured == context.captured && same_exact_history_context(entry.history, context.history);
    }

    std::size_t max_entries_, max_history_;
    std::vector<Entry> entries_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_RECORD_TABLE_H_INCLUDED
