// Experimental board-exact repetition tracking from a replayed history.
#ifndef GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED
#define GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "repetition_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct ExactHistoryPosition {
    HASH_KEY key;
    std::array<Piece, SQ_NB> board;
    Hand black, white;
    Color turn;
    bool checked;

    explicit ExactHistoryPosition(const Position& pos)
        : key(pos.key()), black(pos.hand_of(BLACK)), white(pos.hand_of(WHITE)), turn(pos.side_to_move()),
          checked(bool(pos.checkers())) {
        for (int square = 0; square < SQ_NB; ++square)
            board[square] = pos.piece_on(static_cast<Square>(square));
    }

    bool operator==(const ExactHistoryPosition& other) const {
        return key == other.key && turn == other.turn && black == other.black && white == other.white
            && board == other.board;
    }
};

// 局面の反復判定ではcheckedを比較しないが、履歴文脈では各手の王手状態も比較する。
// 完全に再生・検証済みの履歴だけに使う。探索条件や攻方の一致は別途必要。
inline bool same_exact_history_context(const std::vector<ExactHistoryPosition>& left,
                                       const std::vector<ExactHistoryPosition>& right) {
    if (left.empty() || left.size() != right.size()) return false;
    for (std::size_t index = 0; index < left.size(); ++index)
        if (!(left[index] == right[index]) || left[index].checked != right[index].checked)
            return false;
    return true;
}

// 当事者の勝敗は判定せず、4回目の一致の間に各側が王手を継続したかを記録する。
enum class FourfoldCheck { None, Neither, BlackOnly, WhiteOnly, Both, InvalidTrace };

// traceは初期局面から合法手を実際に再生して得た全局面とする。
// 初期SFENより前の履歴は不明で、連続王手の勝敗は判定しない。
class ExactRepetitionHistory {
   public:
    HistoryStatus start(const Position& root, const std::vector<ExactHistoryPosition>& trace,
                        std::size_t history_limit, std::size_t path_limit) {
        positions_.clear();
        initial_size_ = 0;
        last_fourfold_ = FourfoldCheck::None;
        path_limit_ = path_limit;
        if (trace.empty() || root.rep_window() < 0) return HistoryStatus::InvalidHistory;
        const auto history = static_cast<std::size_t>(root.rep_window());
        if (history > history_limit) return HistoryStatus::HistoryLimit;
        if (trace.size() != history + 1 || !(trace.back() == ExactHistoryPosition(root))
            || trace.back().checked != bool(root.checkers()))
            return HistoryStatus::InvalidHistory;
        for (std::size_t index = 0; index < trace.size(); ++index)
        {
            if (index && trace[index - 1].turn == trace[index].turn)
            {
                positions_.clear();
                return HistoryStatus::InvalidHistory;
            }
            HASH_KEY key;
            if (!root.mate_history_key(static_cast<int>(history - index), key) || key != trace[index].key)
            {
                positions_.clear();
                return HistoryStatus::InvalidHistory;
            }
            if (std::count(positions_.begin(), positions_.end(), trace[index]) >= 3)
            {
                last_fourfold_ = classify_fourfold(trace[index]);
                positions_.clear();
                return HistoryStatus::Fourfold;
            }
            positions_.push_back(trace[index]);
        }
        initial_size_ = positions_.size();
        return HistoryStatus::Ready;
    }

    HistoryStatus enter(const Position& pos) {
        last_fourfold_ = FourfoldCheck::None;
        if (!initial_size_) return HistoryStatus::InvalidHistory;
        if (positions_.size() - initial_size_ >= path_limit_) return HistoryStatus::PathLimit;
        const ExactHistoryPosition current(pos);
        if (positions_.back().turn == current.turn) return HistoryStatus::InvalidHistory;
        if (std::count(positions_.begin(), positions_.end(), current) >= 3)
        {
            last_fourfold_ = classify_fourfold(current);
            return HistoryStatus::Fourfold;
        }
        positions_.push_back(current);
        return HistoryStatus::Ready;
    }

    bool leave() {
        if (positions_.size() <= initial_size_) return false;
        last_fourfold_ = FourfoldCheck::None;
        positions_.pop_back();
        return true;
    }

    std::size_t size() const { return positions_.size(); }
    // 参照はenter()/leave()/start()で内容が変化する。呼び出し側は保持しない。
    const std::vector<ExactHistoryPosition>& positions() const { return positions_; }
    FourfoldCheck last_fourfold_check() const { return last_fourfold_; }

   private:
    FourfoldCheck classify_fourfold(const ExactHistoryPosition& current) const {
        std::size_t first = positions_.size();
        int matches = 0;
        for (std::size_t index = positions_.size(); index > 0; --index)
            if (positions_[index - 1] == current && ++matches == 3)
            {
                first = index - 1;
                break;
            }
        if (first == positions_.size()) return FourfoldCheck::InvalidTrace;
        bool saw[COLOR_NB] = {false, false};
        bool allChecks[COLOR_NB] = {true, true};
        Color previous = positions_[first].turn;
        const auto observe = [&](const ExactHistoryPosition& state) {
            if (state.turn == previous) return false;
            const Color mover = ~state.turn;
            saw[mover] = true;
            allChecks[mover] &= state.checked;
            previous = state.turn;
            return true;
        };
        for (std::size_t index = first + 1; index < positions_.size(); ++index)
            if (!observe(positions_[index])) return FourfoldCheck::InvalidTrace;
        if (!observe(current) || !saw[BLACK] || !saw[WHITE]) return FourfoldCheck::InvalidTrace;
        if (allChecks[BLACK] && allChecks[WHITE]) return FourfoldCheck::Both;
        if (allChecks[BLACK]) return FourfoldCheck::BlackOnly;
        if (allChecks[WHITE]) return FourfoldCheck::WhiteOnly;
        return FourfoldCheck::Neither;
    }

    std::vector<ExactHistoryPosition> positions_;
    std::size_t initial_size_ = 0;
    std::size_t path_limit_ = 0;
    FourfoldCheck last_fourfold_ = FourfoldCheck::None;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED
