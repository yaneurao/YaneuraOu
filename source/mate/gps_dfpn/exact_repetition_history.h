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

    explicit ExactHistoryPosition(const Position& pos)
        : key(pos.key()), black(pos.hand_of(BLACK)), white(pos.hand_of(WHITE)), turn(pos.side_to_move()) {
        for (int square = 0; square < SQ_NB; ++square)
            board[square] = pos.piece_on(static_cast<Square>(square));
    }

    bool operator==(const ExactHistoryPosition& other) const {
        return key == other.key && turn == other.turn && black == other.black && white == other.white
            && board == other.board;
    }
};

// traceは初期局面から合法手を実際に再生して得た全局面とする。
// 初期SFENより前の履歴は不明で、連続王手の勝敗は判定しない。
class ExactRepetitionHistory {
   public:
    HistoryStatus start(const Position& root, const std::vector<ExactHistoryPosition>& trace,
                        std::size_t history_limit, std::size_t path_limit) {
        positions_.clear();
        initial_size_ = 0;
        path_limit_ = path_limit;
        if (trace.empty() || root.rep_window() < 0) return HistoryStatus::InvalidHistory;
        const auto history = static_cast<std::size_t>(root.rep_window());
        if (history > history_limit) return HistoryStatus::HistoryLimit;
        if (trace.size() != history + 1 || !(trace.back() == ExactHistoryPosition(root)))
            return HistoryStatus::InvalidHistory;
        for (std::size_t index = 0; index < trace.size(); ++index)
        {
            HASH_KEY key;
            if (!root.mate_history_key(static_cast<int>(history - index), key) || key != trace[index].key)
            {
                positions_.clear();
                return HistoryStatus::InvalidHistory;
            }
            if (std::count(positions_.begin(), positions_.end(), trace[index]) >= 3)
            {
                positions_.clear();
                return HistoryStatus::Fourfold;
            }
            positions_.push_back(trace[index]);
        }
        initial_size_ = positions_.size();
        return HistoryStatus::Ready;
    }

    HistoryStatus enter(const Position& pos) {
        if (!initial_size_) return HistoryStatus::InvalidHistory;
        if (positions_.size() - initial_size_ >= path_limit_) return HistoryStatus::PathLimit;
        const ExactHistoryPosition current(pos);
        if (std::count(positions_.begin(), positions_.end(), current) >= 3) return HistoryStatus::Fourfold;
        positions_.push_back(current);
        return HistoryStatus::Ready;
    }

    bool leave() {
        if (positions_.size() <= initial_size_) return false;
        positions_.pop_back();
        return true;
    }

    std::size_t size() const { return positions_.size(); }

   private:
    std::vector<ExactHistoryPosition> positions_;
    std::size_t initial_size_ = 0;
    std::size_t path_limit_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED
