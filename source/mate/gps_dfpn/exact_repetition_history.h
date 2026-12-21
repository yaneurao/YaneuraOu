// Experimental board-exact repetition tracking from a replayed history.
#ifndef GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED
#define GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <vector>

#include "repetition_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct ExactHistoryPosition {
    HASH_KEY key;
    std::array<Piece, SQ_NB> board;
    Hand black, white;
    Color turn;
    bool checked;
    // Positionの過去状態から取得した場合は盤面ではなく局面hashで比較する。
    bool key_only = false;

    explicit ExactHistoryPosition(const Position& pos, bool hash_only = false)
        : key(pos.key()), board{}, black(pos.hand_of(BLACK)), white(pos.hand_of(WHITE)), turn(pos.side_to_move()),
          checked(bool(pos.checkers())), key_only(hash_only) {
        if (!hash_only)
            for (int square = 0; square < SQ_NB; ++square)
                board[square] = pos.piece_on(static_cast<Square>(square));
    }

    ExactHistoryPosition(const HASH_KEY& history_key, Color history_turn, bool history_checked)
        : key(history_key), board{}, black(HAND_ZERO), white(HAND_ZERO), turn(history_turn),
          checked(history_checked), key_only(true) {}

    // 履歴文脈との照合。hashのみでよい場合は81升の一時配列を作らない。
    bool matches_position(const Position& pos, bool hash_only = false) const {
        if (key != pos.key() || turn != pos.side_to_move() || checked != bool(pos.checkers()))
            return false;
        if (key_only || hash_only)
            return true;
        if (black != pos.hand_of(BLACK) || white != pos.hand_of(WHITE))
            return false;
        for (int square = 0; square < SQ_NB; ++square)
            if (board[square] != pos.piece_on(static_cast<Square>(square)))
                return false;
        return true;
    }

    bool operator==(const ExactHistoryPosition& other) const {
        if (key != other.key || turn != other.turn) return false;
        return key_only || other.key_only || (black == other.black && white == other.white && board == other.board);
    }
};

// 局面の反復判定ではcheckedを比較しないが、履歴文脈では各手の王手状態も比較する。
// 盤面付きの履歴は完全照合し、key_onlyの過去局面はhashで照合する。
// 探索条件や攻方の一致は別途必要。
inline bool same_exact_history_context(const std::vector<ExactHistoryPosition>& left,
                                       const std::vector<ExactHistoryPosition>& right) {
    if (left.empty() || left.size() != right.size()) return false;
    for (std::size_t index = 0; index < left.size(); ++index)
        if (!(left[index] == right[index]) || left[index].checked != right[index].checked)
            return false;
    return true;
}

// 一致区間で各側が王手を継続したかを記録する。探索中は2回一致にも使う。
enum class FourfoldCheck { None, Neither, BlackOnly, WhiteOnly, Both, InvalidTrace };

// traceは再生した履歴、または呼び出し側が範囲を保証したPositionの保持履歴とする。
// Positionの保持履歴では過去盤面の比較に局面hashを用い、衝突し得る。
// 初期SFENより前の履歴は不明で、連続王手の勝敗は判定しない。
class ExactRepetitionHistory {
   public:
    // 検索中の反復を局面hashで判定する。呼び出し元はhash衝突を考慮する。
    void set_hash_only(bool enabled) { hash_only_ = enabled; }
    // 探索中の判定のみ切り替える。入力履歴は実際の4回一致で検証する。
    void set_twofold_search(bool enabled) { twofold_search_ = enabled; }
    HistoryStatus start(const Position& root, const std::vector<ExactHistoryPosition>& trace,
                        std::size_t history_limit, std::size_t path_limit) {
        positions_.clear();
        previous_.clear();
        indexed_ = false;
        initial_size_ = 0;
        last_fourfold_ = FourfoldCheck::None;
        path_limit_ = path_limit;
        if (trace.empty() || root.rep_window() < 0) return HistoryStatus::InvalidHistory;
        const auto history = static_cast<std::size_t>(root.rep_window());
        if (history > history_limit) return HistoryStatus::HistoryLimit;
        if (trace.size() != history + 1 || !(trace.back() == ExactHistoryPosition(root))
            || trace.back().checked != bool(root.checkers()))
            return HistoryStatus::InvalidHistory;
        // 短い履歴では線形走査のほうが軽い。探索中に長くなった場合も索引へ移す。
        indexed_ = history >= IndexThreshold;
        if (indexed_) heads_.fill(NoIndex);
        for (std::size_t index = 0; index < trace.size(); ++index)
        {
            // 手番は配列の添字にも使う。交互であるだけでは、範囲外の値を検出できない。
            if ((trace[index].turn != BLACK && trace[index].turn != WHITE)
                || (index && trace[index - 1].turn == trace[index].turn))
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
            if (has_matches(trace[index], 3))
            {
                last_fourfold_ = classify_repetition(trace[index], 3);
                positions_.clear();
                return HistoryStatus::Fourfold;
            }
            append(trace[index]);
        }
        initial_size_ = positions_.size();
        return HistoryStatus::Ready;
    }

    HistoryStatus enter(const Position& pos) {
        return enter_state(ExactHistoryPosition(pos, hash_only_));
    }

    // ハッシュのみで履歴を照合する探索に限り、着手せず合成した子も受け取る。
    HistoryStatus enter_key(const ExactHistoryPosition& current) {
        if (!hash_only_ || !current.key_only) return HistoryStatus::InvalidHistory;
        return enter_state(current);
    }

   private:
    HistoryStatus enter_state(const ExactHistoryPosition& current) {
        last_fourfold_ = FourfoldCheck::None;
        if (!initial_size_) return HistoryStatus::InvalidHistory;
        if (positions_.size() - initial_size_ >= path_limit_) return HistoryStatus::PathLimit;
        if (positions_.back().turn == current.turn) return HistoryStatus::InvalidHistory;
        const unsigned previous_matches = twofold_search_ ? 1 : 3;
        if (has_matches(current, previous_matches))
        {
            last_fourfold_ = classify_repetition(current, previous_matches);
            return HistoryStatus::Fourfold;
        }
        append(current);
        return HistoryStatus::Ready;
    }

   public:

    bool leave() {
        if (positions_.size() <= initial_size_) return false;
        if (indexed_)
        {
            const auto slot = bucket(positions_.back().key);
            if (previous_.size() != positions_.size() || heads_[slot] != positions_.size() - 1) return false;
            heads_[slot] = previous_.back();
            previous_.pop_back();
        }
        last_fourfold_ = FourfoldCheck::None;
        positions_.pop_back();
        return true;
    }

    std::size_t size() const { return positions_.size(); }
    // 参照はenter()/leave()/start()で内容が変化する。呼び出し側は保持しない。
    const std::vector<ExactHistoryPosition>& positions() const { return positions_; }
    FourfoldCheck last_fourfold_check() const { return last_fourfold_; }
    std::size_t remaining_path_capacity() const {
        return initial_size_ && positions_.size() >= initial_size_ && positions_.size() - initial_size_ <= path_limit_
             ? path_limit_ - (positions_.size() - initial_size_) : 0;
    }
    // 一時的な検証が失敗しても、呼出元の反復状態を戻すために使う。
    void restore_last_fourfold_check(FourfoldCheck value) { last_fourfold_ = value; }

   private:
    static constexpr std::size_t IndexThreshold = 64;
    static constexpr std::size_t BucketCount = 256;
    static constexpr std::size_t NoIndex = std::numeric_limits<std::size_t>::max();

    // 下位キーは候補を絞るためだけに使い、一致判定は盤面・両手駒・手番まで行う。
    static std::size_t bucket(const HASH_KEY& key) {
        const auto low = static_cast<u64>(key);
        return static_cast<std::size_t>((low ^ (low >> 32)) & (BucketCount - 1));
    }
    bool has_matches(const ExactHistoryPosition& state, unsigned required) const {
        if (!indexed_) return std::count(positions_.begin(), positions_.end(), state) >= static_cast<std::ptrdiff_t>(required);
        unsigned matches = 0;
        for (auto i = heads_[bucket(state.key)]; i != NoIndex; i = previous_[i])
            if (positions_[i] == state && ++matches >= required) return true;
        return false;
    }
    void append(const ExactHistoryPosition& state) {
        if (!indexed_ && positions_.size() < IndexThreshold) {
            positions_.push_back(state);
            return;
        }
        if (!indexed_) {
            // 途中で索引へ移行しても、巻き戻し後に同じ索引を引き続き使う。
            heads_.fill(NoIndex);
            previous_.clear();
            previous_.reserve(positions_.size() + 1);
            for (std::size_t i = 0; i < positions_.size(); ++i) {
                const auto slot = bucket(positions_[i].key);
                previous_.push_back(heads_[slot]);
                heads_[slot] = i;
            }
            indexed_ = true;
        }
        const auto slot = bucket(state.key);
        previous_.push_back(heads_[slot]);
        positions_.push_back(state);
        heads_[slot] = positions_.size() - 1;
    }

    FourfoldCheck classify_repetition(const ExactHistoryPosition& current, unsigned required) const {
        std::size_t first = positions_.size();
        unsigned matches = 0;
        for (std::size_t index = positions_.size(); index > 0; --index)
            if (positions_[index - 1] == current && ++matches == required)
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
    std::vector<std::size_t> previous_;
    std::array<std::size_t, BucketCount> heads_{};
    bool indexed_ = false;
    bool hash_only_ = false;
    bool twofold_search_ = false;
    std::size_t initial_size_ = 0;
    std::size_t path_limit_ = 0;
    FourfoldCheck last_fourfold_ = FourfoldCheck::None;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_EXACT_REPETITION_HISTORY_H_INCLUDED
