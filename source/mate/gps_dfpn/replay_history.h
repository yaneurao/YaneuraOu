// Experimental reconstruction of the history explicitly supplied with a position.
#ifndef GPS_DFPN_REPLAY_HISTORY_H_INCLUDED
#define GPS_DFPN_REPLAY_HISTORY_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "exact_repetition_history.h"
#include "oracle_adjust.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class ReplayHistoryStatus { Complete, InvalidSfen, InvalidMove, Fourfold, Mismatch, Limit, AllocationFailure, Stopped,
                                 UnsupportedOrigin, CopyFailure };

// 入力SFENから指定手順を再生し、盤面・手数・保持履歴を期待する根と照合する。
// SFEN以前の履歴は得られない。失敗時は出力を空にする。
inline ReplayHistoryStatus replay_exact_history(const std::string& sfen, const std::vector<Move>& moves,
                                                const Position& expected, std::size_t history_limit,
                                                std::vector<ExactHistoryPosition>& output,
                                                const std::atomic<bool>* stop = nullptr,
                                                bool allow_final_fourfold = false) {
    output.clear();
    if (stop && stop->load(std::memory_order_relaxed)) return ReplayHistoryStatus::Stopped;
    if (moves.size() > history_limit || moves.size() >= Position::MAX_HIST) return ReplayHistoryStatus::Limit;
    // set()が使う状態を初期化するため、履歴領域全体のゼロ埋めは不要。
    auto position = std::unique_ptr<Position>(new (std::nothrow) Position);
    if (!position) return ReplayHistoryStatus::AllocationFailure;
    if (position->set(sfen).has_value()) return ReplayHistoryStatus::InvalidSfen;
    if (position->game_ply() > std::numeric_limits<int>::max() - static_cast<int>(moves.size()))
        return ReplayHistoryStatus::Limit;
    std::vector<ExactHistoryPosition> trace;
    trace.reserve(moves.size() + 1);
    trace.emplace_back(*position);
    for (Move move : moves)
    {
        if (stop && stop->load(std::memory_order_relaxed)) return ReplayHistoryStatus::Stopped;
        // null move等は履歴の意味を別途定義するまで受け付けない。
        if (!well_formed_oracle_move(move) || type_of(position->piece_on(move.to_sq())) == KING
            || !position->pseudo_legal(move, true) || !position->legal(move))
            return ReplayHistoryStatus::InvalidMove;
        position->do_move(move);
        ExactHistoryPosition current(*position);
        // 探索の根では千日手を受け付けない。分類試験だけは最終局面での成立を許す。
        if (std::count(trace.begin(), trace.end(), current) >= 3
            && !(allow_final_fourfold && trace.size() == moves.size())) return ReplayHistoryStatus::Fourfold;
        trace.push_back(std::move(current));
    }
    if (stop && stop->load(std::memory_order_relaxed)) return ReplayHistoryStatus::Stopped;
    if (expected.rep_window() < 0 || static_cast<std::size_t>(expected.rep_window()) != moves.size()
        || position->game_ply() != expected.game_ply() || !(trace.back() == ExactHistoryPosition(expected)))
        return ReplayHistoryStatus::Mismatch;
    for (std::size_t index = 0; index < trace.size(); ++index)
    {
        HASH_KEY key;
        if (!expected.mate_history_key(static_cast<int>(moves.size() - index), key) || key != trace[index].key)
            return ReplayHistoryStatus::Mismatch;
    }
    output = std::move(trace);
    return ReplayHistoryStatus::Complete;
}

#if defined(USE_MATE_DFPN)
// USIのstartposからの手順だけを受け付け、探索用の空きと完全な保持履歴を確保する。
// 由来は呼び出し側で管理する。成功しても他の終局条件は未検証。
inline ReplayHistoryStatus prepare_startpos_history(bool startpos_origin, const std::string& sfen,
                                                   const std::vector<Move>& moves, const Position& source,
                                                   Position& destination, std::size_t history_limit,
                                                   std::size_t future_states,
                                                   std::vector<ExactHistoryPosition>& output,
                                                   const std::atomic<bool>* stop = nullptr) {
    output.clear();
    if (stop && stop->load(std::memory_order_relaxed)) return ReplayHistoryStatus::Stopped;
    if (!startpos_origin || sfen != StartSFEN) return ReplayHistoryStatus::UnsupportedOrigin;
    if (moves.size() > history_limit || moves.size() >= Position::MAX_HIST) return ReplayHistoryStatus::Limit;
    if (!destination.copy_mate_history_from(source, history_limit, future_states))
        return ReplayHistoryStatus::CopyFailure;
    return replay_exact_history(sfen, moves, destination, history_limit, output, stop);
}
#endif // defined(USE_MATE_DFPN)

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_REPLAY_HISTORY_H_INCLUDED
