// DAG source tracing for the experimental GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::findDagSource.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_DAG_SOURCE_H_INCLUDED
#define GPS_DFPN_DAG_SOURCE_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

#include "predecessor.h"
#include "record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 探索中の子配列を複製せずに、指し手だけを参照する。
// 配列はこのビューより長く生存し、要素数と順序を変えないこと。
class DagMoveView {
   public:
    DagMoveView() = default;
    static DagMoveView from_moves(const std::vector<Move>& moves) {
        return DagMoveView(&moves, moves.size(), [](const void* p, std::size_t i) {
                    return (*static_cast<const std::vector<Move>*>(p))[i];
                });
    }
    static DagMoveView from_moves(std::vector<Move>&&) = delete;
    static DagMoveView from_moves(const std::vector<Move>&&) = delete;
    template<typename Child>
    static DagMoveView from_children(const std::vector<Child>& children) {
        return DagMoveView(&children, children.size(), [](const void* p, std::size_t i) {
                    return (*static_cast<const std::vector<Child>*>(p))[i].move;
                });
    }
    template<typename Child>
    static DagMoveView from_children(std::vector<Child>&&) = delete;
    template<typename Child>
    static DagMoveView from_children(const std::vector<Child>&&) = delete;
    bool valid() const { return data_ && at_; }
    std::size_t size() const { return size_; }
    Move operator[](std::size_t index) const { assert(valid() && index < size_); return at_(data_, index); }

   private:
    using Getter = Move (*)(const void*, std::size_t);
    DagMoveView(const void* data, std::size_t size, Getter at) : data_(data), size_(size), at_(at) {}
    const void* data_ = nullptr;
    std::size_t size_ = 0;
    Getter at_ = nullptr;
};

// 探索中の局面。先頭から現在の局面まで並べる。
// movesはrecordの印と同じ順序、incoming_moveは一つ前の局面から進めた手。
// 参照先は追跡が終わるまで有効に保つ。
struct DagTraceFrame {
    HASH_KEY board;
    Hand black;
    Move incoming_move;
    Record* record;
    DagMoveView moves;
};

enum class DagTraceStatus { Found, NotFound, MissingPredecessor, InvalidFrame };

// Moveには捕獲駒が含まれないため、別途保存した駒も比べる。
// 不明な場合は同じ手と見なし、推測して合流を追跡しない。
inline bool same_dag_predecessor(Move stored, Piece stored_capture, Move current, Piece current_capture) {
    return stored == current && (stored_capture == PIECE_NB || stored_capture == current_capture);
}

// 記録された直前手を戻し、探索中の同じ盤面・先手の手駒と一致する祖先を探す。
// 一致した場合、現在の経路と記録された経路の手に印を付ける。
// offsetは元実装と同じく祖先を調べ始める深さの基準に使い、戻す手数は変えない。
// 表や盤面の整合性は検証しない。十分な履歴がなければ印を変更しない。
template<typename Records>
inline DagTraceStatus trace_dag_source(const HASH_KEY& board, std::array<Hand, COLOR_NB> stands,
                                       Color turn, Record& terminal, const Records& records,
                                       const std::vector<DagTraceFrame>& frames, std::size_t offset,
                                       std::size_t max_steps) {
    if (frames.empty() || offset >= max_steps)
        return DagTraceStatus::NotFound;
    if (frames.size() > std::size_t(MAX_PLY) + 1)
        return DagTraceStatus::InvalidFrame;
    auto current = PredecessorKey{board, stands, turn};
    Record record = terminal;
    const auto active_depth = static_cast<std::ptrdiff_t>(frames.size() - 1);
    for (std::size_t step = offset; step < max_steps; ++step)
    {
        const auto previous = predecessor_key(current.board, current.stands, current.turn, record);
        if (!previous)
            return DagTraceStatus::MissingPredecessor;
        for (std::ptrdiff_t i = active_depth - 4 - static_cast<std::ptrdiff_t>(step % 2); i >= 0; i -= 2)
        {
            const auto& ancestor = frames[static_cast<std::size_t>(i)];
            if (ancestor.board != previous->board || ancestor.black != previous->stands[BLACK])
                continue;
            if (!ancestor.record || !ancestor.moves.valid() || ancestor.moves.size() > MAX_MOVES)
                return DagTraceStatus::InvalidFrame;
            const Move path_move = frames[static_cast<std::size_t>(i) + 1].incoming_move;
            if (!well_formed_oracle_move(path_move) || color_of(path_move.moved_after_piece()) != previous->turn)
                return DagTraceStatus::InvalidFrame;
            for (std::size_t j = 0; j < ancestor.moves.size(); ++j)
                if (const Move move = ancestor.moves[j];
                    move == path_move || move == record.last_move)
                    ancestor.record->dag_moves.set(j);
            terminal.dag_terminal = true;
            return DagTraceStatus::Found;
        }
        current = *previous;
        record = records.probe(current.board, current.stands[BLACK], current.stands[WHITE]);
    }
    return DagTraceStatus::NotFound;
}

#if defined(GPS_DFPN_TRACE_COMPARE)
// オラクル内のフレームは深さと着手だけを保持する。そこで合流した場合は
// 未対応として追跡を止め、主探索の古い祖先に誤って印を付けない。
struct OracleDagVisit { HASH_KEY board; Hand black; Move incoming; };

template<typename Records>
inline DagTraceStatus trace_oracle_dag_source(const Position& pos, Record& terminal,
                                               const Records& records,
                                               const std::vector<DagTraceFrame>& search_frames,
                                               const std::vector<OracleDagVisit>& visits,
                                               std::size_t max_steps) {
    auto frames = search_frames;
    for (const auto& visit : visits)
        frames.push_back({visit.board, visit.black, visit.incoming, nullptr, {}});
    return trace_dag_source(pos.board_key(), terminal.stands, pos.side_to_move(), terminal,
                            records, frames, 1, max_steps);
}
#endif

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_DAG_SOURCE_H_INCLUDED
