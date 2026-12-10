// Identity of the exact search path used to prepare a GPS node.
#ifndef GPS_DFPN_HISTORY_NODE_STAMP_H_INCLUDED
#define GPS_DFPN_HISTORY_NODE_STAMP_H_INCLUDED

#include "history_search_context.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 準備したノードはcontextの寿命を超えて保持しない。
struct HistoryNodeStamp {
    const HistorySearchContext* context = nullptr;
    std::uint64_t token = 0;
    int remaining = 0;
    Move incoming = Move::none();
    Piece captured = PIECE_NB;

    bool matches(const Position& pos, const HistorySearchContext& target) const {
        return context == &target && token && token == target.path_token() && target.matches_position(pos);
    }
};

// 履歴と残り手数を完全照合する試験表だけで使う反証。
// 残り0手の境界と、判定可能な四回目の反復に使う。
// HAND_ZEROは既存のGPS集約APIに必要な仮の値であり、持駒優越による再利用には使えない。
// この記録と、その結果から得た祖先の不詰は指定手数以内の結論である。
inline bool set_history_refutation(Record& record) {
    if (record.pieces_type != RecordBase::PiecesType::Unset) return false;
    record.set_disproof_pieces(HAND_ZERO);
    record.proof_disproof = ProofDisproof::no_checkmate();
    return true;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_NODE_STAMP_H_INCLUDED
