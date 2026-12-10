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

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_NODE_STAMP_H_INCLUDED
