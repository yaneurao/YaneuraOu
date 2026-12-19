// GPS/OpenShogiLib HashKey128, for comparing the port with the original.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_OSL_HASH_KEY_STUDY_H_INCLUDED
#define GPS_DFPN_OSL_HASH_KEY_STUDY_H_INCLUDED

#include <array>
#include <cstdint>
#include <type_traits>

#include "../../types.h"

namespace YaneuraOu { class Position; }

namespace YaneuraOu::Mate::GpsDfpn {

// The first 96 bits contain the board and turn; the final 32 bits contain
// Black's stand in OSL's PieceStand layout. This is a comparison helper and
// is not yet used as the key of the search tables.
struct OslHashKeyStudy {
    std::uint64_t board64 = 0;
    std::uint32_t board32 = 0;
    std::uint32_t black_stand = 0;

    bool operator==(const OslHashKeyStudy& other) const {
        return board64 == other.board64 && board32 == other.board32 && black_stand == other.black_stand;
    }
    bool operator!=(const OslHashKeyStudy& other) const { return !(*this == other); }

    static OslHashKeyStudy from_position(const Position& pos);

    // move must be legal or null; captured is the destination piece before a
    // legal move (NO_PIECE for a null move). As in OSL, make and unmake work
    // without accessing the current board.
    OslHashKeyStudy after(Move move, Piece captured) const {
        OslHashKeyStudy result = *this;
        if (move != Move::null()) {
            ASSERT_LV3(move.is_ok() && move.moved_after_piece() != NO_PIECE);
            const Piece after = move.moved_after_piece();
            const Color mover = color_of(after);
            ASSERT_LV3(mover == ((board64 & 1) ? WHITE : BLACK));
            ASSERT_LV3(captured == NO_PIECE || (color_of(captured) != mover && type_of(captured) != KING));
            if (captured != NO_PIECE) {
                result.change_board(move.to_sq(), captured, false);
                if (mover == BLACK) result.black_stand += std::uint32_t(1) << stand_shift(raw_type_of(captured));
            }
            if (move.is_drop()) {
                if (mover == BLACK) result.black_stand -= std::uint32_t(1) << stand_shift(move.move_dropped_piece());
            } else {
                result.change_board(move.from_sq(), move.is_promote() ? raw_of(after) : after, false);
            }
            result.change_board(move.to_sq(), after, true);
        }
        result.board64 ^= 1;
        return result;
    }

    OslHashKeyStudy before(Move move, Piece captured) const {
        OslHashKeyStudy result = *this;
        if (move != Move::null()) {
            ASSERT_LV3(move.is_ok() && move.moved_after_piece() != NO_PIECE);
            const Piece after = move.moved_after_piece();
            const Color mover = color_of(after);
            ASSERT_LV3(mover != ((board64 & 1) ? WHITE : BLACK));
            ASSERT_LV3(captured == NO_PIECE || (color_of(captured) != mover && type_of(captured) != KING));
            if (captured != NO_PIECE) {
                result.change_board(move.to_sq(), captured, true);
                if (mover == BLACK) result.black_stand -= std::uint32_t(1) << stand_shift(raw_type_of(captured));
            }
            if (move.is_drop()) {
                if (mover == BLACK) result.black_stand += std::uint32_t(1) << stand_shift(move.move_dropped_piece());
            } else {
                result.change_board(move.from_sq(), move.is_promote() ? raw_of(after) : after, true);
            }
            result.change_board(move.to_sq(), after, false);
        }
        result.board64 ^= 1;
        return result;
    }

   private:
    struct TableEntry { std::uint64_t board64; std::uint32_t board32, stand; };
    static const TableEntry table[256 * 32];

    static unsigned osl_square(Square sq) {
        ASSERT_LV3(sq < SQ_NB);
        const auto index = unsigned(sq);
        return (index / 9 + 1) * 16 + index % 9 + 2;
    }
    static unsigned piece_index(Piece pc) {
        constexpr std::array<unsigned, 16> types = {0, 10, 11, 12, 13, 14, 15, 9, 8, 2, 3, 4, 5, 6, 7, 0};
        ASSERT_LV3(type_of(pc) > NO_PIECE_TYPE && type_of(pc) < QUEEN);
        return types[type_of(pc)] + (color_of(pc) == BLACK ? 16 : 0);
    }
    static unsigned stand_shift(PieceType pt) {
        // OSL PieceStand bit offsets in YaneuraOu's PieceType order.
        constexpr std::array<unsigned, 8> shifts = {0, 18, 14, 10, 6, 3, 0, 24};
        ASSERT_LV3(pt >= PAWN && pt <= GOLD);
        return shifts[pt];
    }
    void change_board(Square sq, Piece pc, bool add) {
        const auto& value = table[osl_square(sq) * 32 + piece_index(pc)];
        if (add) { board64 += value.board64; board32 += value.board32; }
        else { board64 -= value.board64; board32 -= value.board32; }
    }
};

static_assert(sizeof(OslHashKeyStudy) == 16);
// Positionのcopy_from()は局面本体をブロックコピーする。
static_assert(std::is_trivially_copyable_v<OslHashKeyStudy>);

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
