// Study-only construction of a fresh position with a captured piece returned.
#ifndef GPS_DFPN_VIRTUAL_RETURN_POSITION_H_INCLUDED
#define GPS_DFPN_VIRTUAL_RETURN_POSITION_H_INCLUDED

#include <array>
#include <optional>
#include <sstream>
#include <string>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// Accumulated transfers from the attacker to the defender. This records hand
// differences only; it does not preserve the history of hypothetical positions.
class VirtualHandTransfers {
   public:
    bool add(PieceType piece) {
        if (piece < PAWN || piece > GOLD || counts_[piece] >= PIECE_BIT_MASK[piece])
            return false;
        ++counts_[piece];
        return true;
    }
    int count(PieceType piece) const {
        return piece >= PAWN && piece <= GOLD ? counts_[piece] : 0;
    }

   private:
    std::array<int, PIECE_HAND_NB> counts_{};
};

// Returns an SFEN only. This does not retain or validate the actual game history,
// nor does it prove that an interposition is futile. The source is never modified.
inline std::optional<std::string> virtual_return_sfen(const Position& source, Color attacker,
                                                      const VirtualHandTransfers& transfers) {
    if (attacker != BLACK && attacker != WHITE) return std::nullopt;
    Hand hands[COLOR_NB] = {source.hand_of(BLACK), source.hand_of(WHITE)};
    bool transferred = false;
    constexpr PieceType order[] = {ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN};
    for (const PieceType piece : order) {
        const int count = transfers.count(piece);
        if (hand_count(hands[attacker], piece) < count
            || hand_count(hands[~attacker], piece) + count > PIECE_BIT_MASK[piece]) return std::nullopt;
        for (int i = 0; i < count; ++i) {
            sub_hand(hands[attacker], piece);
            add_hand(hands[~attacker], piece);
        }
        transferred |= count != 0;
    }
    if (!transferred) return std::nullopt;
    std::istringstream input(source.sfen());
    std::string board, turn, previous_hands, ply, trailing;
    if (!(input >> board >> turn >> previous_hands >> ply) || (input >> trailing)) return std::nullopt;
    std::string result = board + ' ' + turn + ' ';
    bool any = false;
    for (Color color : {BLACK, WHITE}) {
        for (const PieceType piece : order) {
            const int count = hand_count(hands[color], piece);
            if (!count) continue;
            any = true;
            if (count > 1) result += std::to_string(count);
            result += PieceToCharBW[make_piece(color, piece)];
        }
    }
    if (!any) result += '-';
    return result + ' ' + ply;
}

inline std::optional<std::string> virtual_return_sfen(const Position& source, Color attacker, PieceType captured) {
    VirtualHandTransfers transfers;
    return transfers.add(captured) ? virtual_return_sfen(source, attacker, transfers) : std::nullopt;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_VIRTUAL_RETURN_POSITION_H_INCLUDED
