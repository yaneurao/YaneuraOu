// Study-only construction of a fresh position with a captured piece returned.
#ifndef GPS_DFPN_VIRTUAL_RETURN_POSITION_H_INCLUDED
#define GPS_DFPN_VIRTUAL_RETURN_POSITION_H_INCLUDED

#include <optional>
#include <sstream>
#include <string>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// Returns an SFEN only. This does not retain or validate the actual game history,
// nor does it prove that an interposition is futile. The source is never modified.
inline std::optional<std::string> virtual_return_sfen(const Position& source, Color attacker, PieceType captured) {
    if ((attacker != BLACK && attacker != WHITE) || captured < PAWN || captured > GOLD)
        return std::nullopt;
    Hand hands[COLOR_NB] = {source.hand_of(BLACK), source.hand_of(WHITE)};
    if (!hand_count(hands[attacker], captured)
        || hand_count(hands[~attacker], captured) >= PIECE_BIT_MASK[captured]) return std::nullopt;
    sub_hand(hands[attacker], captured);
    add_hand(hands[~attacker], captured);
    std::istringstream input(source.sfen());
    std::string board, turn, previous_hands, ply, trailing;
    if (!(input >> board >> turn >> previous_hands >> ply) || (input >> trailing)) return std::nullopt;
    std::string result = board + ' ' + turn + ' ';
    bool any = false;
    constexpr PieceType order[] = {ROOK, BISHOP, GOLD, SILVER, KNIGHT, LANCE, PAWN};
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

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_VIRTUAL_RETURN_POSITION_H_INCLUDED
