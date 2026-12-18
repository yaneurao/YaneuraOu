#pragma once
#include "../../types.h"
#include "../../bitboard.h"
#include <cstdint>
namespace YaneuraOu {
class Position;
struct GpsPackedEffect {
    std::uint64_t effect[SQ_NB];
    std::uint64_t hands[COLOR_NB][8];
    std::uint64_t pieces_onboard[COLOR_NB], promoted;
    std::uint64_t effected_mask[COLOR_NB];
    Bitboard changed_effects[COLOR_NB];
    std::uint64_t changed_pieces, effected_changed[COLOR_NB];
    std::uint64_t pin_or_open[COLOR_NB];
    std::uint64_t king8_info[COLOR_NB];
    std::uint8_t king_mobility[COLOR_NB][8];
    bool changed_valid;
    std::uint8_t  board_id[SQ_NB], piece_square[40];
    Piece         shadow[SQ_NB];
    std::uint8_t shadow_id[SQ_NB];
    std::uint8_t effected_num[40][8];
    // As in GPS MobilityContent, adjacent direction numbers share a slot:
    // each long-range piece has at most one applicable direction per pair.
    std::uint8_t mobility[8][4];
    bool         valid;
    void         init(const Position& pos);
    void update_king_ray(Color defender, int direction);
    void update_king_mobility(Move move, Color us, std::uint8_t moving, std::uint8_t taken);
    std::uint64_t make_king8_info(Color defender) const;
    template<Color Defender> std::uint64_t make_king8_info_for() const;
    // 取り消し時は利きを更新するが、利かれた駒集合は着手前の値をまとめて復元する。
    template<bool Track, bool Add, bool UpdateMask = true> void apply_effect(Square target, Color attack, std::uint64_t change);
    template<bool Track, bool Add> void apply_empty_effect(Square target, Color attack, std::uint64_t change);
    void refresh_occupied_masks(std::uint8_t moving, std::uint8_t taken, Square moving_square, Square taken_square);
    template<bool Track, bool Add, bool UpdateMask = true> void piece_effect(Piece pc, Square from, unsigned id);
    template<bool Track, bool Add, bool UpdateMask, Color Attacker> void piece_effect_by_color(Piece pc, Square from, unsigned id);
    template<bool Track, bool Add, bool UpdateMask = true> void block_at(Square square, std::uint8_t blocker = 255);
    void         forward(Move move, Color us, std::uint8_t& moving, std::uint8_t& taken);
    void     rewind(Move move, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken,
                    const std::uint64_t previous_effected_mask[COLOR_NB]);
    void     do_ids(Move move, Color us, Piece captured, std::uint8_t& moving, std::uint8_t& taken);
    void     undo_ids(Move move, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken);
    unsigned count(Color c, Square sq) const {
        return unsigned((effect[sq] >> (c == BLACK ? 48 : 54)) & 63);
    }
    bool additional_attack(Square target, Color attack) const;
    void verify(const Position& pos) const;
};
}
