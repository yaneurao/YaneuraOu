#pragma once
#include "../../types.h"
#include "../../bitboard.h"
#include <array>
#include <cstdint>
namespace YaneuraOu {
class Position;
struct GpsPackedEffect {
    // OSL NumSimpleEffectTable::effects と同じ256升の64bit利き情報。
    alignas(16) std::uint64_t effects[256];
    // OSL SimpleStateのstand_maskとstand_count。枚数はKINGからROOKの順。
    std::uint64_t stand_mask[COLOR_NB];
    std::uint8_t stand_count[COLOR_NB][8];
    std::uint64_t pieces_onboard[COLOR_NB], promoted;
    std::uint64_t effected_mask[COLOR_NB];
    Bitboard changed_effects[COLOR_NB];
    std::uint64_t changed_pieces, effected_changed[COLOR_NB];
    std::uint64_t pin_or_open[COLOR_NB];
    std::uint64_t king8_info[COLOR_NB];
    std::uint8_t king_mobility[COLOR_NB][8];
    bool changed_valid;
    // OSL SimpleState::board: 256升、１升に駒種・先後・駒番号・升を格納する。
    alignas(16) std::uint32_t shadow_board[256];
    // OSL SimpleState::pieces: 駒番号ごとに同じ形式の駒情報を保持する。
    alignas(16) std::uint32_t piece_info[40];
    std::uint8_t effected_num[40][8];
    // OSL MobilityContent: 本家の方向番号を２で割った位置に終点の256升形式を保持する。
    std::uint8_t mobility[8][4];
    bool         valid;
    static constexpr std::size_t osl_square(Square sq) {
        const auto index = std::size_t(sq);
        return (index / 9 + 1) * 16 + index % 9 + 2;
    }
    static constexpr bool osl_on_board(unsigned index) {
        return index / 16 >= 1 && index / 16 <= 9 && index % 16 >= 2 && index % 16 <= 10;
    }
    static constexpr unsigned mobility_slot(unsigned direction) {
        constexpr std::array<unsigned, 8> slots = {1, 0, 0, 2, 1, 3, 3, 2};
        return slots[direction];
    }
    static Square from_osl_square(unsigned index) {
        ASSERT_LV3(osl_on_board(index));
        return Square((index / 16 - 1) * 9 + index % 16 - 2);
    }
    static constexpr unsigned stand_index(PieceType pt) {
        constexpr std::array<unsigned, 8> indexes = {0, 2, 3, 4, 5, 6, 7, 1};
        return indexes[pt];
    }
    static constexpr std::uint64_t piece_type_mask(PieceType pt) {
        switch (pt) {
        case PAWN:   return (std::uint64_t(1) << 18) - 1;
        case KNIGHT: return std::uint64_t(15) << 18;
        case SILVER: return std::uint64_t(15) << 22;
        case GOLD:   return std::uint64_t(15) << 26;
        case LANCE:  return std::uint64_t(15) << 32;
        case BISHOP: return std::uint64_t(3) << 36;
        case ROOK:   return std::uint64_t(3) << 38;
        default:     return 0;
        }
    }
    std::uint64_t hand_numbers(Color c, PieceType pt) const {
        ASSERT_LV3((c == BLACK || c == WHITE) && pt >= PAWN && pt < KING);
        return stand_mask[c] & piece_type_mask(pt);
    }
    void add_stand_piece(Color c, PieceType pt, unsigned number) {
        ASSERT_LV3(number < 40 && (piece_type_mask(pt) & (std::uint64_t(1) << number)));
        const auto bit = std::uint64_t(1) << number;
        ASSERT_LV3(!(stand_mask[c] & bit));
        stand_mask[c] ^= bit;
        ++stand_count[c][stand_index(pt)];
    }
    void remove_stand_piece(Color c, PieceType pt, unsigned number) {
        ASSERT_LV3(number < 40 && (piece_type_mask(pt) & (std::uint64_t(1) << number)));
        const auto bit = std::uint64_t(1) << number;
        ASSERT_LV3((stand_mask[c] & bit) && stand_count[c][stand_index(pt)]);
        stand_mask[c] ^= bit;
        --stand_count[c][stand_index(pt)];
    }
    Piece shadow_piece(Square sq) const {
        constexpr std::array<std::uint8_t, 16> from_osl = {
          0, 0, 9, 10, 11, 12, 13, 14, 8, 7, 1, 2, 3, 4, 5, 6};
        const auto value = shadow_board[osl_square(sq)];
        const auto pt = from_osl[(value >> 16) & 15];
        return pt ? make_piece(value >> 31 ? WHITE : BLACK, PieceType(pt)) : NO_PIECE;
    }
    unsigned shadow_number(Square sq) const {
        const auto value = shadow_board[osl_square(sq)];
        const unsigned number = (value >> 8) & 255;
        return number < 40 ? number : 255;
    }
    static std::uint32_t pack_piece(Piece pc, unsigned number, Square sq) {
        constexpr std::array<std::uint8_t, 16> to_osl = {
          0, 10, 11, 12, 13, 14, 15, 9, 8, 2, 3, 4, 5, 6, 7, 0};
        ASSERT_LV3(number < 40 && type_of(pc) > NO_PIECE_TYPE && type_of(pc) < QUEEN);
        ASSERT_LV3(sq == SQ_NB || sq < SQ_NB);
        const auto index = sq == SQ_NB ? 0 : osl_square(sq);
        const std::uint32_t owner = color_of(pc) == WHITE ? 0xfff00000u : 0;
        return owner | (std::uint32_t(to_osl[type_of(pc)]) << 16)
                     | (std::uint32_t(number) << 8) | std::uint32_t(index);
    }
    void set_shadow(Square sq, Piece pc, unsigned number) {
        const auto index = osl_square(sq);
        shadow_board[index] = pc == NO_PIECE ? 0x8000 : pack_piece(pc, number, sq);
    }
    Square piece_square(unsigned number) const {
        ASSERT_LV3(number < 40);
        const unsigned index = piece_info[number] & 255;
        if (!index) return SQ_NB;
        return from_osl_square(index);
    }
    std::uint64_t& effect_at(Square sq) { return effects[osl_square(sq)]; }
    std::uint64_t effect_at(Square sq) const { return effects[osl_square(sq)]; }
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
    void     do_ids(Move move, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken);
    void     undo_ids(Move move, Color us, Piece captured, std::uint8_t moving, std::uint8_t taken);
    unsigned count(Color c, Square sq) const {
        return unsigned((effect_at(sq) >> (c == BLACK ? 48 : 54)) & 63);
    }
    bool additional_attack(Square target, Color attack) const;
    void verify(const Position& pos) const;
};
}
