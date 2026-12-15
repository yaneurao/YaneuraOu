// Based on OpenShogiLib std/osl/pathEncoding.h and pathEncoding.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PATH_ENCODING_H_INCLUDED
#define GPS_DFPN_PATH_ENCODING_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
#include <random>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 指し手の出現位置・移動元・移動先・駒種を、元実装と同じ形式で記録する。
// 局面キーとは別であり、異なる手順での循環・合流を識別するために使う。
class PathEncoding {
   public:
    explicit PathEncoding(Color turn, int depth = 0) : path(turn == BLACK ? 0 : 1), depth_(depth) {
        assert(depth >= 0);
    }

    Color turn() const { return path & 1 ? WHITE : BLACK; }
    std::uint64_t value() const { return path; }
    int depth() const { return depth_; }

    // 詰み探索で使う通常の指し手のみを受け取る。null moveには未対応。
    void push(Move move) {
        assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
        assert(color_of(move.moved_after_piece()) == turn());
        path += move_key(depth_, move);
        ++depth_;
    }

    void pop(Move move) {
        assert(depth_ > 0 && move.is_ok() && move.moved_after_piece() != NO_PIECE);
        --depth_;
        path -= move_key(depth_, move);
        assert(color_of(move.moved_after_piece()) == turn());
    }

    friend bool operator==(const PathEncoding& a, const PathEncoding& b) {
        return a.path == b.path;
    }
    friend bool operator!=(const PathEncoding& a, const PathEncoding& b) { return !(a == b); }

   private:
    static constexpr std::size_t DepthCount = 256;
    // OSLの添字は256升だが、将棋で使うのは駒打ち元0と盤上81升だけ。
    static constexpr std::size_t OriginalSquareCount = 256;
    static constexpr std::size_t StoredSquareCount = 1 + SQ_NB;
    static constexpr std::size_t PieceCount = 16;
    using Values = std::array<std::uint64_t, DepthCount * StoredSquareCount * PieceCount>;

    static constexpr bool stored_square(std::size_t square) {
        return square == 0 || (square / 16 >= 1 && square / 16 <= 9
                               && square % 16 >= 2 && square % 16 <= 10);
    }
    static constexpr std::size_t compact_square(std::size_t square) {
        return square == 0 ? 0 : 1 + (square / 16 - 1) * 9 + (square % 16 - 2);
    }

    // 一度だけ生成し、全インスタンスで読み取り専用に共有する。
    static const Values& values() {
        static const auto table = [] {
            auto result = std::make_unique<Values>();
            std::mt19937 rng;
            // 全256升分の乱数を生成し、OSLと同じ順序の値を必要な升だけ保存する。
            for (std::size_t depth = 0; depth < DepthCount; ++depth)
                for (std::size_t square = 0; square < OriginalSquareCount; ++square)
                    for (std::size_t piece = 0; piece < PieceCount; ++piece)
                    {
                        const std::uint64_t high = rng();
                        const std::uint32_t low = rng();
                        if (stored_square(square))
                            (*result)[(depth * StoredSquareCount + compact_square(square)) * PieceCount + piece]
                              = (high << 32) + (low & ~std::uint32_t(1));
                    }
            return result;
        }();
        return *table;
    }

    // OpenShogiLibの駒種番号。移動前と移動後で成りを区別する。
    static std::size_t piece_index(PieceType pt) {
        constexpr std::array<std::uint8_t, 16> indexes = {
          0, 10, 11, 12, 13, 14, 15, 9, 8, 2, 3, 4, 5, 6, 7, 0};
        assert(pt > NO_PIECE_TYPE && pt < QUEEN);
        return indexes[pt];
    }

    static std::uint64_t move_key(int depth, Move move) {
        // 圧縮添字は打ち駒の移動元が0、盤上の升が1 + Square。
        // 元の256升形式に変換してから圧縮し直す必要はない。
        static_assert(SQ_11 == 0 && SQ_12 == 1 && SQ_21 == 9 && SQ_99 == 80 && SQ_NB == 81);
        assert(depth >= 0 && int(move.to_sq()) < SQ_NB);
        const PieceType after = type_of(move.moved_after_piece());
        const PieceType before = move.is_promote() ? raw_type_of(move.moved_after_piece()) : after;
        const std::size_t from = move.is_drop() ? 0 : 1 + std::size_t(move.from_sq());
        const std::size_t to = 1 + std::size_t(move.to_sq());
        assert(from < StoredSquareCount && to < StoredSquareCount);
        const auto offset = std::size_t(depth) % DepthCount * StoredSquareCount * PieceCount;
        const auto& table = values();
        return table[offset + from * PieceCount + piece_index(before)]
             + table[offset + to * PieceCount + piece_index(after)] + 1;
    }

    std::uint64_t path;
    int depth_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PATH_ENCODING_H_INCLUDED
