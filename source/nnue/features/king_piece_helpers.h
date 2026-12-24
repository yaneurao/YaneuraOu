// Shared piece collection and feature-coordinate helpers for shogi HalfKP/HalfKA.
// 将棋のHalfKP・HalfKA系で共用する駒情報収集・特徴量座標変換の補助処理。

#ifndef NNUE_FEATURES_KING_PIECE_HELPERS_H_INCLUDED
#define NNUE_FEATURES_KING_PIECE_HELPERS_H_INCLUDED

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
#include "../../evaluate.h"
#include "../../position.h"
#include "features_common.h"
#include "index_list.h"

namespace YaneuraOu::Eval::NNUE::Features {

// Mirror a board piece for a horizontally mirrored king; hand pieces are unchanged.
// 左右反転した玉に合わせて盤上の駒を反転する。持駒は反転しない。
inline BonaPiece mirror_piece(BonaPiece p) {
    if (p >= fe_hand_end) {
        IndexType piece_index = (p - fe_hand_end) / SQ_NB;
        Square sq_p = static_cast<Square>((p - fe_hand_end) % SQ_NB);
        sq_p = Mir(sq_p);
        p = static_cast<BonaPiece>(fe_hand_end + piece_index * static_cast<IndexType>(SQ_NB) + sq_p);
    }
    return p;
}

// Return the associated king square in the feature's perspective, not the side to move.
// 特徴量の視点に合わせた玉位置を返す。perspectiveは現在の手番とは独立。
// 全計算で駒を収集済みの場合は、下のcollect_pieces_with_kingでその結果から玉位置を得る。
// Passing perspective by reference preserves GCC code for the friend-king feature path.
// 自玉を使う現行構成でGCCの生成コードを維持するため、perspectiveは参照で渡す。
template<Side AssociatedKing>
inline Square oriented_king_square(const Position& pos, const Color& perspective) {
    const Color target = AssociatedKing == Side::kFriend ? perspective : ~perspective;
    // 単玉の詰将棋で通常探索に戻る場合、不在玉には全計算・差分計算とも
    // 視点変換後の先頭の列を使う。SQ_NB は特徴量の添字には使えない。
    const Square sq = pos.square<KING>(target);
    if (sq == SQ_NB) return SQ_ZERO;
    return perspective == BLACK ? sq : Inv(sq);
}

// Enumerate both old and new features, including kings, for HalfKA variants.
// HalfKA系の変更前後の特徴量を、玉を含めて元の順序で列挙する。
// 玉のplaneを分けるか統合するか、左右反転するかは各Featureのmake_indexに任せる。
// Keep the loop in its caller, including the larger mirrored HalfKA_hm1 instantiation.
// 左右反転を含むHalfKA_hm1でも、このループの関数呼び出しを増やさない。
template<typename Feature>
sf_always_inline void append_halfka_changed_indices(
  Square sq_k, Color perspective, IndexList* removed, IndexList* added,
  const Eval::DirtyPiece& dp) {
    for (int i = 0; i < dp.count(); ++i) {
        const auto old_p = static_cast<BonaPiece>(dp.change(i).old_piece.from[perspective]);
        removed->push_back(Feature::make_index(sq_k, old_p));
        const auto new_p = static_cast<BonaPiece>(dp.change(i).new_piece.from[perspective]);
        added->push_back(Feature::make_index(sq_k, new_p));
    }
}

// Preserve the fixed BonaPiece order and derive the perspective-oriented king square
// from that same collection. No extra board scan or king lookup is needed.
// BonaPieceの固定順序を維持し、同じ収集結果から視点に合わせた玉のマスを求める。
// 盤面の再走査や玉の位置の再取得は行わない。
template<Side AssociatedKing>
inline void collect_pieces_with_king(const Position& pos, Color perspective,
                                    BonaPiece* pieces, Square* sq_target_k) {
    collect_bona_pieces(pos, perspective, pieces);
    const PieceNumber target = (AssociatedKing == Side::kFriend) ?
      static_cast<PieceNumber>(PIECE_NUMBER_KING + perspective) :
      static_cast<PieceNumber>(PIECE_NUMBER_KING + ~perspective);
    *sq_target_k = pieces[target] == BONA_PIECE_ZERO ? SQ_ZERO
                                                    : static_cast<Square>((pieces[target] - f_king) % SQ_NB);
}

// Enumerate all pieces, including kings, in the existing BonaPiece order.
// 玉を含む全駒を従来のBonaPiece順で列挙する。座標変換は各Featureのmake_indexに任せる。
template<typename Feature, Side AssociatedKing>
sf_always_inline void append_halfka_active_indices(
  const Position& pos, Color perspective, IndexList* active) {
    // Preserve the compile-time guard for architectures with smaller index storage.
    // 選択されていない特徴量もコンパイルされるため、格納容量が不足する構成では書き込まない。
    if (RawFeatures::MaxActiveDimensions < Feature::MaxActiveDimensions) return;

    BonaPiece pieces[PIECE_NUMBER_NB];
    Square sq_target_k;
    collect_pieces_with_king<AssociatedKing>(pos, perspective, pieces, &sq_target_k);
    for (PieceNumber i = PIECE_NUMBER_ZERO; i < PIECE_NUMBER_NB; ++i)
        active->push_back(Feature::make_index(sq_target_k, pieces[i]));
}

} // namespace YaneuraOu::Eval::NNUE::Features
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // NNUE_FEATURES_KING_PIECE_HELPERS_H_INCLUDED
