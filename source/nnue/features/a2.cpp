// NNUE評価関数の入力特徴量A2の定義

#include "../../config.h"

#if (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#include "a2.h"
#include "index_list.h"

namespace YaneuraOu::Eval::NNUE::Features {

namespace {
  // 相手玉(e_king..fe_end2)を視点側の玉のplane(f_king..e_king)にまとめる。
  inline IndexType MapToA2Index(BonaPiece bp) {
    return static_cast<IndexType>(bp >= e_king ? bp - SQ_NB : bp);
  }
}

// 特徴量のうち、値が1であるインデックスのリストを取得する
void A2::append_active_indices(
    const Position& pos, Color perspective, IndexList* active) {
  // 選択されていない特徴量もコンパイルされるため、格納容量が不足する構成では書き込まない。
  if (RawFeatures::MaxActiveDimensions < MaxActiveDimensions) return;

  BonaPiece pieces[PIECE_NUMBER_NB];
  collect_bona_pieces(pos, perspective, pieces);
  for (PieceNumber i = PIECE_NUMBER_ZERO; i < PIECE_NUMBER_NB; ++i) {
    active->push_back(MapToA2Index(pieces[i]));
  }
}

// 特徴量のうち、一手前から値が変化したインデックスのリストを取得する
void A2::append_changed_indices(
    const Position& pos, Color perspective,
    IndexList* removed, IndexList* added, const Eval::DirtyPiece& dp) {
  for (int i = 0; i < dp.count(); ++i) {
    removed->push_back(MapToA2Index(static_cast<BonaPiece>(
        dp.change(i).old_piece.from[perspective])));
    added->push_back(MapToA2Index(static_cast<BonaPiece>(
        dp.change(i).new_piece.from[perspective])));
  }
}

} // namespace YaneuraOu::Eval::NNUE::Features

#endif  // (defined(EVAL_NNUE) || defined(EVAL_SFNN))
