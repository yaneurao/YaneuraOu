// NNUE評価関数の入力特徴量Kの定義

#include "../../config.h"

#if (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#include <initializer_list>

#include "k.h"
#include "../../position.h"
#include "index_list.h"

namespace YaneuraOu::Eval::NNUE::Features {

// 特徴量のうち、値が1であるインデックスのリストを取得する
void K::append_active_indices(
    const Position& pos, Color perspective, IndexList* active) {
  // 選択されていない特徴量もコンパイルされるため、格納容量が不足する構成では書き込まない。
  if (RawFeatures::MaxActiveDimensions < MaxActiveDimensions) return;

  for (Color c : {BLACK, WHITE}) {
    const Square sq = pos.square<KING>(c);
    ASSERT_LV5(is_ok(sq));
    active->push_back(board_bona_piece(make_piece(c, KING), sq).from[perspective] - fe_end);
  }
}

// 特徴量のうち、一手前から値が変化したインデックスのリストを取得する
void K::append_changed_indices(
    const Position&, Color perspective,
    IndexList* removed, IndexList* added, const Eval::DirtyPiece& dp) {
  if (dp.king_moved()) {
    removed->push_back(
        dp.change(0).old_piece.from[perspective] - fe_end);
    added->push_back(
        dp.change(0).new_piece.from[perspective] - fe_end);
  }
}


} // namespace YaneuraOu::Eval::NNUE::Features

#endif  // (defined(EVAL_NNUE) || defined(EVAL_SFNN))
