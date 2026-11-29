// NNUE評価関数の入力特徴量A2の定義
// 玉を含む全駒のBonaPiece。視点側の玉と相手玉を同じplaneにまとめるv2エンコーディング。

#ifndef NNUE_FEATURES_A2_H_INCLUDED
#define NNUE_FEATURES_A2_H_INCLUDED

#include "../../config.h"

#if (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#include "../../evaluate.h"
#include "features_common.h"

namespace YaneuraOu::Eval::NNUE::Features {

// 特徴量A2：玉を含む全駒のBonaPiece
// 相手玉(e_king..fe_end2)は視点側の玉のplane(f_king..e_king)にまとめるので、次元数はe_king。
class A2 {
 public:
  static constexpr const char* kName = "A2";
  static constexpr u32 HashValue = 0xA20DCB9Bu;
  static constexpr IndexType Dimensions = e_king;
  static constexpr IndexType MaxActiveDimensions = PIECE_NUMBER_NB;
  static constexpr TriggerEvent kRefreshTrigger = TriggerEvent::kNone;

  static void append_active_indices(const Position& pos, Color perspective,
                                  IndexList* active);

  static void append_changed_indices(const Position& pos, Color perspective,
                                   IndexList* removed, IndexList* added, const Eval::DirtyPiece& dp);
};

} // namespace YaneuraOu::Eval::NNUE::Features

#endif  // (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#endif
