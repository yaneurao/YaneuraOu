// NNUE評価関数に関するUSI拡張コマンド

#include "../config.h"

#if defined(ENABLE_TEST_CMD) && (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#include "nnue_test_command.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "../engine.h"
#include "../evaluate.h"
#include "../extra/tools.h"
#include "../misc.h"
#include "../movegen.h"
#include "../position.h"
#include "../types.h"
#include "../usi.h"
#include "network.h"
#if defined(EVAL_SFNN)
#include "layers/affine_transform_sparse_input.h"
#include "layers/clipped_relu.h"
#include "layers/sqr_clipped_relu.h"
#endif
#include "nnue_accumulator.h"
#include "nnz_helper.h"

namespace YaneuraOu::Eval::NNUE {

namespace {

#if defined(USE_SSSE3) || USE_NEON >= 8
// Compare sparse indices with a scalar scan, including incomplete SIMD groups.
// SIMDの端数を含む非ゼロ列挙を、単純な走査結果と照合する。
template<IndexType Dimensions>
bool check_nnz() {
  alignas(64) std::array<i32, Dimensions> input{};
  std::array<u16, Dimensions> indices{};
  for (unsigned pattern = 0; pattern < 16; ++pattern) {
    for (IndexType i = 0; i < Dimensions; ++i)
      input[i] = ((i * 19 + pattern * 13) % 7 < pattern % 8) ? i32(i + 1) : 0;
    IndexType count = 0;
    find_nnz<Dimensions>(input.data(), indices.data(), count);
    IndexType expected = 0;
    for (IndexType i = 0; i < Dimensions; ++i)
      if (input[i] && (expected >= count || indices[expected++] != i))
        return false;
    if (count != expected)
      return false;
  }
  return true;
}

void test_nnz() {
  const bool ok = check_nnz<1>() && check_nnz<7>() && check_nnz<8>() && check_nnz<9>()
               && check_nnz<15>() && check_nnz<16>() && check_nnz<17>() && check_nnz<31>()
               && check_nnz<32>() && check_nnz<33>() && check_nnz<63>() && check_nnz<64>()
               && check_nnz<65>() && check_nnz<66>() && check_nnz<384>();
  std::cout << (ok ? "test_nnz passed" : "test_nnz FAILED") << std::endl;
}
#endif

#if defined(EVAL_SFNN)
// 正常な符号付き整数と、途中で切れた圧縮データの読み込みを確認する。
void test_leb128() {
  auto block = [](u32 size, const std::string& payload) {
    std::string data = Leb128MagicString;
    for (int i = 0; i < 4; ++i)
      data += char((size >> (8 * i)) & 0xff);
    return data + payload;
  };
  auto check = [](const std::string& data, usize count, bool success,
                  const std::vector<i32>& expected = {}) {
    std::istringstream stream(data, std::ios::in | std::ios::binary);
    std::vector<i32> values(count);
    read_leb_128(stream, values.data(), count);
    return !stream.fail() == success && (!success || values == expected);
  };

  const std::string payload("\x00\x7f\xc0\x00\xbf\x7f\xff\xff\xff\xff\x07"
                            "\x80\x80\x80\x80\x78", 16);
  const std::string valid = block(u32(payload.size()), payload);
  bool ok = check(valid, 6, true, {0, -1, 64, -65, 2147483647, (-2147483647 - 1)});
  ok &= check("COMPRESSED", 1, false);
  ok &= check(std::string(Leb128MagicStringSize, 'x'), 1, false);
  ok &= check(std::string(Leb128MagicString) + std::string("\x01\x00", 2), 1, false);
  ok &= check(block(0, ""), 1, false);
  ok &= check(block(1, std::string("\x80", 1)), 1, false);
  ok &= check(block(2, std::string("\x00", 1)), 2, false);
  ok &= check(block(2, std::string("\x00\x00", 2)), 1, false);
  const std::string large(8200, '\0');
  ok &= check(block(u32(large.size()), large), large.size(), true, std::vector<i32>(large.size()));
  std::cout << (ok ? "test_leb128 passed" : "test_leb128 FAILED") << std::endl;
}

// Compare the loaded affine layers with scalar matrix multiplication.
template<template<IndexType, IndexType> class LayerType, IndexType Inputs, IndexType Outputs>
bool check_affine() {
  using Layer = LayerType<Inputs, Outputs>;
  const auto weight = [](IndexType row, IndexType col) { return int((row * 7 + col * 3) % 11) - 5; };
  std::stringstream parameters(std::ios::in | std::ios::out | std::ios::binary);
  for (IndexType row = 0; row < Outputs; ++row)
    write_little_endian<i32>(parameters, int(row) - 3);
  for (IndexType row = 0; row < Outputs; ++row)
    for (IndexType col = 0; col < Layer::PaddedInputDimensions; ++col)
      write_little_endian<i8>(parameters, col < Inputs ? weight(row, col) : 0);

  Layer layer{};
  if (!layer.read_parameters(parameters))
    return false;
  alignas(64) std::array<u8, Layer::PaddedInputDimensions> input{};
  alignas(64) std::array<i32, Layer::PaddedOutputDimensions> output{};
  for (unsigned pattern = 0; pattern < 10; ++pattern) {
    for (IndexType col = 0; col < Inputs; ++col)
      input[col] = ((col * 19 + pattern * 13) % 7 < pattern % 8) ? u8(col % 100 + 1) : 0;
    layer.propagate(input.data(), output.data());
    for (IndexType row = 0; row < Outputs; ++row) {
      int expected = int(row) - 3;
      for (IndexType col = 0; col < Inputs; ++col)
        expected += int(input[col]) * weight(row, col);
      if (output[row] != expected)
        return false;
    }
  }
  return true;
}

void test_sparse_affine() {
  // FT幅32はAVX512の非ゼロ列挙では1 SIMD単位に満たない。
  const bool ok = check_affine<Layers::AffineTransformSparseInput, 32, 8>()
               && check_affine<Layers::AffineTransformSparseInput, 96, 8>()
               && check_affine<Layers::AffineTransformSparseInput, 66, 8>()
               && check_affine<Layers::AffineTransformSparseInput, 66, 16>()
               && check_affine<Layers::AffineTransformSparseInput, 1536, 8>()
               && check_affine<Layers::AffineTransformSparseInput, 1536, 16>();
  std::cout << (ok ? "test_sparse_affine passed" : "test_sparse_affine FAILED") << std::endl;
}

void test_dense_affine() {
  const bool ok = check_affine<Layers::AffineTransform, 64, 1>()
               && check_affine<Layers::AffineTransform, 32, 3>()
               && check_affine<Layers::AffineTransform, 64, 3>()
               && check_affine<Layers::AffineTransform, 96, 3>()
               && check_affine<Layers::AffineTransform, 32, 8>()
               && check_affine<Layers::AffineTransform, 32, 16>();
  std::cout << (ok ? "test_dense_affine passed" : "test_dense_affine FAILED") << std::endl;
}

// Test separate and combined activation paths, including adjacent outputs in the network layout.
// 個別計算と融合計算を、出力が隣接するネットワーク上の配置でも比較する。
template<IndexType Dimensions>
bool check_activation() {
  alignas(64) std::array<i32, 64> input{};
  alignas(64) std::array<u8, 128> squared{}, clipped{}, combined{};
  Layers::SqrClippedReLU<Dimensions> sqr_layer;
  Layers::ClippedReLU<Dimensions> clip_layer;
  for (int pattern = 0; pattern < 40; ++pattern) {
    for (IndexType i = 0; i < Dimensions; ++i)
      input[i] = int((i * 9329 + pattern * 1013) % 100001) - 50000;
    sqr_layer.propagate(input.data(), squared.data());
    clip_layer.propagate(input.data(), clipped.data());
    sqr_layer.propagate_pair(input.data(), combined.data(), combined.data() + Dimensions);
    for (IndexType i = 0; i < Dimensions; ++i) {
      const i64 value = input[i];
      const u8 expected_sqr = u8(std::min<i64>(127, (value * value) >> (2 * WeightScaleBits + 7)));
      const u8 expected_clip = u8(std::clamp(input[i] >> WeightScaleBits, 0, 127));
      if (squared[i] != expected_sqr || clipped[i] != expected_clip
          || combined[i] != expected_sqr || combined[Dimensions + i] != expected_clip)
        return false;
    }
  }
  return true;
}

void test_activation() {
  const bool ok = check_activation<7>() && check_activation<8>() && check_activation<15>()
               && check_activation<16>() && check_activation<32>();
  std::cout << (ok ? "test_activation passed" : "test_activation FAILED") << std::endl;
}
#endif

// Check the actual int16 accumulator, not only the rounded final score.
// Exercise both perspectives, promotions, captures, fallback paths and undo.
// 丸めた最終評価値だけでなく16bitのFT累積値を比較し、両視点・成り・捕獲・全計算への切り替え・undoを検証する。
void test_accumulator(const Network& network, std::istream& stream) {
  int games = 100;
  stream >> games;
  if (games <= 0) {
    std::cout << "test_accumulator: games must be positive" << std::endl;
    return;
  }

  constexpr int max_ply = MAX_PLY;
  Position pos;

  auto stack = std::make_unique<AccumulatorStack>();
  AccumulatorCaches refreshTable;
  refreshTable.clear(network);
  auto current_state = [&]() { return &stack->latest(); };
  auto do_move = [&](Move move) {
    auto& dirties = stack->push(pos);
    pos.do_move(move, pos.gives_check(move), dirties);
  };
  auto undo_move = [&](Move move) { pos.undo_move(move); stack->pop(); };
  auto evaluate = [&]() { return Eval::evaluate(network, pos, *stack, refreshTable); };
  auto fresh_evaluate = [&]() { return Eval::evaluate(network, pos); };
#if defined(NNUE_SFNN2) && defined(NNUE_CYF) && !defined(NNUE_SFNN2_GENERIC) \
    && !defined(NNUE_CYF_THREATFULL) && !defined(NNUE_CYF_EK)
  // Evaluate after a king move with two earlier unevaluated frames: only
  // WHITE can be propagated through the king move at first.
  pos.set_hirate();
  stack->reset();
  network.featureTransformer.ensure_accumulator(pos, true, current_state(), refreshTable);
  std::vector<Move> view_sequence;
  AccumulatorState* before_king = nullptr;
  for (const char* text : {"7g7f", "3c3d", "5i6h", "8c8d"}) {
    const Move move = USIEngine::to_move(pos, text);
    if (move == Move::none() || !pos.legal(move)) {
      std::cout << "test_accumulator FAILED view test setup " << text << std::endl;
      return;
    }
    if (std::string(text) == "5i6h") before_king = current_state();
    do_move(move);
    view_sequence.push_back(move);
  }
  if (evaluate() != fresh_evaluate() || !before_king->computed_view[WHITE]
      || before_king->computed_view[BLACK]) {
    std::cout << "test_accumulator FAILED partial view propagation" << std::endl;
    return;
  }
  for (auto it = view_sequence.rbegin(); it != view_sequence.rend(); ++it) {
    undo_move(*it);
    if (evaluate() != fresh_evaluate()) {
      std::cout << "test_accumulator FAILED partial view undo" << std::endl;
      return;
    }
  }
#endif
#if defined(NNUE_SFNN2) && defined(NNUE_CYF_THREATFULL) && !defined(NNUE_SFNN2_GENERIC)
  // Delay evaluation through a bishop promotion and immediate recapture.
  // The intermediate horse cancels, but both hands and the Threat rows change.
  pos.set_hirate();
  stack->reset();
  network.featureTransformer.ensure_accumulator(pos, true, current_state(), refreshTable);
  for (const char* text : {"7g7f", "3c3d", "8h2b+", "3a2b"}) {
    const Move move = USIEngine::to_move(pos, text);
    if (move == Move::none() || !pos.legal(move)) {
      std::cout << "test_accumulator FAILED recapture setup " << text << std::endl;
      return;
    }
    do_move(move);
  }
  const Value recapture_score = evaluate();
  const auto recapture = accumulator_of(current_state());
  network.featureTransformer.refresh_accumulator_for_test(pos, current_state());
  if (recapture_score != evaluate()
      || std::memcmp(recapture.accumulation, accumulator_of(current_state()).accumulation,
                     sizeof(recapture.accumulation)) != 0) {
    std::cout << "test_accumulator FAILED delayed recapture" << std::endl;
    return;
  }
#endif
  PRNG prng(20261025);
  u64 moves = 0, pawn_moves = 0, pawn_captures = 0, promotions = 0, king_moves = 0, checksum = 0;
  for (int game = 0; game < games; ++game) {
    pos.set_hirate();
    stack->reset();
    network.featureTransformer.ensure_accumulator(pos, true, current_state(), refreshTable);
    // Cover delayed updates and null moves before testing ordinary one-ply updates.
    // 通常の1手差分に加え、評価を省略した連続着手とnull moveも検証する。
    PRNG delayed_prng(20261113 + game);
    for (int delay = 1; delay <= 6; ++delay) {
      const Value root_score = evaluate();
      std::vector<Move> sequence;
      for (int n = 0; n < delay; ++n) {
        MoveList<LEGAL_ALL> legal(pos);
        if (legal.size() == 0) break;
        Move move = legal.begin()[delayed_prng.rand(legal.size())];
        do_move(move);
        sequence.push_back(move);
      }
      if (!pos.checkers()) {

        pos.do_null_move(0);
        // Also evaluate a child while the null move is still active.
        // null moveを戻す前に子局面へ進み、null moveをまたぐ差分更新も検証する。
        MoveList<LEGAL_ALL> null_legal(pos);
        if (null_legal.size() != 0) {
          const Move child = null_legal.begin()[delayed_prng.rand(null_legal.size())];
          do_move(child);
          const Value child_score = evaluate();
          const auto child_accumulator = accumulator_of(current_state());
          network.featureTransformer.refresh_accumulator_for_test(pos, current_state());
          if (child_score != evaluate()
              || std::memcmp(child_accumulator.accumulation,
                             accumulator_of(current_state()).accumulation,
                             sizeof(child_accumulator.accumulation)) != 0) {
            std::cout << "test_accumulator FAILED child after null move" << std::endl;
            return;
          }
          undo_move(child);
        }
        if (evaluate() != fresh_evaluate()) {
          std::cout << "test_accumulator FAILED delayed null move" << std::endl;
          return;
        }
        pos.undo_null_move();
      }
      if (evaluate() != fresh_evaluate()) {
        std::cout << "test_accumulator FAILED delayed update" << std::endl;
        return;
      }
      const auto delayed = accumulator_of(current_state());
      network.featureTransformer.refresh_accumulator_for_test(pos, current_state());
      if (std::memcmp(delayed.accumulation, accumulator_of(current_state()).accumulation,
                      sizeof(delayed.accumulation)) != 0) {
        std::cout << "test_accumulator FAILED delayed FT" << std::endl;
        return;
      }
      for (auto it = sequence.rbegin(); it != sequence.rend(); ++it) {
        undo_move(*it);
        const Value ancestor_score = evaluate();
        const auto ancestor = accumulator_of(current_state());
        network.featureTransformer.refresh_accumulator_for_test(pos, current_state());
        if (ancestor_score != evaluate()
            || std::memcmp(ancestor.accumulation, accumulator_of(current_state()).accumulation,
                           sizeof(ancestor.accumulation)) != 0) {
          std::cout << "test_accumulator FAILED backward update" << std::endl;
          return;
        }
      }
      if (evaluate() != root_score) {
        std::cout << "test_accumulator FAILED delayed undo" << std::endl;
        return;
      }
    }
    for (int ply = 0; ply < max_ply; ++ply) {
      MoveList<LEGAL_ALL> legal(pos);
      if (legal.size() == 0) break;
      const Move move = legal.begin()[prng.rand(legal.size())];
      const auto parent = accumulator_of(current_state());
      do_move(move);
      const auto& dirty = current_state()->dirtyPiece;
      if (dirty.king_moved()) ++king_moves;
      for (int n = 0; n < dirty.count(); ++n) {
        const int before = dirty.change(n).old_piece.fb;
        const int after = dirty.change(n).new_piece.fb;
        if (before >= f_pawn && before < f_pawn + 162) {
          if (after >= f_hand_pawn && after < f_hand_lance) ++pawn_captures;
          else {
            ++pawn_moves;
            if (after < f_pawn || after >= f_pawn + 162) ++promotions;
          }
        }
      }
      network.featureTransformer.update_accumulator_if_possible(pos, current_state(), refreshTable);
#if defined(EVAL_SFNN) && NNUE_SFNN_PROGRESS_BUCKETS != 1
      {
      const auto progress = network.progress.sum_q16(pos, current_state());
      if (progress != network.progress.sum_q16(pos)) {
        std::cout << "test_accumulator FAILED incremental progress" << std::endl;
        return;
      }
      }
#endif
#if defined(USE_AVX512) && defined(NNUE_HAS_SFNN16_ACCUMULATOR_PROPAGATE)
      // Check raw fc_0 outputs, including values hidden by FV_SCALE rounding.
      // FV_SCALEで丸めると見えなくなる差も検出できるよう、fc_0の生の出力を比較する。
      alignas(CacheLineSize) TransformedFeatureType features[FeatureTransformer::BufferSize];
      network.featureTransformer.transform(pos, features, false, current_state(), refreshTable);
      const auto& fc = network.network[moves % kLayerStacks].fc_0;
      using Fc = std::remove_cv_t<std::remove_reference_t<decltype(fc)>>;
      alignas(CacheLineSize) typename Fc::OutputBuffer separate, fused;
      fc.propagate(features, separate);
      fc.template propagate_sfnn16_from_accumulator<kTransformedFeatureDimensions>(
          accumulator_of(current_state()).accumulation, pos.side_to_move(), fused);
      if (std::memcmp(separate, fused, sizeof(typename Fc::OutputType) * Fc::OutputDimensions) != 0) {
        std::cout << "test_accumulator FAILED fused fc_0 game " << game << " ply " << ply << std::endl;
        return;
      }
#endif
      const auto incremental = accumulator_of(current_state());
      const Value score = evaluate();
      network.featureTransformer.ensure_accumulator(pos, true, current_state(), refreshTable);
      const Value cached_reference = evaluate();
      if (score != cached_reference || std::memcmp(incremental.accumulation,
          accumulator_of(current_state()).accumulation, sizeof(incremental.accumulation)) != 0) {
        std::cout << "test_accumulator FAILED cached refresh game " << game << " ply " << ply << std::endl;
        return;
      }
      network.featureTransformer.refresh_accumulator_for_test(pos, current_state());
      const Value reference = evaluate();
      if (score != reference || std::memcmp(incremental.accumulation,
          accumulator_of(current_state()).accumulation, sizeof(incremental.accumulation)) != 0) {
        std::cout << "test_accumulator FAILED game " << game << " ply " << ply
                  << " sfen " << pos.sfen() << std::endl;
        return;
      }
      checksum = checksum * 6364136223846793005ULL + static_cast<u64>(score);
      undo_move(move);
      if (std::memcmp(parent.accumulation, accumulator_of(current_state()).accumulation,
                      sizeof(parent.accumulation)) != 0) {
        std::cout << "test_accumulator FAILED undo" << std::endl;
        return;
      }
      do_move(move);
      network.featureTransformer.update_accumulator_if_possible(pos, current_state(), refreshTable);
#if defined(EVAL_SFNN) && NNUE_SFNN_PROGRESS_BUCKETS != 1
      {
      const auto progress = network.progress.sum_q16(pos, current_state());
      if (progress != network.progress.sum_q16(pos)) {
        std::cout << "test_accumulator FAILED incremental progress" << std::endl;
        return;
      }
      }
#endif
      if (std::memcmp(incremental.accumulation, accumulator_of(current_state()).accumulation,
                      sizeof(incremental.accumulation)) != 0) {
        std::cout << "test_accumulator FAILED redo" << std::endl;
        return;
      }
      // Also test null from a computed, non-root parent with nonzero DirtyPiece.
      // DirtyPieceを持つ評価済みの非ルート局面からもnull moveを検証する。
      if (!pos.checkers()) {
        const Value parent_score = evaluate();
        pos.do_null_move();
        if (evaluate() != fresh_evaluate()) {
          std::cout << "test_accumulator FAILED computed parent null move" << std::endl;
          return;
        }
        pos.undo_null_move();
        if (evaluate() != parent_score) {
          std::cout << "test_accumulator FAILED computed parent null undo" << std::endl;
          return;
        }
      }
      ++moves;
    }
  }
  pos.set_hirate();
  std::cout << "test_accumulator passed: " << games << " games, " << moves
            << " moves, pawn moves " << pawn_moves << ", pawn captures " << pawn_captures
            << ", promotions " << promotions << ", king moves " << king_moves
            << ", checksum " << checksum << std::endl;
}

// 主に差分計算に関するRawFeaturesのテスト
void test_features() {
  Position pos;
  const u64 num_games = 1000;

  pos.set_hirate();
  const int MAX_PLY = 256; // 256手までテスト

  int ply; // 初期局面からの手数

  PRNG prng(20171128);

  u64 num_moves = 0;
  std::vector<u64> num_updates(kRefreshTriggers.size() + 1);
  std::vector<u64> num_resets(kRefreshTriggers.size());
  constexpr IndexType kUnknown = -1;
  std::vector<IndexType> trigger_map(RawFeatures::Dimensions, kUnknown);
  auto make_index_sets = [&](const Position& pos) {
    std::vector<std::vector<std::set<IndexType>>> index_sets(
        kRefreshTriggers.size(), std::vector<std::set<IndexType>>(2));
    for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
      Features::IndexList active_indices[2];
      RawFeatures::append_active_indices(pos, kRefreshTriggers[i],
                                       active_indices);
      for (const auto perspective : COLOR) {
        for (const auto index : active_indices[perspective]) {
          ASSERT(index < RawFeatures::Dimensions);
          ASSERT(index_sets[i][perspective].count(index) == 0);
          ASSERT(trigger_map[index] == kUnknown || trigger_map[index] == i);
          index_sets[i][perspective].insert(index);
          trigger_map[index] = i;
        }
      }
    }
    return index_sets;
  };
  auto update_index_sets = [&](const Position& pos, const Eval::DirtyPiece& dirty, auto* index_sets) {
    for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
      Features::IndexList removed_indices[2], added_indices[2];
      bool reset[2]{};
      RawFeatures::append_changed_indices(pos, kRefreshTriggers[i],
                                        removed_indices, added_indices, reset, dirty);
      for (const auto perspective : COLOR) {
        if (reset[perspective]) {
          (*index_sets)[i][perspective].clear();
          ++num_resets[i];
        } else {
          for (const auto index : removed_indices[perspective]) {
            ASSERT(index < RawFeatures::Dimensions);
            ASSERT((*index_sets)[i][perspective].count(index) == 1);
            ASSERT(trigger_map[index] == kUnknown || trigger_map[index] == i);
            (*index_sets)[i][perspective].erase(index);
            ++num_updates.back();
            ++num_updates[i];
            trigger_map[index] = i;
          }
        }
        for (const auto index : added_indices[perspective]) {
          ASSERT(index < RawFeatures::Dimensions);
          ASSERT((*index_sets)[i][perspective].count(index) == 0);
          ASSERT(trigger_map[index] == kUnknown || trigger_map[index] == i);
          (*index_sets)[i][perspective].insert(index);
          ++num_updates.back();
          ++num_updates[i];
          trigger_map[index] = i;
        }
      }
    }
  };

  std::cout << "feature set: " << RawFeatures::GetName()
            << "[" << RawFeatures::Dimensions << "]" << std::endl;
  std::cout << "start testing with random games";

  for (u64 i = 0; i < num_games; ++i) {
    auto index_sets = make_index_sets(pos);
    for (ply = 0; ply < MAX_PLY; ++ply) {
      MoveList<LEGAL_ALL> mg(pos); // 全合法手の生成

      // 合法な指し手がなかった == 詰み
      if (mg.size() == 0)
        break;

      // 生成された指し手のなかからランダムに選び、その指し手で局面を進める。
      Move m = mg.begin()[prng.rand(mg.size())];
      Dirties dirties;
      pos.do_move(m, pos.gives_check(m), dirties);
      const auto& dirty = dirties.dirtyPiece;
      ++num_moves;
      update_index_sets(pos, dirty, &index_sets);
      ASSERT(index_sets == make_index_sets(pos));
    }

    pos.set_hirate();

    // 100回に1回ごとに'.'を出力(進んでいることがわかるように)
    if ((i % 100) == 0)
      std::cout << "." << std::flush;
  }
  std::cout << "passed." << std::endl;
  std::cout << num_games << " games, " << num_moves << " moves, "
            << num_updates.back() << " updates, "
            << (1.0 * num_updates.back() / num_moves)
            << " updates per move" << std::endl;
  usize num_observed_indices = 0;
  for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
    const auto count = std::count(trigger_map.begin(), trigger_map.end(), i);
    num_observed_indices += count;
    std::cout << "TriggerEvent(" << static_cast<int>(kRefreshTriggers[i])
              << "): " << count << " features ("
              << (100.0 * count / RawFeatures::Dimensions) << "%), "
              << num_updates[i] << " updates ("
              << (1.0 * num_updates[i] / num_moves) << " per move), "
              << num_resets[i] << " resets ("
              << (100.0 * num_resets[i] / num_moves) << "%)"
              << std::endl;
  }
  std::cout << "observed " << num_observed_indices << " ("
            << (100.0 * num_observed_indices / RawFeatures::Dimensions)
            << "% of " << RawFeatures::Dimensions
            << ") features" << std::endl;
}

// 評価関数の構造を表す文字列を出力する
void print_info(std::istream& stream) {
  std::cout << "network architecture: " << get_architecture_string() << std::endl;

  while (true) {
    std::string file_name;
    stream >> file_name;
    if (file_name.empty()) break;

    u32 hashValue;
    std::string architecture;
    const Tools::Result result = [&]() {
      std::ifstream file_stream(file_name, std::ios::binary);
      if (!file_stream) return Tools::Result(Tools::ResultCode::FileReadError);
	  return read_header(file_stream, &hashValue, &architecture);
    }();

    std::cout << file_name << ": ";
    if (result.is_ok()) {
      if (hashValue == Network::hash) {
        std::cout << "matches with this binary";
        if (architecture != get_architecture_string()) {
          std::cout << ", but architecture string differs: " << architecture;
        }
        std::cout << std::endl;
      } else {
        std::cout << architecture << std::endl;
      }
    } else {
      std::cout << "failed to read header" << std::endl;
    }
  }
}

}  // namespace

// NNUE評価関数に関するUSI拡張コマンド
void TestCommand(IEngine& engine, std::istream& stream) {
  std::string sub_command;
  stream >> sub_command;

#if defined(EVAL_SFNN)
  if (sub_command == "test_leb128") {
    test_leb128();
  } else if (sub_command == "test_sparse_affine") {
    test_sparse_affine();
  } else if (sub_command == "test_dense_affine") {
    test_dense_affine();
  } else if (sub_command == "test_activation") {
    test_activation();
  } else
#endif
#if defined(USE_SSSE3) || USE_NEON >= 8
  if (sub_command == "test_nnz") {
    test_nnz();
  } else
#endif
  if (sub_command == "test_features") {
    test_features();
  } else if (sub_command == "test_accumulator") {
    if (const auto* network = engine.get_network())
      test_accumulator(*network, stream);
    else
      std::cout << "test_accumulator: NNUE/SFNN network unavailable (run isready first)" << std::endl;
  } else if (sub_command == "info") {
    print_info(stream);
  } else {
    std::cout << "usage:" << std::endl;
#if defined(EVAL_SFNN)
    std::cout << " test nn test_leb128" << std::endl;
    std::cout << " test nn test_sparse_affine" << std::endl;
    std::cout << " test nn test_dense_affine" << std::endl;
    std::cout << " test nn test_activation" << std::endl;
#endif
#if defined(USE_SSSE3) || USE_NEON >= 8
    std::cout << " test nn test_nnz" << std::endl;
#endif
    std::cout << " test nn test_features" << std::endl;
    std::cout << " test nn test_accumulator [games=100]" << std::endl;
    std::cout << " test nn info [path/to/" << EvalFileDefaultName << "...]" << std::endl;
  }
}

} // namespace YaneuraOu::Eval::NNUE

#endif  // defined(ENABLE_TEST_CMD) && (defined(EVAL_NNUE) || defined(EVAL_SFNN))
