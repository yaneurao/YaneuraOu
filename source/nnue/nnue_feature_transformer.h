// A class that converts the input features of the NNUE evaluation function
// NNUE評価関数の入力特徴量の変換を行うクラス

#ifndef NNUE_FEATURE_TRANSFORMER_H_INCLUDED
#define NNUE_FEATURE_TRANSFORMER_H_INCLUDED

#include "../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include <algorithm>
#if !STOCKFISH
#include <array>
#endif
#include <cstdint>
#include <cstring>
#include <iosfwd>
#if STOCKFISH
#include <iterator>
#endif
#if !STOCKFISH
#include <initializer_list>
#include <string>
#include <type_traits>
#endif

#include "../position.h"
#include "../types.h"
#include "nnue_accumulator.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "simd.h"

#if !STOCKFISH
#include "features/index_list.h"

#if defined(USE_FINNY_TABLES) || (defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE > 1)
#include "features/half_ka_hm2.h"
#include "features/half_ka2.h"
#include "features/half_ka1.h"
#include "features/half_ka_hm1.h"
#include "features/half_kp_vm.h"
#include "features/half_kp.h"
#include "features/k.h"
#include "features/king_piece_helpers.h"
#endif

// Lossless packed FT weights; keep unsupported builds on the original path.
// FT重みを可逆に圧縮する。非対応のビルドでは従来経路を使う。
#if defined(NNUE_FT_SPARSE8) && (defined(USE_AVX512) || defined(USE_AVX2)) && defined(EVAL_SFNN)
#define NNUE_FT_PACKED8
#include <limits>
#include <vector>
#endif
#endif // !STOCKFISH


#if defined(NNUE_CYF)
#include "cyf_ft8.h"
#else

namespace YaneuraOu::Eval::NNUE {

#if STOCKFISH
// Returns the inverse of a permutation
// 順列の逆順列を返す。
template<usize Len>
constexpr std::array<usize, Len> invert_permutation(const std::array<usize, Len>& order) {
    std::array<usize, Len> inverse{};
    for (usize i = 0; i < order.size(); i++)
        inverse[order[i]] = i;
    return inverse;
}

// Divide a byte region of size TotalSize to chunks of size
// BlockSize, and permute the blocks by a given order
// バイト領域をBlockSize単位に分け、指定された順序でブロックを並べ替える。
template<usize BlockSize, typename T, usize N, usize OrderSize>
void permute(std::array<T, N>& data, const std::array<usize, OrderSize>& order) {
    constexpr usize TotalSize = N * sizeof(T);

    static_assert(TotalSize % (BlockSize * OrderSize) == 0,
                  "ChunkSize * OrderSize must perfectly divide TotalSize");

    constexpr usize ProcessChunkSize = BlockSize * OrderSize;

    std::array<std::byte, ProcessChunkSize> buffer{};

    std::byte* const bytes = reinterpret_cast<std::byte*>(data.data());

    for (usize i = 0; i < TotalSize; i += ProcessChunkSize)
    {
        std::byte* const values = &bytes[i];

        for (usize j = 0; j < OrderSize; j++)
        {
            auto* const buffer_chunk = &buffer[j * BlockSize];
            auto* const value_chunk  = &values[order[j] * BlockSize];

            std::copy(value_chunk, value_chunk + BlockSize, buffer_chunk);
        }

        std::copy(std::begin(buffer), std::end(buffer), values);
    }
}
#endif

/*
 例) FT1536のときのkNumChunksの計算

┌─────────┬───────────────┬─────────────────┬────────────┐
│  SIMD            │ sizeof(vec_t)                │ / sizeof(int16)                  │ kNumChunks             │
├─────────┼───────────────┼─────────────────┼────────────┤
│ AVX-512          │ 64                           │ 32                               │ 1536/32=48             │
├─────────┼───────────────┼─────────────────┼────────────┤
│ AVX2             │ 32                           │ 16                               │ 1536/16=96             │
├─────────┼───────────────┼─────────────────┼────────────┤
│ SSE2             │ 16                           │ 8                                │ 1536/8=192             │
├─────────┼───────────────┼─────────────────┼────────────┤
│ NEON             │ 16                           │ 8                                │ 1536/8=192             │
└─────────┴───────────────┴─────────────────┴────────────┘
*/

// Input feature converter
// 入力特徴量変換器
class FeatureTransformer {
#if STOCKFISH
    // Number of output dimensions for one side
    // 片側分の出力の次元数。
    static constexpr IndexType HalfDimensions = L1;
#else
#if defined(VECTOR)
    using vec_t = SIMD::vec_t;
#endif
  // SIMD width (in bytes)
  // SIMD幅（バイト単位）
  // Stockfishでは削除済みだが、従来NNUEの変換ではこの幅を使う。
  // AVX512でも値は32。sizeof(vec_t)へ置換すると既存の変換処理が変わるため維持する。
  #if defined(USE_AVX2)
  static constexpr usize kSimdWidth = 32;
  #elif defined(USE_SSE2) || defined(USE_NEON) || defined(USE_WASM_SIMD)
  static constexpr usize kSimdWidth = 16;
  #endif
#endif

   public:
#if !STOCKFISH
    // Number of output dimensions for one side
    // 片側分の出力の次元数
    static constexpr IndexType HalfDimensions = kTransformedFeatureDimensions;
#endif

    // Output type
    // 出力の型
    using OutputType = TransformedFeatureType;
#if !STOCKFISH
    using BiasType   = Eval::NNUE::BiasType;
    using WeightType = Eval::NNUE::WeightType;
#endif

    // Number of input/output dimensions
    // 入出力の次元数
#if STOCKFISH
    static constexpr IndexType ThreatInputDimensions = ThreatFeatureSet::Dimensions;
    static constexpr IndexType PairInputDimensions   = PairFeatureSet::Dimensions;
    static constexpr IndexType PsqDimensions         = PSQFeatureSet::Dimensions;
    static constexpr IndexType ThreatAndPpDimensions = ThreatInputDimensions + PairInputDimensions;
    static constexpr IndexType InputDimensions       = PsqDimensions + ThreatAndPpDimensions;
    static constexpr IndexType OutputDimensions      = HalfDimensions;
    static constexpr IndexType ThreatWeightSize      = ThreatInputDimensions * HalfDimensions;
    static constexpr IndexType PairWeightSize        = PairInputDimensions * HalfDimensions;
    static constexpr IndexType ThreatAndPpWeightSize = ThreatAndPpDimensions * HalfDimensions;

    using BiasesArray            = std::array<BiasType, HalfDimensions>;
    using WeightArray            = std::array<WeightType, HalfDimensions * PsqDimensions>;
    using ThreatAndPpWeightArray = std::array<ThreatWeightType, ThreatAndPpWeightSize>;
#else
    static constexpr IndexType InputDimensions  = RawFeatures::Dimensions;
#if defined(EVAL_SFNN)
    static constexpr IndexType OutputDimensions = HalfDimensions;
#else
    static constexpr IndexType OutputDimensions = HalfDimensions * 2;
#endif // defined(EVAL_SFNN)
#endif // if STOCKFISH

    // Size of forward propagation buffer
    // 順伝播用バッファのサイズ
    static constexpr usize BufferSize = OutputDimensions * sizeof(OutputType);

#if STOCKFISH
    // Store the order by which 128-bit blocks of a 1024-bit data must
    // be permuted so that calling packus on adjacent vectors of 16-bit
    // integers loaded from the data results in the pre-permutation order
    // packusの結果が元の順序になるよう、128bitブロックの事前並べ替え順を保持する。
    static constexpr auto PackusEpi16Order = []() -> std::array<usize, 8> {
#if defined(USE_AVX512)
        // _mm512_packus_epi16 after permutation:
        // |   0   |   2   |   4   |   6   | // Vector 0
        // |   1   |   3   |   5   |   7   | // Vector 1
        // | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | // Packed Result
        return {0, 2, 4, 6, 1, 3, 5, 7};
#elif defined(USE_AVX2) || defined(USE_LASX)
        // _mm256_packus_epi16 after permutation:
        // |   0   |   2   |  |   4   |   6   | // Vector 0, 2
        // |   1   |   3   |  |   5   |   7   | // Vector 1, 3
        // | 0 | 1 | 2 | 3 |  | 4 | 5 | 6 | 7 | // Packed Result
        return {0, 2, 1, 3, 4, 6, 5, 7};
#else
        return {0, 1, 2, 3, 4, 5, 6, 7};
#endif
    }();

    static constexpr auto InversePackusEpi16Order = invert_permutation(PackusEpi16Order);

#if defined(USE_PAIRED_WIDENING_ADD)
    // The int8 weight rows are consumed one full vector register (sizeof(vec_t)
    // bytes) at a time: unpack{lo,hi}_epi8 interleave the bytes of two rows and
    // maddubs against a vector of ones sums each pair into an int16 lane. Both
    // unpacks work within 128-bit lanes, so the int16 results of a chunk come out
    // with its 8-byte blocks in the order {0, 2, 4, 6, ...} (lo) and {1, 3, 5, 7,
    // ...} (hi). Storing the 8-byte blocks of every chunk in this order at load
    // time makes the two output registers hold consecutive accumulator lanes, so
    // the accumulator layout is unchanged.
    // 2行の8bit重みをunpackとmaddubsで加算する際のレーン順に合わせて、
    // 読み込み時に8byteブロックを並べ替え、累積値の配置を維持する。
    static constexpr auto WideningPairOrder = []() {
        constexpr usize              NumBlocks = sizeof(SIMD::vec_t) / 8;
        std::array<usize, NumBlocks> order{};
        for (usize i = 0; i < NumBlocks; ++i)
            order[i] = i % 2 == 0 ? i / 2 : NumBlocks / 2 + i / 2;
        return order;
    }();

    static constexpr auto InverseWideningPairOrder = invert_permutation(WideningPairOrder);
#endif

    static constexpr u32 combine_hash(std::initializer_list<u32> hashes) {
        u32 hash = 0;
        for (const auto component_hash : hashes)
        {
            hash = (hash << 1) | (hash >> 31);
            hash ^= component_hash;
        }
        return hash;
    }
#endif

    // Hash value embedded in the evaluation file
    // 評価関数ファイルに埋め込むハッシュ値
    static constexpr u32 get_hash_value() {
#if STOCKFISH
        return combine_hash(
                 {ThreatFeatureSet::HashValue, PairFeatureSet::HashValue, PSQFeatureSet::HashValue})
             ^ (OutputDimensions * 2);
#else
#if defined(EVAL_SFNN)
		// 学習部と整合性とるの面倒なのでSFNNのときはこれに固定しておく。
		return 0x5f134ab8u;
#else
		return RawFeatures::HashValue ^ OutputDimensions;
#endif // defined(EVAL_SFNN)
#endif // STOCKFISH
    }

#if STOCKFISH
    void permute_weights() {
        permute<16>(biases, PackusEpi16Order);
        permute<8>(weights, PackusEpi16Order);

        permute<8>(threatAndPpWeights, PackusEpi16Order);

#if defined(USE_PAIRED_WIDENING_ADD)
        // With 128-bit vectors the order is the identity
        // 128bitベクトルでは並べ替えは不要。
        if constexpr (sizeof(SIMD::vec_t) > 16)
        {
            permute<8>(weights, WideningPairOrder);
            permute<8>(threatAndPpWeights, WideningPairOrder);
        }
#endif
    }

    void unpermute_weights() {
#if defined(USE_PAIRED_WIDENING_ADD)
        if constexpr (sizeof(SIMD::vec_t) > 16)
        {
            permute<8>(weights, InverseWideningPairOrder);
            permute<8>(threatAndPpWeights, InverseWideningPairOrder);
        }
#endif

        permute<16>(biases, InversePackusEpi16Order);
        permute<8>(weights, InversePackusEpi16Order);
        permute<8>(threatAndPpWeights, InversePackusEpi16Order);
    }

    ThreatWeightType* threatWeightData() { return threatAndPpWeights.data(); }
    ThreatWeightType* pawnPairWeightData() { return threatWeightData() + ThreatWeightSize; }
#endif

#if !STOCKFISH
	// A string that represents the structure
	// 構造を表す文字列
	static std::string GetStructureString() {
		return RawFeatures::GetName() + "[" + std::to_string(InputDimensions) + "->"
		       + std::to_string(HalfDimensions) + "x2]";
	}
#endif

    // Read network parameters
    // パラメータを読み込む
    bool read_parameters(std::istream& stream) {
#if STOCKFISH
        read_little_endian(stream, biases.data(), HalfDimensions);

        read_little_endian(stream, threatWeightData(), ThreatWeightSize);
        read_little_endian(stream, pawnPairWeightData(), PairWeightSize);

        read_little_endian(stream, weights.data(), weights.size());

        permute_weights();

#else
#if defined(EVAL_SFNN)
#if defined(NNUE_FT_PACKED8)
		sparse8_enabled_ = false;
#endif
		read_leb_128<BiasType>(stream, biases, HalfDimensions);
		read_leb_128<WeightType>(stream, weights, HalfDimensions * InputDimensions);

#if defined(VECTOR) && !defined(NNUE_SMALL_SFNN_FT)
		permute_weights();
#endif
		scale_weights();
#if defined(NNUE_FT_PACKED8)
		if (!stream.fail())
			prepare_sparse8_weights();
#endif

#else
		read_little_endian(stream, biases, HalfDimensions);
		read_little_endian(stream, weights, HalfDimensions * InputDimensions);
#endif // defined(EVAL_SFNN)
#endif // STOCKFISH
        return !stream.fail();
    }

    // Write network parameters
    // パラメータを書き込む
	// SFNNの読み込みはLEB128形式と重みの変換を使うが、この書き出しはその逆変換に対応していない。
	// そのため、SFNNのnn.binを再読込可能な形式で保存する用途には使えない。
    bool write_parameters(std::ostream& stream) const {
#if STOCKFISH
        std::unique_ptr<FeatureTransformer> copy = std::make_unique<FeatureTransformer>(*this);

        copy->unpermute_weights();

        write_little_endian(stream, copy->biases.data(), HalfDimensions);

        write_little_endian(stream, copy->threatWeightData(), ThreatWeightSize);
        write_little_endian(stream, copy->pawnPairWeightData(), PairWeightSize);

        write_little_endian(stream, copy->weights.data(), copy->weights.size());

#else
		write_little_endian(stream, biases, HalfDimensions);
#if defined(NNUE_FT_PACKED8)
		if (sparse8_enabled_) {
			// Preserve the existing writer's int16 layout, including permutation/scaling.
			// 並べ替えとスケールを含め、既存の書き出し処理のint16配置を維持する。
			alignas(CacheLineSize) WeightType column[HalfDimensions];
			const auto* packed = reinterpret_cast<const i8*>(weights);
			for (IndexType i = 0; i < InputDimensions; ++i) {
				for (IndexType j = 0; j < HalfDimensions; ++j)
					column[j] = int(packed[i * HalfDimensions + j]) * 2;
				apply_sparse8_corrections(column, i, 1);
				write_little_endian(stream, column, HalfDimensions);
			}
		} else
#endif
		write_little_endian(stream, weights, HalfDimensions * InputDimensions);
#endif
        return !stream.fail();
    }

#if STOCKFISH
    usize get_content_hash() const {
        usize h = 0;

        hash_combine(h, get_raw_data_hash(biases));
        hash_combine(h, get_raw_data_hash(weights));

        hash_combine(h, get_raw_data_hash(threatAndPpWeights));

        hash_combine(h, get_hash_value());

        return h;
    }

    const WeightType* psq_weights(int block) const {
        return &weights[usize(PSQFeatureSet::block_offset(block)) * HalfDimensions];
    }
#endif

#if !STOCKFISH
	// Proceed with the difference calculation if possible
	// 可能なら差分計算を進める
	bool update_accumulator_if_possible(const Position& pos, AccumulatorState* state, [[maybe_unused]] AccumulatorCaches& refreshTable) const {
        assert(state);
		const auto now = state;
		if (accumulator_of(now).computed_accumulation) {
			return true;
		}
		const auto prev = now->previous;
		if (prev && accumulator_of(prev).computed_accumulation) {
#if defined(USE_BOARD_EFFECT_PREV)
            // 利きの1手前のコピーはundoなどで無効になる。その場合は全計算する。
            if (!pos.board_effect_prev_valid)
                return false;
#endif
#if defined(NNUE_FT_PACKED8)
			if (sparse8_enabled_) update_accumulator<true>(pos, state, refreshTable);
			else
#endif
				update_accumulator<false>(pos, state, refreshTable);
			return true;
		}
#if defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE > 1
        if constexpr (kUseGenericMultiPly) {
            if constexpr (kUseKA2)
                if (update_forward_chain(pos, state, refreshTable))
                    return true;
#if defined(NNUE_FT_PACKED8)
            if (sparse8_enabled_) return update_generic_from_computed_ancestor<true>(pos, state);
#endif
            return update_generic_from_computed_ancestor<false>(pos, state);
        }
        if constexpr (kUseMultiPly) {
#if defined(NNUE_FT_PACKED8)
            if (sparse8_enabled_) return update_from_computed_ancestor<true>(pos, state, refreshTable);
#endif
            return update_from_computed_ancestor<false>(pos, state, refreshTable);
        }
#endif
        return false;
    }

#if defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE > 1
    // Reuse intermediate accumulators when other branches reach them, as in Stockfish.
    // 途中局面の累積値も作り、他の枝で再利用する。Stockfishと同じ考え方。
    bool update_forward_chain(const Position& pos, AccumulatorState* state,
                              AccumulatorCaches& refreshTable) const {
        AccumulatorState* frames[USE_LAZY_EVALUATE];
        int count = 0;
        auto* current = state;
        while (current && !accumulator_of(current).computed_accumulation
               && count < USE_LAZY_EVALUATE) {
            // K+A2は玉を基準にしないので、玉の移動も差分更新できる。
            if (!current->previous)
                return false;
            frames[count++] = current;
            current = current->previous;
        }
        if (!current || !accumulator_of(current).computed_accumulation) return false;
        while (count) {
            auto* frame = frames[--count];
#if defined(NNUE_FT_PACKED8)
            if (sparse8_enabled_) update_accumulator<true>(pos, frame, refreshTable);
            else
#endif
                update_accumulator<false>(pos, frame, refreshTable);
        }
        return true;
    }

    // 対応する特徴量は、計算済み祖先までの変更をまとめて反映する。
    // 玉基準の特徴量では玉の移動で座標系が変わるため、その場合は通常経路に戻る。
    template<bool Packed>
    bool update_generic_from_computed_ancestor(const Position& pos, AccumulatorState* state) const {
        const auto* ancestor = state;
        int distance = 0;
        while (ancestor && !accumulator_of(ancestor).computed_accumulation
               && distance < USE_LAZY_EVALUATE) {
            if (!ancestor->previous || (!(kUseKP || kUseKA2) && ancestor->dirtyPiece.king_moved()))
                return false;
            ++distance;
            ancestor = ancestor->previous;
        }
        if (!ancestor || !accumulator_of(ancestor).computed_accumulation)
            return false;

        // K+A2は玉が捕獲するとKの1個とA2の2個が変化する。
        constexpr int maxChangesPerPly = kUseKA2 ? 3 : 2;
        std::array<IndexType, maxChangesPerPly * USE_LAZY_EVALUATE> removed[COLOR_NB], added[COLOR_NB];
        int removedCount[COLOR_NB]{}, addedCount[COLOR_NB]{};
        for (auto* current = state; current != ancestor; current = current->previous) {
            Features::IndexList stepRemoved[COLOR_NB], stepAdded[COLOR_NB];
            bool reset[COLOR_NB]{};
            RawFeatures::append_changed_indices(pos, kRefreshTriggers[0], stepRemoved, stepAdded,
                                                reset, current->dirtyPiece);
            if (reset[BLACK] || reset[WHITE])
                return false;
            for (const Color c : COLOR) {
                auto record = [](auto& opposite, int& oppositeCount, IndexType value,
                                 auto& own, int& ownCount) {
                    for (int i = 0; i < oppositeCount; ++i)
                        if (opposite[i] == value) {
                            opposite[i] = opposite[--oppositeCount];
                            return;
                        }
                    assert(usize(ownCount) < own.size());
                    own[ownCount++] = value;
                };
                for (const auto index : stepRemoved[c])
                    record(added[c], addedCount[c], index, removed[c], removedCount[c]);
                for (const auto index : stepAdded[c])
                    record(removed[c], removedCount[c], index, added[c], addedCount[c]);
            }
        }
        auto& accumulator = accumulator_of(state);
        for (const Color c : COLOR) {
            const auto* source = accumulator_of(ancestor).accumulation[c][0];
            auto* destination = accumulator.accumulation[c][0];
#if defined(VECTOR)
            update_accumulator_tiled<Packed>(source, destination, [&](vec_t* acc, IndexType offset) {
                for (int i = 0; i < removedCount[c]; ++i) sub_weight_from_tile<Packed>(acc, removed[c][i], offset);
                for (int i = 0; i < addedCount[c]; ++i) add_weight_to_tile<Packed>(acc, added[c][i], offset);
            });
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
            update_accumulator_rvv(source, destination, removed[c].data(), removedCount[c],
                                   added[c].data(), addedCount[c]);
#elif defined(USE_LSX) || defined(USE_LASX)
            update_accumulator_loong(source, destination, removed[c].data(), removedCount[c],
                                     added[c].data(), addedCount[c]);
#else
            std::copy_n(source, HalfDimensions, destination);
            for (int i = 0; i < removedCount[c]; ++i)
                for (IndexType j = 0; j < HalfDimensions; ++j)
                    destination[j] -= weights[HalfDimensions * removed[c][i] + j];
            for (int i = 0; i < addedCount[c]; ++i)
                for (IndexType j = 0; j < HalfDimensions; ++j)
                    destination[j] += weights[HalfDimensions * added[c][i] + j];
#endif
        }
        accumulator.computed_accumulation = true;
        return true;
    }

    // Merge changes directly from a computed ancestor, skipping intermediate FT states.
    // 計算済み祖先からの変化をまとめ、中間局面のFT計算を省略する。
    template<bool Packed>
    bool update_from_computed_ancestor(const Position& pos, AccumulatorState* state, [[maybe_unused]] AccumulatorCaches& refreshTable) const {
        assert(state);
        const auto* ancestor = state;
        // Find a usable ancestor before converting any feature indices.
        // 利用できる祖先を先に探し、差分更新できない場合の特徴量変換を省く。
        int distance = 0;
        bool reset[COLOR_NB]{};
        while (ancestor && !accumulator_of(ancestor).computed_accumulation
               && distance < USE_LAZY_EVALUATE) {
            if (!ancestor->previous)
                return false;
            const auto& dirty = ancestor->dirtyPiece;
            if (dirty.king_moved()) {
                reset[color_of(dirty.pc)] = true;
                if (reset[BLACK] && reset[WHITE])
                    return false;
            }
            ++distance;
            ancestor = ancestor->previous;
        }
        if (!ancestor || !accumulator_of(ancestor).computed_accumulation)
            return false;

        // Cancel matching columns in FT coordinates, without a BonaPiece round trip.
        // BonaPieceを経由せずFTの座標系で相殺する。中間で移動した駒の列は読み込まない。
        std::array<IndexType, 2 * USE_LAZY_EVALUATE> removedPieces[2], addedPieces[2];
        int removedCount[2]{}, addedCount[2]{};
        for (const Color color : COLOR) {
            if (reset[color]) continue;
            const Square king = color == BLACK ? pos.square<KING>(color)
                                               : Inv(pos.square<KING>(color));
            using DirectFeature = std::conditional_t<kUseHalfKAHm2,
              Features::HalfKA_hm2<Features::Side::kFriend>, Features::HalfKA2<Features::Side::kFriend>>;
            const typename DirectFeature::IndexContext indices(king, color);
            auto record = [](auto& opposite, int& oppositeCount, IndexType value,
                             auto& own, int& ownCount) {
                for (int i = 0; i < oppositeCount; ++i)
                    if (opposite[i] == value) {
                        opposite[i] = opposite[--oppositeCount];
                        return;
                    }
                own[ownCount++] = value;
            };
            auto remove = [&](IndexType index) {
                record(addedPieces[color], addedCount[color], index,
                       removedPieces[color], removedCount[color]);
            };
            auto add = [&](IndexType index) {
                record(removedPieces[color], removedCount[color], index,
                       addedPieces[color], addedCount[color]);
            };
            for (auto* current = state; current != ancestor; current = current->previous) {
                const auto& dirty = current->dirtyPiece;
                if (!dirty.count()) continue;
                remove(dirty.from == SQ_NONE
                  ? indices.hand(color_of(dirty.pc), raw_type_of(dirty.pc), dirty.handSlot)
                  : indices.board(dirty.pc, dirty.from));
                add(indices.board(dirty.after, dirty.to));
                if (dirty.captured != NO_PIECE) {
                    remove(indices.board(dirty.captured, dirty.to));
                    add(indices.hand(color_of(dirty.pc), raw_type_of(dirty.captured), dirty.handSlot));
                }
            }
        }

        auto& accumulator = accumulator_of(state);
        for (int c = 0; c < COLOR_NB; ++c) {
            const auto color = Color(c);
            // A king move invalidates only that king's perspective, as in Stockfish.
            // Stockfishと同様に、玉を動かした側だけを更新し直し、他方は祖先の累積値を使う。
            if (reset[c]) {
#if defined(USE_FINNY_TABLES) && defined(USE_FINNY_RESET) && defined(VECTOR)
                if (kUseFinnyTables && !refreshTable.empty()) {
                    auto& cache = *refreshTable;
                    auto& entry = cache.entries[0][c][pos.square<KING>(color)];
                    refresh_from_position<Packed>(pos, color, accumulator.accumulation[c][0], entry, 0);
                    continue;
                }
#endif
                Features::IndexList active[2];
                RawFeatures::append_active_indices(pos, kRefreshTriggers[0], active);
                refresh_accumulator_from_scratch<Packed>(accumulator.accumulation[c][0], active[c], 0);
                continue;
            }
            Features::IndexList removed, added;
            for (int i = 0; i < removedCount[c]; ++i)
                removed.push_back(removedPieces[c][i]);
            for (int i = 0; i < addedCount[c]; ++i)
                added.push_back(addedPieces[c][i]);
#if defined(VECTOR)
            update_accumulator_tiled<Packed>(accumulator_of(ancestor).accumulation[c][0],
              accumulator.accumulation[c][0], [&](vec_t* acc, IndexType offset) {
#if defined(NNUE_FT_PACKED8) && defined(USE_AVX2) && !defined(USE_AVX512) && !defined(NO_PREFETCH)
                  if constexpr (Packed) {
                      // 複数列を同時に更新する際、次タイルの各キャッシュラインを先読みする。
                      if (offset + kTileHeight < HalfDimensions) {
                          const auto* base = reinterpret_cast<const i8*>(weights);
                          auto prefetch_tile = [&](IndexType index) {
                              const auto* next = base + usize(HalfDimensions) * index + offset + kTileHeight;
                              for (IndexType k = 0; k < kTileHeight; k += CacheLineSize)
                                  _mm_prefetch(reinterpret_cast<const char*>(next + k), _MM_HINT_T0);
                          };
                          for (auto index : removed) prefetch_tile(index);
                          for (auto index : added) prefetch_tile(index);
                      }
                  }
#endif // defined(NNUE_FT_PACKED8) && defined(USE_AVX2) && !defined(USE_AVX512) && !defined(NO_PREFETCH)
                  for (auto index : removed) sub_weight_from_tile<Packed>(acc, index, offset);
                  for (auto index : added) add_weight_to_tile<Packed>(acc, index, offset);
              });
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
            update_accumulator_rvv(accumulator_of(ancestor).accumulation[c][0],
              accumulator.accumulation[c][0], removed.begin(), removed.size(), added.begin(), added.size());
#elif defined(USE_LSX) || defined(USE_LASX)
            update_accumulator_loong(accumulator_of(ancestor).accumulation[c][0],
              accumulator.accumulation[c][0], removed.begin(), removed.size(), added.begin(), added.size());
#else
            auto* destination = accumulator.accumulation[c][0];
            std::copy_n(accumulator_of(ancestor).accumulation[c][0], HalfDimensions, destination);
            for (auto index : removed)
                for (IndexType j = 0; j < HalfDimensions; ++j)
                    destination[j] -= weights[HalfDimensions * index + j];
            for (auto index : added)
                for (IndexType j = 0; j < HalfDimensions; ++j)
                    destination[j] += weights[HalfDimensions * index + j];
#endif
        }
        accumulator.computed_accumulation = true;
        return true;
    }
#endif

#if defined(EVAL_SFNN) && defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE > 1
    // A refreshed child can also supply uncomputed parent accumulators.
    // 全計算した子局面から逆向きに差分更新し、未計算の親局面も準備する。
    template<bool Packed>
    void backward_update_incremental(const Position& pos, AccumulatorState* state) const {
        int distance = 0;
        while (state->previous && !state->previous->computed_accumulation) {
            auto* parent = state->previous;
            ++distance;
            if (distance > USE_LAZY_EVALUATE)
                break;
            const auto& dirty = state->dirtyPiece;
            const bool kingMoved = dirty.king_moved();
            if (kingMoved)
                break;

            // Until a king moves, all these states use the current feature coordinates.
            // 玉が動く手の直前まで、各フレームは現在と同じ特徴量の座標系を使える。
            Features::IndexList removed[2], added[2];
            bool reset[2]{};
            RawFeatures::append_changed_indices(pos, kRefreshTriggers[0], removed, added,
                                              reset, dirty);
            for (const Color perspective : COLOR) {
                assert(!reset[perspective]);
                const auto* source = state->accumulation[perspective][0];
                auto* target = parent->accumulation[perspective][0];
#if defined(VECTOR)
                update_accumulator_tiled<Packed>(source, target, [&](vec_t* acc, IndexType offset) {
                    for (auto index : added[perspective]) sub_weight_from_tile<Packed>(acc, index, offset);
                    for (auto index : removed[perspective]) add_weight_to_tile<Packed>(acc, index, offset);
                });
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
                update_accumulator_rvv(source, target, added[perspective].begin(), added[perspective].size(),
                                       removed[perspective].begin(), removed[perspective].size());
#elif defined(USE_LSX) || defined(USE_LASX)
                update_accumulator_loong(source, target, added[perspective].begin(), added[perspective].size(),
                                         removed[perspective].begin(), removed[perspective].size());
#else
                std::copy_n(source, HalfDimensions, target);
                for (auto index : added[perspective])
                    for (IndexType j = 0; j < HalfDimensions; ++j)
                        target[j] -= weights[HalfDimensions * index + j];
                for (auto index : removed[perspective])
                    for (IndexType j = 0; j < HalfDimensions; ++j)
                        target[j] += weights[HalfDimensions * index + j];
#endif
            }
            parent->computed_accumulation = true;
            state = parent;
        }
    }
#endif

    void ensure_accumulator(const Position& pos, bool refresh, AccumulatorState* state, [[maybe_unused]] AccumulatorCaches& refreshTable) const {
        assert(state);
		if (refresh || !update_accumulator_if_possible(pos, state, refreshTable)) {
#if defined(NNUE_FT_PACKED8)
			if (sparse8_enabled_) refresh_accumulator<true>(pos, state, refreshTable);
			else
#endif
				refresh_accumulator<false>(pos, state, refreshTable);
#if defined(EVAL_SFNN) && defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE > 1
            if constexpr (kUseMultiPly) {
#if defined(NNUE_FT_PACKED8)
                if (sparse8_enabled_) backward_update_incremental<true>(pos, state);
                else
#endif
                    backward_update_incremental<false>(pos, state);
            }
#endif
		}
	}

#if defined(ENABLE_TEST_CMD)
	// Independent reference for checking both incremental updates and Finny.
	// Deliberately bypass all cached accumulators.
	// 差分更新とFinnyを検査するため、キャッシュを使わない独立した基準値を計算する。
	void refresh_accumulator_for_test(const Position& pos, AccumulatorState* state) const {
        assert(state);
		auto& accumulator = accumulator_of(state);
		for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
			Features::IndexList active_indices[2];
			RawFeatures::append_active_indices(pos, kRefreshTriggers[i], active_indices);
			for (const auto perspective : COLOR) {
#if defined(NNUE_FT_PACKED8)
				if (sparse8_enabled_) refresh_accumulator_from_scratch<true>(
					accumulator.accumulation[perspective][i], active_indices[perspective], i);
				else
#endif
					refresh_accumulator_from_scratch<false>(
						accumulator.accumulation[perspective][i], active_indices[perspective], i);
			}
		}
		accumulator.computed_accumulation = true;
	}
#endif // defined(ENABLE_TEST_CMD)

#endif // !STOCKFISH

	// Convert input features
	// 入力特徴量を変換する
#if STOCKFISH
    void transform(const Position&                             pos,
                   AccumulatorStack&                           accumulatorStack,
                   AccumulatorCaches&                          cache,
                   OutputType*                                 output,
                   [[maybe_unused]] NNZInfo<OutputDimensions>& nnzInfo) const {
        accumulatorStack.evaluate(pos, *this, cache);
        const auto& accumulatorState = accumulatorStack.latest();

        const Color perspectives[2] = {pos.side_to_move(), ~pos.side_to_move()};
        const auto& accumulation    = accumulatorState.accumulation;

        for (IndexType p = 0; p < 2; ++p)
            transform_perspective(accumulation[perspectives[p]], output, p, nnzInfo);
    }
#else
	void transform(const Position& pos, OutputType* output, bool refresh, AccumulatorState* state,
                   AccumulatorCaches& refreshTable) const {
        assert(state);
		ensure_accumulator(pos, refresh, state, refreshTable);
		const auto& accumulation = accumulator_of(state).accumulation;

#if defined(EVAL_SFNN)

#if defined(VECTOR) && !defined(NNUE_SMALL_SFNN_FT)
			// Packed output is sizeof(vec_t) bytes for each SIMD register
			// SIMDレジスター1個につきsizeof(vec_t)バイトの出力を得る。
			constexpr IndexType OutputChunkSize = MaxChunkSize;
		static_assert((HalfDimensions / 2) % OutputChunkSize == 0);
		constexpr IndexType NumOutputChunks = HalfDimensions / 2 / OutputChunkSize;

		vec_t Zero = vec_zero();
		vec_t One = vec_set_16(127 * 2);

		const Color perspectives[2] = { pos.side_to_move(), ~pos.side_to_move() };
		for (IndexType p = 0; p < 2; ++p) {
			const IndexType offset = (HalfDimensions / 2) * p;

			const vec_t* in0 = reinterpret_cast<const vec_t*>(&(accumulation[perspectives[p]][0][0]));
			const vec_t* in1 = reinterpret_cast<const vec_t*>(&(accumulation[perspectives[p]][0][HalfDimensions / 2]));
			vec_t* out = reinterpret_cast<vec_t*>(output + offset);

			constexpr int shift =
#if defined(USE_SSE2)
				7;
#else
				6;
#endif

			// The first input is clipped to nonnegative values. A negative second
			// input yields a negative product, which packus clips to zero.
			// 片方の入力だけを0以上に制限する。もう片方が負なら積も負になり、
			// 最後の符号なしパックで0に切り詰められるため、maxを省ける。
			for (IndexType j = 0; j < NumOutputChunks; ++j)
			{
				const vec_t sum0a =
					vec_slli_16(vec_max_16(vec_min_16(in0[j * 2 + 0], One), Zero), shift);
				const vec_t sum0b =
					vec_slli_16(vec_max_16(vec_min_16(in0[j * 2 + 1], One), Zero), shift);
				const vec_t sum1a = vec_min_16(in1[j * 2 + 0], One);
				const vec_t sum1b = vec_min_16(in1[j * 2 + 1], One);

				const vec_t pa = vec_mulhi_16(sum0a, sum1a);
				const vec_t pb = vec_mulhi_16(sum0b, sum1b);

				out[j] = vec_packus_16(pa, pb);
			}

		}

#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
		// Process the two accumulator halves in the same order as the scalar path.
		// 累積値の前半と後半をスカラー版と同じ順序で処理する。
		const Color perspectives[2] = { pos.side_to_move(), ~pos.side_to_move() };
		for (IndexType p = 0; p < 2; ++p) {
			const IndexType offset = (HalfDimensions / 2) * p;
			const BiasType* in = accumulation[perspectives[p]][0];
			for (IndexType j = 0; j < HalfDimensions / 2;) {
				const usize vl = __riscv_vsetvl_e16m2(HalfDimensions / 2 - j);
				vint16m2_t a = __riscv_vle16_v_i16m2(in + j, vl);
				vint16m2_t b = __riscv_vle16_v_i16m2(in + j + HalfDimensions / 2, vl);
				a = __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(a, 0, vl), 254, vl);
				b = __riscv_vmin_vx_i16m2(__riscv_vmax_vx_i16m2(b, 0, vl), 254, vl);
				const vuint32m4_t product = __riscv_vwmulu_vv_u32m4(
				  __riscv_vreinterpret_v_i16m2_u16m2(a), __riscv_vreinterpret_v_i16m2_u16m2(b), vl);
				const vuint16m2_t value = __riscv_vnsrl_wx_u16m2(product, 9, vl);
				__riscv_vse8_v_u8m1(output + offset + j, __riscv_vnsrl_wx_u8m1(value, 0, vl), vl);
				j += vl;
			}
		}

#elif defined(USE_LSX) || defined(USE_LASX)
		// Convert in the scalar layout; LASX packing needs its 64-bit lanes reordered.
		// スカラー版の順序で変換する。LASXのパック後は64bit単位の並びを戻す。
		const Color perspectives[2] = { pos.side_to_move(), ~pos.side_to_move() };
		for (IndexType p = 0; p < 2; ++p) {
			const IndexType offset = (HalfDimensions / 2) * p;
			const BiasType* a = accumulation[perspectives[p]][0];
			const BiasType* b = a + HalfDimensions / 2;
			IndexType j = 0;
#if defined(USE_LASX)
			const __m256i zero = __lasx_xvldi(0), limit = __lasx_xvreplgr2vr_h(254);
			for (; j + 32 <= HalfDimensions / 2; j += 32) {
				const __m256i a0 = __lasx_xvmax_h(__lasx_xvmin_h(__lasx_xvld(a + j, 0), limit), zero);
				const __m256i a1 = __lasx_xvmax_h(__lasx_xvmin_h(__lasx_xvld(a + j + 16, 0), limit), zero);
				const __m256i b0 = __lasx_xvmax_h(__lasx_xvmin_h(__lasx_xvld(b + j, 0), limit), zero);
				const __m256i b1 = __lasx_xvmax_h(__lasx_xvmin_h(__lasx_xvld(b + j + 16, 0), limit), zero);
				const __m256i lo = __lasx_xvmuh_h(__lasx_xvslli_h(a0, 7), b0);
				const __m256i hi = __lasx_xvmuh_h(__lasx_xvslli_h(a1, 7), b1);
#if defined(__clang__) && defined(__has_builtin) && __has_builtin(__builtin_lasx_xvssrani_bu_h)
				const __m256i packed = (__m256i) __builtin_lasx_xvssrani_bu_h((v32i8) hi, (v32i8) lo, 0);
#else
				const __m256i packed = __lasx_xvssrani_bu_h(hi, lo, 0);
#endif
				__lasx_xvst(__lasx_xvpermi_d(packed, 0xd8), output + offset + j, 0);
			}
#else
			const __m128i zero = __lsx_vldi(0), limit = __lsx_vreplgr2vr_h(254);
			for (; j + 16 <= HalfDimensions / 2; j += 16) {
				const __m128i a0 = __lsx_vmax_h(__lsx_vmin_h(__lsx_vld(a + j, 0), limit), zero);
				const __m128i a1 = __lsx_vmax_h(__lsx_vmin_h(__lsx_vld(a + j + 8, 0), limit), zero);
				const __m128i b0 = __lsx_vmax_h(__lsx_vmin_h(__lsx_vld(b + j, 0), limit), zero);
				const __m128i b1 = __lsx_vmax_h(__lsx_vmin_h(__lsx_vld(b + j + 8, 0), limit), zero);
				const __m128i lo = __lsx_vmuh_h(__lsx_vslli_h(a0, 7), b0);
				const __m128i hi = __lsx_vmuh_h(__lsx_vslli_h(a1, 7), b1);
#if defined(__clang__) && defined(__has_builtin) && __has_builtin(__builtin_lsx_vssrani_bu_h)
				const __m128i packed = (__m128i) __builtin_lsx_vssrani_bu_h((v16i8) hi, (v16i8) lo, 0);
#else
				const __m128i packed = __lsx_vssrani_bu_h(hi, lo, 0);
#endif
				__lsx_vst(packed, output + offset + j, 0);
			}
#endif
			for (; j < HalfDimensions / 2; ++j) {
				const int x = std::clamp<int>(a[j], 0, 254);
				const int y = std::clamp<int>(b[j], 0, 254);
				output[offset + j] = static_cast<OutputType>(x * y / 512);
			}
		}

#else
		constexpr int shift =
#if defined(VECTOR) && !defined(USE_SSE2)
			6;
#else
			7;
#endif

		const Color perspectives[2] = { pos.side_to_move(), ~pos.side_to_move() };
		for (IndexType p = 0; p < 2; ++p) {
			const IndexType offset = (HalfDimensions / 2) * p;

			for (IndexType j = 0; j < HalfDimensions / 2; ++j)
			{
				BiasType sum0 = accumulation[perspectives[p]][0][j];
				BiasType sum1 = accumulation[perspectives[p]][0][j + HalfDimensions / 2];
				sum0 = std::clamp<BiasType>(sum0, 0, 127 * 2);
				sum1 = std::clamp<BiasType>(sum1, 0, 127 * 2);
				const int product = (int(sum0) << shift) * int(sum1);
				const int value = product >> 16;
				output[offset + j] = static_cast<OutputType>(std::clamp(value, 0, 255));
			}

		}
#endif

#else // defined(EVAL_SFNN)

		// 以下は旧NNUEのコード。
		// ループ本体がx86とNEONで異なる（2入力→1出力 vs 1入力→1出力）ため、
		// kNumChunksの意味自体がアーキテクチャごとに違うため、共通化しにくい。触らないことにする。

#if defined(USE_AVX512)
		constexpr IndexType kNumChunks = HalfDimensions / (kSimdWidth * 2);
		static_assert(HalfDimensions % (kSimdWidth * 2) == 0);
		const __m512i kControl = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
		const __m512i kZero    = _mm512_setzero_si512();

#elif defined(USE_AVX2)
		constexpr IndexType kNumChunks = HalfDimensions / kSimdWidth;
		constexpr int       kControl   = 0b11011000;
		const __m256i       kZero      = _mm256_setzero_si256();

#elif defined(USE_SSE2)
		constexpr IndexType kNumChunks = HalfDimensions / kSimdWidth;
#if defined(USE_SSE41)
		const __m128i kZero = _mm_setzero_si128();
#else  // SSE41非対応だがSSE2は使える環境
		const __m128i k0x80s = _mm_set1_epi8(-128);
#endif

#elif defined(USE_NEON)
		constexpr IndexType kNumChunks = HalfDimensions / (kSimdWidth / 2);
		const int8x8_t      kZero      = {0};
#endif
		const Color perspectives[2] = {pos.side_to_move(), ~pos.side_to_move()};
		for (IndexType p = 0; p < 2; ++p) {
			const IndexType offset = HalfDimensions * p;
#if defined(USE_AVX512)
			auto out = reinterpret_cast<__m512i*>(&output[offset]);
			for (IndexType j = 0; j < kNumChunks; ++j) {
				__m512i sum0 =
				    _mm512_load_si512(&reinterpret_cast<const __m512i*>(accumulation[perspectives[p]][0])[j * 2 + 0]);
				__m512i sum1 =
				    _mm512_load_si512(&reinterpret_cast<const __m512i*>(accumulation[perspectives[p]][0])[j * 2 + 1]);
				for (IndexType i = 1; i < kRefreshTriggers.size(); ++i) {
					sum0 = _mm512_add_epi16(
					    sum0,
					    reinterpret_cast<const __m512i*>(accumulation[perspectives[p]][i])[j * 2 + 0]);
					sum1 = _mm512_add_epi16(
					    sum1,
					    reinterpret_cast<const __m512i*>(accumulation[perspectives[p]][i])[j * 2 + 1]);
				}
				_mm512_store_si512(&out[j], _mm512_permutexvar_epi64(
								 kControl, _mm512_max_epi8(_mm512_packs_epi16(sum0, sum1), kZero)));
			}

#elif defined(USE_AVX2)
			auto out = reinterpret_cast<__m256i*>(&output[offset]);
			for (IndexType j = 0; j < kNumChunks; ++j) {
					__m256i sum0 =
					    _mm256_loadu_si256(&reinterpret_cast<const __m256i*>(accumulation[perspectives[p]][0])[j * 2 + 0]);
					__m256i sum1 =
					    _mm256_loadu_si256(&reinterpret_cast<const __m256i*>(accumulation[perspectives[p]][0])[j * 2 + 1]);
					for (IndexType i = 1; i < kRefreshTriggers.size(); ++i) {
						sum0 = _mm256_add_epi16(
							sum0,
							_mm256_loadu_si256(&reinterpret_cast<const __m256i*>(accumulation[perspectives[p]][i])[j * 2 + 0]));
						sum1 = _mm256_add_epi16(
							sum1,
							_mm256_loadu_si256(&reinterpret_cast<const __m256i*>(accumulation[perspectives[p]][i])[j * 2 + 1]));
					}
					_mm256_store_si256(&out[j], _mm256_permute4x64_epi64(
									 _mm256_max_epi8(_mm256_packs_epi16(sum0, sum1), kZero), kControl));
			}

#elif defined(USE_SSE2)
			auto out = reinterpret_cast<__m128i*>(&output[offset]);
			for (IndexType j = 0; j < kNumChunks; ++j) {
				__m128i sum0 =
				    _mm_load_si128(&reinterpret_cast<const __m128i*>(accumulation[perspectives[p]][0])[j * 2 + 0]);
				__m128i sum1 =
				    _mm_load_si128(&reinterpret_cast<const __m128i*>(accumulation[perspectives[p]][0])[j * 2 + 1]);
				for (IndexType i = 1; i < kRefreshTriggers.size(); ++i) {
					sum0 = _mm_add_epi16(sum0,
					                     reinterpret_cast<const __m128i*>(accumulation[perspectives[p]][i])[j * 2 + 0]);
					sum1 = _mm_add_epi16(sum1,
					                     reinterpret_cast<const __m128i*>(accumulation[perspectives[p]][i])[j * 2 + 1]);
				}

				const __m128i packedbytes = _mm_packs_epi16(sum0, sum1);
				_mm_store_si128(&out[j],
#if defined(USE_SSE41)
				                _mm_max_epi8(packedbytes, kZero)
#else  // SSE41非対応だがSSE2は使える環境
				                _mm_subs_epi8(_mm_adds_epi8(packedbytes, k0x80s), k0x80s)
#endif
				);
			}

#elif defined(USE_NEON)
			const auto out = reinterpret_cast<int8x8_t*>(&output[offset]);
			for (IndexType j = 0; j < kNumChunks; ++j) {
				int16x8_t sum = reinterpret_cast<const int16x8_t*>(accumulation[perspectives[p]][0])[j];
				for (IndexType i = 1; i < kRefreshTriggers.size(); ++i) {
					sum = vaddq_s16(sum, reinterpret_cast<const int16x8_t*>(accumulation[perspectives[p]][i])[j]);
				}
				out[j] = vmax_s8(vqmovn_s16(sum), kZero);
			}
#else
			for (IndexType j = 0; j < HalfDimensions; ++j) {
				BiasType sum = accumulation[perspectives[p]][0][j];
				for (IndexType i = 1; i < kRefreshTriggers.size(); ++i) {
					sum += accumulation[perspectives[p]][i][j];
				}
				output[offset + j] = static_cast<OutputType>(std::clamp<int>(sum, 0, 127));
			}
#endif
		}
#endif // defined(EVAL_SFNN)
	}
#endif // STOCKFISH

   private:
#if STOCKFISH
    static void transform_perspective(const std::array<i16, HalfDimensions>&      accumulation,
                                      OutputType*                                 output,
                                      IndexType                                   perspective,
                                      [[maybe_unused]] NNZInfo<OutputDimensions>& nnzInfo) {

        using namespace SIMD;
        const IndexType offset = (HalfDimensions / 2) * perspective;

#if defined(VECTOR)

        [[maybe_unused]] auto cursor = nnzInfo.make_cursor(perspective);

        constexpr IndexType OutputChunkSize = MaxChunkSize;
        static_assert((HalfDimensions / 2) % OutputChunkSize == 0);
        constexpr IndexType NumOutputChunks = HalfDimensions / 2 / OutputChunkSize;

        [[maybe_unused]] const vec_t   Zero  = vec_zero();
        [[maybe_unused]] const vec_t   FtMax = vec_set_16(FtMaxVal);
        [[maybe_unused]] constexpr int shift = 7;

        const vec_t* in0 = reinterpret_cast<const vec_t*>(&accumulation[0]);
        const vec_t* in1 = reinterpret_cast<const vec_t*>(&accumulation[HalfDimensions / 2]);
        vec_t*       out = reinterpret_cast<vec_t*>(output + offset);

        // Per the NNUE architecture, here we want to multiply pairs of
        // clipped elements and divide the product by 512. To do this,
        // we can naively perform min/max operation to clip each of the
        // four int16 vectors, mullo pairs together, then pack them into
        // one int8 vector. However, there exists a faster way.
        // 一般的には各要素をクリップして積を求めint8へパックするが、より速い方法がある。

        // The idea here is to use the implicit clipping from packus to
        // save us two vec_max_16 instructions. This clipping works due
        // to the fact that any int16 integer below zero will be zeroed
        // on packus.
        // packusでは負のint16が0になる性質を使い、最大値演算を2回省く。

        // Consider the case where the second element is negative.
        // If we do standard clipping, that element will be zero, which
        // means our pairwise product is zero. If we perform packus and
        // remove the lower-side clip for the second element, then our
        // product before packus will be negative, and is zeroed on pack.
        // The two operations produce equivalent results, but the second
        // one (using packus) saves one max operation per pair.
        // 片方が負の場合、先にクリップしても積をpackusで0にしても結果は同じになる。

        // But here we run into a problem: mullo does not preserve the
        // sign of the multiplication. We can get around this by doing
        // mulhi, which keeps the sign. But that requires an additional
        // tweak.
        // mulloは積の符号を保持しないため、符号を保持するmulhiを使う。

        // mulhi cuts off the last 16 bits of the resulting product,
        // which is the same as performing a rightward shift of 16 bits.
        // We can use this to our advantage. Recall that we want to
        // divide the final product by 512, which is equivalent to a
        // 9-bit right shift. Intuitively, if we shift the clipped
        // value left by 7, and perform mulhi, which shifts the product
        // right by 16 bits, then we will net a right shift of 9 bits.
        // 値を7bit左へ移し、mulhiで積を16bit右へ移すことで、積を512で割る。

        for (IndexType j = 0; j < NumOutputChunks; j += 2)
        {
            vec_t packed[2];
            UNROLLED_FOR (IndexType k = 0; k < 2; ++k)
            {
                const IndexType i = (j + k) * 2;

                vec_t acc0a = in0[i + 0];
                vec_t acc0b = in0[i + 1];
                vec_t acc1a = in1[i + 0];
                vec_t acc1b = in1[i + 1];

                static_assert(FtMaxVal == 255);

    #if defined(USE_NEON)
                uint16x8_t mul0 = vmull_u8(vqmovun_s16(acc0a), vqmovun_s16(acc1a));
                uint16x8_t mul1 = vmull_u8(vqmovun_s16(acc0b), vqmovun_s16(acc1b));

                uint8x16x2_t uzp = vuzpq_u8(vreinterpretq_u8_u16(mul0), vreinterpretq_u8_u16(mul1));
                uint8x16_t   pab = vshrq_n_u8(uzp.val[1], 1);
                vec_t        result = reinterpret_cast<vec_t>(pab);
    #elif defined(USE_LSX) || defined(USE_LASX)
                vec_t pa = vec_packus_16(acc0a, acc0b);
                vec_t pb = vec_packus_16(acc1a, acc1b);

                vec_t hi     = vec_mulhi_8(pa, pb);
                vec_t result = vec_srli_8(hi, 1);
    #elif defined(__wasm__)
                // _mm_mulhi_epi16 is lowered to 32-bit multiplies, so we take
                // a similar approach as the NEON path.
                // 32bit乗算に展開されるため、NEON経路と同様の方法を使う。
                vec_t mul0 = vec_packus_16(acc0a, acc0b);
                vec_t mul1 = vec_packus_16(acc1a, acc1b);

                vec_t low = wasm_u16x8_extmul_low_u8x16(mul0, mul1);
                vec_t hi  = wasm_u16x8_extmul_high_u8x16(mul0, mul1);

                // equivalent to vuzp2_u8
                // vuzp2_u8と等価。
                vec_t merged = wasm_i8x16_shuffle(low, hi, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21,
                                                  23, 25, 27, 29, 31);
                vec_t result = wasm_u8x16_shr(merged, 1);
    #else
                vec_t sum0a = vec_slli_16(vec_max_16(vec_min_16(acc0a, FtMax), Zero), shift);
                vec_t sum0b = vec_slli_16(vec_max_16(vec_min_16(acc0b, FtMax), Zero), shift);
                vec_t sum1a = vec_min_16(acc1a, FtMax);
                vec_t sum1b = vec_min_16(acc1b, FtMax);

                vec_t pa = vec_mulhi_16(sum0a, sum1a);
                vec_t pb = vec_mulhi_16(sum0b, sum1b);

                vec_t result = vec_packus_16(pa, pb);
    #endif

                packed[k] = out[j + k] = result;
            }

            cursor.record2(packed[0], packed[1]);
        }

#elif defined(USE_RVV)

        usize       j  = 0;
        usize       VL = __riscv_vsetvlmax_e8m1();
        vuint8m1_t  vid8;
        vuint16m2_t vid16;
        if (VL <= 256)
            vid8 = __riscv_vid_v_u8m1(VL);
        else
            vid16 = __riscv_vid_v_u16m2(VL);

        for (usize vl; j < HalfDimensions / 2; j += vl)
        {
            vl = __riscv_vsetvl_e16m2(HalfDimensions / 2 - j);

            vint16m2_t acc0 = __riscv_vle16_v_i16m2(&accumulation[j], vl);
            vint16m2_t acc1 = __riscv_vle16_v_i16m2(&accumulation[j + HalfDimensions / 2], vl);

            acc0 = __riscv_vmax(acc0, 0, vl);
            acc1 = __riscv_vmax(acc1, 0, vl);

            vuint8m1_t pa = __riscv_vnclipu(__riscv_vreinterpret_u16m2(acc0), 0, 0, vl);
            vuint8m1_t pb = __riscv_vnclipu(__riscv_vreinterpret_u16m2(acc1), 0, 0, vl);

            vuint8m1_t hi     = __riscv_vmulhu(pa, pb, vl);
            vuint8m1_t result = __riscv_vsrl(hi, 1, vl);

            __riscv_vse8(&output[offset + j], result, vl);

            vbool8_t    m   = __riscv_vmsne(result, 0, vl);
            usize       cnt = __riscv_vcpop(m, vl);
            vuint16m2_t vidx;
            if (VL <= 256)
                vidx = __riscv_vzext_vf2(__riscv_vcompress(vid8, m, vl), cnt);
            else
                vidx = __riscv_vcompress(vid16, m, vl);
            __riscv_vse16(&nnzInfo.nnz[nnzInfo.count], __riscv_vadd(vidx, offset + j, cnt), cnt);
            nnzInfo.count += cnt;
        }

#else

        for (IndexType j = 0; j < HalfDimensions / 2; ++j)
        {
            BiasType sum0 = accumulation[j];
            BiasType sum1 = accumulation[j + HalfDimensions / 2];

            sum0 = std::clamp<BiasType>(sum0, 0, FtMaxVal);
            sum1 = std::clamp<BiasType>(sum1, 0, FtMaxVal);

            output[offset + j] = static_cast<OutputType>(unsigned(sum0 * sum1) / 512);
        }

#endif
    }

#endif

#if !STOCKFISH
    // Convert loaded shogi SFNN weights to the existing SIMD order and scale.
    // 読み込んだ将棋用SFNNの重みを、従来のSIMD配置・内部スケールへ変換する。
    // 書き出し側からは呼ばず、共有ネットワークを確定する前の読み込み時だけ変更する。
	static void inverse_order_packs([[maybe_unused]] u64* v) {
#if defined(USE_AVX512)
		u64 tmp0 = v[2], tmp1 = v[3];
		v[2] = v[4], v[3] = v[5];
		v[4] = v[8], v[5] = v[9];
		v[8] = tmp0, v[9] = tmp1;
		tmp0 = v[6], tmp1 = v[7];
		v[6] = v[12], v[7] = v[13];
		v[12] = v[10], v[13] = v[11];
		v[10] = tmp0, v[11] = tmp1;
#elif defined(USE_AVX2)  // Inverse _mm256_packs_epi16 ordering
		u64 tmp0 = v[2], tmp1 = v[3];
		v[2] = v[4], v[3] = v[5];
		v[4] = tmp0, v[5] = tmp1;
#endif
	}

	void permute_weights() {
#if defined(USE_AVX2)
#if defined(USE_AVX512)
		constexpr IndexType di = 16;
#else
		constexpr IndexType di = 8;
#endif
		u64* b = reinterpret_cast<u64*>(&biases[0]);
		for (IndexType i = 0; i < HalfDimensions * sizeof(BiasType) / sizeof(u64); i += di)
			inverse_order_packs(&b[i]);

		for (IndexType j = 0; j < InputDimensions; ++j)
		{
			u64* w =
				reinterpret_cast<u64*>(&weights[j * HalfDimensions]);
			for (IndexType i = 0; i < HalfDimensions * sizeof(WeightType) / sizeof(u64);
					i += di)
				inverse_order_packs(&w[i]);
		}
#endif
	}

	void scale_weights() {
		for (IndexType j = 0; j < InputDimensions; ++j)
		{
			WeightType* w = &weights[j * HalfDimensions];
			for (IndexType i = 0; i < HalfDimensions; ++i)
				w[i] *= 2;
		}

		BiasType* b = biases;
		for (IndexType i = 0; i < HalfDimensions; ++i)
			b[i] *= 2;
	}

#if defined(NNUE_FT_PACKED8)
	// The signed low byte stores half the already-scaled weight. Only values
	// outside [-128,127] need a (position, residual) correction. The first half
	// of weights holds bytes; its second half holds correction records.
	// Allocation size stays unchanged; the frequently read weight data is halved.
	// すでにスケール済みの重みの半分を符号付き8bitで保持し、
	// [-128, 127]の範囲外だけ位置と残差を記録する。
	// 重み領域の前半に8bit値、後半に補正情報を置く。
	// 確保サイズは変えず、頻繁に読む重みデータを半分にする。
	struct Sparse8Correction {
		u16 position;
		i16 residual;
	};
	static_assert(sizeof(Sparse8Correction) == 4);
	// Packed rows and SIMD tiles use the actual FT width; only correction positions are u16.
	// 重みの列とSIMDタイルはFT幅に追従する。補正位置がu16に収まることだけを確認する。
	static_assert(HalfDimensions - 1 <= std::numeric_limits<u16>::max(),
	              "NNUE_FT_SPARSE8 correction positions must fit in u16");
	static constexpr usize kSparse8Bytes = usize(HalfDimensions) * InputDimensions;

	void prepare_sparse8_weights() {
		usize count = 0;
		for (usize i = 0; i < kSparse8Bytes; ++i) {
			const int value = weights[i] / 2;
			count += value < -128 || value > 127;
		}
		// Check before overwriting any int16 weights. Keep outliers below
		// 1/128 to bound scalar fixups (also well within the available space).
		// Other models retain the original implementation and file format.
		// 16bitの重みを上書きする前に、範囲外の重みが全体の1/128以下かを確認する。
		// 補正で元の整数値を保ち、これを超えるモデルは従来の16bit経路を使う。
		// 評価関数のファイル形式と確保サイズは変更しない。
		if (count > kSparse8Bytes / 128)
			return;
		std::vector<Sparse8Correction> corrections;
		corrections.reserve(count);
		auto* packed = reinterpret_cast<i8*>(weights);
		for (IndexType i = 0; i < InputDimensions; ++i) {
			sparse8_offsets_[i] = static_cast<u32>(corrections.size());
			for (IndexType j = 0; j < HalfDimensions; ++j) {
				const int value = weights[usize(i) * HalfDimensions + j];
				const auto base = static_cast<i8>(value / 2);
				// Forward packing cannot overwrite the next unread int16.
				// 前から詰めるので、まだ読んでいないint16の重みは上書きしない。
				packed[usize(i) * HalfDimensions + j] = base;
				const int residual = value - int(base) * 2;
				if (residual)
					corrections.push_back({u16(j), i16(residual)});
			}
		}
		sparse8_offsets_[InputDimensions] = static_cast<u32>(corrections.size());
		if (!corrections.empty())
			std::memcpy(packed + kSparse8Bytes, corrections.data(), corrections.size() * sizeof(Sparse8Correction));
		sparse8_enabled_ = true;
	}

#if !defined(NO_PREFETCH)
	// 実際に加減算する列の先頭だけを先読みする。列全体には命令を発行しない。
	void prefetch_sparse8_columns(const Features::IndexList& indices) const {
		const auto* base = reinterpret_cast<const i8*>(weights);
		for (const auto index : indices)
			_mm_prefetch(reinterpret_cast<const char*>(base + usize(HalfDimensions) * index), _MM_HINT_T2);
	}
#endif

	void apply_sparse8_corrections(BiasType* destination, IndexType index, int sign) const {
		const auto* bytes = reinterpret_cast<const unsigned char*>(weights) + kSparse8Bytes;
		for (auto i = sparse8_offsets_[index]; i < sparse8_offsets_[index + 1]; ++i) {
			Sparse8Correction item;
			// memcpy avoids aliasing/lifetime assumptions about the int16 storage.
			// int16領域の型別名やオブジェクト寿命に依存しないようmemcpyで取り出す。
			std::memcpy(&item, bytes + usize(i) * sizeof(item), sizeof(item));
			destination[item.position] += sign * item.residual;
		}
	}

	template <bool Add>
	void change_sparse8_tile(vec_t* acc, IndexType index, IndexType offset) const {
		// A final callback after the SIMD pass applies the sparse corrections
		// directly to the destination, once per column rather than once per tile.
		// SIMD処理後のコールバックで、タイルごとではなく列ごとに補正を適用する。
		if (offset == HalfDimensions) {
			apply_sparse8_corrections(reinterpret_cast<BiasType*>(acc), index, Add ? 1 : -1);
			return;
		}
		const auto* packed = reinterpret_cast<const i8*>(weights) + usize(HalfDimensions) * index + offset;
		for (IndexType k = 0; k < kTileRegs; ++k) {
#if defined(USE_AVX512)
			const auto w = _mm512_slli_epi16(vec_convert_8_16(
				_mm256_load_si256(reinterpret_cast<const __m256i*>(packed + k * 32))), 1);
#else
			// Expand only the bytes used by this AVX2 vector; corrections stay unchanged.
			// AVX2の1ベクトル分だけ8bitから16bitへ展開する。範囲外の重みの補正は共通。
			const auto w = _mm256_slli_epi16(vec_convert_8_16(
				_mm_load_si128(reinterpret_cast<const __m128i*>(packed + k * 16))), 1);
#endif
			if constexpr (Add) acc[k] = vec_add_16(acc[k], w);
			else acc[k] = vec_sub_16(acc[k], w);
		}
	}
#endif

#if defined(VECTOR)
	// 変更された各特徴量ごとにaccumulator全体を読み書きするのを避けるため、
	// SIMDレジスタに収まるタイル単位で差分をまとめて適用する。
	static constexpr IndexType kVectorHeight = sizeof(vec_t) / sizeof(BiasType);
	static_assert(HalfDimensions % kVectorHeight == 0, "kVectorHeight must divide HalfDimensions");
	// 将棋版では重みと累積値がどちらも16bitなので、従来と同じタイル幅になる。
	static_assert(sizeof(WeightType) == sizeof(BiasType));
	using Tiling = SIMD::SIMDTiling<HalfDimensions, HalfDimensions>;
	static constexpr IndexType kTileRegs = Tiling::NumRegs;
	static constexpr IndexType kTileHeight = Tiling::TileHeight;

#if defined(NNUE_FT_SPECIALIZED) || defined(NNUE_FT_PACKED8)
	template <IndexType Removed, IndexType Added, bool Packed>
	void update_accumulator_fixed(const BiasType* source, BiasType* destination,
	                              const Features::IndexList& removed,
	                              const Features::IndexList& added) const {
#if defined(NNUE_FT_PACKED8)
		if constexpr (Packed) {
			for (IndexType offset = 0; offset < HalfDimensions; offset += kTileHeight) {
				vec_t acc[kTileRegs];
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_load(reinterpret_cast<const vec_t*>(source + offset) + k);
				for (IndexType n = 0; n < Removed; ++n)
					change_sparse8_tile<false>(acc, removed[n], offset);
				for (IndexType n = 0; n < Added; ++n)
					change_sparse8_tile<true>(acc, added[n], offset);
				for (IndexType k = 0; k < kTileRegs; ++k)
					vec_store(reinterpret_cast<vec_t*>(destination + offset) + k, acc[k]);
			}
			for (IndexType n = 0; n < Removed; ++n)
				apply_sparse8_corrections(destination, removed[n], -1);
			for (IndexType n = 0; n < Added; ++n)
				apply_sparse8_corrections(destination, added[n], 1);
			return;
		}
#endif
		const WeightType* remove_columns[Removed];
		const WeightType* add_columns[Added];
		for (IndexType n = 0; n < Removed; ++n)
			remove_columns[n] = weights + HalfDimensions * removed[n];
		for (IndexType n = 0; n < Added; ++n)
			add_columns[n] = weights + HalfDimensions * added[n];
		for (IndexType offset = 0; offset < HalfDimensions; offset += kTileHeight) {
			vec_t acc[kTileRegs];
			const auto* src = reinterpret_cast<const vec_t*>(source + offset);
			for (IndexType k = 0; k < kTileRegs; ++k)
				acc[k] = vec_load(src + k);
			for (IndexType n = 0; n < Removed; ++n) {
				const auto* column = reinterpret_cast<const vec_t*>(remove_columns[n] + offset);
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_sub_16(acc[k], vec_load(column + k));
			}
			for (IndexType n = 0; n < Added; ++n) {
				const auto* column = reinterpret_cast<const vec_t*>(add_columns[n] + offset);
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_add_16(acc[k], vec_load(column + k));
			}
			auto* dst = reinterpret_cast<vec_t*>(destination + offset);
			for (IndexType k = 0; k < kTileRegs; ++k)
				vec_store(dst + k, acc[k]);
		}
	}
#endif

	template <bool Packed, typename ApplyChanges>
	void update_accumulator_tiled(
		const BiasType* source, BiasType* destination,
		ApplyChanges apply_changes) const {
		for (IndexType tile_offset = 0; tile_offset < HalfDimensions; tile_offset += kTileHeight) {
			vec_t acc[kTileRegs];

			if (source) {
				const auto* source_tile = reinterpret_cast<const vec_t*>(source + tile_offset);
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_load(source_tile + k);
			} else {
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_zero();
			}

			apply_changes(acc, tile_offset);

			auto* destination_tile = reinterpret_cast<vec_t*>(destination + tile_offset);
			for (IndexType k = 0; k < kTileRegs; ++k)
				vec_store(destination_tile + k, acc[k]);
		}

#if defined(NNUE_FT_PACKED8)
		if constexpr (Packed)
			apply_changes(reinterpret_cast<vec_t*>(destination), HalfDimensions);
#endif
	}

	template <bool Packed = false>
	void add_weight_to_tile(vec_t* acc, IndexType index, IndexType tile_offset) const {
#if defined(NNUE_FT_PACKED8)
		if constexpr (Packed) {
			change_sparse8_tile<true>(acc, index, tile_offset);
			return;
		}
#endif

		const auto* column = reinterpret_cast<const vec_t*>(
			&weights[HalfDimensions * index + tile_offset]);
		for (IndexType k = 0; k < kTileRegs; ++k)
			acc[k] = vec_add_16(acc[k], vec_load(column + k));
	}

	template <bool Packed = false>
	void sub_weight_from_tile(vec_t* acc, IndexType index, IndexType tile_offset) const {
#if defined(NNUE_FT_PACKED8)
		if constexpr (Packed) {
			change_sparse8_tile<false>(acc, index, tile_offset);
			return;
		}
#endif

		const auto* column = reinterpret_cast<const vec_t*>(
			&weights[HalfDimensions * index + tile_offset]);
		for (IndexType k = 0; k < kTileRegs; ++k)
			acc[k] = vec_sub_16(acc[k], vec_load(column + k));
	}
#endif

	// StockfishのAccumulatorCaches(Finny Tables)と同じ発想。
	// 王位置ごとにrefresh済みaccumulatorを持ち、次回はactive featureの差分だけを適用する。
#if defined(USE_FINNY_TABLES)
	static constexpr bool kUseFinnyTables = HalfDimensions <= 4096;
    static constexpr bool kUseDirectFinny = AccumulatorCaches::kUseDirectFinny;
    using FinnyEntry = AccumulatorCaches::Entry;

	static Square finny_bucket_square(
		const Position& pos, Features::TriggerEvent trigger, Color perspective) {
		switch (trigger) {
		case Features::TriggerEvent::kFriendKingMoved:
			return pos.square<KING>(perspective);
		case Features::TriggerEvent::kEnemyKingMoved:
			return pos.square<KING>(~perspective);
		case Features::TriggerEvent::kAnyKingMoved:
			return pos.square<KING>(perspective);
		default:
			return SQ_ZERO;
		}
	}

    static void make_index_diff(
        const Features::IndexList& old_active,
        const Features::IndexList& new_active,
        Features::IndexList& removed,
        Features::IndexList& added) {
        // 入力の並びは駒番号ではなく盤面の列挙順。駒落ちでは0特徴量が重複する。
#if defined(USE_AVX2) && !defined(USE_AVX512) && defined(USE_FINNY_RESET)
        // 同数なら対応する要素を引き足しすれば、並びが違っても累積値は一致する。
        // 相殺できる列を探すコストを省き、差分が多い場合は呼び出し側で全計算する。
        // HalfKPE9は利き数も特徴量に含むため、盤面だけの直接更新を使えない。
        if constexpr (kUseHalfKPE9) {
            if (old_active.size() == new_active.size()) {
                for (usize i = 0; i < old_active.size(); ++i) {
                    if (old_active[i] != new_active[i]) {
                        removed.push_back(old_active[i]);
                        added.push_back(new_active[i]);
                    }
                }
                return;
            }
        }
#endif
#if defined(USE_AVX512)
        if constexpr (RawFeatures::MaxActiveDimensions <= 64) {
            u64 oldMatched = 0, newMatched = 0;
            constexpr usize maxBlocks = (RawFeatures::MaxActiveDimensions + 15) / 16;
            __m512i blocks[maxBlocks];
            __mmask16 masks[maxBlocks];
            const usize blockCount = (new_active.size() + 15) / 16;
            const usize common = std::min(old_active.size(), new_active.size());
            for (usize b = 0; b < blockCount; ++b) {
                const usize count = std::min(usize(16), new_active.size() - 16 * b);
                masks[b] = __mmask16((u32(1) << count) - 1);
                blocks[b] = _mm512_maskz_loadu_epi32(masks[b], new_active.begin() + 16 * b);
                if (16 * b < common) {
                    const usize countCommon = std::min(usize(16), common - 16 * b);
                    const __mmask16 commonMask = __mmask16((u32(1) << countCommon) - 1);
                    const auto old = _mm512_maskz_loadu_epi32(commonMask, old_active.begin() + 16 * b);
                    oldMatched |= u64(_mm512_mask_cmpeq_epi32_mask(commonMask, old, blocks[b])) << (16 * b);
                }
            }
            newMatched = oldMatched;
            const u64 fullMask = new_active.size() == 64 ? ~u64(0)
                                 : (u64(1) << new_active.size()) - 1;
            if (old_active.size() == new_active.size() && oldMatched == fullMask)
                return;
            for (usize i = 0; i < old_active.size(); ++i) {
                if (oldMatched & (u64(1) << i))
                    continue;
                const auto value = _mm512_set1_epi32(old_active[i]);
                u64 matches = 0;
                for (usize b = 0; b < blockCount; ++b)
                    matches |= u64(_mm512_mask_cmpeq_epi32_mask(masks[b], value, blocks[b])) << (16 * b);
                matches &= ~newMatched;
                if (matches)
                    newMatched |= matches & (~matches + 1);
                else
                    removed.push_back(old_active[i]);
            }
            for (usize i = 0; i < new_active.size(); ++i)
                if (!(newMatched & (u64(1) << i)))
                    added.push_back(new_active[i]);
            return;
        }
#endif
        bool oldMatched[RawFeatures::MaxActiveDimensions]{};
        bool newMatched[RawFeatures::MaxActiveDimensions]{};
        for (usize i = 0; i < std::min(old_active.size(), new_active.size()); ++i)
            if (old_active[i] == new_active[i])
                oldMatched[i] = newMatched[i] = true;
        for (usize oi = 0; oi < old_active.size(); ++oi) {
            if (oldMatched[oi])
                continue;
            for (usize ni = 0; ni < new_active.size(); ++ni)
                if (!newMatched[ni] && old_active[oi] == new_active[ni]) {
                    oldMatched[oi] = newMatched[ni] = true;
                    break;
                }
        }
        for (usize i = 0; i < old_active.size(); ++i)
            if (!oldMatched[i])
                removed.push_back(old_active[i]);
        for (usize i = 0; i < new_active.size(); ++i)
            if (!newMatched[i])
                added.push_back(new_active[i]);
    }

	static void copy_index_list(
		Features::IndexList& destination,
		const Features::IndexList& source) {
		destination.resize(source.size());
		for (usize i = 0; i < source.size(); ++i)
			destination[i] = source[i];
	}
#endif

#if defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
	// Apply feature changes in FT order; 16-bit additions wrap as in the scalar path.
	// FTの順に特徴量差分を反映する。16bit加算はスカラー版と同じく桁あふれを切り捨てる。
	void update_accumulator_rvv(const BiasType* source, BiasType* destination,
	                            const IndexType* removed, usize removedCount,
	                            const IndexType* added, usize addedCount) const {
		for (IndexType j = 0; j < HalfDimensions;) {
			const usize vl = __riscv_vsetvl_e16m2(HalfDimensions - j);
			vint16m2_t acc = __riscv_vle16_v_i16m2(source + j, vl);
			for (usize n = 0; n < removedCount; ++n)
				acc = __riscv_vsub_vv_i16m2(
				  acc, __riscv_vle16_v_i16m2(weights + HalfDimensions * removed[n] + j, vl), vl);
			for (usize n = 0; n < addedCount; ++n)
				acc = __riscv_vadd_vv_i16m2(
				  acc, __riscv_vle16_v_i16m2(weights + HalfDimensions * added[n] + j, vl), vl);
			__riscv_vse16_v_i16m2(destination + j, acc, vl);
			j += vl;
		}
	}
#endif

#if defined(USE_LSX) || defined(USE_LASX)
	// Apply the feature changes in vector-sized tiles, then handle the tail.
	// 特徴量差分をベクトル単位で反映し、端数はスカラーで処理する。
	void update_accumulator_loong(const BiasType* source, BiasType* destination,
	                              const IndexType* removed, usize removedCount,
	                              const IndexType* added, usize addedCount,
	                              BiasType* destination2 = nullptr) const {
		IndexType j = 0;
#if defined(USE_LASX)
		for (; j + 16 <= HalfDimensions; j += 16) {
			__m256i acc = __lasx_xvld(source + j, 0);
			for (usize n = 0; n < removedCount; ++n)
				acc = __lasx_xvsub_h(acc, __lasx_xvld(weights + HalfDimensions * removed[n] + j, 0));
			for (usize n = 0; n < addedCount; ++n)
				acc = __lasx_xvadd_h(acc, __lasx_xvld(weights + HalfDimensions * added[n] + j, 0));
			__lasx_xvst(acc, destination + j, 0);
			if (destination2)
				__lasx_xvst(acc, destination2 + j, 0);
		}
#else
		for (; j + 8 <= HalfDimensions; j += 8) {
			__m128i acc = __lsx_vld(source + j, 0);
			for (usize n = 0; n < removedCount; ++n)
				acc = __lsx_vsub_h(acc, __lsx_vld(weights + HalfDimensions * removed[n] + j, 0));
			for (usize n = 0; n < addedCount; ++n)
				acc = __lsx_vadd_h(acc, __lsx_vld(weights + HalfDimensions * added[n] + j, 0));
			__lsx_vst(acc, destination + j, 0);
			if (destination2)
				__lsx_vst(acc, destination2 + j, 0);
		}
#endif
		for (; j < HalfDimensions; ++j) {
			BiasType acc = source[j];
			for (usize n = 0; n < removedCount; ++n)
				acc -= weights[HalfDimensions * removed[n] + j];
			for (usize n = 0; n < addedCount; ++n)
				acc += weights[HalfDimensions * added[n] + j];
			destination[j] = acc;
			if (destination2)
				destination2[j] = acc;
		}
	}
#endif

	template <bool Packed = false>
	void refresh_accumulator_from_scratch(
		BiasType* current, const Features::IndexList& active_indices, IndexType trigger_index) const {
#if defined(VECTOR)
		const auto* source = trigger_index == 0 ? biases : nullptr;
		update_accumulator_tiled<Packed>(
			source, current,
			[&](vec_t* acc, IndexType tile_offset) {
				for (const auto index : active_indices)
					add_weight_to_tile<Packed>(acc, index, tile_offset);
			});
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
		// Keep a variable-length tile in registers while adding its weight columns.
		// 可変長のタイルをレジスターに保持し、各特徴量の重みを加算する。
		for (IndexType j = 0; j < HalfDimensions;) {
			const usize vl = __riscv_vsetvl_e16m2(HalfDimensions - j);
			vint16m2_t acc = trigger_index == 0
			  ? __riscv_vle16_v_i16m2(biases + j, vl)
			  : __riscv_vmv_v_x_i16m2(0, vl);
			for (const auto index : active_indices)
				acc = __riscv_vadd_vv_i16m2(
				  acc, __riscv_vle16_v_i16m2(weights + HalfDimensions * index + j, vl), vl);
			__riscv_vse16_v_i16m2(current + j, acc, vl);
			j += vl;
		}
#elif defined(USE_LASX)
		// Process 16 accumulator elements per LASX vector.
		// LASXの1ベクトルで累積値16要素を処理する。
		IndexType j = 0;
		for (; j + 16 <= HalfDimensions; j += 16) {
			__m256i acc = trigger_index == 0 ? __lasx_xvld(biases + j, 0) : __lasx_xvldi(0);
			for (const auto index : active_indices)
				acc = __lasx_xvadd_h(acc, __lasx_xvld(weights + HalfDimensions * index + j, 0));
			__lasx_xvst(acc, current + j, 0);
		}
		for (; j < HalfDimensions; ++j) {
			BiasType acc = trigger_index == 0 ? biases[j] : 0;
			for (const auto index : active_indices)
				acc += weights[HalfDimensions * index + j];
			current[j] = acc;
		}
#elif defined(USE_LSX)
		// Process 8 accumulator elements per LSX vector.
		// LSXの1ベクトルで累積値8要素を処理する。
		IndexType j = 0;
		for (; j + 8 <= HalfDimensions; j += 8) {
			__m128i acc = trigger_index == 0 ? __lsx_vld(biases + j, 0) : __lsx_vldi(0);
			for (const auto index : active_indices)
				acc = __lsx_vadd_h(acc, __lsx_vld(weights + HalfDimensions * index + j, 0));
			__lsx_vst(acc, current + j, 0);
		}
		for (; j < HalfDimensions; ++j) {
			BiasType acc = trigger_index == 0 ? biases[j] : 0;
			for (const auto index : active_indices)
				acc += weights[HalfDimensions * index + j];
			current[j] = acc;
		}
#else
		if (trigger_index == 0)
			std::memcpy(current, biases, HalfDimensions * sizeof(BiasType));
		else
			std::memset(current, 0, HalfDimensions * sizeof(BiasType));

		for (const auto index : active_indices) {
			const IndexType offset = HalfDimensions * index;
			for (IndexType j = 0; j < HalfDimensions; ++j)
				current[j] += weights[offset + j];
		}
#endif
	}

#if defined(USE_FINNY_TABLES)
#if defined(VECTOR)
	template <bool Packed, typename ApplyChanges>
	void update_accumulator_tiled_to_two(
		const BiasType* source, BiasType* destination0, BiasType* destination1,
		ApplyChanges apply_changes) const {
		for (IndexType tile_offset = 0; tile_offset < HalfDimensions; tile_offset += kTileHeight) {
			vec_t acc[kTileRegs];

			if (source) {
				const auto* source_tile = reinterpret_cast<const vec_t*>(source + tile_offset);
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_load(source_tile + k);
			} else {
				for (IndexType k = 0; k < kTileRegs; ++k)
					acc[k] = vec_zero();
			}

			apply_changes(acc, tile_offset);

			auto* destination0_tile = reinterpret_cast<vec_t*>(destination0 + tile_offset);
			auto* destination1_tile = reinterpret_cast<vec_t*>(destination1 + tile_offset);
			for (IndexType k = 0; k < kTileRegs; ++k) {
				vec_store(destination0_tile + k, acc[k]);
				vec_store(destination1_tile + k, acc[k]);
			}
		}

#if defined(NNUE_FT_PACKED8)
		if constexpr (Packed) {
			apply_changes(reinterpret_cast<vec_t*>(destination0), HalfDimensions);
			if (destination1 != destination0)
				apply_changes(reinterpret_cast<vec_t*>(destination1), HalfDimensions);
		}
#endif
	}
#endif

	template <bool Packed = false>
	void refresh_accumulator_using_finny_entry(
		BiasType* current,
		FinnyEntry& entry,
		const Features::IndexList& active_indices,
		IndexType trigger_index) const {
		Features::IndexList removed_indices, added_indices;
		if (entry.is_initialized())
			make_index_diff(entry.active_indices, active_indices, removed_indices, added_indices);
		bool rebuild = !entry.is_initialized();
#if defined(USE_FINNY_RESET)
		// Avoid reading more weight columns than rebuilding from the bias.
		// 差分の列数が全計算と同数以上の場合は、biasから再構築する。
		rebuild = rebuild || removed_indices.size() + added_indices.size() >= active_indices.size();
#endif

#if defined(NNUE_FT_PACKED8) && !defined(NO_PREFETCH)
		if constexpr (Packed) {
			if (rebuild)
				prefetch_sparse8_columns(active_indices);
			else {
				prefetch_sparse8_columns(removed_indices);
				prefetch_sparse8_columns(added_indices);
			}
		}
#endif
		if (rebuild) {
#if defined(VECTOR)
			const auto* source = trigger_index == 0 ? biases : nullptr;
			update_accumulator_tiled_to_two<Packed>(
				source, entry.accumulation, current,
				[&](vec_t* acc, IndexType tile_offset) {
					for (const auto index : active_indices)
						add_weight_to_tile<Packed>(acc, index, tile_offset);
				});
#else
			refresh_accumulator_from_scratch<Packed>(entry.accumulation, active_indices, trigger_index);
			std::memcpy(current, entry.accumulation, HalfDimensions * sizeof(BiasType));
#endif
			copy_index_list(entry.active_indices, active_indices);
		} else {
#if defined(VECTOR)
			update_accumulator_tiled_to_two<Packed>(
				entry.accumulation, entry.accumulation, current,
				[&](vec_t* acc, IndexType tile_offset) {
					for (const auto index : removed_indices)
						sub_weight_from_tile<Packed>(acc, index, tile_offset);
					for (const auto index : added_indices)
						add_weight_to_tile<Packed>(acc, index, tile_offset);
				});
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
			// Update the cached and current accumulators from the same tile.
			// キャッシュと現在局面の累積値へ、同じ差分をまとめて反映する。
			for (IndexType j = 0; j < HalfDimensions;) {
				const usize vl = __riscv_vsetvl_e16m2(HalfDimensions - j);
				vint16m2_t acc = __riscv_vle16_v_i16m2(entry.accumulation + j, vl);
				for (const auto index : removed_indices)
					acc = __riscv_vsub_vv_i16m2(
					  acc, __riscv_vle16_v_i16m2(weights + HalfDimensions * index + j, vl), vl);
				for (const auto index : added_indices)
					acc = __riscv_vadd_vv_i16m2(
					  acc, __riscv_vle16_v_i16m2(weights + HalfDimensions * index + j, vl), vl);
				__riscv_vse16_v_i16m2(entry.accumulation + j, acc, vl);
				__riscv_vse16_v_i16m2(current + j, acc, vl);
				j += vl;
			}
#elif defined(USE_LSX) || defined(USE_LASX)
			// Update both the cached and current accumulators from the same tile.
			// キャッシュと現在局面の累積値へ、同じ差分をまとめて反映する。
			update_accumulator_loong(entry.accumulation, entry.accumulation,
			                         removed_indices.begin(), removed_indices.size(),
			                         added_indices.begin(), added_indices.size(), current);
#else
			for (const auto index : removed_indices) {
				const IndexType offset = HalfDimensions * index;
				for (IndexType j = 0; j < HalfDimensions; ++j)
					entry.accumulation[j] -= weights[offset + j];
			}
			for (const auto index : added_indices) {
				const IndexType offset = HalfDimensions * index;
				for (IndexType j = 0; j < HalfDimensions; ++j)
					entry.accumulation[j] += weights[offset + j];
			}
#endif
			copy_index_list(entry.active_indices, active_indices);
#if !defined(VECTOR) && !defined(USE_LSX) && !defined(USE_LASX) \
  && !(defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000)
			std::memcpy(current, entry.accumulation, HalfDimensions * sizeof(BiasType));
#endif
		}
	}

#if defined(VECTOR)
    // Compare cached board data as Stockfish does, converting only changed squares to features.
    // Stockfish同様に保存盤面を比較し、変化したマスだけを特徴量番号へ変換する。
    template<bool Packed>
    void refresh_from_position(const Position& pos, Color perspective, BiasType* current,
                               FinnyEntry& entry, IndexType trigger_index) const {
        const Square king = Features::oriented_king_square<Features::Side::kFriend>(pos, perspective);
        Features::IndexList removed, added;
        using DirectFeature = std::conditional_t<kUseKP, Features::K,
          std::conditional_t<kUseHalfKP, Features::HalfKP<Features::Side::kFriend>,
          std::conditional_t<kUseHalfKPvm, Features::HalfKP_vm<Features::Side::kFriend>,
          std::conditional_t<kUseHalfKA1, Features::HalfKA1<Features::Side::kFriend>,
          std::conditional_t<kUseHalfKAHm1, Features::HalfKA_hm1<Features::Side::kFriend>,
          std::conditional_t<kUseHalfKAHm2, Features::HalfKA_hm2<Features::Side::kFriend>, Features::HalfKA2<Features::Side::kFriend>>>>>>>;
        using DirectContext = std::conditional_t<kUseKA2, Features::K::IndexContextA2, typename DirectFeature::IndexContext>;
        const DirectContext indices(king, perspective);
        constexpr bool excludesKings = kUseHalfKP || kUseHalfKPvm;
        const int oldPieceCount = entry.position.pieceCount - (excludesKings && entry.is_initialized() ? 1 : 0);
        int pieceCount = oldPieceCount;
        const auto& currentPieces = pos.piece_array();
#if defined(USE_AVX512)
        constexpr int compareWidth = 64;
#else
        constexpr int compareWidth = 32;
#endif
        for (int base = 0; base < SQ_NB; base += compareWidth) {
            const int count = std::min(compareWidth, int(SQ_NB) - base);
            u64 changed = 0;
#if defined(USE_AVX512)
            const __mmask64 mask = count == 64 ? ~u64(0) : (u64(1) << count) - 1;
            const auto previous = _mm512_maskz_loadu_epi8(mask, entry.position.pieces.data() + base);
            const auto currentPc = _mm512_maskz_loadu_epi8(mask, currentPieces.data() + base);
            changed = _mm512_mask_cmpneq_epi8_mask(mask, previous, currentPc);
#elif defined(USE_AVX2)
            if (count == 32) {
                const auto previous = _mm256_loadu_si256(
                  reinterpret_cast<const __m256i*>(entry.position.pieces.data() + base));
                const auto currentPc = _mm256_loadu_si256(
                  reinterpret_cast<const __m256i*>(currentPieces.data() + base));
                changed = ~u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(previous, currentPc)));
            } else {
                int offset = 0;
                if (count >= 16) {
                    const auto previous = _mm_loadu_si128(
                      reinterpret_cast<const __m128i*>(entry.position.pieces.data() + base));
                    const auto currentPc = _mm_loadu_si128(
                      reinterpret_cast<const __m128i*>(currentPieces.data() + base));
                    changed = u16(~_mm_movemask_epi8(_mm_cmpeq_epi8(previous, currentPc)));
                    offset = 16;
                }
                // The final 17 squares use a 16-byte load plus one scalar comparison.
                // 末尾17マスは16バイトの読み込みと1マスの比較に分け、盤面配列の外を読まない。
                for (; offset < count; ++offset)
                    changed |= u64(entry.position.pieces[base + offset] != currentPieces[base + offset]) << offset;
            }
#else
            for (int offset = 0; offset < count; ++offset)
                changed |= u64(entry.position.pieces[base + offset] != currentPieces[base + offset]) << offset;
#endif
            while (changed) {
                const Square sq = Square(base + int(lsb(changed)));
                changed &= changed - 1;
                Piece before = entry.position.pieces[sq], after = currentPieces[sq];
                if constexpr (excludesKings) {
                    if (before != NO_PIECE && type_of(before) == KING) before = NO_PIECE;
                    if (after != NO_PIECE && type_of(after) == KING) after = NO_PIECE;
                }
                // Promoted minor pieces share the gold feature in these nets.
                // この特徴量では成香・成桂・成銀が金と同じ特徴を使う。
                if (before != NO_PIECE && after != NO_PIECE
                    && kpp_board_index[before].from[perspective] == kpp_board_index[after].from[perspective])
                    continue;
                if (before != NO_PIECE) {
                    removed.push_back(indices.board(before, sq));
                    // K+A2ではA2の玉に加え、区別されたKの玉も更新する。
                    if constexpr (kUseKA2)
                        if (type_of(before) == KING)
                            removed.push_back(kpp_board_index[before].from[perspective]
                                              + IndexType(perspective == BLACK ? sq : Inv(sq)) + SQ_NB);
                    --pieceCount;
                }
                if (after != NO_PIECE) {
                    added.push_back(indices.board(after, sq));
                    if constexpr (kUseKA2)
                        if (type_of(after) == KING)
                            added.push_back(kpp_board_index[after].from[perspective]
                                            + IndexType(perspective == BLACK ? sq : Inv(sq)) + SQ_NB);
                    ++pieceCount;
                }
            }
        }
        for (Color c : {BLACK, WHITE}) {
            const Hand before = entry.position.hands[c], after = pos.hand_of(c);
            if (before == after) continue;
            for (PieceType pt = PAWN; pt < KING; ++pt) {
                const int oldCount = hand_count(before, pt), newCount = hand_count(after, pt);
                pieceCount += newCount - oldCount;
                for (int n = newCount; n < oldCount; ++n)
                    removed.push_back(indices.hand(c, pt, n));
                for (int n = oldCount; n < newCount; ++n)
                    added.push_back(indices.hand(c, pt, n));
            }
        }
        if (entry.is_initialized()) {
            for (int n = oldPieceCount; n < pieceCount; ++n)
                removed.push_back(indices.zero());
            for (int n = pieceCount; n < oldPieceCount; ++n)
                added.push_back(indices.zero());
        }
        bool rebuild = !entry.is_initialized();
#if defined(USE_FINNY_RESET)
        // 除去・追加する特徴量が合計40個以上なら、差分更新せず全計算する。
        rebuild = rebuild || removed.size() + added.size() >= 40;
#endif
        Features::IndexList active;
        if (rebuild) {
            if constexpr (kUseKP || kUseKA2) {
                Features::IndexList both[COLOR_NB];
                RawFeatures::append_active_indices(pos, kRefreshTriggers[0], both);
                copy_index_list(active, both[perspective]);
            } else
                DirectFeature::append_active_indices(pos, perspective, &active);
        }
#if defined(NNUE_FT_PACKED8) && !defined(NO_PREFETCH)
        if constexpr (Packed) {
            if (rebuild) prefetch_sparse8_columns(active);
            else {
                prefetch_sparse8_columns(removed);
                prefetch_sparse8_columns(added);
            }
        }
#endif
        if (rebuild) {
            const auto* source = trigger_index == 0 ? biases : nullptr;
            update_accumulator_tiled_to_two<Packed>(source, entry.accumulation, current,
              [&](vec_t* acc, IndexType offset) {
                  for (auto idx : active) add_weight_to_tile<Packed>(acc, idx, offset);
              });
        } else {
            update_accumulator_tiled_to_two<Packed>(entry.accumulation, entry.accumulation, current,
              [&](vec_t* acc, IndexType offset) {
                  for (auto idx : removed) sub_weight_from_tile<Packed>(acc, idx, offset);
                  for (auto idx : added) add_weight_to_tile<Packed>(acc, idx, offset);
              });
        }
        entry.position.pieces = currentPieces;
        entry.position.hands[BLACK] = pos.hand_of(BLACK);
        entry.position.hands[WHITE] = pos.hand_of(WHITE);
        // 玉を含まないHalfKP系は、駒落ちの0枚と未初期化を区別する。
        entry.position.pieceCount = pieceCount + (excludesKings ? 1 : 0);
    }
#endif

	template <bool Packed = false>
	void refresh_accumulator_with_finny_cache(const Position& pos, AccumulatorState* state, [[maybe_unused]] AccumulatorCaches& refreshTable) const {
        assert(state);
		auto& cache = *refreshTable;

		auto& accumulator = accumulator_of(state);
#if defined(VECTOR)
        if constexpr (kUseDirectFinny) {
            for (Color perspective : {BLACK, WHITE}) {
                // K+P・K+A2の特徴量は玉の位置で区分しない。
                auto& entry = cache.entries[0][perspective][(kUseKP || kUseKA2) ? SQ_ZERO : pos.square<KING>(perspective)];
                refresh_from_position<Packed>(pos, perspective,
                  accumulator.accumulation[perspective][0], entry, 0);
            }
            accumulator.computed_accumulation = true;
            return;
        }
#endif
		for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
			Features::IndexList active_indices[2];
			const auto trigger = kRefreshTriggers[i];
			RawFeatures::append_active_indices(pos, trigger, active_indices);
			for (int c = 0; c < COLOR_NB; ++c) {
				const Color perspective = static_cast<Color>(c);
				const Square bucket = finny_bucket_square(pos, trigger, perspective);
				auto& entry = cache.entries[i][perspective][bucket];
				refresh_accumulator_using_finny_entry<Packed>(
					accumulator.accumulation[perspective][i], entry,
					active_indices[perspective], i);
			}
		}

		accumulator.computed_accumulation = true;
	}
#endif

	// Calculate cumulative value without using difference calculation
	// 差分計算を用いずに累積値を計算する
	template <bool Packed = false>
	void refresh_accumulator(const Position& pos, AccumulatorState* state, [[maybe_unused]] AccumulatorCaches& refreshTable) const {
        assert(state);
#if defined(USE_FINNY_TABLES)
		if (kUseFinnyTables && !refreshTable.empty()) {
			refresh_accumulator_with_finny_cache<Packed>(pos, state, refreshTable);
			return;
		}
#endif

		auto& accumulator = accumulator_of(state);
		for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
			Features::IndexList active_indices[2];
			RawFeatures::append_active_indices(pos, kRefreshTriggers[i], active_indices);
			for (int c = 0; c < COLOR_NB; ++c) {
				const Color perspective = static_cast<Color>(c);
                refresh_accumulator_from_scratch<Packed>(
                  accumulator.accumulation[perspective][i], active_indices[perspective], i);
			}
		}

		accumulator.computed_accumulation = true;
	}

	// Calculate cumulative value using difference calculation
	// 差分計算を用いて累積値を計算する
	template <bool Packed = false>
	void update_accumulator(const Position& pos, AccumulatorState* state, [[maybe_unused]] AccumulatorCaches& refreshTable) const {
        assert(state);
		const auto& prev_accumulator = accumulator_of(state->previous);
		auto&      accumulator      = accumulator_of(state);
		for (IndexType i = 0; i < kRefreshTriggers.size(); ++i) {
			Features::IndexList removed_indices[2], added_indices[2];
			bool                reset[2]{};
#if defined(USE_FINNY_TABLES) && defined(USE_FINNY_RESET) && defined(VECTOR)
            if constexpr (kUseDirectFinny && !kUseKP && !kUseKA2) {
                for (Color c : {BLACK, WHITE}) {
                    reset[c] = state->dirtyPiece.pc == make_piece(c, KING);
                    if (!reset[c])
                        std::conditional_t<kUseHalfKP, Features::HalfKP<Features::Side::kFriend>,
                          std::conditional_t<kUseHalfKPvm, Features::HalfKP_vm<Features::Side::kFriend>,
                          std::conditional_t<kUseHalfKA1, Features::HalfKA1<Features::Side::kFriend>,
                          std::conditional_t<kUseHalfKAHm1, Features::HalfKA_hm1<Features::Side::kFriend>,
                          std::conditional_t<kUseHalfKAHm2, Features::HalfKA_hm2<Features::Side::kFriend>,
                          Features::HalfKA2<Features::Side::kFriend>>>>>>::append_changed_indices(
                          pos, c, &removed_indices[c], &added_indices[c], state->dirtyPiece);
                }
            } else
#endif
                RawFeatures::append_changed_indices(pos, kRefreshTriggers[i], removed_indices, added_indices, reset, state->dirtyPiece);
#if defined(NNUE_FT_PACKED8) && !defined(NO_PREFETCH)
			if constexpr (Packed) {
				for (int c = 0; c < COLOR_NB; ++c) {
					if (!reset[c]) {
						prefetch_sparse8_columns(removed_indices[c]);
						prefetch_sparse8_columns(added_indices[c]);
					}
				}
			}
#endif

			for (int c = 0; c < COLOR_NB; ++c) {
				const Color perspective = static_cast<Color>(c);
#if defined(USE_FINNY_TABLES) && defined(USE_FINNY_RESET)
				if (kUseFinnyTables && !refreshTable.empty()) {
					if (reset[perspective]) {
						auto& cache = *refreshTable;
						const auto bucket = finny_bucket_square(pos, kRefreshTriggers[i], perspective);
						auto& entry = cache.entries[i][perspective][bucket];
						// On reset, added_indices contains every active feature.
						// The other perspective keeps its ordinary incremental update.
						// reset側のadded_indicesは全特徴を含む。反対側は通常の差分更新を使う。
#if defined(VECTOR)
                        if constexpr (kUseDirectFinny)
                            refresh_from_position<Packed>(pos, perspective,
                              accumulator.accumulation[perspective][i], entry, i);
                        else
#endif
                            refresh_accumulator_using_finny_entry<Packed>(
                              accumulator.accumulation[perspective][i], entry,
                              added_indices[perspective], i);
						continue;
					}
				}
#endif
#if defined(VECTOR)
				auto* current = accumulator.accumulation[perspective][i];
				if (reset[perspective]) {
					const auto* source = i == 0 ? biases : nullptr;
					update_accumulator_tiled<Packed>(
						source, current,
						[&](vec_t* acc, IndexType tile_offset) {
							for (const auto index : added_indices[perspective])
								add_weight_to_tile<Packed>(acc, index, tile_offset);
						});
				} else {
#if defined(NNUE_FT_SPECIALIZED) || defined(NNUE_FT_PACKED8)
#if defined(NNUE_FT_PACKED8) && !defined(NNUE_FT_SPECIALIZED)
					if constexpr (Packed) {
#endif
					const auto& removed = removed_indices[perspective];
					const auto& added = added_indices[perspective];
					const auto* source = prev_accumulator.accumulation[perspective][i];
					if (removed.size() == 1 && added.size() == 1) {
						update_accumulator_fixed<1, 1, Packed>(source, current, removed, added);
						continue;
					}
					if (removed.size() == 2 && added.size() == 2) {
						update_accumulator_fixed<2, 2, Packed>(source, current, removed, added);
						continue;
					}
#if defined(NNUE_FT_PACKED8) && !defined(NNUE_FT_SPECIALIZED)
					}
#endif
#endif
					update_accumulator_tiled<Packed>(
						prev_accumulator.accumulation[perspective][i],
						current,
						[&](vec_t* acc, IndexType tile_offset) {
							for (const auto index : removed_indices[perspective])
								sub_weight_from_tile<Packed>(acc, index, tile_offset);
							for (const auto index : added_indices[perspective])
								add_weight_to_tile<Packed>(acc, index, tile_offset);
						});
				}
#elif defined(USE_RVV) && defined(__riscv_v_intrinsic) && __riscv_v_intrinsic >= 12000
				auto* current = accumulator.accumulation[perspective][i];
				if (reset[perspective]) {
					refresh_accumulator_from_scratch<Packed>(current, added_indices[perspective], i);
				} else {
					const auto* source = prev_accumulator.accumulation[perspective][i];
					const auto& removed = removed_indices[perspective];
					const auto& added = added_indices[perspective];
					update_accumulator_rvv(source, current, removed.begin(), removed.size(), added.begin(), added.size());
				}
#elif defined(USE_LSX) || defined(USE_LASX)
				auto* current = accumulator.accumulation[perspective][i];
				if (reset[perspective]) {
					refresh_accumulator_from_scratch<Packed>(current, added_indices[perspective], i);
				} else {
					const auto* source = prev_accumulator.accumulation[perspective][i];
					const auto& removed = removed_indices[perspective];
					const auto& added = added_indices[perspective];
					update_accumulator_loong(source, current, removed.begin(), removed.size(), added.begin(), added.size());
				}
#else
				if (reset[perspective]) {
					if (i == 0) {
						std::memcpy(accumulator.accumulation[perspective][i], biases,
						            HalfDimensions * sizeof(BiasType));
					} else {
						std::memset(accumulator.accumulation[perspective][i], 0, HalfDimensions * sizeof(BiasType));
					}
				} else {
					// Difference calculation for the feature amount changed from 1 to 0
					// 1から0に変化した特徴量に関する差分計算
					std::memcpy(accumulator.accumulation[perspective][i], prev_accumulator.accumulation[perspective][i],
					            HalfDimensions * sizeof(BiasType));
					for (const auto index : removed_indices[perspective]) {
						const IndexType offset = HalfDimensions * index;
						for (IndexType j = 0; j < HalfDimensions; ++j) {
							accumulator.accumulation[perspective][i][j] -= weights[offset + j];
						}
					}
				}
				// Difference calculation for features that changed from 0 to 1
				// 0から1に変化した特徴量に関する差分計算
				for (const auto index : added_indices[perspective]) {
					const IndexType offset = HalfDimensions * index;
					for (IndexType j = 0; j < HalfDimensions; ++j) {
							accumulator.accumulation[perspective][i][j] += weights[offset + j];
					}
				}
#endif
			}
		}

		accumulator.computed_accumulation = true;
	}

#endif // !STOCKFISH

#if STOCKFISH
   public:
    alignas(CacheLineSize) BiasesArray biases;
    alignas(CacheLineSize) WeightArray weights;

    // Threats and pawn-pair features are concatenated into one array to allow for a single index to address either.
    // The first pawn-pair feature is at index ThreatFeatureSet::Dimensions.
    // 利きと歩ペアの特徴量は同じ配列に連結し、単一のインデックスで参照する。
    // 歩ペアの先頭はThreatFeatureSet::Dimensionsから始まる。
    static_assert(PairFeatureSet::IndexBase == ThreatFeatureSet::Dimensions);

    alignas(CacheLineSize) ThreatAndPpWeightArray threatAndPpWeights;
#else
	// parameter
	// パラメータ
	// Stockfishはstd::arrayだが、ここは既存のコード生成を保つため生配列を維持する。
	alignas(CacheLineSize) BiasType biases[HalfDimensions];
	alignas(CacheLineSize) WeightType weights[HalfDimensions * InputDimensions];
#if defined(NNUE_FT_PACKED8)
	u32 sparse8_offsets_[InputDimensions + 1];
	bool sparse8_enabled_ = false;
#endif
#endif

};

} // namespace YaneuraOu::Eval::NNUE
#endif // NNUE_CYF

#if STOCKFISH
template<>
struct std::hash<YaneuraOu::Eval::NNUE::FeatureTransformer> {
    YaneuraOu::usize
    operator()(const YaneuraOu::Eval::NNUE::FeatureTransformer& ft) const noexcept {
        return ft.get_content_hash();
    }
};
#endif

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#if !STOCKFISH
#if defined(NNUE_FT_PACKED8)
#undef NNUE_FT_PACKED8
#endif
#endif

#endif  // #ifndef NNUE_FEATURE_TRANSFORMER_H_INCLUDED
