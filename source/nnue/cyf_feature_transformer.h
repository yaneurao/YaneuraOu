// Feature transformer for the CYF shogi SFNN editions.
#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <type_traits>
#include <vector>

#include "../attacks.h"
#include "../position.h"
#include "features/half_ka_hm2.h"
#include "features/index_list.h"
#include "nnue_accumulator.h"
#include "nnue_architecture.h"
#include "nnue_common.h"
#include "sfnn2_feature_transform.h"
#include "simd.h"

namespace YaneuraOu::Eval::NNUE {

class FeatureTransformer {
#if defined(NNUE_SFNN2)
    using PieceWeight = i8;
#else
    using PieceWeight = i16;
#endif
    using PieceFeatures = Features::HalfKA_hm2<Features::Side::kFriend>;
    static constexpr int PieceRows = PieceFeatures::Dimensions;
#if defined(NNUE_CYF_THREATFULL)
    static constexpr int ThreatRows = 216720;
#else
    static constexpr int ThreatRows = 0;
#endif
#if defined(NNUE_CYF_EK)
    static constexpr int EkRows = 1296;
#else
    static constexpr int EkRows = 0;
#endif

   public:
    static constexpr int HalfDimensions = kTransformedFeatureDimensions;
    static constexpr int InputDimensions = PieceRows + ThreatRows + EkRows;
    static constexpr int BufferSize = HalfDimensions;
    static constexpr u32 get_hash_value() { return 0x5f134ab8u; }

#if defined(NNUE_SFNN2) && defined(NNUE_CYF_THREATFULL)
    static constexpr bool CanPackThreat = HalfDimensions >= 1024 && HalfDimensions % 256 == 0;
#else
    static constexpr bool CanPackThreat = false;
#endif
    static constexpr int PackedWidth = 512;

    bool read_parameters(std::istream& in, [[maybe_unused]] int threatWidth = 0) {
        // The Windows release uses -fno-threadsafe-statics. Build the lookup
        // tables on the loader thread before sharing the network with workers.
        if constexpr (ThreatRows) (void)threat_table();
#if defined(NNUE_SFNN2)
        read_little_endian(in, biases, HalfDimensions);
        in.read(reinterpret_cast<char*>(pieceWeights), sizeof(pieceWeights));
        // SFNN2's file format uses symmetric quantization ranges.
        if (!in) return false;
        if (std::find(std::begin(biases), std::end(biases), std::numeric_limits<i16>::min()) != std::end(biases)
            || std::find(std::begin(pieceWeights), std::end(pieceWeights), std::numeric_limits<i8>::min()) != std::end(pieceWeights))
            return false;
#else
        read_leb_128(in, biases, HalfDimensions);
        read_leb_128(in, pieceWeights, PieceRows * HalfDimensions);
        if (!in || read_little_endian<u32>(in) != 23) return false;
#endif
#if defined(NNUE_SFNN2) && defined(NNUE_CYF_THREATFULL)
        if constexpr (CanPackThreat) {
            packedThreat = threatWidth == PackedWidth;
            if (packedThreat) {
                // 共有用Networkの固定長レイアウトを維持し、先頭にThreatとEKを詰める。
                constexpr usize used = usize(ThreatRows) * PackedWidth + usize(EkRows) * HalfDimensions;
                in.read(reinterpret_cast<char*>(extraWeights.data()), used);
                if (!in) return false;
                std::fill(extraWeights.begin() + used, extraWeights.end(), 0);
#if defined(USE_AVX2) && !defined(USE_AVX512)
                reorder_threat(extraWeights.data(), usize(ThreatRows) * PackedWidth);
#endif
                return std::find(extraWeights.begin(), extraWeights.begin() + used,
                                 std::numeric_limits<i8>::min()) == extraWeights.begin() + used;
            }
        }
        if (threatWidth) {
            // BulletOu の部分幅は積を取る前の各半分の先頭に対応する。
            // 読み込み時に全幅へ展開し、差分更新と再出力は従来の全幅形式を使う。
            if (threatWidth < 0 || threatWidth >= HalfDimensions || threatWidth % 2) return false;
            const auto half = threatWidth / 2;
            for (int i = 0; i < ThreatRows; ++i) {
                auto* row = extraWeights.data() + usize(i) * HalfDimensions;
                in.read(reinterpret_cast<char*>(row), threatWidth);
                if (!in) return false;
                std::memmove(row + HalfDimensions / 2, row + half, half);
                std::fill(row + half, row + HalfDimensions / 2, 0);
                std::fill(row + HalfDimensions / 2 + half, row + HalfDimensions, 0);
            }
            if constexpr (EkRows)
                in.read(reinterpret_cast<char*>(extraWeights.data() + usize(ThreatRows) * HalfDimensions),
                        usize(EkRows) * HalfDimensions);
        } else
#endif
            in.read(reinterpret_cast<char*>(extraWeights.data()), extraWeights.size());
#if defined(NNUE_SFNN2)
        if (!in || std::find(extraWeights.begin(), extraWeights.end(), std::numeric_limits<i8>::min()) != extraWeights.end())
            return false;
#endif
        return bool(in);
    }
#if defined(NNUE_SFNN2)
    bool write_parameters(std::ostream& out) const {
        write_little_endian(out, biases, HalfDimensions);
        out.write(reinterpret_cast<const char*>(pieceWeights), sizeof(pieceWeights));
        if constexpr (CanPackThreat) {
            if (packedThreat) {
                // 書き出しは従来の全幅形式。各半分の末尾をゼロで補う。
                std::array<i8, HalfDimensions> row{};
                const auto* src = extraWeights.data();
                for (int i = 0; i < ThreatRows; ++i, src += PackedWidth) {
                    std::copy_n(src, PackedWidth / 2, row.data());
                    std::copy_n(src + PackedWidth / 2, PackedWidth / 2, row.data() + HalfDimensions / 2);
#if defined(USE_AVX2) && !defined(USE_AVX512)
                    reorder_threat(row.data(), row.size());
#endif
                    out.write(reinterpret_cast<const char*>(row.data()), row.size());
                }
                out.write(reinterpret_cast<const char*>(src), usize(EkRows) * HalfDimensions);
                return bool(out);
            }
        }
        out.write(reinterpret_cast<const char*>(extraWeights.data()), extraWeights.size());
        return bool(out);
    }
#endif

    void ensure_accumulator(const Position& pos, bool refresh, AccumulatorState* st,
                            AccumulatorCaches& cache) const {
#if defined(NNUE_SFNN2)
        // Threat/EK also need their historical edges and king-point rows;
        // retain the existing complete-state path until those are available.
        if constexpr (ThreatRows == 0 && EkRows == 0) {
            if (refresh) update(pos, st, {}, cache.kings.get());
            else if (!st->computed_accumulation)
                for (Color c : {BLACK, WHITE})
                    if (!st->computed_view[c]) {
                        if (auto* base = piece_view_ancestor(st, c))
                            forward_piece_view(pos, st, base, c);
                        else
                            refresh_piece_view(pos, st, c, cache.kings.get());
                    }
            return;
        }
#endif
        if (refresh || !st->computed_accumulation)
            update(pos, st, refresh ? Ancestor{} : computed_ancestor(st), cache.kings.get());
    }
    bool update_accumulator_if_possible(const Position& pos, AccumulatorState* st,
                                        AccumulatorCaches& cache) const {
#if defined(NNUE_SFNN2)
        if constexpr (ThreatRows == 0 && EkRows == 0) {
            if (st->computed_accumulation) return true;
            AccumulatorState* base[COLOR_NB]{};
            bool needsRefresh = false;
            for (Color c : {BLACK, WHITE})
                if (!st->computed_view[c]) {
                    base[c] = piece_view_ancestor(st, c);
                    needsRefresh |= !base[c];
                }
            // As in the existing path, a calculated ancestor permits a
            // refresh for a perspective whose king moved.
            if (needsRefresh && !computed_ancestor(st).base) return false;
            for (Color c : {BLACK, WHITE})
                if (!st->computed_view[c]) {
                    if (base[c]) forward_piece_view(pos, st, base[c], c);
                    else refresh_piece_view(pos, st, c, cache.kings.get());
                }
            return true;
        }
#endif
        if (!st->computed_accumulation) {
            const auto ancestor = computed_ancestor(st);
            if (!ancestor.base) return false;
            update(pos, st, ancestor, cache.kings.get());
        }
        return true;
    }
    void refresh_accumulator_for_test(const Position& pos, AccumulatorState* st) const {
        update(pos, st, {}, nullptr);
    }
    void transform(const Position& pos, TransformedFeatureType* out, bool refresh,
                   AccumulatorState* st, AccumulatorCaches& cache) const {
        ensure_accumulator(pos, refresh, st, cache);
        for (Color view : {pos.side_to_move(), ~pos.side_to_move()}) {
            const auto* a = st->accumulation[view][0];
            constexpr int divisorShift =
#if defined(NNUE_SFNN2)
              9;
            constexpr int capValue = 255;
#else
              7;
            constexpr int capValue = 127;
#endif
#if defined(USE_AVX512)
            const auto zero = _mm512_setzero_si512(), cap = _mm512_set1_epi16(capValue);
            int j = 0;
            for (; j + 32 <= HalfDimensions / 2; j += 32) {
                const auto x = _mm512_min_epi16(cap, _mm512_max_epi16(zero, load(a + j)));
                const auto y = _mm512_min_epi16(cap, _mm512_max_epi16(zero, load(a + HalfDimensions / 2 + j)));
                const auto v = _mm512_srli_epi16(_mm512_mullo_epi16(x, y), divisorShift);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j), _mm512_cvtepi16_epi8(v));
            }
            for (; j < HalfDimensions / 2; ++j)
                out[j] = std::clamp<int>(a[j], 0, capValue)
                       * std::clamp<int>(a[j + HalfDimensions / 2], 0, capValue) >> divisorShift;
#elif defined(USE_AVX2)
#if !defined(NNUE_SFNN2)
            const auto zero = _mm256_setzero_si256(), cap = _mm256_set1_epi16(capValue);
#endif
            int j = 0;
            for (; j + 32 <= HalfDimensions / 2; j += 32) {
#if defined(NNUE_SFNN2)
                const auto v = sfnn2_transform(a + j, a + HalfDimensions / 2 + j);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j), _mm256_permute4x64_epi64(v, 0xd8));
#else
                auto product = [&](int k) {
                    const auto x = _mm256_min_epi16(cap, _mm256_max_epi16(zero, load(a + k)));
                    const auto y = _mm256_min_epi16(cap, _mm256_max_epi16(zero, load(a + HalfDimensions / 2 + k)));
                    return _mm256_srli_epi16(_mm256_mullo_epi16(x, y), divisorShift);
                };
                const auto v = _mm256_packus_epi16(product(j), product(j + 16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j), _mm256_permute4x64_epi64(v, 0xd8));
#endif
            }
            for (; j < HalfDimensions / 2; ++j)
                out[j] = std::clamp<int>(a[j], 0, capValue)
                       * std::clamp<int>(a[j + HalfDimensions / 2], 0, capValue) >> divisorShift;
#else
            for (int j = 0; j < HalfDimensions / 2; ++j)
                out[j] = std::clamp<int>(a[j], 0, capValue)
                       * std::clamp<int>(a[j + HalfDimensions / 2], 0, capValue) >> divisorShift;
#endif
            out += HalfDimensions / 2;
        }
    }

#if defined(NNUE_SFNN2) && (defined(USE_AVX512) || defined(USE_AVX2))
    // Record nonzero four-byte groups while their transformed values are in registers.
    // compute_score supplies a cache-line-aligned output buffer for the SIMD stores.
    template<usize Width>
    void transform(const Position& pos, TransformedFeatureType* out, bool refresh,
                   AccumulatorState* st, AccumulatorCaches& cache, NNZInfo<Width>& nnz) const {
        ensure_accumulator(pos, refresh, st, cache);
        const Color perspectives[2] = {pos.side_to_move(), ~pos.side_to_move()};
        for (IndexType p = 0; p < 2; ++p)
            transform_perspective(st->accumulation[perspectives[p]][0], out, p, nnz);
    }

   private:
    template<usize Width>
    static void transform_perspective(const i16* accumulation, TransformedFeatureType* output,
                                      IndexType perspective, NNZInfo<Width>& nnz) {
        using SIMD::vec_t;
        constexpr IndexType OutputChunkSize = sizeof(vec_t);
        static_assert(Width == HalfDimensions && HalfDimensions % (4 * OutputChunkSize) == 0);
        constexpr IndexType NumOutputChunks = HalfDimensions / 2 / OutputChunkSize;
        auto cursor = nnz.make_cursor(perspective);
#if defined(USE_AVX2) && !defined(USE_AVX512) && defined(NNUE_CYF_SYMDEDUP) && defined(__clang__)
        // Accumulator は64バイト境界にあり、FT2304の各視点も同じ境界から始まる。
        // Clang 19 が32バイトのロードを16バイトずつに分割するのを防ぐ。
        if constexpr (HalfDimensions == 2304)
            accumulation = static_cast<const i16*>(__builtin_assume_aligned(accumulation, 32));
#endif
        const auto* in0 = accumulation;
        const auto* in1 = accumulation + HalfDimensions / 2;
        auto* out = reinterpret_cast<vec_t*>(output + (HalfDimensions / 2) * perspective);
        for (IndexType j = 0; j < NumOutputChunks; j += 2) {
            vec_t packed[2];
            UNROLLED_FOR (IndexType k = 0; k < 2; ++k) {
                const IndexType i = (j + k) * OutputChunkSize;
                packed[k] = out[j + k] = sfnn2_transform(in0 + i, in1 + i);
            }
            cursor.record2(packed[0], packed[1]);
        }
    }
#endif

   private:
    // Order in the nn.bin, independent of the engine's PieceType numbering.
    static constexpr PieceType classes[] = {PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK, HORSE, DRAGON};
    static int piece_class(Piece pc) {
        switch (type_of(pc)) {
        case PAWN: return 0;
        case LANCE: return 1;
        case KNIGHT: return 2;
        case SILVER: return 3;
        case BISHOP: return 5;
        case ROOK: return 6;
        case HORSE: return 7;
        case DRAGON: return 8;
        default: return 4; // Gold and promoted minors. Kings are excluded by the caller.
        }
    }

    // Stockfish の append_changed_indices_both と同様に駒の組を先後で共有する。
    // 将棋の駒番号は5ビットなので、後手視点では両方の色ビットを反転する。
    static constexpr unsigned PieceCount = PIECE_NB;
    static constexpr unsigned piece_pair(unsigned attacker, unsigned target) {
        static_assert(PIECE_NB == 32);
        return attacker * PieceCount + target;
    }

    // 歩・香・桂・銀・金相当だけは先後で利きが異なる。
    // 角・飛・馬・龍は升の列挙順も同じなので、Stockfishのlut2と同様に共有する。
    static unsigned movement_class(Piece pc) {
        const int ac = piece_class(pc);
        return ac < 5 && color_of(pc) == WHITE ? ac + 9 : ac;
    }

    struct alignas(CacheLineSize) ThreatTable {
        // Fold promoted minors using native piece IDs.
        unsigned base[PieceCount * PieceCount];
        // 歩・香・桂・銀・金相当は、利き先の升番号が利き元から±11以内。
        // from * 22 + to = from * 23 + (to - from) なので、隣の行と重ならない。
        // 角・飛・馬・龍は従来どおり全81升を使う。
        static constexpr unsigned NarrowStride = 22;
        static constexpr unsigned NarrowSize = NarrowStride * (int(SQ_NB) - 1) + int(SQ_NB);
        static constexpr unsigned FullSize = unsigned(SQ_NB) * unsigned(SQ_NB);
        struct Layout {
            u16 start;
            u16 stride;
            unsigned index(Square from, Square to) const {
                return start + stride * int(from) + int(to);
            }
        };
        Layout layout[PieceCount]{};
        static_assert(10 * NarrowSize + 4 * FullSize <= 65536);
        u16 offset[10 * NarrowSize + 4 * FullSize]{};
        Bitboard steps[PIECE_NB][SQ_NB]{};
#if defined(NNUE_CYF_SYMDEDUP)
        // Stockfish FullThreats の lut1 と同じく、駒の組と正規化後の from < to で引く。
        // 将棋では同種でも利きが一方向の場合があるため、逆向きの利きも照合する。
        u16 exclude[PieceCount * PieceCount][2]{};
        // 順方向の利きが通っていれば、逆方向の利きは駒の種類と相対位置だけで決まる。
        // 筋差・段差は各々 -8～8。1筋を17升として差を取り、144を足して0～288に収める。
        u16 reverse[17 * 17]{};
        static int delta(Square from, Square to) {
            static constexpr auto padded = [] {
                std::array<u8, SQ_NB> sq{};
                for (int i = 0; i < SQ_NB; ++i) sq[i] = u8(17 * (i / 9) + i % 9);
                return sq;
            }();
            return 144 + padded[from] - padded[to];
        }
#endif
        ThreatTable() {
            for (Color c : {BLACK, WHITE})
                for (PieceType pt = PAWN; pt <= DRAGON; ++pt) {
                    const Piece pc = make_piece(c, pt);
                    const auto m = movement_class(pc);
                    if (m >= 5 && m < 9)
                        layout[pc] = {u16(10 * NarrowSize + (m - 5) * FullSize), SQ_NB};
                    else
                        layout[pc] = {u16((m < 5 ? m : m - 4) * NarrowSize), NarrowStride};
                    if (has_long_effect(pc)) continue;
                    for (Square sq = SQ_ZERO; sq < SQ_NB; ++sq)
                        steps[pc][sq] = Attacks::attacks_bb(pc, sq, Bitboard(0));
                }
#if defined(NNUE_CYF_SYMDEDUP)
            for (Color c : {BLACK, WHITE})
                for (PieceType pt = PAWN; pt <= DRAGON; ++pt) {
                    if (pt == KING) continue;
                    const Piece target = make_piece(c, pt);
                    const int tc = piece_class(target);
                    const u16 bit = u16(1u << movement_class(target));
                    // 順方向の利きがあるので、逆方向にも途中の遮蔽物はない。
                    for (Square to = SQ_ZERO; to < SQ_NB; ++to) {
                        auto sources = Attacks::attacks_bb(target, to, Bitboard(0));
                        while (sources) reverse[delta(sources.pop_lsb(), to)] |= bit;
                    }
                    for (int a = 0; a < PIECE_NB; ++a) {
                        const int ac = piece_class(Piece(a));
                        exclude[piece_pair(a, target)][0] = ac < tc ? bit : 0;
                        exclude[piece_pair(a, target)][1] = ac <= tc ? bit : 0;
                    }
                }
#endif
            unsigned bases[2][9][2][9];
            unsigned row = 0;
            for (int side = 0; side < 2; ++side)
                for (int ac = 0; ac < 9; ++ac) {
                    const auto pc = make_piece(Color(side), classes[ac]);
                    unsigned count = 0;
                    for (Square from = SQ_ZERO; from < SQ_NB; ++from) {
                        auto targets = Attacks::attacks_bb(pc, from, Bitboard(0));
                        while (targets) {
                            const Square to = targets.pop_lsb();
                            ASSERT_LV3(layout[pc].stride == SQ_NB || std::abs(int(to) - int(from)) <= 11);
                            offset[layout[pc].index(from, to)] = count++;
                        }
                    }
                    for (auto& sideBases : bases[side][ac])
                        for (auto& b : sideBases) {
                            b = row;
                            row += count;
                        }
                }
            assert(row == 216720);
            for (int a = 0; a < PIECE_NB; ++a)
                for (int t = 0; t < PIECE_NB; ++t)
                    base[piece_pair(a, t)] = bases[color_of(Piece(a))][piece_class(Piece(a))]
                                      [color_of(Piece(t))][piece_class(Piece(t))];
        }
    };

    static const ThreatTable& threat_table() {
        static const ThreatTable table;
        return table;
    }

    // A short-range piece has the same geometric attacks in both positions.
    // Store them by native piece number so the hot path is one table lookup.
    static Bitboard attacks(Piece pc, Square from, const Bitboard& occ) {
        return has_long_effect(pc) ? Attacks::attacks_bb(pc, from, occ)
                              : threat_table().steps[pc][from];
    }
    using Context = PieceFeatures::IndexContext;

    static Context context(const Position& pos, Color view) {
        const auto king = pos.square<KING>(view);
        return Context(view == BLACK ? king : Inv(king), view);
    }

    static int points(const Position& pos, Color owner) {
        const auto camp = pos.pieces(owner) & enemy_field(owner);
        const Hand h = pos.hand_of(owner);
        return (camp & ~pos.pieces(KING)).popcount()
             + 4 * (camp & pos.pieces(owner, BISHOP_HORSE, ROOK_DRAGON)).popcount()
             + hand_count(h, PAWN) + hand_count(h, LANCE) + hand_count(h, KNIGHT)
             + hand_count(h, SILVER) + hand_count(h, GOLD)
             + 5 * (hand_count(h, BISHOP) + hand_count(h, ROOK));
    }

    struct Ancestor {
        const AccumulatorState* base = nullptr;
        bool kingMoved[COLOR_NB]{};
    };

    // 探索済みの累積値を探すときに、玉移動で再計算が必要な側も記録する。
    static Ancestor computed_ancestor(const AccumulatorState* st) {
        Ancestor result;
        for (int i = 0; i < 4 && st->previous; ++i) {
            const auto& d = st->dirtyPiece;
            if (d.king_moved()) result.kingMoved[color_of(d.pc)] = true;
            st = st->previous;
            if (st->computed_accumulation) {
                result.base = st;
                break;
            }
        }
        return result;
    }

    // Remaining sources keep their square and class. A changed edge must touch
    // a dirty square or be a ray through one. Removing the blockers gives a
    // superset of incoming sources in both occupancies.
    template<class Before, class Emit>
    static void changed_edges(const Position& pos, Bitboard dirty, Bitboard oldOcc,
                              Before oldPiece, Emit emit) {
        const Bitboard occ = pos.pieces();
        const Bitboard clear = occ & ~dirty;
        Bitboard sources = dirty;
        // Stockfish の update_piece_threats と同様に変更升への短い利きは
        // 逆引きの結果から直接列挙する。変更升の駒と、遮蔽が変わり得る
        // 飛び駒だけは下で着手前後の利き先を比較する。
        const auto sliders = pos.pieces(BISHOP_HORSE, ROOK_DRAGON, LANCE);
        for (auto squares = dirty; squares;) {
            const auto to = squares.pop_lsb();
            const auto incoming = pos.attackers_to(to, clear) & clear;
            sources |= incoming & sliders;
            // 玉はThreatの対象外。遮蔽が変わる飛び駒の処理だけ残す。
            const auto before = oldPiece(to), after = pos.piece_on(to);
            const bool remove = before && type_of(before) != KING;
            const bool add = after && type_of(after) != KING;
            if (!remove && !add) continue;
            auto steps = incoming & ~(sliders | pos.pieces(KING));
            while (steps) {
                const auto from = steps.pop_lsb();
                const Piece pc = pos.piece_on(from);
                if (remove) emit(false, pc, from, before, to);
                if (add) emit(true, pc, from, after, to);
            }
        }
        while (sources) {
            const Square from = sources.pop_lsb();
            const Piece before = oldPiece(from), after = pos.piece_on(from);
            Bitboard removed(0), added(0);
            if (before && type_of(before) != KING) removed = attacks(before, from, oldOcc) & oldOcc;
            if (after && type_of(after) != KING) added = attacks(after, from, occ) & occ;
            if (before == after) {
                const auto stable = removed & added & ~dirty;
                removed ^= stable;
                added ^= stable;
            }
            while (removed) {
                const auto to = removed.pop_lsb();
                const auto target = oldPiece(to);
                if (type_of(target) != KING) emit(false, before, from, target, to);
            }
            while (added) {
                const auto to = added.pop_lsb();
                const auto target = pos.piece_on(to);
                if (type_of(target) != KING) emit(true, after, from, target, to);
            }
        }
    }

    // Separate row types allow the tile kernel to sign-extend only i8 rows.
    // A full refresh has 40 piece slots, eight targets per non-king and two EK rows.
    static constexpr int PieceCapacity = 40 + (CanPackThreat ? 2 : 0);
    template<class T, int Capacity>
    struct Rows {
        const T* data[Capacity];
        unsigned count = 0;
        void push(const T* row, [[maybe_unused]] unsigned width = HalfDimensions) {
            assert(count < Capacity);
#if defined(USE_AVX2) || defined(USE_AVX512)
            // Stockfish omits next-tile prefetch when there are only two tiles.
            // Removing this whole-row prefetch for SFNN2 1024 on c8a reduced
            // bench 1024 1 from 1,305,606 to 1,289,250 NPS (five alternating
            // pairs after warmup; GCC 15.2, AVX512VNNI, 4sb; 2026-12-08).
            // Stockfishは2タイル時に次タイルを先読みしないが、全行先読みを
            // 外した案は上記のc8a計測で約1.25%遅く、現行方式を維持した。
#if defined(USE_AVX512)
            // 1536-wide CYF rows need 12 prefetches instead of 24, and a
            // compact 512-byte Threat row needs 4 instead of 8. Keep the
            // original AVX2 stride, which was faster in the same bench.
            constexpr unsigned stride = CanPackThreat ? 2 * CacheLineSize : CacheLineSize;
#else
            constexpr unsigned stride = CacheLineSize;
#endif
#if defined(USE_AVX512) && defined(USE_VNNI) && defined(NNUE_CYF_SYMDEDUP) && defined(__clang__)
            // FT2304の駒配置行では両半分の先頭256列を先に使う。
            // 各半分の先頭512列だけを先読みし、残りはCPUの連続読み出しに任せる。
            if constexpr (CanPackThreat && HalfDimensions == 2304 && Capacity == PieceCapacity)
            {
                constexpr unsigned half = HalfDimensions / 2;
                for (unsigned start : {0u, half, PackedWidth / 2u, half + PackedWidth / 2u})
                    for (unsigned offset = start; offset < start + PackedWidth / 2; offset += stride)
                        _mm_prefetch(reinterpret_cast<const char*>(row) + offset, _MM_HINT_T0);
            }
            else
#endif
                for (unsigned offset = 0; offset < width * sizeof(T); offset += stride)
                    _mm_prefetch(reinterpret_cast<const char*>(row) + offset, _MM_HINT_T0);
#endif
            data[count++] = row;
        }
    };
    struct RowSet {
        Rows<PieceWeight, PieceCapacity> piece;
        Rows<i8, 38 * 8 + 2> extra;
    };
#if defined(USE_AVX512) && defined(NNUE_CYF_SYMDEDUP)
    static u16 reverse_mask(Square from, Square to) {
        return threat_table().reverse[ThreatTable::delta(from, to)];
    }

    void record_edge(RowSet& set, const Context& ctx, Square from, Square to, unsigned pair) const {
        record_edge(set, ctx, from, to, pair, reverse_mask(from, to));
    }

    sf_always_inline
    void record_edge(RowSet& set, const Context& ctx, Square from, Square to, unsigned pair, u16 reverse) const {
#else
    void record_edge(RowSet& set, const Context& ctx, Square from, Square to, unsigned pair) const {
#endif
        const auto& table = threat_table();
        const auto f = ctx.squares[from], t = ctx.squares[to];
#if defined(NNUE_CYF_SYMDEDUP)
        // 逆方向の利き判定は元の盤面の駒番号と升を使う。
#if !defined(USE_AVX512)
        const auto reverse = table.reverse[ThreatTable::delta(from, to)];
#endif
        if (reverse & table.exclude[pair][f < t]) return;
#endif
        constexpr unsigned swap = piece_pair(PIECE_WHITE, PIECE_WHITE);
        const auto oriented = pair ^ (ctx.perspective == WHITE ? swap : 0);
        const auto row = table.base[oriented] + table.offset[table.layout[oriented / PieceCount].index(f, t)];
        if constexpr (CanPackThreat) {
            if (packedThreat) {
                set.extra.push(extraWeights.data() + usize(row) * PackedWidth, PackedWidth);
                return;
            }
        }
        set.extra.push(extraWeights.data() + usize(row) * HalfDimensions);
    }

    void record(RowSet& set, unsigned row) const {
        // Threatはrecord_edge()で登録する。EKなしのFT2304ではAVX512の駒配置行の判定を省く。
        constexpr bool pieceOnly = Lanes == 32 && CanPackThreat && HalfDimensions == 2304 && !EkRows;
        ASSERT_LV3(!pieceOnly || row < PieceRows);
        if (pieceOnly || row < PieceRows) set.piece.push(pieceWeights + usize(row) * HalfDimensions);
        else {
            row -= PieceRows;
#if defined(NNUE_SFNN2) && defined(NNUE_CYF_THREATFULL)
            if constexpr (CanPackThreat) {
                if (packedThreat) {
                    ASSERT_LV3(row >= ThreatRows);
                    set.piece.push(extraWeights.data() + usize(ThreatRows) * PackedWidth
                                   + usize(row - ThreatRows) * HalfDimensions);
                    return;
                }
            }
#endif
            set.extra.push(extraWeights.data() + usize(row) * HalfDimensions);
        }
    }

#if defined(USE_AVX512)
    using TileVec = __m512i;
    static TileVec load(const i16* p) {
        if constexpr (HalfDimensions % 64 == 0) return _mm512_load_si512(p);
        else return _mm512_loadu_si512(p);
    }
    static TileVec load(const i8* p) {
        if constexpr (HalfDimensions % 64 == 0)
            return _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p)));
        else return _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    }
    static TileVec plus(TileVec a, TileVec b) { return _mm512_add_epi16(a, b); }
    static TileVec minus(TileVec a, TileVec b) { return _mm512_sub_epi16(a, b); }
    static void store(i16* p, TileVec v) {
        if constexpr (HalfDimensions % 64 == 0) _mm512_store_si512(p, v);
        else _mm512_storeu_si512(p, v);
    }
#elif defined(USE_AVX2)
    using TileVec = __m256i;
    static TileVec load(const i16* p) {
        if constexpr (HalfDimensions % 64 == 0) return _mm256_load_si256(reinterpret_cast<const TileVec*>(p));
        else return _mm256_loadu_si256(reinterpret_cast<const TileVec*>(p));
    }
    static TileVec load(const i8* p) {
        if constexpr (HalfDimensions % 64 == 0)
            return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
        else return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    }
    static TileVec plus(TileVec a, TileVec b) { return _mm256_add_epi16(a, b); }
    static TileVec minus(TileVec a, TileVec b) { return _mm256_sub_epi16(a, b); }
    static void store(i16* p, TileVec v) {
        if constexpr (HalfDimensions % 64 == 0) _mm256_store_si256(reinterpret_cast<TileVec*>(p), v);
        else _mm256_storeu_si256(reinterpret_cast<TileVec*>(p), v);
    }
#elif defined(USE_SSE2) && !defined(__wasm__)
    using TileVec = __m128i;
    static TileVec load(const i16* p) {
        if constexpr (HalfDimensions % 64 == 0) return _mm_load_si128(reinterpret_cast<const TileVec*>(p));
        else return _mm_loadu_si128(reinterpret_cast<const TileVec*>(p));
    }
    static TileVec load(const i8* p) {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const TileVec*>(p));
        return _mm_unpacklo_epi8(bytes, _mm_cmpgt_epi8(_mm_setzero_si128(), bytes));
    }
    static TileVec plus(TileVec a, TileVec b) { return _mm_add_epi16(a, b); }
    static TileVec minus(TileVec a, TileVec b) { return _mm_sub_epi16(a, b); }
    static void store(i16* p, TileVec v) {
        if constexpr (HalfDimensions % 64 == 0) _mm_store_si128(reinterpret_cast<TileVec*>(p), v);
        else _mm_storeu_si128(reinterpret_cast<TileVec*>(p), v);
    }
#else
    using TileVec = i16;
    template<class T> static i16 load(const T* p) { return *p; }
    static i16 plus(i16 a, i16 b) { return i16(a + b); }
    static i16 minus(i16 a, i16 b) { return i16(a - b); }
    static void store(i16* p, i16 v) { *p = v; }
#endif
    // Stockfish 2f24354c. Match the accumulator lane type to the 16-bit adds
    // so GCC need not keep two representations of each register alive.
    template<int Count>
    struct Tile {
#if defined(__GNUC__) && defined(USE_SSE2) && !defined(__wasm__)
        typedef u16 Lanes __attribute__((vector_size(sizeof(TileVec))));
        struct Ref {
            Lanes& lanes;
            operator TileVec() const { return TileVec(lanes); }
            void operator=(TileVec v) { lanes = Lanes(v); }
        };
        Lanes inner[Count];
        Ref operator[](int i) { return {inner[i]}; }
#else
        TileVec inner[Count];
        TileVec& operator[](int i) { return inner[i]; }
#endif
    };

    static constexpr int Lanes = sizeof(TileVec) / sizeof(i16);
#if defined(USE_AVX512)
    static constexpr int Regs = HalfDimensions % 512 == 0 ? 16 :
                                HalfDimensions % 256 == 0 ? 8 :
                                HalfDimensions % 128 == 0 ? 4 : 2;
#elif defined(USE_AVX2)
    static constexpr int Regs = HalfDimensions % 128 == 0 ? 8 : 4;
#else
    static constexpr int Regs = 8;
#endif
    template<bool Add, class T, int Capacity, int Count>
#if defined(USE_AVX2) && !defined(USE_AVX512) && defined(NNUE_SFNN2)
    sf_always_inline
#endif
    static void apply(Tile<Count>& tile, unsigned offset, const Rows<T, Capacity>& rows) {
#if defined(USE_SSE2) && !defined(USE_AVX2) && !defined(USE_AVX512) && !defined(__wasm__)
        if constexpr (std::is_same_v<T, i8>) {
            const auto zero = _mm_setzero_si128();
            for (unsigned i = 0; i < rows.count; ++i) {
                const T* row = rows.data[i] + offset;
                for (unsigned r = 0; r < Count; r += 2) {
                    const auto* p = reinterpret_cast<const TileVec*>(row + r * Lanes);
                    const auto bytes = HalfDimensions % 64 == 0 ? _mm_load_si128(p) : _mm_loadu_si128(p);
                    const auto signs = _mm_cmpgt_epi8(zero, bytes);
                    auto lo = _mm_unpacklo_epi8(bytes, signs);
                    auto hi = _mm_unpackhi_epi8(bytes, signs);
                    tile[r] = Add ? plus(tile[r], lo) : minus(tile[r], lo);
                    tile[r + 1] = Add ? plus(tile[r + 1], hi) : minus(tile[r + 1], hi);
                }
            }
            return;
        }
#endif
        for (unsigned i = 0; i < rows.count; ++i) {
            const T* row = rows.data[i] + offset;
            for (unsigned r = 0; r < Count; ++r) {
                auto w = load(row + r * Lanes);
                tile[r] = Add ? plus(tile[r], w) : minus(tile[r], w);
            }
        }
    }

#if defined(USE_AVX2) && !defined(USE_AVX512) && defined(NNUE_SFNN2)
    // AVX2 unpacks within 128-bit lanes. Swap the middle qwords once on
    // load and undo the same permutation on export. EK rows stay canonical.
    static void reorder_threat(i8* data, usize bytes) {
        for (usize i = 0; i < bytes; i += 32) {
            auto* p = reinterpret_cast<TileVec*>(data + i);
            _mm256_storeu_si256(p, _mm256_permute4x64_epi64(_mm256_loadu_si256(p), 0xd8));
        }
    }

    template<bool Add, int Count, int Capacity>
    static sf_always_inline void apply_threat(Tile<Count>& tile, unsigned offset, const Rows<i8, Capacity>& rows) {
        static_assert(Count % 2 == 0);
        // Stockfish's paired widening add. Each pair sums to [-254,254],
        // so maddubs cannot saturate. Sign-extend the odd row separately.
        const auto ones = _mm256_set1_epi8(1);
        const auto zero = _mm256_setzero_si256();
        unsigned i = 0;
        auto update = [&](unsigned r, TileVec lo, TileVec hi) {
            tile[r] = Add ? plus(tile[r], lo) : minus(tile[r], lo);
            tile[r + 1] = Add ? plus(tile[r + 1], hi) : minus(tile[r + 1], hi);
        };
        for (; i + 1 < rows.count; i += 2) {
            const auto* a = reinterpret_cast<const TileVec*>(rows.data[i] + offset);
            const auto* b = reinterpret_cast<const TileVec*>(rows.data[i + 1] + offset);
            UNROLLED_FOR (unsigned r = 0; r < Count; r += 2) {
                const auto x = a[r / 2], y = b[r / 2];
                update(r, _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(x, y)),
                          _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(x, y)));
            }
        }
        if (i < rows.count) {
            const auto* a = reinterpret_cast<const TileVec*>(rows.data[i] + offset);
            UNROLLED_FOR (unsigned r = 0; r < Count; r += 2) {
                const auto x = a[r / 2];
                // FT2304では余った1行もゼロと組にして、2行更新と同じ積和命令で符号拡張する。
                if constexpr (HalfDimensions == 2304)
                    update(r, _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(x, zero)),
                              _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(x, zero)));
                else
                    update(r, _mm256_srai_epi16(_mm256_unpacklo_epi8(zero, x), 8),
                              _mm256_srai_epi16(_mm256_unpackhi_epi8(zero, x), 8));
            }
        }
    }
#endif

    // Threat幅512の圧縮時は、FTの各半分の先頭256列にだけThreatが加わる。残りは駒配置とEKのみ。
    template<int Width, bool WithThreat, int count = Regs, int RowsChanged = 0, bool Packed = false>
    static void accumulate_span(i16* dst, const i16* base, const RowSet& added,
                                const RowSet& removed, unsigned start, unsigned threatStart) {
        static_assert(Width % (count * Lanes) == 0);
        for (unsigned j = 0; j < Width; j += count * Lanes) {
            Tile<count> tile;
            for (unsigned r = 0; r < count; ++r) tile[r] = load(base + start + j + r * Lanes);
            // As in Stockfish, keep the piece count fixed across tiles.
            // Threat rows and larger piece deltas still use the variable-count path.
            if constexpr (RowsChanged) {
                for (unsigned i = 0; i < RowsChanged; ++i) {
                    const auto* sub = removed.piece.data[i] + start + j;
                    const auto* add = added.piece.data[i] + start + j;
                    for (unsigned r = 0; r < count; ++r)
                        tile[r] = plus(minus(tile[r], load(sub + r * Lanes)), load(add + r * Lanes));
                }
            } else {
                apply<false>(tile, start + j, removed.piece);
                apply<true>(tile, start + j, added.piece);
            }
            if constexpr (WithThreat) {
#if defined(USE_AVX2) && !defined(USE_AVX512) && defined(NNUE_SFNN2)
                if constexpr (Packed) {
                    apply_threat<false>(tile, threatStart + j, removed.extra);
                    apply_threat<true>(tile, threatStart + j, added.extra);
                } else
#endif
                {
                    apply<false>(tile, threatStart + j, removed.extra);
                    apply<true>(tile, threatStart + j, added.extra);
                }
            }
            for (unsigned r = 0; r < count; ++r) store(dst + start + j + r * Lanes, tile[r]);
        }
    }

    // In the packed layout EK and piece rows span both halves. Specialize
    // the common row counts once, outside the tile loops.
    template<int RowsChanged = 0>
    static void accumulate_packed(i16* dst, const i16* base, const RowSet& added, const RowSet& removed) {
        constexpr int width = PackedWidth / 2;
        constexpr int tail = HalfDimensions / 2 - width;
        // FT幅が256の倍数なら残りは128列単位。FT2304では各半分に896列が残る。
        // AVX512では896列を14レジスタずつ2回で処理し、差分行の走査を7回から2回に減らす。
        constexpr int tailRegs = Lanes == 32 && tail == 896 ? 14 :
                                 tail % (Regs * Lanes) == 0 ? Regs : 128 / Lanes;
        constexpr int count = std::min(Regs, width / Lanes);
#if defined(USE_AVX512) && defined(NNUE_SFNN2)
        // Keep both Threat spans in registers. Each packed row is consumed
        // in one pass, without fetching its address again for the other half.
        static_assert(!CanPackThreat || width == count * Lanes);
        Tile<2 * count> tile;
        constexpr int half = HalfDimensions / 2;
        for (unsigned r = 0; r < 2 * count; ++r)
            tile[r] = load(base + (r / count) * half + (r % count) * Lanes);
        auto pieces = [&](const auto& rows, bool add) {
            for (unsigned i = 0; i < rows.count; ++i)
                for (unsigned r = 0; r < 2 * count; ++r) {
                    const auto w = load(rows.data[i] + (r / count) * half + (r % count) * Lanes);
                    tile[r] = add ? plus(tile[r], w) : minus(tile[r], w);
                }
        };
        pieces(removed.piece, false);
        pieces(added.piece, true);
        apply<false>(tile, 0, removed.extra);
        apply<true>(tile, 0, added.extra);
        for (unsigned r = 0; r < 2 * count; ++r)
            store(dst + (r / count) * half + (r % count) * Lanes, tile[r]);
#endif
        for (unsigned side = 0; side < 2; ++side) {
            const unsigned start = side * HalfDimensions / 2;
#if !defined(USE_AVX512) || !defined(NNUE_SFNN2)
            accumulate_span<width, true, count, RowsChanged, true>(dst, base, added, removed, start, side * width);
#endif
            const unsigned offset = start + width;
#if (defined(USE_AVX512) || defined(USE_AVX2)) && defined(NNUE_SFNN2)
            if constexpr (RowsChanged)
                accumulate_common<RowsChanged, tail>(dst, base, added, removed, offset);
            else
#endif
                accumulate_span<tail, false, tailRegs>(dst, base, added, removed, offset, 0);
        }
    }

    void accumulate(i16* dst, const i16* parent, const RowSet& added, const RowSet& removed) const {
#if (defined(USE_AVX512) || defined(USE_AVX2)) && defined(NNUE_SFNN2)
        // Common one-move deltas need one row removed/added, or two for a capture.
        // Threat/EK architectures and longer histories keep the general path.
        if constexpr (HalfDimensions == 1024 && ThreatRows == 0 && EkRows == 0) {
            if (parent && !added.extra.count && !removed.extra.count) {
                if (added.piece.count == 1 && removed.piece.count == 1) {
                    accumulate_common<1>(dst, parent, added, removed);
                    return;
                }
                if (added.piece.count == 2 && removed.piece.count == 2) {
                    accumulate_common<2>(dst, parent, added, removed);
                    return;
                }
            }
        }
#endif
        const auto* base = parent ? parent : biases;
        if constexpr (CanPackThreat) {
            if (packedThreat) {
#if defined(USE_AVX512)
                // Threat に差分がないときは駒配置だけを連続して更新できる。
                if (!added.extra.count && !removed.extra.count && added.piece.count == removed.piece.count) {
                    if (added.piece.count == 1) {
                        accumulate_common<1>(dst, base, added, removed);
                        return;
                    }
                    if (added.piece.count == 2) {
                        accumulate_common<2>(dst, base, added, removed);
                        return;
                    }
                }
#endif
#if (defined(USE_AVX512) || defined(USE_AVX2)) && defined(NNUE_SFNN2)
                if (added.piece.count == 1 && removed.piece.count == 1)
                    accumulate_packed<1>(dst, base, added, removed);
                else if (added.piece.count == 2 && removed.piece.count == 2)
                    accumulate_packed<2>(dst, base, added, removed);
#if defined(USE_AVX512) && defined(USE_VNNI) && defined(NNUE_CYF_SYMDEDUP)
                // FT2304では差分3行が累積更新の約1割を占める。AVX2では汎用処理が速かった。
                else if (HalfDimensions == 2304 && added.piece.count == 3 && removed.piece.count == 3)
                    accumulate_packed<3>(dst, base, added, removed);
#endif
                else
#endif
                    accumulate_packed(dst, base, added, removed);
                return;
            }
        }
        constexpr int tiled = HalfDimensions / (Regs * Lanes) * (Regs * Lanes);
        accumulate_span<tiled, true>(dst, base, added, removed, 0, 0);
        for (unsigned j = tiled; j < HalfDimensions; ++j) {
            u16 value = u16(base[j]);
            for (unsigned i = 0; i < removed.piece.count; ++i) value -= removed.piece.data[i][j];
            for (unsigned i = 0; i < added.piece.count; ++i) value += added.piece.data[i][j];
            for (unsigned i = 0; i < removed.extra.count; ++i) value -= removed.extra.data[i][j];
            for (unsigned i = 0; i < added.extra.count; ++i) value += added.extra.data[i][j];
            std::memcpy(dst + j, &value, sizeof(value));
        }
    }

#if (defined(USE_AVX512) || defined(USE_AVX2)) && defined(NNUE_SFNN2)
    template<int Count, int Width = HalfDimensions>
    static void accumulate_common(i16* dst, const i16* parent,
                                  const RowSet& added, const RowSet& removed, unsigned start = 0) {
        static_assert(Count >= 1 && Count <= 3);
        const i8* a0 = added.piece.data[0];
        const i8* r0 = removed.piece.data[0];
#if defined(USE_AVX512)
        // 2行以上の差分では2行目の重みのアドレスもループ外で取得する。
        const i8* a1 = Count >= 2 ? added.piece.data[1] : nullptr;
        const i8* r1 = Count >= 2 ? removed.piece.data[1] : nullptr;
#endif
        // Processing four vectors as a Stockfish-style tile averaged 1,309,518
        // NPS versus 1,315,340 here on c8a (bench 1024 1, AVX512VNNI,
        // GCC 15.2, 4sb 1024-16-32; five alternating pairs, 2026-12-08).
        // Speeds drifted during the run, so no improvement was established.
        // 4ベクトルをまとめる案はc8aの計測で改善を確認できず、現行を維持。
        for (unsigned i = start; i < start + Width; i += Lanes) {
            auto v = plus(minus(load(parent + i), load(r0 + i)), load(a0 + i));
            if constexpr (Count >= 2)
#if defined(USE_AVX512)
                v = plus(minus(v, load(r1 + i)), load(a1 + i));
#else
                v = plus(minus(v, load(removed.piece.data[1] + i)),
                         load(added.piece.data[1] + i));
#endif
            if constexpr (Count >= 3)
                v = plus(minus(v, load(removed.piece.data[2] + i)), load(added.piece.data[2] + i));
            store(dst + i, v);
        }
    }
#endif

#if defined(NNUE_SFNN2)
    static void mark_piece_view(AccumulatorState* state, Color c) {
        state->computed_view[c] = true;
        state->computed_accumulation = state->computed_view[BLACK] && state->computed_view[WHITE];
    }

    // A king move changes this perspective's feature mapping; earlier frames
    // are not usable even if the king later returns to the same square.
    static AccumulatorState* piece_view_ancestor(AccumulatorState* state, Color c) {
        while (state->previous) {
            const auto& d = state->dirtyPiece;
            if (d.king_moved() && color_of(d.pc) == c) return nullptr;
            state = state->previous;
            if (state->computed_view[c]) return state;
        }
        return nullptr;
    }

    void piece_delta(const Eval::DirtyPiece& d, const Context& ctx,
                     RowSet& added, RowSet& removed) const {
        if (!d.count()) return;
        const auto mover = color_of(d.pc);
        record(removed, d.from == SQ_NONE ? ctx.hand(mover, raw_type_of(d.pc), d.handSlot)
                                         : ctx.board(d.pc, d.from));
        record(added, ctx.board(d.after, d.to));
        if (d.captured) {
            record(removed, ctx.board(d.captured, d.to));
            record(added, ctx.hand(mover, raw_type_of(d.captured), d.handSlot));
        }
    }

    void forward_piece_view(const Position& pos, AccumulatorState* state,
                            AccumulatorState* base, Color c) const {
        AccumulatorState* path[MAX_PLY + 1];
        unsigned count = 0;
        for (auto* frame = state; frame != base; frame = frame->previous) {
            assert(count < MAX_PLY + 1);
            path[count++] = frame;
        }
        const auto ctx = context(pos, c);
        while (count) {
            auto* frame = path[--count];
            RowSet added, removed;
            piece_delta(frame->dirtyPiece, ctx, added, removed);
            accumulate(frame->accumulation[c][0], frame->previous->accumulation[c][0], added, removed);
            mark_piece_view(frame, c);
        }
    }

    void refresh_piece_view(const Position& pos, AccumulatorState* state, Color c,
                            AccumulatorCaches::KingEntries* kings) const {
        const auto ctx = context(pos, c);
        Bitboard dirty(0);
        bool hit = false;
        AccumulatorCaches::KingEntry* entry = nullptr;
        if (kings) entry = select_entry(pos, (*kings)[c][pos.square<KING>(c)], dirty, hit);
        RowSet added, removed;
        if (hit)
            from_king_entry(pos, ctx, *entry, dirty, added, removed);
        else {
            Features::IndexList pieces;
            PieceFeatures::append_active_indices(pos, c, &pieces);
            for (auto row : pieces) record(added, row);
        }
        auto* dst = state->accumulation[c][0];
        accumulate(dst, hit ? entry->sum : nullptr, added, removed);
        if (entry) {
            std::copy_n(dst, HalfDimensions, entry->sum);
            entry->board = pos.piece_array();
            entry->occupied = pos.pieces();
            for (Color owner : {BLACK, WHITE}) entry->hands[owner] = pos.hand_of(owner);
            entry->valid = true;
        }
        mark_piece_view(state, c);

        // After a refresh, reconstruct earlier states until this king moved.
        for (auto* child = state; child->previous; child = child->previous) {
            const auto& d = child->dirtyPiece;
            if (d.king_moved() && color_of(d.pc) == c) break;
            auto* parent = child->previous;
            if (parent->computed_view[c]) break;
            RowSet forwardAdded, forwardRemoved;
            piece_delta(d, ctx, forwardAdded, forwardRemoved);
            accumulate(parent->accumulation[c][0], child->accumulation[c][0],
                       forwardRemoved, forwardAdded);
            mark_piece_view(parent, c);
        }
    }
#endif

    // A repeated king destination often differs by just a few board squares.
    // Reuse the previous complete sum for that square, including Threat and EK.
    static Bitboard changed_squares(const Position& pos, const AccumulatorCaches::KingEntry& e) {
#if defined(USE_AVX2) || defined(USE_AVX512)
        static_assert(sizeof(Piece) == 1 && SQ_NB == 81);
        const auto* now = pos.piece_array().data();
        const auto* old = e.board.data();
#if defined(USE_AVX512) && defined(__AVX512BW__)
        // Two unaligned loads per board, both entirely within the 81 squares.
        // The high bitboard word starts at square 63, i.e. byte 46 of the second load.
        const auto low = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(now), _mm512_loadu_si512(old));
        const auto high = _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(now + 17), _mm512_loadu_si512(old + 17));
        const Bitboard dirty(low & 0x7fffffffffffffffULL, high >> 46);
#else
        auto different = [&](int offset) -> u32 {
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(now + offset));
            const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(old + offset));
            return ~u32(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)));
        };
        // The two bitboard words start at square 0 and square 63. Overlap the
        // last vector load with the second to keep all reads inside the board.
        const u64 low = different(0) | (u64(different(32) & 0x7fffffff) << 32);
        const Bitboard dirty(low, different(49) >> 14);
#endif
#else
        Bitboard dirty = e.occupied ^ pos.pieces();
        auto common = e.occupied & pos.pieces();
        while (common) {
            auto sq = common.pop_lsb();
            if (e.board[sq] != pos.piece_on(sq)) dirty |= Bitboard(sq);
        }
#endif
        return dirty;
    }

    static AccumulatorCaches::KingEntry* select_entry(const Position& pos, AccumulatorCaches::KingBucket& bucket,
                                                       Bitboard& dirty, bool& hit) {
        int distance = 82;
        unsigned closest = 0;
        for (unsigned i = 0; i < 2; ++i) {
            const auto& e = bucket.entries[i];
            if (!e.valid) continue;
            const auto changed = changed_squares(pos, e);
            const int n = changed.popcount();
            if (n < distance) {
                closest = i;
                distance = n;
                dirty = changed;
                // 同点なら先の候補を使うので、盤面差が0なら次の候補は不要。持ち駒は呼び出し側で照合する。
                if constexpr (Lanes == 32 && CanPackThreat && HalfDimensions == 2304)
                    if (n == 0) break;
            }
        }
        hit = distance <= 14;
        bucket.last = hit ? closest : 1 - bucket.last;
        return &bucket.entries[bucket.last];
    }

    void from_king_entry(const Position& pos, const Context& ctx, const AccumulatorCaches::KingEntry& e,
                         Bitboard dirty, RowSet& added, RowSet& removed) const {
        int change = pos.pieces().popcount() - e.occupied.popcount();
        // Stockfish の append_changed_psq_indices と同様に、変更升を
        // 更新前後の占有升で絞り、空き升に対する駒の有無の判定を省く。
        for (auto squares = dirty & e.occupied; squares;) {
            const auto sq = squares.pop_lsb();
            record(removed, ctx.board(e.board[sq], sq));
        }
        for (auto squares = dirty & pos.pieces(); squares;) {
            const auto sq = squares.pop_lsb();
            record(added, ctx.board(pos.piece_on(sq), sq));
        }
        for (Color c : {BLACK, WHITE}) {
            const Hand hand = pos.hand_of(c);
            if (e.hands[c] == hand) continue;
            for (PieceType pt = PAWN; pt < KING; ++pt) {
                const int n = hand_count(hand, pt), old = hand_count(e.hands[c], pt);
                change += n - old;
                for (int i = old; i < n; ++i) record(added, ctx.hand(c, pt, i));
                for (int i = n; i < old; ++i) record(removed, ctx.hand(c, pt, i));
            }
        }
        // Missing pieces in handicap positions occupy the zero feature.
        for (int i = 0; i < change; ++i) record(removed, ctx.zero());
        for (int i = 0; i < -change; ++i) record(added, ctx.zero());
        if constexpr (ThreatRows)
            changed_edges(pos, dirty, e.occupied, [&](Square sq) { return e.board[sq]; },
                          [&](bool add, Piece pc, Square from, Piece target, Square to) {
#if defined(NNUE_CYF_NEE)
                              if (color_of(pc) != ctx.perspective && color_of(target) != ctx.perspective) return;
#endif
                              record_edge(add ? added : removed, ctx, from, to, piece_pair(pc, target));
                          });
    }

    void update(const Position& pos, AccumulatorState* st, Ancestor ancestor,
                AccumulatorCaches::KingEntries* kings) const {
        const Context ctx[] = {context(pos, BLACK), context(pos, WHITE)};
        const auto* base = ancestor.base;
        const bool reuse[2] = {base && !ancestor.kingMoved[BLACK], base && !ancestor.kingMoved[WHITE]};
        const i16* initial[2]{};
        AccumulatorCaches::KingEntry* entry[2]{};
        RowSet adds[2], removes[2];
        bool exact[2]{};
        int ekBucket[2]{};
        if constexpr (EkRows)
            for (Color c : {BLACK, WHITE}) ekBucket[c] = std::min(7, points(pos, c) / 4);
        // AVX2のFT2304では、複数手を遡るときだけ盤面をコピーしてから着手を戻す。
        // 変更前の利きを列挙する際、参照する升ごとの変更判定を省ける。
#if defined(USE_AVX2) && !defined(USE_AVX512) && defined(NNUE_CYF_SYMDEDUP) && defined(__clang__)
        constexpr bool CopyBoard = CanPackThreat && HalfDimensions == 2304;
#else
        constexpr bool CopyBoard = false;
#endif
        Piece original[CopyBoard ? SQ_NB_PLUS1 : SQ_NB];
        Bitboard dirty(0), occ = pos.pieces();
        // Stockfish の forward_update_incremental_both と同様に、先後で共通の
        // 手順を一度だけたどる。玉が動いた側は下でキャッシュから更新する。
        if (base && (reuse[BLACK] || reuse[WHITE])) {
            if constexpr (CopyBoard)
                if (base != st->previous)
                    std::copy_n(pos.piece_array().data(), SQ_NB_PLUS1, original);
            bool skipTo = false;
            for (auto frame = static_cast<const AccumulatorState*>(st); frame != base; frame = frame->previous) {
                const auto& d = frame->dirtyPiece;
                if (!d.count()) continue;
                // 複数手をまとめる場合、同じ走査でThreat用の変更前の盤面も復元する。
                if constexpr (ThreatRows) {
                    if (base != st->previous) {
                        original[d.to] = d.captured;
                        dirty |= Bitboard(d.to);
                        if (!d.captured) occ ^= Bitboard(d.to);
                        if (d.from != SQ_NONE) {
                            original[d.from] = d.pc;
                            dirty |= Bitboard(d.from);
                            occ |= Bitboard(d.from);
                        }
                    }
                }
                // 直前に移動した駒を取り返す場合は中間局面の加減算を相殺する。
                bool skipCapture = false;
#if defined(USE_AVX512)
                if constexpr (CanPackThreat)
                    skipCapture = d.captured && frame->previous != base && frame->previous->dirtyPiece.to == d.to;
#endif
                const auto mover = color_of(d.pc);
                for (Color c : {BLACK, WHITE}) {
                    if (!reuse[c]) continue;
                    const auto& x = ctx[c];
                    record(removes[c], d.from == SQ_NONE ? x.hand(mover, raw_type_of(d.pc), d.handSlot)
                                                         : x.board(d.pc, d.from));
                    if (!skipTo) record(adds[c], x.board(d.after, d.to));
                    if (d.captured) {
                        if (!skipCapture) record(removes[c], x.board(d.captured, d.to));
                        record(adds[c], x.hand(mover, raw_type_of(d.captured), d.handSlot));
                    }
                }
                skipTo = skipCapture;
            }
        }
        for (Color c : {BLACK, WHITE}) {
            Bitboard cacheDirty(0);
            bool hit = false;
            if (kings && !reuse[c])
                entry[c] = select_entry(pos, (*kings)[c][pos.square<KING>(c)], cacheDirty, hit);
            if (reuse[c]) {
                initial[c] = base->accumulation[c][0];
            } else if (hit) {
                exact[c] = !cacheDirty && entry[c]->hands[BLACK] == pos.hand_of(BLACK)
                                   && entry[c]->hands[WHITE] == pos.hand_of(WHITE);
                if (!exact[c])
                    from_king_entry(pos, ctx[c], *entry[c], cacheDirty, adds[c], removes[c]);
                initial[c] = entry[c]->sum;
            } else {
                Features::IndexList pieces;
                PieceFeatures::append_active_indices(pos, c, &pieces);
                for (auto row : pieces) record(adds[c], row);
                if constexpr (ThreatRows) {
                    const auto nonKings = pos.pieces() ^ pos.pieces(KING);
                    auto sources = nonKings;
                    while (sources) {
                        const Square from = sources.pop_lsb();
                        const Piece pc = pos.piece_on(from);
                        auto targets = attacks(pc, from, pos.pieces()) & nonKings;
#if defined(NNUE_CYF_NEE)
                        if (color_of(pc) != c) targets &= pos.pieces(c);
#endif
                        while (targets) {
                            const Square to = targets.pop_lsb();
                            record_edge(adds[c], ctx[c], from, to, piece_pair(pc, pos.piece_on(to)));
                        }
                    }
                }
            }
            if constexpr (EkRows)
                for (Color owner : {BLACK, WHITE}) {
                    const auto row = PieceRows + ThreatRows + ((owner != c) * 8 + ekBucket[owner]) * 81
                                   + unsigned(ctx[c].squares[pos.square<KING>(owner)]);
                    st->ekRows[c][owner] = row;
                    if (initial[c]) {
                        const auto old = reuse[c] ? base->ekRows[c][owner] : entry[c]->ek[owner];
                        if (old == row) continue;
                        record(removes[c], old);
                    }
                    record(adds[c], row);
                }
        }
        if constexpr (ThreatRows) {
            if (base && (reuse[0] || reuse[1])) {
                auto emit = [&](bool added, Piece pc, Square from, Piece target, Square to) {
                    const auto pair = piece_pair(pc, target);
#if defined(USE_AVX512) && defined(NNUE_CYF_SYMDEDUP)
                    // 逆向きの利きは先後で共通。同種の駒を除外する升の順序は視点ごとに判定する。
                    const auto reverse = reverse_mask(from, to);
#endif
                    for (Color c : {BLACK, WHITE}) {
                        if (!reuse[c]) continue;
#if defined(NNUE_CYF_NEE)
                        if (color_of(pc) != c && color_of(target) != c) continue;
#endif
#if defined(USE_AVX512) && defined(NNUE_CYF_SYMDEDUP)
                        record_edge(added ? adds[c] : removes[c], ctx[c], from, to, pair, reverse);
#else
                        record_edge(added ? adds[c] : removes[c], ctx[c], from, to, pair);
#endif
                    }
                };
                if (base == st->previous) {
                    const auto& d = st->dirtyPiece;
                    if (d.count()) {
                        dirty = Bitboard(d.to);
                        if (!d.captured) occ ^= Bitboard(d.to);
                        if (d.from != SQ_NONE) {
                            dirty |= Bitboard(d.from);
                            occ |= Bitboard(d.from);
                        }
                        changed_edges(pos, dirty, occ, [&](Square sq) {
                            return sq == d.to ? d.captured : sq == d.from ? d.pc : pos.piece_on(sq);
                        }, emit);
                    }
                } else {
                    // 複数手の途中だけ駒があった升は、更新前後のどちらでも空なので除外する。
                    if constexpr (CopyBoard) dirty &= occ | pos.pieces();
                    changed_edges(pos, dirty, occ, [&](Square sq) {
                        return CopyBoard || dirty.test(sq) ? original[sq] : pos.piece_on(sq);
                    }, emit);
                }
            }
        }
        for (Color c : {BLACK, WHITE}) {
            auto* dst = st->accumulation[c][0];
            if (exact[c]) {
                std::copy_n(initial[c], HalfDimensions, dst);
                continue;
            }
            accumulate(dst, initial[c], adds[c], removes[c]);
            if (entry[c]) {
                // Keep the closest snapshot for siblings, replacing the other
                // slot only after applying the delta from the selected entry.
                auto& bucket = (*kings)[c][pos.square<KING>(c)];
                if (initial[c]) bucket.last ^= 1;
                auto* e = &bucket.entries[bucket.last];
                std::copy_n(dst, HalfDimensions, e->sum);
                e->board = pos.piece_array();
                e->occupied = pos.pieces();
                for (Color owner : {BLACK, WHITE}) {
                    e->hands[owner] = pos.hand_of(owner);
                    if constexpr (EkRows) e->ek[owner] = st->ekRows[c][owner];
                }
                e->valid = true;
            }
        }
#if defined(NNUE_SFNN2)
        st->computed_view[BLACK] = st->computed_view[WHITE] = true;
#endif
        st->computed_accumulation = true;
    }

#if defined(NNUE_SFNN2) && defined(NNUE_CYF_THREATFULL)
    bool packedThreat = false;
#else
    static constexpr bool packedThreat = false;
#endif
    alignas(CacheLineSize) i16 biases[HalfDimensions];
    alignas(CacheLineSize) PieceWeight pieceWeights[PieceRows * HalfDimensions];
    alignas(CacheLineSize) std::array<i8, (ThreatRows + EkRows) * HalfDimensions> extraWeights;
};
} // namespace YaneuraOu::Eval::NNUE
