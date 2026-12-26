#include "movepick.h"

#include <cassert>
#include <cstring>  // IWYU pragma: keep
#include <limits>
#include <utility>

#if defined(USE_AVX2)
    #include <immintrin.h>
#endif

#include "bitboard.h"
#include "misc.h"
#include "position.h"

#if !STOCKFISH
#include "evaluate.h"
#endif

namespace YaneuraOu {
#if !STOCKFISH
using Eval::PieceValue;
#endif

// 指し手生成・返却の段階。headerの前方宣言と同じYaneuraOu名前空間で定義する。
enum Stages : i8 {
    TT,
    INIT_FIRST_STAGE,

    GOOD_CAPTURE,
    GOOD_QUIET,
    BAD_MOVES,

    QSEARCH,

    EVASION,

    PROBCUT,
};

/*
状態遷移（有効なTT手がなければINIT_FIRST_STAGEから開始する）。

    通常探索: TT → INIT_FIRST_STAGE → GOOD_CAPTURE → GOOD_QUIET → BAD_MOVES
    静止探索: TT → INIT_FIRST_STAGE → QSEARCH
    王手中  : TT → INIT_FIRST_STAGE → EVASION
    ProbCut : TT → INIT_FIRST_STAGE → PROBCUT

    first_stageはGOOD_CAPTURE / QSEARCH / EVASION / PROBCUTのいずれか。
    INIT_FIRST_STAGEでは王手回避手または捕獲手を生成・採点・全数ソートする。
    GOOD_CAPTUREの終了後、quietを生成して部分ソートし、GOOD_QUIETで良い手を返す。
    BAD_MOVESでは悪い捕獲手、悪いquietの順に返す。
    skip_quiet_moves()は通常探索のquiet生成・返却を省略し、生成済みの悪いquietも除外する。
    TT手と王手回避手はこの指定にかかわらず返す。
    静止探索の生成対象は捕獲手のみ。ただし、先行するTT手には捕獲の制約がない。
    王手中は捕獲手以外の王手回避手も生成する。

    将棋ではBAD_CAPTUREをquietの前にした方がよいという従来説を覆した実験:
     r300, 2585 - 62 - 2993(46.34% R - 25.46)[2016/08/19]
    b1000, 1051 - 43 - 1256(45.56% R - 30.95)[2016/08/19]
*/

namespace {

#ifdef USE_AVX512
// Sorts up to 16 moves.
// 最大16手をソートする。
struct MoveSorter {
    static constexpr int MAX_ELEMENTS = 16;

    // Set the uninitialized move values to INT_MIN, so that they sort less than any other move
    // 未使用レーンのスコアをINT_MINにして、実際の指し手より後ろに並ぶようにする。
    __m512i sortedValues = _mm512_set1_epi32(std::numeric_limits<int>::min());
    __m512i sortedMoves  = _mm512_setzero_si512();

    void insert(const ExtMove& m) {
#if STOCKFISH
        const __m512i move  = _mm512_set1_epi32(m.raw());
#else
        // 指し手の上位16bitにある駒情報も保持する。
        const __m512i move  = _mm512_set1_epi32(m.to_u32());
#endif
        const __m512i value = _mm512_set1_epi32(m.value);

        assert(m.value > std::numeric_limits<int>::min());
        const u16 below = _mm512_cmplt_epi32_mask(sortedValues, value);

        // min picks the new score at the insertion point and the previous lane's score after it.
        // 挿入位置には新しいスコア、それ以降には直前のレーンのスコアを置く。
        const __m512i predecessors = _mm512_alignr_epi32(sortedValues, value, 15);
        sortedValues = _mm512_mask_min_epi32(sortedValues, below, value, predecessors);
        sortedMoves  = _mm512_mask_expand_epi32(move, _kadd_mask16(below, -1), sortedMoves);
    }

    void write_sorted(ExtMove* moves, isize count) const {
        static_assert(sizeof(ExtMove) == 8);
        assert(count <= MAX_ELEMENTS);

        // Because values and moves are stored separately, we need to reassemble the ExtMoves
        // スコアと指し手を別々に保持しているため、書き戻す際にExtMoveへ組み直す。
        auto write = [&](int offset, const __m512i indices) {
            const isize storeCount = count - offset;

            if (storeCount > 0)
            {
                const __m512i extMoves =
                  _mm512_permutex2var_epi32(sortedMoves, indices, sortedValues);
                _mm512_mask_storeu_epi64(moves + offset, (1 << storeCount) - 1, extMoves);
            }
        };

        write(0, _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23));
        write(8, _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31));
    }
};
#elif defined(__GNUC__) && (defined(USE_SSE2) || defined(USE_NEON))
struct MoveSorter {
    static constexpr int MAX_ELEMENTS = 32;

    #ifdef USE_AVX2
    typedef int Vec __attribute__((vector_size(32)));
    #else
    typedef int Vec __attribute__((vector_size(16)));
    #endif
    static constexpr int LANES = sizeof(Vec) / sizeof(int);

    int     values[MAX_ELEMENTS];
    ExtMove moves[MAX_ELEMENTS];

    MoveSorter() {
        for (int& v : values)
            v = std::numeric_limits<int>::min();
    }

    template<int N>
    void write_ranked(ExtMove* dst, int n) const {
        constexpr int CHUNKS = N / LANES;
        Vec vals[CHUNKS], index[CHUNKS];
        for (int k = 0; k < CHUNKS; ++k)
        {
            std::memcpy(&vals[k], values + k * LANES, sizeof(Vec));
            for (int l = 0; l < LANES; ++l)
                index[k][l] = k * LANES + l;
        }
        for (int i = 0; i < n; ++i)
        {
            const int v    = values[i];
            int       rank = 0;

            assert(v > std::numeric_limits<int>::min());
    #ifdef USE_AVX2
            // Count one sign bit per comparison, including earlier moves tied with v.
            for (int k = 0; k < CHUNKS; ++k)
            {
                const Vec above = Vec(vals[k] > v + Vec(index[k] < i));
                rank += POPCNT32(_mm256_movemask_ps(reinterpret_cast<__m256>(above)));
            }
    #else
            Vec above = {};
            for (int k = 0; k < CHUNKS; ++k)
                above -= Vec(vals[k] > v + Vec(index[k] < i));

            for (int l = 0; l < LANES; ++l)
                rank += above[l];
    #endif

            dst[rank] = moves[i];
        }
    }

    void write_sorted(ExtMove* dst, isize count) {
        assert(count <= MAX_ELEMENTS);
        if (count < MAX_ELEMENTS)
            values[count] = std::numeric_limits<int>::min();
        if (count <= 8)
            write_ranked<8>(dst, int(count));
        else if (count <= 16)
            write_ranked<16>(dst, int(count));
        else
            write_ranked<32>(dst, int(count));
    }
};
#endif


#ifdef USE_AVX512
// Nagisa 5α の QuietRank を基に、従来と同じ閾値で全候補を選別する。
namespace QuietRank {
// 16手の中で距離Dのレーンを入れ替え、大きい方をマスクの立つ位置へ置く。
template<int D, u16 Mask>
inline __m512i compare(__m512i x) {
    __m512i y;
    if constexpr (D == 1) y = _mm512_shuffle_epi32(x, _MM_PERM_CDAB);
    if constexpr (D == 2) y = _mm512_shuffle_epi32(x, _MM_PERM_BADC);
    if constexpr (D == 4) y = _mm512_shuffle_i32x4(x, x, 0xb1);
    if constexpr (D == 8) y = _mm512_shuffle_i32x4(x, x, 0x4e);
    return _mm512_mask_max_epi32(_mm512_min_epi32(x, y), Mask, x, y);
}

inline __m512i merge(__m512i x) {
    x = compare<8, 0x00ff>(x);
    x = compare<4, 0x0f0f>(x);
    x = compare<2, 0x3333>(x);
    return compare<1, 0x5555>(x);
}

inline __m512i sort16(__m512i x) {
    x = compare<1, 0x9999>(x);
    x = compare<2, 0xc3c3>(x);
    x = compare<1, 0xa5a5>(x);
    x = compare<4, 0xf00f>(x);
    x = compare<2, 0xcc33>(x);
    return merge(compare<1, 0xaa55>(x));
}

inline void network(int* keys, int width) {
    const auto reverse = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    auto flip = [&](auto v) { return _mm512_permutexvar_epi32(reverse, v); };
    auto get = [&](int i) { return _mm512_load_si512(keys + 16 * i); };
    auto put = [&](int i, auto v) { _mm512_store_si512(keys + 16 * i, v); };
    const int count = width / 16;
    for (int i = 0; i < count; ++i) put(i, sort16(get(i)));
    for (int half = 1; half < count; half *= 2) {
        for (int lo = 0; lo < count; lo += half * 2)
            for (int j = 0; j < half; ++j) {
                const int a = lo + j, b = lo + half * 2 - 1 - j;
                const auto x = get(a), y = flip(get(b));
                put(a, _mm512_max_epi32(x, y));
                put(b, flip(_mm512_min_epi32(x, y)));
            }
        for (int stride = half / 2; stride; stride /= 2)
            for (int lo = 0; lo < count; lo += stride * 2)
                for (int a = lo; a < lo + stride; ++a) {
                    const auto x = get(a), y = get(a + stride);
                    put(a, _mm512_max_epi32(x, y));
                    put(a + stride, _mm512_min_epi32(x, y));
                }
        for (int i = 0; i < count; ++i) put(i, merge(get(i)));
    }
}

// 生成順を下位10ビットに保持し、同点の手は生成順のままにする。
// 得点が範囲外なら何も書き換えずに元の方法に戻す。
bool sort(ExtMove* begin, ExtMove* end, int limit) {
    constexpr int Bits = 10, Width = 1 << Bits, Ordinal = Width - 1, Bound = 1 << (31 - Bits);
    static_assert(sizeof(ExtMove) == 8 && MAX_MOVES < Width);
    const auto count = int(end - begin);
    if (count <= 16 || count > MAX_MOVES) return false;
    u64 masks[(MAX_MOVES + 63) / 64]{};
    // x86 の ExtMove は上位32bitが符号付き得点、下位32bitが指し手。
    const auto threshold = _mm512_set1_epi64(u64(u32(limit)) << 32);
    const auto bias = _mm512_set1_epi64(u64(Bound) << 32);
    const auto cap = _mm512_set1_epi64(u64(Bound) << 33);
    auto all = _mm512_setzero_si512();
    for (int i = 0; i < count; i += 8) {
        const auto keep = __mmask8((1u << std::min(8, count - i)) - 1);
        const auto row = _mm512_maskz_loadu_epi64(keep, begin + i);
        all = _mm512_or_si512(all, _mm512_add_epi64(row, bias));
        masks[i / 64] |= u64(_mm512_mask_cmpge_epi64_mask(keep, row, threshold)) << (i % 64);
    }
    // 加算で許容範囲を [0, 2*Bound) に移す。上位ビットが一つでも立てば範囲外。
    if (_mm512_cmpge_epu64_mask(all, cap)) return false;

    int passed = 0;
    for (int i = 0; i < count; i += 64)
        passed += _mm_popcnt_u64(masks[i / 64]);
    // 小さい集合でも、既に調べた閾値と位置を使う。対象外の手を再走査しない。
    if (passed <= MoveSorter::MAX_ELEMENTS) {
        MoveSorter sorter;
        int used = 0;
        for (int base = 0; base < count; base += 64) {
            auto bits = masks[base / 64];
            while (bits) {
                const int i = base + pop_lsb(bits);
                sorter.insert(begin[i]);
                begin[i] = begin[used++];
            }
        }
        sorter.write_sorted(begin, used);
        return true;
    }
    alignas(64) int keys[Width];
    ExtMove selected[MAX_MOVES];
    int used = 0;
    // 除外した手を挿入ソートと同じ順序で末尾に残す。
    for (int base = 0; base < count; base += 64) {
        u64 bits = masks[base / 64];
        while (bits) {
            const int i = base + pop_lsb(bits);
            auto m = begin[i];
            if (i != used) begin[i] = begin[used];
            selected[used] = m;
            keys[used] = int((u32(m.value) << Bits) | u32(Ordinal - used));
            ++used;
        }
    }
    int width = 16;
    while (width < used) width *= 2;
    std::fill(keys + used, keys + width, std::numeric_limits<int>::min());
    network(keys, width);
    for (int i = 0; i < used; ++i)
        begin[i] = selected[Ordinal - (keys[i] & Ordinal)];
    return true;
}
}  // namespace QuietRank
#endif

// Sort moves in descending order up to and including a given limit.
// The order of moves smaller than the limit is left unspecified.
// 指し手のスコアがlimit以上のものを降順に並べる。limit未満の順序は規定しない。
void partial_insertion_sort(ExtMove* begin, ExtMove* end, int limit) {

    if (end - begin <= 1)
        return;

    // With two moves only the second can displace the first. Keep ties stable.
    if (end - begin == 2)
    {
        if (begin[1].value >= limit && begin[0] < begin[1])
            std::swap(begin[0], begin[1]);
        return;
    }

#ifdef USE_AVX512
    if (limit != std::numeric_limits<int>::min() && QuietRank::sort(begin, end, limit))
        return;
#endif

    ExtMove *sortedEnd = begin, *p = begin;

#ifdef USE_AVX512
    MoveSorter sorter;
    for (; p < end; ++p)
        if (p->value >= limit)
        {
            if (sortedEnd - begin >= MoveSorter::MAX_ELEMENTS)  // sorter full
                // ソーターが満杯なら、残りはスカラー処理へ回す。
                break;

            sorter.insert(*p);
            *p = *sortedEnd++;
        }
    sorter.write_sorted(begin, sortedEnd - begin);
    // Use scalar implementation for any remaining elements
    // 残りの要素にはスカラー版の処理を使う。
#elif defined(__GNUC__) && (defined(USE_SSE2) || defined(USE_NEON))
    MoveSorter sorter;
    isize      count = 0;
    // Captures and evasions all qualify, so there is no partition to maintain.
    if (limit == std::numeric_limits<int>::min())
    {
        count = std::min<isize>(end - begin, MoveSorter::MAX_ELEMENTS);
        for (isize i = 0; i < count; ++i)
        {
            sorter.values[i] = begin[i].value;
            sorter.moves[i]  = begin[i];
        }
        p = begin + count;
    }
    else
        for (; p < end && count < MoveSorter::MAX_ELEMENTS; ++p)
        {
            const bool keep = p->value >= limit;

            sorter.values[count] = p->value;
            sorter.moves[count]  = *p;

            *p = p[(begin + count - p) & -isize(keep)];
            count += keep;
        }
    sorter.write_sorted(begin, count);
    sortedEnd = begin + count;
#endif

    for (; p < end; ++p)
        if (p->value >= limit)
        {
            ExtMove tmp = *p, *q;
            *p          = *sortedEnd;
            // ExtMoveのoperator<()はvalueを比較する。
            for (q = sortedEnd++; q != begin && *(q - 1) < tmp; --q)
                *q = *(q - 1);
            *q = tmp;
        }
}

} // namespace

// 指し手オーダリング器

// Constructors of the MovePicker class. As arguments, we pass information
// to decide which class of moves to emit, to help sorting the (presumably)
// good moves first, and how important move ordering is at the current node.
// MovePickerのコンストラクタ。返す指し手の種類、良さそうな手を先に並べるための情報、
// 現在のノードで指し手の順序がどれほど重要かを判断する情報を引数として渡す。

// MovePicker constructor for the main search and for the quiescence search
// 通常探索と静止探索で用いるMovePickerのコンストラクタ。
MovePicker::MovePicker(const Position&              p,
                       Move                         ttm,
                       Depth                        d,
                       const ButterflyHistory*      mh,
                       const LowPlyHistory*         lph,
                       const CapturePieceToHistory* cph,
                       const PieceToHistory**       ch,
                       const SharedHistories*       sh,
                       int                          pl) :
    pos(p),
    mainHistory(mh),
    lowPlyHistory(lph),
    captureHistory(cph),
    continuationHistory(ch),
    sharedHistory(sh),
    ttMove(ttm),
    depth(d),
    ply(pl) {
#if !STOCKFISH
    generate_all_legal_moves = p.generate_all_legal_moves();
#endif
    // 王手中は王手回避、王手なしではdepth > 0なら通常探索、それ以外は静止探索。
    first_stage = pos.checkers() ? EVASION : depth > 0 ? GOOD_CAPTURE : QSEARCH;

#if STOCKFISH
    stage = ttm && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
#else
    // やねうら王では、不成を省略するかどうかの指定もpseudo_legal()に渡す。
    stage = ttm && pos.pseudo_legal(ttm, generate_all_legal_moves) && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
#endif

    // TT手はpseudo_legalとlegalの両方を満たすなら最初に返す。静止探索でも捕獲手には限定しない。
    // TT手が無効なら、対応する指し手生成の段階から開始する。
    // 生成手はselect()で返却直前に合法性を確認する。千日手への対処は探索側で行う。
}

// MovePicker constructor for ProbCut: we generate captures with Static Exchange
// Evaluation (SEE) greater than or equal to the given threshold.
// ProbCut用のコンストラクタ。SEEが指定された閾値以上の捕獲手を返す。
// thresholdは呼び出し元が指定する枝刈りの閾値（probCutBeta - ss->staticEval）。
// ただし、先に返すTT手は捕獲手かつ合法手であることを確認し、SEEでは制限しない。

MovePicker::MovePicker(const Position& p, Move ttm, int th, const CapturePieceToHistory* cph) :
    pos(p),
    captureHistory(cph),
    ttMove(ttm),
    threshold(th) {
#if !STOCKFISH
    generate_all_legal_moves = p.generate_all_legal_moves();
#endif

    // ProbCutから呼び出されているので王手はかかっていないはず。
    ASSERT_LV3(!pos.checkers());

    // PROBCUT段階ではSEEがthreshold以上の手を返す。
    // 先行するTT手については、捕獲と合法性の条件を確認する。
    first_stage = PROBCUT;
#if STOCKFISH
    stage       = ttm && pos.capture_stage(ttm) && pos.legal(ttm) ? TT : INIT_FIRST_STAGE;
#else
    stage = ttm && pos.capture_stage(ttm) && pos.pseudo_legal(ttm, generate_all_legal_moves) && pos.legal(ttm)
              ? TT : INIT_FIRST_STAGE;
#endif
    // TT手にはSEEの閾値を適用しない。生成した捕獲手にはPROBCUT段階で適用する。
}

// Assigns a numerical value to each move in a list, used for sorting.
// Captures are ordered by Most Valuable Victim (MVV), preferring captures
// with a good history. Quiet moves are ordered using the history tables.

// リスト内の各手にソート用の数値を割り当てる。
// 捕獲手は取る駒の価値（MVV）と履歴を用いて採点する。
// quietな手は履歴テーブルなどを用いて採点する。

// QUIETS、EVASIONS、CAPTURESの指し手のオーダリングのためのスコアリング。似た処理なので一本化。
template<GenType Type>
ExtMove* MovePicker::generate_and_score() {

#if STOCKFISH
    static_assert(Type == CAPTURES || Type == QUIETS || Type == EVASIONS, "Wrong type");
#else
    static_assert(Type == CAPTURES || Type == CAPTURES_ALL || Type == QUIETS || Type == QUIETS_ALL
                    || Type == EVASIONS || Type == EVASIONS_ALL,
                  "Wrong type");
#endif

    const Color us = pos.side_to_move();

#if STOCKFISH
    [[maybe_unused]] Bitboard threatByLesser[KING + 1];
    if constexpr (Type == QUIETS)
    {
        threatByLesser[PAWN]   = 0;
        threatByLesser[KNIGHT] = threatByLesser[BISHOP] = pos.threats_by(PAWN);
        threatByLesser[ROOK] =
          pos.threats_by(KNIGHT) | pos.threats_by(BISHOP) | threatByLesser[KNIGHT];
        threatByLesser[QUEEN] = pos.threats_by(ROOK) | threatByLesser[ROOK];
        threatByLesser[KING]  = 0;
    }
#else
    // 指し手の駒より価値の低い敵駒の利きを、駒種ごとにまとめる。
    [[maybe_unused]] Bitboard threatByLesser[PIECE_TYPE_NB];
#endif

    const MoveList<Type> ml(pos);  // move generation
                                  // 指し手を生成する。

#if STOCKFISH
    [[maybe_unused]] const Bitboard threats =
      Type == CAPTURES && ml.size() ? pos.threats_by(ALL_PIECES) : 0;
#else
    [[maybe_unused]] const Bitboard threats =
      (Type == CAPTURES || Type == CAPTURES_ALL) && ml.size() ? pos.threats_by(ALL_PIECES) : Bitboard(ZERO);
    if constexpr (Type == QUIETS || Type == QUIETS_ALL)
        if (ml.size()) {
            // 同じ駒価値は同じ利きの集合を使う。価値順にまとめて和を作り、
            // 全駒種の組合せでbitboardを重複してORしない。
            // 通常の駒価値順を先に並べ、値が変更されている場合だけsortする。
            // 金と成駒4種の駒価値は常に同じものとして扱う。
            ASSERT_LV3(PieceValue[GOLD] == PieceValue[PRO_PAWN]
                       && PieceValue[GOLD] == PieceValue[PRO_LANCE]
                       && PieceValue[GOLD] == PieceValue[PRO_KNIGHT]
                       && PieceValue[GOLD] == PieceValue[PRO_SILVER]);
            std::array<PieceType, 9> order = {
              PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, HORSE, ROOK, DRAGON};
            const auto lessValue = [](PieceType a, PieceType b) { return PieceValue[a] < PieceValue[b]; };
            if (!std::is_sorted(order.begin(), order.end(), lessValue))
                std::sort(order.begin(), order.end(), lessValue);
            const usize count = order.size();
            Bitboard lower(ZERO);
            threatByLesser[KING] = Bitboard(ZERO);
            for (usize first = 0; first < count;) {
                usize last = first + 1;
                while (last < count && PieceValue[order[first]] == PieceValue[order[last]])
                    ++last;
                for (usize i = first; i < last; ++i)
                    threatByLesser[order[i]] = lower;
                for (usize i = first; i < last; ++i)
                    lower |= pos.threats_by(order[i] == GOLD ? GOLDS : order[i]);
                first = last;
            }
            // 金と成駒4種は同じ駒価値なので、低価値の敵駒の利きも同じ。
            threatByLesser[PRO_PAWN] = threatByLesser[PRO_LANCE] =
              threatByLesser[PRO_KNIGHT] = threatByLesser[PRO_SILVER] = threatByLesser[GOLD];
        }
#endif

#if STOCKFISH
    const auto* mainHist = Type != CAPTURES ? &(*mainHistory)[us] : nullptr;
    const auto* pawnHist = Type == QUIETS ? &sharedHistory->pawn_entry(pos) : nullptr;
    const auto* ch0      = Type != CAPTURES ? continuationHistory[0] : nullptr;
    const auto* ch1      = Type == QUIETS ? continuationHistory[1] : nullptr;
    const auto* ch2      = Type == QUIETS ? continuationHistory[2] : nullptr;
    const auto* ch3      = Type == QUIETS ? continuationHistory[3] : nullptr;
    const auto* ch5      = Type == QUIETS ? continuationHistory[5] : nullptr;
    const auto* lph =
      Type == QUIETS && ply < LOW_PLY_HISTORY_SIZE ? &(*lowPlyHistory)[ply] : nullptr;
#else
    constexpr bool captures = Type == CAPTURES || Type == CAPTURES_ALL;
    constexpr bool quiets   = Type == QUIETS || Type == QUIETS_ALL;
    const auto* mainHist = !captures ? &(*mainHistory)[us] : nullptr;
    const auto* pawnHist = quiets ? &sharedHistory->pawn_entry(pos) : nullptr;
    const auto* ch0      = !captures ? continuationHistory[0] : nullptr;
    const auto* ch1      = quiets ? continuationHistory[1] : nullptr;
    const auto* ch2      = quiets ? continuationHistory[2] : nullptr;
    const auto* ch3      = quiets ? continuationHistory[3] : nullptr;
    const auto* ch5      = quiets ? continuationHistory[5] : nullptr;
    const auto* lph = quiets && ply < LOW_PLY_HISTORY_SIZE ? &(*lowPlyHistory)[ply] : nullptr;
#endif

    ExtMove* it = cur;
    for (const Move move : ml)
    {
        ExtMove& m = *it++;
        m          = move;

        const Square    from          = m.from_sq();
        const Square    to            = m.to_sq();
        const Piece     pc            = pos.moved_piece(m);
        const PieceType pt            = type_of(pc);
        const Piece     capturedPiece = pos.piece_on(to);

#if STOCKFISH
        if constexpr (Type == CAPTURES)
#else
        if constexpr (Type == CAPTURES || Type == CAPTURES_ALL)
#endif
            // MVVとcaptureHistoryで採点する。ここではSEEを呼ばない。
            // CAPTURESは捕獲手だけを生成し、駒を取らない歩の成りは含めない。

#if STOCKFISH
            m.value =
              capture_entry(*captureHistory, pos, move, threats) + 7 * PieceValue[capturedPiece];
#else
        {
            // やねうら王ではQ8化する。係数は256倍し、合算後に整数へ戻す。
            const int captureScoreQ8 =
              256 * int((*captureHistory)[pc][to][bool(threats & to)][type_of(capturedPiece)])
              + 1792 * PieceValue[capturedPiece];
            m.value = captureScoreQ8 / 256;
        }
#endif
            // GOOD_CAPTUREでは、このスコアからSEEの閾値（-cur->value / 18）を求める。
            // 駒の価値だけでなくcaptureHistoryも、良い捕獲手と後回しにする捕獲手の分類に影響する。

#if STOCKFISH
        else if constexpr (Type == QUIETS)
#else
        else if constexpr (Type == QUIETS || Type == QUIETS_ALL)
#endif
        {
            // 駒を取らない指し手を履歴で採点する。駒打ちや駒を取らない成りもここに含む。
            // この段階ではevaluate()を呼ばず、以下のスコアで探索順を決める。
            // Use a local accumulator to eliminate redundant stores to m.value
            // ローカル変数へ集計し、m.valueへの冗長な書き込みをなくす。

            // histories
            // 各種の履歴テーブル。

#if STOCKFISH
            int value = 2 * (*mainHist)[m.raw()];
            value += 2 * (*pawnHist)[pc][to];
            value += (*ch0)[pc][to];
            value += (*ch1)[pc][to];
            value += (*ch2)[pc][to];
            value += (*ch3)[pc][to];
            value += (*ch5)[pc][to];
#else
            // やねうら王ではQ8化する。各項を合算してから一度だけ丸める。
            int quietScoreQ8 = 512 * int((*mainHist)[m.raw()]);
            quietScoreQ8 += 512 * int((*pawnHist)[pc][to]);
            quietScoreQ8 += 256 * int((*ch0)[pc][to]);
            quietScoreQ8 += 256 * int((*ch1)[pc][to]);
            quietScoreQ8 += 256 * int((*ch2)[pc][to]);
            quietScoreQ8 += 256 * int((*ch3)[pc][to]);
            quietScoreQ8 += 256 * int((*ch5)[pc][to]);

            // SEEの閾値と王手ボーナス自体の単位は従来どおり。
            quietScoreQ8 += ((pos.check_squares(pt) & to) && pos.see_ge(m, -75)) * 256 * 16384;
            int value = quietScoreQ8 / 256;
#endif
            // これ、効果があるのか検証したほうが良さげ。

#if STOCKFISH
            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.

            // より価値の低い敵駒の利きへ移動する手にはペナルティ、
            // そのような利きから逃れる手にはボーナスを与える。

            int v = 20 * (bool(threatByLesser[pt] & from) - bool(threatByLesser[pt] & to));
            value += PieceValue[pt] * v;
#else
            // 打ち手には移動元がない。成りは移動元の元の駒と移動先の成駒を別々に扱う。
            const bool fromThreatened = !m.is_drop()
                                     && bool(threatByLesser[type_of(pos.piece_on(from))] & from);
            const bool toThreatened = bool(threatByLesser[pt] & to);
            value += PieceValue[pt] * 20 * (int(fromThreatened) - int(toThreatened));
#endif

            // lowPlyHistoryも加算
#if STOCKFISH
            if (lph)
                value += 8 * (*lph)[m.raw()] / (1 + ply);

            // bonus for checks
            // SEEの条件を満たす王手にボーナスを加える。
            if ((pos.check_squares(pt) & to) && pos.see_ge(m, -75))
                value += 16384;
#else
            // やねうら王ではQ8化する。plyによる除算とまとめて整数へ戻す。
            if (lph)
                value += 2048 * int((*lph)[m.raw()]) / (256 * (1 + ply));
#endif

            m.value = value;
        }

        else  // Type == EVASIONS
             // || EVASIONS_ALL
        {
            // 王手回避の指し手をスコアリングする。
            if (pos.capture_stage(m))
                m.value = PieceValue[capturedPiece] + (1 << 28);
            // 捕獲手は(1 << 28)を加えて非捕獲手より優先し、取る駒の価値で並べる。
            // ここではSEEもLVAも用いず、動かす駒の価値や成りの価値は採点に含めない。

            else
                // それ以外の指し手に関してはhistoryの値の順番
                m.value = (*mainHist)[m.raw()] + (*ch0)[pc][to];
        }
    }
    return it;
}

// Returns the next move satisfying a predicate function.
// This never returns the TT move, as it was emitted before.

// 指定された条件を満たす次の手を返す。
// TT手は先に返しているため、ここでは重複して返さない。
// filter()は引数を取らず、必要に応じてcurの指す候補を参照する。

template<typename Pred>
Move MovePicker::select(Pred filter) {

    for (; cur < endCur; ++cur)
#if STOCKFISH
        if (*cur != ttMove && filter())
#else
        // Stockfishは合法手を生成するが、将棋では疑似合法手を生成してから確認する。
        // 一括で合法手を生成するよりも、filter通過後の候補だけを確認する方が低コスト。
        if (*cur != ttMove && filter() && pos.legal(*cur))
#endif
            return *cur++;

    return Move::none();
}

// This is the most important method of the MovePicker class. We emit one
// new legal move on every call until there are no more moves left,
// picking the move with the highest score from a list of generated moves.
// MovePickerの中心となるメソッド。呼び出しごとに合法手を一手返し、
// 指し手が尽きるとMove::none()を返す。各段階の採点と並び順に従って選ぶ。
// 通常探索ではquietを部分ソートするため、全体の厳密なスコア降順とは限らない。
// TT手は最初に返し、それ以降は重複を除外する。
// skipQuietsなら通常探索のquietを省くが、TT手と王手回避手は対象外。
SYSV_ABI Move MovePicker::next_move() {

    constexpr int goodQuietThreshold = -14000;
dispatch:
    switch (stage)
    {

    case TT :
        stage = INIT_FIRST_STAGE;
        return ttMove;

    case INIT_FIRST_STAGE :
        cur = endBadMoves = moves;

        if (first_stage == EVASION)
#if STOCKFISH
            endCur = generate_and_score<EVASIONS>();
#else
            endCur = generate_all_legal_moves ? generate_and_score<EVASIONS_ALL>()
                                             : generate_and_score<EVASIONS>();
#endif
        else
#if STOCKFISH
            endCur = generate_and_score<CAPTURES>();
#else
            endCur = generate_all_legal_moves ? generate_and_score<CAPTURES_ALL>()
                                             : generate_and_score<CAPTURES>();
#endif

        // 捕獲手と王手回避手は、生成後に全数ソートする。
        partial_insertion_sort(cur, endCur, std::numeric_limits<int>::min());

        stage = first_stage;
        goto dispatch;

    case GOOD_CAPTURE :
        if (Move move = select([&]() {
                if (pos.see_ge(*cur, -cur->value / 18))
                    return true;
                *endBadMoves++ = *cur;
                return false;
            }))
            return move;

        endBadCaptures = endBadMoves;

        if (!skipQuiets)
        {
            // initialize quiet moves
            // quietな指し手を生成するための初期化。
            /*
            指し手バッファ（区間はすべて半開区間）。

                [ 悪い捕獲手 | quietを生成する領域                       ]
                moves        endBadCaptures = endBadMoves = cur

            返却済み等の捕獲手の領域を再利用してquietを生成する。
            GOOD_QUIETで条件を満たさなかった手をendBadMovesへ順に詰める。

                [ 悪い捕獲手 | 悪いquiet | 処理済みquiet | 未処理quiet ]
                moves        endBadCaptures             cur          endCur
                                        endBadMoves

            BAD_MOVESでは[moves, endBadMoves)を走査する。
            quietをskipする場合はendBadCapturesまでに縮める。
            */
            cur    = endBadMoves;
#if STOCKFISH
            endCur = generate_and_score<QUIETS>();
#else
            // 駒を取らない成りと駒打ちもQUIETSに含む。
            endCur = generate_all_legal_moves ? generate_and_score<QUIETS_ALL>()
                                             : generate_and_score<QUIETS>();
#endif

            // 深さに応じた閾値で部分ソートする。浅い探索では全数ソートを避ける。
            // goodQuietThresholdとは別の閾値であり、良いquietの全数ソートを保証しない。
            partial_insertion_sort(cur, endCur, -3560 * depth);

            stage = GOOD_QUIET;
            [[fallthrough]];

        case GOOD_QUIET :
            if (Move move = select([&]() {
                    if (cur->value > goodQuietThreshold)
                        return true;
                    *endBadMoves++ = *cur;
                    return false;
                }))
                return move;
        }

        // Prepare the pointers to loop over the bad captures
        // 悪い捕獲手から走査を始め、その後に悪いquietを返すようポインタを設定する。
        cur    = moves;
        endCur = endBadMoves;

        stage = BAD_MOVES;
        [[fallthrough]];

    case BAD_MOVES :
    case QSEARCH :
    case EVASION :
        // TT手はselect()で除外する。王手回避手と静止探索の手は全数ソート済み。
        return select([]() { return true; });

    case PROBCUT :
        return select([&]() { return pos.see_ge(*cur, threshold); });

    default :
#if STOCKFISH
        assert(false);
#else
        ASSERT(false);
#endif
        sf_unreachable();
    }
}

void MovePicker::skip_quiet_moves() {
    skipQuiets = true;
    if (stage == BAD_MOVES || stage == GOOD_QUIET)
        endCur = endBadMoves = endBadCaptures;  // discards current-stage and bad quiet moves
                                                // 現段階の残りのquietと、退避した悪いquietを除外する。
}

} // namespace YaneuraOu
