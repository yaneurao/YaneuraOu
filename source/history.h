#ifndef HISTORY_H_INCLUDED
#define HISTORY_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>  // IWYU pragma: keep
// 📝 IWYU pragmaとは、Include What You Use（IWYU） というincludeを整理してくれるツールに対する指示コメント。
//     keepというのは人間の判断で必要(暗黙的に使っている)ので消すなという意味。

#include "memory.h"
#include "misc.h"
#include "position.h"

namespace YaneuraOu {

// -----------------------
//		history
// -----------------------

// 歩の陣形に対するhistoryのサイズ
constexpr int PAWN_HISTORY_BASE_SIZE   = 8192;  // has to be a power of 2
                                                // 2の冪である必要がある。
constexpr int UINT_16_HISTORY_SIZE     = std::numeric_limits<u16>::max() + 1;
// correction historyのサイズ
constexpr int CORRHIST_BASE_SIZE       = 2 * UINT_16_HISTORY_SIZE;
constexpr int CORRECTION_HISTORY_LIMIT = 1024;
constexpr int LOW_PLY_HISTORY_SIZE     = 5;

static_assert((PAWN_HISTORY_BASE_SIZE & (PAWN_HISTORY_BASE_SIZE - 1)) == 0,
              "PAWN_HISTORY_BASE_SIZE has to be a power of 2");

static_assert((CORRHIST_BASE_SIZE & (CORRHIST_BASE_SIZE - 1)) == 0,
              "CORRHIST_BASE_SIZE has to be a power of 2");

// StatsEntry is the container of various numerical statistics. We use a class
// instead of a naked value to directly call history update operator<<() on
// the entry. The first template parameter T is the base type of the array,
// and the second template parameter D limits the range of updates in [-D, D]
// when we update values with the << operator

// StatsEntry は各種数値統計のコンテナです。
// 生の値ではなくクラスを使うことで、エントリに対して直接 << 演算子で履歴を更新できます。
// 最初のテンプレートパラメータ T は配列の基本型を表し、
// 2 番目のテンプレートパラメータ D は << 演算子による更新時の範囲を [-D, D] に制限します。

// T : このEntryの実体
// D : abs(entry) <= Dとなるように制限される。
// Shared : これがtrueなら、スレッド共有用のRelaxedAtomic版になる。
template<typename T, int D, bool Shared = false>
struct StatsEntry {

    static_assert(std::is_integral_v<T> && std::is_signed_v<T>, "Not a signed integer type");
    static_assert(D > 0 && D <= std::numeric_limits<T>::max()
                    && D <= std::numeric_limits<int>::max() / D,
                  "D can lead to overflows");

   private:
    // 共有しない場合はT、共有する場合はRelaxedAtomic<T>。
    std::conditional_t<Shared, RelaxedAtomic<T>, T> entry;

   public:
    void operator=(const T& v) { entry = v; }

    operator T() const { return entry; }

    // このStatsEntry(Statsの1要素)に対して"<<"演算子でbonus値の加算が出来るようにしておく。
    // 値が範囲外にならないように制限してある。
    void operator<<(int bonus) {

        // Make sure that bonus is in range [-D, D]
        // bonusが[-D,D]の範囲に収まるようにする

        int clampedBonus = std::clamp(bonus, -D, D);

        T   val          = *this;
        *this            = val + clampedBonus - val * std::abs(clampedBonus) / D;

#if STOCKFISH
        assert(std::abs(T(*this)) <= D);
#else
        ASSERT_LV3(std::abs(T(*this)) <= D);
#endif

        // Stockfishと同じ、履歴の値を[-D,D]に保つ更新式。
        // b = clampedBonus、v = 更新前の値、a = abs(b) / Dを実数で考える。
        // b != 0のとき、丸めを除く更新後は(1 - a) * v + a * sign(b) * Dとなる。
        // bonusの絶対値に応じた割合で、正なら+D、負なら-Dへ近づける。
        // b == 0なら変化せず、b == Dなら+D、b == -Dなら-Dになる。
        // 更新前の値が[-D,D]なら、整数除算の丸めを含めても更新後は同じ範囲に収まる。

    }
};

enum StatsType {
    NoCaptures,
    Captures
};

template<typename T, int D, usize... Sizes>
using Stats = MultiArray<StatsEntry<T, D>, Sizes...>;

template<typename T, int D, usize... Sizes>
using AtomicStats = MultiArray<StatsEntry<T, D, true>, Sizes...>;

// DynStats is a dynamically sized array of Stats, used for thread-shared histories
// which should scale with the total number of threads. The SizeMultiplier gives
// the per-thread allocation count of T.

// DynStats は Stats の動的サイズ配列で、
// スレッド数に応じてスケールする必要がある、スレッド間で共有される履歴情報のために使われます。
// SizeMultiplier は、スレッド1本あたりに確保される T の個数を表します。

// 📓 Tをs × SizeMultiplier個確保する。sにはスレッド数を2の冪に切り上げた値を渡す。
template<typename T, int SizeMultiplier>
struct DynStats {
    // s : 確保サイズを決めるスレッド数（2の冪に切り上げ済み）
    explicit DynStats(usize s) :
        size(s * SizeMultiplier),
        data(make_unique_large_page<T[]>(size)) {}

    // Sets all values in the range to 0
    // 範囲内のすべての値を0にする。
    // 注: Stockfishの原文は0としているが、実装は指定したvalueでこのスレッドの担当範囲を初期化する。
    // 📓 並列で呼び出すことを想定している。threadIdxはNUMAノード内の番号、
    //    numaTotalは同じノード内のスレッド数。
    void clear_range(int value, usize threadIdx, usize numaTotal) {
        usize start = u64(threadIdx) * size / numaTotal;
        assert(start < size);

        // 最後のスレッドは、末尾まで。さもなくば、次のスレッドの開始点まで。
        usize end = threadIdx + 1 == numaTotal ? size : u64(threadIdx + 1) * size / numaTotal;

        while (start < end)
            data[start++].fill(value);
    }

    // 確保されている配列のサイズ
    usize get_size() const { return size; }

    // 配列の要素へのaccessor
    T&    operator[](usize index) {
        assert(index < size);
        return data[index];
    }
    const T& operator[](usize index) const {
        assert(index < size);
        return data[index];
    }

   private:
    // 確保されている配列のsize
    usize             size;

    // 確保されている配列の実体
    LargePagePtr<T[]> data;
};


// ButterflyHistory records how often quiet moves have been successful or unsuccessful
// during the current search, and is used for reduction and move ordering decisions.
// It uses 2 tables (one for each color) indexed by the move's from and to squares,
// see https://www.chessprogramming.org/Butterfly_Boards

// ButterflyHistory は、現在の探索中に quiet moves がどれくらい成功または失敗したかを記録し、
// reductionや move ordering の判断に使用されます。
// これは 2 つのテーブル（各手番ごとに1つ）を使用し、手の移動元と移動先のマスでインデックス付けします。
// 詳細は https://www.chessprogramming.org/Butterfly_Boards を参照してください。
// やねうら王では、手番とMove::raw()の下位16bitを添字とする。

using ButterflyHistory = Stats<i16, 7183, COLOR_NB, UINT_16_HISTORY_SIZE>;

/*
	 📓 Move::raw()は指し手の下位16bitを返す。
	     bit 0～6は移動先、bit 7～13は移動元または打つ駒の種類、
	     bit 14は駒打ち、bit 15は成りを表す。
	     駒打ちも通常の移動と区別して記録でき、先後は第1添字のColorで区別する。

	     やねうら王V8.60までは添字順を入れ替えるwrapper classを用意していたが、
	     管理が複雑でStockfishとの差分も大きいため、現在は使っていない。
*/

// LowPlyHistory is addressed by ply and move's from and to squares, used
// to improve move ordering near the root

// LowPlyHistoryは探索開始局面からの手数と指し手を添字とし、
// ルート付近での指し手の順序付けに使う。
// やねうら王ではMove::raw()の下位16bitを使うため、移動元・移動先に加え、
// 駒打ちと成りも区別する。

using LowPlyHistory = Stats<i16, 7183, LOW_PLY_HISTORY_SIZE, UINT_16_HISTORY_SIZE>;

#if STOCKFISH
using CaptureHistoryEntry = StatsEntry<i16, 10692>;
#endif

// CapturePieceToHistory is addressed by a move's [piece][to][attacked to][captured piece type]
// 捕獲先への敵の利きの有無ごとに履歴を分ける。
#if STOCKFISH
using CapturePieceToHistory = MultiArray<CaptureHistoryEntry, PIECE_NB, SQUARE_NB, 2, PIECE_TYPE_NB>;
#else
using CapturePieceToHistory = Stats<i16, 10692, PIECE_NB, SQUARE_NB, 2, PIECE_TYPE_NB>;
#endif

#if STOCKFISH
template<typename History>
auto& capture_entry(History& history, const Position& pos, Move m, Bitboard threats) {
    const Square to = m.to_sq();
    return history[pos.moved_piece(m)][to][bool(threats & to)][type_of(pos.piece_on(to))];
}
#endif

// PieceToHistory is like ButterflyHistory but is addressed by a move's [piece][to]
// PieceToHistoryは、ButterflyHistoryに似たものだが、指し手の[piece][to]で示される。

using PieceToHistory = AtomicStats<i16, 30000, PIECE_NB, SQUARE_NB>;

// ContinuationHistory is the combined history of a given pair of moves, usually
// the current one given a previous one. The nested history table is based on
// PieceToHistory instead of ButterflyBoards.

// ContinuationHistoryは、与えられた2つの指し手のhistoryを組み合わせたもので、
// 普通、1手前によって与えられる現在の指し手(によるcombined history)
// このnested history tableは、ButterflyBoardsの代わりに、PieceToHistoryをベースとしている。

using ContinuationHistory = MultiArray<PieceToHistory, PIECE_NB, SQUARE_NB>;

// PawnHistory is addressed by the pawn structure and a move's [piece][to]
// PawnHistoryは、pawn structureと指し手の[piece][to]で示される。
// ※　歩の陣形に対するhistory。

using PawnHistory = DynStats<AtomicStats<i16, 8192, PIECE_NB, SQUARE_NB>, PAWN_HISTORY_BASE_SIZE>;

// Correction histories record differences between the static evaluation of
// positions and their search score. It is used to improve the static evaluation
// used by some search heuristics.
// see https://www.chessprogramming.org/Static_Evaluation_Correction_History

// Correction History(修正履歴)は、局面の静的評価と探索スコアとの差異を記録する。
// これは、一部の探索ヒューリスティックで使用される静的評価を改善するために用いられる。

/*
	📓 UnifiedCorrectionHistoryが保持する補正履歴と、指し手に基づく補正履歴

		Pawn         : 歩の陣形(先後の区別はする)に対するもの
		Minor        : 先後それぞれの盤上の香、桂、銀、金、およびと・成香・成桂・成銀に対するもの。
		NonPawn      : 歩以外の陣形(先後の区別はする)
		PieceTo      : 移動させる駒と移動先に対するもの。
		Continuation : 指し手のペアの組み合わせhistory。
*/

// Correction Historyのひとまとめにしたもの。
// 歩、小駒、先後それぞれの歩以外の駒に対する補正。
template<typename T, int D>
struct CorrectionBundle {
#if STOCKFISH
    StatsEntry<T, D, true> pawn[2];  // Indexed by queen exists
                                    // Queenの有無で添字を分ける。
#else
    // 将棋には、チェスのqueenのような強い駒がないので、これは、将棋では意味はない。
    StatsEntry<T, D, true> pawn;
#endif
    StatsEntry<T, D, true> minor;
    StatsEntry<T, D, true> nonPawnWhite;
    StatsEntry<T, D, true> nonPawnBlack;

    // 各メンバーを同じ値で初期化する。
    void fill(T val) {
#if STOCKFISH
        pawn[0]      = val;
        pawn[1]      = val;
#else
        pawn         = val;
#endif
        minor        = val;
        nonPawnWhite = val;
        nonPawnBlack = val;
    }
};

using UnifiedCorrectionHistory =
  DynStats<CorrectionBundle<i16, CORRECTION_HISTORY_LIMIT>, CORRHIST_BASE_SIZE>;

// PieceToCorrectionHistory is addressed by a move's [piece][to]
// 移動後の駒と移動先による補正。
using PieceToCorrectionHistory = Stats<i16, CORRECTION_HISTORY_LIMIT, PIECE_NB, SQUARE_NB>;

// ContinuationCorrectionHistory is the combined correction history of a given pair of moves
// 指し手の組み合わせによる補正。
using ContinuationCorrectionHistory = MultiArray<PieceToCorrectionHistory, PIECE_NB, SQUARE_NB>;

using TTMoveHistory = StatsEntry<i16, 8192>;

// The continuation histories are shared within a NUMA node and allocated on large pages.
// continuation historyはNUMAノード内で共有し、large pageへ確保する。
struct ContinuationHistoryBlock {
    ContinuationHistory table[2][2];
};


// Set of histories shared between groups of threads. To avoid excessive
// cross-node data transfer, histories are shared only between threads
// on a given NUMA node. The passed size must be a power of two to make
// the indexing more efficient.

// スレッドのグループ間で共有される履歴情報の集合です。
// 過度なノード間データ転送を避けるため、履歴は
// 同一の NUMA ノード上にあるスレッド間でのみ共有されます。
// 渡される size は、インデックス計算をより効率的にするため、
// 2 の冪である必要があります。

struct SharedHistories {
    SharedHistories(usize threadCount) :
        correctionHistory(threadCount),
        continuationHistoryBlock(make_unique_large_page<ContinuationHistoryBlock>()),
        pawnHistory(threadCount) {
        assert((threadCount & (threadCount - 1)) == 0 && threadCount != 0);
        sizeMinus1         = correctionHistory.get_size() - 1;
        pawnHistSizeMinus1 = pawnHistory.get_size() - 1;
    }

    auto& continuationHistory() { return continuationHistoryBlock->table; }

    usize get_size() const { return sizeMinus1 + 1; }

    // 通常の歩履歴はキーの手番bitを除いて歩の配置を参照する。
    // 指し手の駒は別の添字で先後を区別する。
    auto& pawn_entry(const Position& pos) {
        return pawnHistory[pos.pawn_key() >> 1 & pawnHistSizeMinus1];
    }
    const auto& pawn_entry(const Position& pos) const {
        return pawnHistory[pos.pawn_key() >> 1 & pawnHistSizeMinus1];
    }

    // 補正履歴はキーの手番bitを残し、同じ配置でも手番ごとに分ける。
    auto& pawn_correction_entry(const Position& pos) {
        return correctionHistory[pos.pawn_key() & sizeMinus1];
    }
    const auto& pawn_correction_entry(const Position& pos) const {
        return correctionHistory[pos.pawn_key() & sizeMinus1];
    }

    auto& minor_piece_correction_entry(const Position& pos) {
        return correctionHistory[pos.minor_piece_key() & sizeMinus1];
    }
    const auto& minor_piece_correction_entry(const Position& pos) const {
        return correctionHistory[pos.minor_piece_key() & sizeMinus1];
    }

    template<Color c>
    auto& nonpawn_correction_entry(const Position& pos) {
        return correctionHistory[pos.non_pawn_key(c) & sizeMinus1];
    }
    template<Color c>
    const auto& nonpawn_correction_entry(const Position& pos) const {
        return correctionHistory[pos.non_pawn_key(c) & sizeMinus1];
    }

    UnifiedCorrectionHistory               correctionHistory;
    LargePagePtr<ContinuationHistoryBlock> continuationHistoryBlock;
    PawnHistory                            pawnHistory;

   private:
    usize sizeMinus1, pawnHistSizeMinus1;
};


} // namespace YaneuraOu

#endif // #ifndef HISTORY_H_INCLUDED

