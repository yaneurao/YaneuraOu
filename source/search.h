#ifndef SEARCH_H_INCLUDED
#define SEARCH_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <cstring>

#include "config.h"

#if !STOCKFISH
#if defined(YANEURAOU_ENGINE)
#include "evaluate.h"
#endif // defined(YANEURAOU_ENGINE)
#endif
#if defined(YANEURAOU_ENGINE)
#include "history.h"
#endif // defined(YANEURAOU_ENGINE)
#include "misc.h"
#if defined(YANEURAOU_ENGINE)
#include "nnue/nnue_accumulator.h"
#include "numa.h"
#endif // defined(YANEURAOU_ENGINE)
#include "position.h"
#include "score.h"
#if STOCKFISH
#include "syzygy/tbprobe.h"
#endif
#include "timeman.h"
#include "types.h"

namespace YaneuraOu {

// -----------------------
//      探索用の定数
// -----------------------

// Different node types, used as a template parameter
// テンプレートパラメータとして使用される異なるノードタイプ
enum NodeType {
    NonPV,
    PV,
    Root
};

class TranspositionTable;
class ThreadPool;
class OptionsMap;
#if !STOCKFISH
namespace Book { struct BookMoveSelector; }
#endif // !STOCKFISH

#if STOCKFISH
namespace Eval::NNUE {
class Network;
}
#endif

// 探索関係
namespace Search {

#if !STOCKFISH
#if defined(YANEURAOU_ENGINE)
class SearchManager;
// 🌈 やねうら王 探索部の設定
//     エンジンオプションで設定した設定値
struct SearchOptions
{
    SearchOptions();
#if defined(USE_ROOT_DFPN)
    std::shared_ptr<class RootDfpn> rootDfpn;
    void prepare_root_dfpn(const OptionsMap& options, ThreadPool& pool);
#endif

    // この構造体メンバーに対応するエンジンオプションを生やす
    void add_options(OptionsMap& options);

    // この手数で引き分けとなる。256なら256手目を指したあとに引き分け。
    // 📝 options["MaxMovesToDraw"]の設定値。
    int max_moves_to_draw;

    // PVの出力の抑制のために前回出力時間からの間隔を指定できる。単位は[ms]
    // 📝 options["PvInterval"]の設定値。
    // ⚠ 探索中は、こちらの値を使うのではなく、computed_pv_intervalを使う。
    TimePoint pv_interval;

    // 検討モード用のPVを出力するのか
    // 📝 options["ConsiderationMode"]の設定値。
    bool consideration_mode;

    // fail low/highの時にPVを出力するか。
    // 📝 options["OutputFailLHPV"]の設定値。
    bool output_fail_lh_pv;

    // 合法手を生成する時に全合法手を生成するのか(歩の不成など)
    // エンジンオプションのGenerateAllLegalMovesの値がこのフラグに反映される。
    // 📝 options["GenerateAllLegalMoves"]の設定値。
    bool generate_all_legal_moves;

    // 入玉ルール設定
    // 📝 options["EnteringKingRule"]の値。
    EnteringKingRule enteringKingRule;

    // 📌 ここ以降は、SearchManagerで用いるメンバ変数 📌

    // 前回のPV出力した時刻。PVが詰まるのを抑制するためのもの。
    // lastPvInfoTime       : 出力した時のnow()の値。
    // computed_pv_interval : 実際のPVの出力間隔[ms]。
    //                      📝 options["PvInterval"]とoptions["ConsiderationMode"]から決定したもの。
    //                      ⚠ "go infinite"された時や、ConsiderationMode == trueなら、0 が設定される。
    TimePoint lastPvInfoTime;
    TimePoint computed_pv_interval;
};
#endif // defined(YANEURAOU_ENGINE)
struct UpdateContext;
#endif // !STOCKFISH

// -----------------------
//  探索のときに使うPV
// -----------------------

// syzygy_extend_pv() may lead to PVs longer than MAX_PLY
// ルートのPVはテーブルベースによる延長でMAX_PLYを超えることがある。
// やねうら王はテーブルベースを使わないが、同じ可変長のPV用コンテナーを使う。
struct RootPVMoves: public std::vector<Move> {
    RootPVMoves() { reserve(MAX_PLY); }
};

struct PVMoves {
    Move  moves[MAX_PLY + 1];
    usize length = 0;

    Move*       begin() { return moves; }
    const Move* begin() const { return moves; }
    Move*       end() { return moves + length; }
    const Move* end() const { return moves + length; }

    Move&       operator[](usize index) { return moves[index]; }
    const Move& operator[](usize index) const { return moves[index]; }

    bool  empty() const { return length == 0; }
    usize size() const { return length; }

    void clear() { length = 0; }

    void push_back(Move move) {
        assert(length < MAX_PLY + 1);
        moves[length++] = move;
    }

    void resize(usize newSize) {
        assert(newSize <= length);
        length = newSize;
    }

    void update(Move move, const PVMoves* childPv) {
        assert(childPv == nullptr || childPv->size() <= MAX_PLY);
        length = childPv ? childPv->length : 0;

        if (childPv)
            std::memcpy(moves + 1, childPv->moves, length * sizeof(Move));

        moves[0] = move;
        ++length;
    }

    PVMoves& operator=(const RootPVMoves& rhs) {
        length = std::min(rhs.size(), usize(MAX_PLY));
        std::memcpy(moves, rhs.data(), length * sizeof(Move));
        return *this;
    }
};

#if defined(YANEURAOU_ENGINE)
// -----------------------
//  探索のときに使うStack
// -----------------------

// Stack struct keeps track of the information we need to remember from nodes
// shallower and deeper in the tree during the search. Each search thread has
// its own array of Stack objects, indexed by the current ply.

// Stack構造体は、検索中にツリーの浅いノードや深いノードから記憶する必要がある情報を管理します。
// 各検索スレッドは、現在の深さ（ply）に基づいてインデックスされた、独自のStackオブジェクトの配列を持っています。

struct Stack {
    // PVへのポインター。
    PVMoves* pv;

    // この指し手を起点とするcontinuation historyへのポインター。
    // テーブル本体は同じNUMAノードのWorker間で共有する。
    PieceToHistory* continuationHistory;

    // [pc][to]のペアに対する correction history。
    PieceToCorrectionHistory* continuationCorrectionHistory;

#if STOCKFISH
    CaptureHistoryEntry* captureEntry;
#endif

    // rootからの手数。rootならば0。
    int ply;

    // そのスレッドの探索においてこの局面で現在選択されている指し手
    Move currentMove;

    // singular extension判定のときに置換表の指し手をそのnodeで除外して探索したいのでその除外する指し手
    Move excludedMove;

    // このnodeの静的評価値。通常は補正履歴を適用した値で、王手中は2手前の値を引き継ぐ。
    Value staticEval;

    // 一度計算したhistoryの合計値をcacheしておくのに用いる。
    int statScore;

    // このnodeで、除外手やrootの探索対象外を除いた何手目の候補か。
    // 後続の枝刈りで探索されない候補も含む。
    int moveCount;

    // この局面で王手がかかっていたかのフラグ
    bool inCheck;

    // このnodeをPV扱いするか。PV探索、TTのPVフラグ、親からの伝播などで設定される。
    bool ttPv;

    // 置換表にhitしたかのフラグ
    bool ttHit;

    // 前回の反復深化で得たPVを辿っているnodeか。
    // Stockfishと同様、このPV line上では一部の浅い枝刈りを抑制する。
    bool followPV;

#if !STOCKFISH
    // 捕獲先に、着手前の局面で相手の利きがあったか。
    bool captureToAttacked;
#endif

    // beta以上でカットオフした回数。ただし、非PVノードで2手以上延長した場合は加算しない。
    int cutoffCnt;

    // このnodeでのreductionの量
    int reduction;

    // 同一ノードでNMPにより枝刈りした回数。検証探索が必要な場合は、その成功時に加算する。
    int priorNMPFailHigh;
};
#endif // defined(YANEURAOU_ENGINE)


// RootMove struct is used for moves at the root of the tree. For each root move
// we store a score and a PV (really a refutation in the case of moves which
// fail low). Score is normally set at -VALUE_INFINITE for all non-pv moves.

// root(探索開始局面)での指し手として使われる。それぞれのroot moveに対して、
// その指し手のscore（評価値）とPVを保持する。fail lowした手では、PVはその手への反証手順となる。
// scoreはnon-pvの指し手では-VALUE_INFINITEで初期化される。
struct RootMove {
	// 探索開始直後の停止でも初手を出力できるよう、両方のPVを初期化する。
    explicit RootMove(Move m) {
        pv.push_back(m);
        previousPV.push_back(m);
    }

	// Called in case we have no ponder move before exiting the search,
	// for instance, in case we stop the search during a fail high at root.
	// We try hard to have a ponder move to return to the GUI,
	// otherwise in case of 'ponder on' we have nothing to think about.

	// 探索を終了する前にponder moveがない場合に呼び出されます。
	// 例えば、rootでfail highが発生して探索を中断した場合などです。
	// GUIに返すponder moveをできる限り準備しようとしますが、
	// そうでない場合、「ponder on」の際に考えるべきものが何もなくなります。

#if STOCKFISH
    bool extract_ponder_from_tt(const TranspositionTable& tt, Position& pos);
#else
    // 将棋版は、反復深化で得たponder候補も補完に使う。
    bool extract_ponder_from_tt(const TranspositionTable& tt, Position& pos, Move ponder_candidate);
#endif

    // 未確定の評価値を、証明済みの勝ち・負けとして扱わないための判定。
    bool is_inexact() const { return inexactLower || inexactUpper; }
    bool is_exact_loss() const {
        return score != -VALUE_INFINITE && is_loss(score) && !is_inexact();
    }
    void unset_inexact() { inexactLower = inexactUpper = false; }

	// std::count(),std::find()などで指し手と比較するときに必要。
	bool operator==(const Move& m) const { return pv[0] == m; }

    // Sort in descending order
	// sortするときに必要。std::stable_sort()で降順になって欲しいので比較の不等号を逆にしておく。
	// 同じ値のときは、previousScoreも調べる。
	bool operator<(const RootMove& m) const {
        return m.score != score ? m.score < score : m.previousScore < previousScore;
	}

	// この指し手のためにどれだけのnodeを探索したか。
	// 💡 反復深化がもう1回回りそうかの判定に用いる。
    u64         effort           = 0;

	// 今回の(反復深化の)iterationでの探索結果のスコア
    Value       score            = -VALUE_INFINITE;

	// 前回の(反復深化の)iterationでの探索結果のスコア
	// 次のiterationの表示・途中停止時の復元や、詰み探索モードの判定などに使う。
    Value       previousScore    = -VALUE_INFINITE;

	// aspiration windowの中心に用いる、探索スコアの移動平均。
    Value       averageScore     = -VALUE_INFINITE;

	// aspiration windowの幅に用いる、score * abs(score)の移動平均。
    Value       meanSquaredScore = -VALUE_INFINITE * VALUE_INFINITE;

	// USIに出力する用のscore
	// 🤔 (usiScoreではなく)Stockfishの変数名のままuciScoreにしておくことで
	//     ソースコードの差分を減らすことにする。
    Value       uciScore         = -VALUE_INFINITE;

    bool        inexactLower     = false;  // By default root scores are exact, unless flagged as a
    bool        inexactUpper     = false;  // one-sided bound here. See also `enum Bound` in types.h
    // ルートのスコアは既定では確定値。inexactLowerは下界のみ、inexactUpperは上界のみの
    // 未確定値であることを示す。types.hのBound列挙型も参照。

    // 前回の評価値が確定値であるか。MultiPVの途中停止時の復元に用いる。
    bool previousScoreExact = false;

	// このスレッドがrootから最大、何手目まで探索したか(選択深さの最大)
    int         selDepth           = 0;

#if STOCKFISH
	// 💡 チェスのtablebase絡みの変数。将棋では未使用。
    int         tbRank             = 0;
    Value       tbScore;
#endif

    // pvはこの指し手で進めたときのPV。
    // previousPVは前回の反復で得たPVで、previousScoreと組にして保存する。
    RootPVMoves pv, previousPV;
};

using RootMoves = std::vector<RootMove>;

// LimitsType struct stores information sent by the caller about the analysis required.
// LimitsTypeは、goコマンドで指定された持ち時間・探索条件を保持する。
// ponderModeは受信時の指定。実行中のponder状態は各探索部の管理側が保持する。
struct LimitsType {

    // Init explicitly due to broken value-initialization of non POD in MSVC
    // MSVCでは非POD型の値初期化に問題があるため、明示的に初期化する。
    LimitsType() {
#if STOCKFISH
        time[WHITE] = time[BLACK] = inc[WHITE] = inc[BLACK] = npmsec = movetime = TimePoint(0);
        movestogo = depth = mate = perft = infinite = 0;
#else
        time[WHITE] = time[BLACK] = inc[WHITE] = inc[BLACK] = movetime = TimePoint(0);
        depth = mate = perft = infinite = 0;
#endif
        nodes                                       = 0;
        ponderMode                                  = false;

#if !STOCKFISH
        // 🌈 将棋用に追加したメンバーの初期化。
        byoyomi[WHITE] = byoyomi[BLACK] = TimePoint(0);
        rtime                           = 0;
        disablePvInterval               = false;
        stochasticPonderRewound         = false;
#endif
    }

#if STOCKFISH
    bool use_time_management() const { return time[WHITE] || time[BLACK]; }
#else
    // 将棋では残り時間が0でも秒読みがあるため、time[]だけでは判定しない。
    // 詰将棋・固定時間・固定深さ・固定ノード数・perft・無制限の指定時は時間配分を行わない。
    bool use_time_management() const {
        return !(mate | movetime | depth | nodes | perft | infinite);
    }
#endif

    // root(探索開始局面)で、探索する指し手集合。特定の指し手を除外したいときにここから省く
    std::vector<std::string> searchmoves;

    // time[]    : 残り時間(ms換算で)
    // inc[]     : 1手ごとに増加する時間(フィッシャールール)
    // npmsec    : nodes-as-timeで使う1msあたりのノード換算値。0ならこのモードを使わない。
    //             将棋版ではこの機能をサポートしない。
    // movetime  : 思考時間固定(0以外が指定してあるなら) : 単位は[ms]
    // startTime : 探索開始時刻。"go"コマンドを受け取った時のnow()。なるべく早くに格納しておき、時差をなくす。
    //             💡 この時刻は、USIEngineの"go"のhandlerで設定される。
#if STOCKFISH
    TimePoint                time[COLOR_NB], inc[COLOR_NB], npmsec, movetime, startTime;
#else
    TimePoint                time[COLOR_NB], inc[COLOR_NB], movetime, startTime;
#endif

    // movestogo: 次の時間制御までの残り手数。将棋版では保持しない。
    // depth    : 探索深さ固定(0以外を指定してあるなら)
    // mate     : 詰み専用探索(USIの'go mate'コマンドを使ったとき)
    //          Stockfishでは詰みを探す手数。将棋版では詰将棋探索の制限時間[ms]。
    //          将棋版で時間制限なしならINT32_MAXが入る。
    // perft    : perft(performance test)中であるかのフラグ。非0なら、perft時の深さが入る。
    // infinite : 思考時間無制限かどうかのフラグ。非0なら無制限。
#if STOCKFISH
    int                      movestogo, depth, mate, perft, infinite;
#else
    int                      depth, mate, perft, infinite;
#endif

    // 今回のgoコマンドでの指定されていた"nodes"(探索ノード数)の値。
    // goコマンドで"nodes"が指定されていない場合は、エンジンオプション"NodesLimit"の値。
    u64                      nodes;

    // "go"コマンドに"ponder"が付随していたかのフラグ。
    // 💡 ponder探索中であるかのフラグは、別途SearchManager::ponderが持っている。
    //     ponderhitで実行中の状態が変わっても、こちらは変化しない。
    bool                     ponderMode;

#if !STOCKFISH
    // 🌈 やねうら王が将棋用に追加したメンバー

    // 秒読み(ms換算で)
    TimePoint byoyomi[COLOR_NB];

    // "go rtime 100"では100～149msを設定する。手数が進むと乱数の幅は小さくなる。
    TimePoint rtime;

    // benchコマンド中はPV出力間隔の抑制を無効化して、最終info nodesを安定して取得する。
    bool disablePvInterval;

    // Stochastic Ponderで実際に1手戻した探索か。履歴がなく戻せない場合はfalse。
    // trueならrootの手番は自分ではなく相手なので、引き分けの評価もその前提で設定する。
    bool stochasticPonderRewound;
#endif
};

// The UCI stores the uci options, thread pool, and transposition table.
// This struct is used to easily forward data to the Search::Worker class.
// UCI側が保持するオプション、スレッドプール、置換表などを
// Search::Workerへまとめて渡すための構造体。
// やねうら王ではUSIとEngineの構成に合わせて共通データを渡す。
#if defined(YANEURAOU_ENGINE)
struct SharedState {
    SharedState(const OptionsMap&                                        optionsMap,
                ThreadPool&                                              threadPool,
                TranspositionTable&                                      transpositionTable,
                std::map<NumaIndex, SharedHistories>&                    sharedHists,
#if STOCKFISH
                const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& net) :
#else
                const Eval::NetworkStorage&           net,
                const std::array<int, MAX_MOVES>&      reductionsTable,
                Book::BookMoveSelector&               bookSelector,
                SearchOptions&                        sharedSearchOptions) :
#endif
        options(optionsMap),
        threads(threadPool),
        tt(transpositionTable),
        sharedHistories(sharedHists),
        network(net)
#if !STOCKFISH
        , reductions(reductionsTable), book(bookSelector),
        searchOptions(sharedSearchOptions)
#endif // !STOCKFISH
    {}

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    std::map<NumaIndex, SharedHistories>&                    sharedHistories;

#if STOCKFISH
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;
#else
    // NNUE以外ではダミー型へ切り替えるため、共通のNetworkStorageを使う。
    const Eval::NetworkStorage& network;
    // やねうら王のWorkerが共有する探索設定と定跡。
    const std::array<int, MAX_MOVES>& reductions;
    Book::BookMoveSelector& book;
    SearchOptions& searchOptions;
#endif
};
#endif // defined(YANEURAOU_ENGINE)

class Worker;

/*
	📌  読み筋を表現する構造体  📌

	読み筋の出力は、USIEngineに実装されている。(on_update_no_movesなど)
	UpdateContextがそのlistenerになっていて、読み筋を出力したい時は、UpdateContext経由で
	読み筋出力を呼び出す。

	UpdateContextのlistenerを変更することでEngine側は、読み筋の出力の抑制などができる。
	(benchmarkや教師生成の時は抑制したいので…)	
*/

// 探索深さとスコアを通知する短い情報。
struct InfoShort {
    int   depth;
    Score score;
};

// 読み筋、ノード数、経過時間などを含む詳細な探索情報。
// MultiPVの場合は、候補ごとに通知する。
struct InfoFull: InfoShort {
    // 選択的な探索深さ
    int selDepth;

    // "multipv"の値。
    usize multiPV;

#if STOCKFISH
    // 💡勝率はやねうら王では使わない
    std::string_view wdl;
#endif

    // boundを文字列化したもの
	// 💡 評価値とともに出力されるupperboundとかlowerboundとか。
    std::string_view bound;

    // 経過時間
    usize timeMs;

    // 探索したnode数
    usize nodes;

    // NPS
    // 1秒当たりの探索ノード数。
    usize nps;

#if STOCKFISH
    // 💡tbHitsもやねうら王では使わない。(tb = tablebases)
    usize           tbHits;
#endif

    // PVを文字列化したもの
    std::string_view pv;

    // 置換表の使用率（千分率）。
    int hashfull;
};

// 反復深化のIteration中のPV出力
struct InfoIteration {
    // 探索深さ
    int depth;

	// 現在探索中の指し手を文字列化したもの
    std::string_view currmove;

	// 現在探索中の指し手のナンバー
    usize currmovenumber;
};

// 📌 Skill .. 手加減のための仕組み 📌
//    やねうら王では実装しない。

#if STOCKFISH
// Skill structure is used to implement strength limit. If we have a UCI_Elo,
// we convert it to an appropriate skill level, anchored to the Stash engine.
// This method is based on a fit of the Elo results for games played between
// Stockfish at various skill levels and various versions of the Stash engine.
// Skill 0 .. 19 now covers CCRL Blitz Elo from 1320 to 3190, approximately
// Reference: https://github.com/vondele/Stockfish/commit/a08b8d4e9711c2

// Skill 構造体は強さ制限を実装するために使われる。
// UCI_Elo が指定されている場合、Stash エンジンを基準として
// 適切なスキルレベルに変換する。
// この方法は、さまざまなスキルレベルの Stockfish と
// さまざまなバージョンの Stash エンジンとの対局結果に基づいている。
// 現在、Skill 0 から 19 は、おおよそ CCRL Blitz の Elo 1320 から 3190 をカバーする。
// 参考: https://github.com/vondele/Stockfish/commit/a08b8d4e9711c2

// 💡 Skill構造体は強さの制限の実装に用いられる。
//    (わざと手加減して指すために用いる) →　やねうら王では未使用

struct Skill {
    // Lowest and highest Elo ratings used in the skill level calculation
    // スキルレベルの計算に用いるEloレーティングの下限と上限。
    constexpr static int LowestElo  = 1320;
    constexpr static int HighestElo = 3190;

    // skill_level : 手加減のレベル。20未満であれば手加減が有効。0が一番弱い。(R2000以上下がる)
    // uci_elo     : 0以外ならば、そのelo ratingになるように調整される。
    Skill(int skill_level, int uci_elo) {
        if (uci_elo)
        {
            double e = double(uci_elo - LowestElo) / (HighestElo - LowestElo);
            level = std::clamp((((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438), 0.0, 19.0);
        }
        else
            level = double(skill_level);
    }

    // 手加減が有効であるか。
    bool enabled() const { return level < 20.0; }

    // SkillLevelがNなら探索深さもNぐらいにしておきたいので、
    // depthがSkillLevelに達したのかを判定する。
    bool time_to_pick(Depth depth) const { return depth == 1 + int(level); }

    // 手加減が有効のときはMultiPV = 4で探索
    Move pick_best(const RootMoves&, usize multiPV);

    double level;
    Move   best = Move::none();
};

#else

#if defined(YANEURAOU_ENGINE)
// 💡 やねうら王ではSkillLevelを実装しない。
struct Skill {
    // dummy constructor
    // 互換用の、何もしないコンストラクター。
    Skill(int, int) {}

    // 常にfalseを返す。つまり、手加減の無効化。
    bool enabled() { return false; }
    bool time_to_pick(Depth) const { return true; }
    Move pick_best(const RootMoves&, usize) { return Move::none(); }
    Move best = Move::none();
};

#endif // defined(YANEURAOU_ENGINE)
#endif

// SearchManager manages the search from the main thread. It is responsible for
// keeping track of the time, and storing data strictly related to the main thread.
// メインスレッドの探索を管理し、時間とメインスレッド専用のデータを保持する。
#if defined(YANEURAOU_ENGINE)
class SearchManager {
   public:
#if STOCKFISH
    using UpdateShort    = std::function<void(const InfoShort&)>;
    using UpdateFull     = std::function<void(const InfoFull&)>;
    using UpdateIter     = std::function<void(const InfoIteration&)>;
    using UpdateBestmove = std::function<void(std::string_view, std::string_view)>;
    using UpdateStart    = std::function<void()>;

    struct UpdateContext {
        UpdateShort    onUpdateNoMoves;
        UpdateFull     onUpdateFull;
        UpdateIter     onIter;
        UpdateBestmove onBestmove;
        UpdateStart    onStart;
    };
#else
    // USI側や他のエンジンでも使う共通の通知先。
    using UpdateContext = Search::UpdateContext;
#endif

    SearchManager(const UpdateContext& updateContext) :
        updates(updateContext) {}

    // 思考を終了する時刻かどうかを確認する。
    void check_time(Search::Worker& worker);

    // 現在のPVを通知先に出力する。
    void output_pv(Search::Worker&           worker,
                   const ThreadPool&         threads,
                   const TranspositionTable& tt,
                   Depth                     depth);

    // 時間管理と、定期的に残り時間を調べるためのカウンター。
    YaneuraOu::TimeManagement tm;
#if STOCKFISH
    double                    originalTimeAdjust;
#endif
    int                       callsCnt;
    std::atomic_bool          ponder; // ponderhitで解除する。

    std::array<Value, 4> iterValue;
    // 前回の探索で使った時間短縮係数と最善値。
    double               previousTimeReduction;
    Value                bestPreviousScore;
    Value                bestPreviousAverageScore;
    bool                 stopOnPonderhit; // ponderhit後に停止できる状態。

    const UpdateContext& updates;
#if !STOCKFISH
    // ponder候補がない場合に用いる、前回の反復深化のPV上の相手の手。
    Move ponder_candidate;
    // Stochastic Ponderで手番が変わった時の前回評価値の符号反転に使う。
    int  lastGamePly;
#endif // !STOCKFISH
};
#endif // defined(YANEURAOU_ENGINE)

#if !STOCKFISH
// 📌 読み筋を出力する時に呼び出すlistener
// 🤔 StockfishではSearchManagerで定義されているが、
//     やねうら王では各探索エンジンで共用するため、namespace Searchで定義しておく。

// Infoを更新した時のcallback。このcallbackを行うと標準出力に出力する。
using UpdateShort    = std::function<void(const InfoShort&)>;
using UpdateFull     = std::function<void(const InfoFull&)>;
using UpdateIter     = std::function<void(const InfoIteration&)>;
using UpdateBestmove = std::function<void(std::string_view, std::string_view)>;
using UpdateStart    = std::function<void()>;
// 📝 UpdateInfoは、"info string ..."にそのまま出力する。
//    やねうら王独自拡張。
using UpdateInfo     = std::function<void(std::string_view)>;

// 読み筋を出力するための関数を呼び出すlistener
struct UpdateContext {
    UpdateShort    onUpdateNoMoves;  // root局面で指し手がない時に用いる。
    UpdateFull     onUpdateFull;     // PVを出力する時に用いる。
    UpdateIter     onIter;           // 反復深化で現在探索中の指し手。
    UpdateBestmove onBestmove;       // bestmoveを出力する時に用いる。
    UpdateStart    onStart;         // メインワーカーが探索を開始する時に呼ぶ。
    UpdateInfo     onUpdateString;   // "info string "でそのまま出力する。
};
#endif // !STOCKFISH

// Search::Worker is the class that does the actual search.
// It is instantiated once per thread, and it is responsible for keeping track
// of the search history, and storing data required for the search.

// Search::Worker は実際の探索を行うクラスです。
// このクラスはスレッドごとに1つインスタンス化され、探索履歴を管理し、
// 探索に必要なデータを保持する役割を担います。

// 自作エンジンのWorkerにはextra/generic_worker.hを使用できる。
// 例はengine/user-engine/user-search.cppを参照。

#if defined(YANEURAOU_ENGINE)
// やねうら王の探索Worker
// 💡 Stockfishと同じく通常探索用のWorkerをここに定義する。
// Search::Worker is the class that does the actual search.
// It is instantiated once per thread, and it is responsible for keeping track
// of the search history, and storing data required for the search.
// Search::Workerは実際の探索を担当するクラスで、スレッドごとに1つ生成される。
// 探索履歴と探索に必要なデータを保持する。
// やねうら王では、この役割をWorkerが担う。
class Worker {
#if !STOCKFISH
   private:
    LimitsType limits;
    RelaxedAtomic<u64> nodes;

   public:
    Position rootPos;
    RootMoves rootMoves;

   private:
    usize threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;
    const OptionsMap& options;
    ThreadPool& threads;
    TranspositionTable& tt;
#endif // !STOCKFISH

   public:
    // 共有状態とスレッド識別情報を受け取る。
    Worker(
      SharedState&, std::unique_ptr<SearchManager>, usize, usize, usize, NumaReplicatedAccessToken);

    // Reset histories, usually before a new game.
    // 通常は新しい対局の前に、履歴をリセットする。
    void clear();

    // Called when the program receives the UCI 'go' command.
    // It searches from the root position and outputs the "bestmove".
    // goコマンドを受信したときに呼び出され、ルート局面から探索してbestmoveを出力する。
    // やねうら王ではUSIのgoを扱う。補助スレッドでは探索のみを行う。
    void start_searching();

    bool is_mainthread() const { return threadIdx == 0; }

    // 評価関数のパラメーターが各NUMAにコピーされているようにする。
    void ensure_network_replicated();

#if !STOCKFISH
    // qsearch<PV>()をTT hitなし扱いで行い、この呼び出し中に得られたPVを返す。
    // 返されたPVを進めた局面が、qsearchで到達したleaf nodeになる。
    Value qsearch_pv(Position& pos, PVMoves& pv);
#endif // !STOCKFISH

    // 📌 Stockfishのsearch.hで定義されているWorkerが持っているメンバ変数 📌

	// Public because they need to be updatable by the stats
    // stats によって更新可能である必要があるため、public

    // 指し手の並べ替えに使うWorkerごとの履歴。continuation historyは下記の共有テーブルを参照する。
    ButterflyHistory mainHistory;
    LowPlyHistory    lowPlyHistory;

    CapturePieceToHistory captureHistory;

    ContinuationCorrectionHistory continuationCorrectionHistory;

    TTMoveHistory    ttMoveHistory;
    SharedHistories& sharedHistory;
    // 添字は[inCheck][capture_stage]。実体はNUMAノード内で共有する。
    ContinuationHistory (&continuationHistory)[2][2];
#if !STOCKFISH
    const std::array<int, MAX_MOVES>& reductions;
#endif // !STOCKFISH

   private:
    // 反復深化
    // 💡 並列探索のentry point。
    //     start_searching()から呼び出される。
    bool iterative_deepening();

    // 📌 do_move～undo_move
    // 📝 do_move()は、Worker::nodesをインクリメントする。
    //     do_null_move()は、nodesはインクリメントしない。
    // 💡 givesCheckはこの指し手moveで王手になるか。
    //     givesCheckとcapture_stage()の結果を呼び出し元から渡し、再計算を避ける。

    void
    do_move(Position& pos, const Move move, const bool givesCheck, const bool capture, Stack& ss);
    void do_null_move(Position& pos, Stack* const ss);

	void undo_move(Position& pos, const Move move);
    void undo_null_move(Position& pos);

	// 探索本体
    // This is the main search function, for both PV and non-PV nodes
    // これは PV ノードおよび非 PV ノードの両方に対応するメインの探索関数
    // 💡 最初、iterative_deepening()のなかから呼び出される。
    template<NodeType nodeType>
#if STOCKFISH
    Value search(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode);
#else
    SYSV_ABI Value search(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode);
#endif

    // 静止探索
    // Quiescence search function, which is called by the main search
    // メイン探索から呼ばれる静止探索関数
    // 💡 search()から、残りdepthが小さくなった時に呼び出される。
#if STOCKFISH
    template<NodeType nodeType>
#else
    // PSV変換用のTT読取無効化。通常探索は既定のtrueを使う。
    template<NodeType nodeType, bool ReadTT = true>
#endif
    Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta);

	// LMRのreductionの値を計算する。
    // ⚠ この関数は、Stockfish 17(2024.11)で、1024倍して返すことになった。
    //   i     : improving , 評価値が2手前から上がっているかのフラグ。
    //                       上がっていないなら悪化していく局面なので深く読んでも仕方ないからreduction量を心もち増やす。
    //   d     : depth
    //   mn    : move_count
    //   dは探索深さ、mnは指し手番号。
    int reduction(bool i, Depth d, int mn) const;

	// Pointer to the search manager, only allowed to be called by the main thread
    // 検索マネージャへのポインタ。メインスレッドからのみ呼び出すことが許可されています。

    SearchManager* main_manager() const {
        assert(threadIdx == 0);
        assert(manager.get() != nullptr);
        return manager.get();
    }

	// 時間経過。
	// 💡 やねうら王では、SearchManagerがTimeManagement tmを持っていて、
	//     このclassがelapsed()を持っているのでそちらを用いる。
#if STOCKFISH
    TimePoint elapsed() const;
#endif

	// 評価関数
    Value evaluate(const Position& /*pos*/);

#if STOCKFISH
    LimitsType limits;
#endif // STOCKFISH

    // MultiPVの時の現在探索中のPVのindexと、PVの末尾
    usize pvIdx, pvLast;

    // nodes           : やねうら王ではクラス冒頭のWorkerごとのカウンター。
    // tbHits          : tablebaseにhitした回数。将棋では使わない。
    // bestMoveChanges : bestMoveが反復深化のなかで変化した回数
#if STOCKFISH
    RelaxedAtomic<u64> nodes, tbHits, bestMoveChanges;
#else
    RelaxedAtomic<u64> bestMoveChanges;
#endif

    // selDepth : 選択探索の深さ。
    // 💡depthとPV lineに対するUSI infoで出力するselDepth。
    int selDepth, nmpMinPly;

#if STOCKFISH
	// 探索開始局面
	// 📝 やねうら王でも、これらはWorker自身が上で保持している。
    Position  rootPos;

    RootMoves rootMoves;
#endif

    // 現在探索中、または最後に開始した反復深化の深さ。
    Depth rootDepth;
    // 詰みを探すために一部の枝刈りを緩めるモード。
    bool seekMate = false;

    // 現在のMultiPV候補について、前回の反復深化で得たPV。
    // 次の反復深化でこのPV lineを辿っている間は、IIRとquiet shallow pruningを抑制する。
    PVMoves lastIterationIdxPV;

#if STOCKFISH
	// 📓 やねうら王でも、これらはWorker自身が上で保持している。
	// threadIdx     : threadのindex(0からの連番), 0がmain thread
	// numaThreadIdx : NUMA内のthread index。
	// numaTotal     : NUMA内のtotal thread数。numaTotalThreads。
	// 📑この3つはコンストラクタで渡されたもの

	usize                     threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;
#endif

    // The main thread has a SearchManager, the others have a nullptr
    // メインスレッドはSearchManagerを持ち、他のスレッドはnullptrを持つ。

    std::unique_ptr<SearchManager> manager;

#if !STOCKFISH
	// ThreadPoolが各Workerのスレッド上で実行する探索開始前の準備。
    // 全Workerの準備が終わってから、メインWorkerの探索が開始される。
    void pre_start_searching();
#endif // !STOCKFISH

#if STOCKFISH
    // NNUE評価関数のパラメーターをNUMAノードごとに複製する。
	// やねうら王では、これらはWorker自身が上で保持している。

    // 📝 tablebaseは将棋では使わない。
    Tablebases::Config tbConfig;

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;

    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;
#else
    const Eval::NetworkStorage& network;
    using Dirties = Eval::NNUE::Dirties;
#endif

    // Used by NNUE
    // NNUEで使用する。旧評価関数では共通ヘッダーが対応する実装を選ぶ。
    // accumulatorStackは評価用の累積値、refreshTableはFinnyキャッシュを保持する。
    Eval::NNUE::AccumulatorStack  accumulatorStack;
    Eval::NNUE::AccumulatorCaches refreshTable;

#if STOCKFISH
    friend class Stockfish::ThreadPool;
#else
    // 🌈 以下、やねうら王独自追加 🌈

    // このエンジンのWorkerが共有する定跡。
    Book::BookMoveSelector& book;
    // 追加の探索オプションはマネージャーを経由せず共有する。
    SearchOptions& searchOptions;
#endif

	friend class SearchManager;
#if !STOCKFISH
    friend class YaneuraOu::ThreadPool;
#endif // !STOCKFISH
};

// ContinuationHistoryに対するbonusの係数
struct ConthistBonus {
    int index;
    int weight;
};
#endif // defined(YANEURAOU_ENGINE)

} // namespace Search
} // namespace YaneuraOu

#endif  // #ifndef SEARCH_H_INCLUDED

