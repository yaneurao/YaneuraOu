#ifndef YANEURAOU_ENGINE_H_INCLUDED
#define YANEURAOU_ENGINE_H_INCLUDED

#include "../../config.h"

#if defined (YANEURAOU_ENGINE)

#include <array>
#include <functional>
#include <memory>
#include <string_view>

#include "../../engine.h"
#include "../../nnue/network.h"
#include "../../search.h"
#include "../../thread.h"
#include "../../tt.h"
#include "../../book/book.h"
#include "../../nnue/nnue_accumulator.h"

namespace YaneuraOu {

namespace Search {

class Worker;

// 🌈 やねうら王 探索部の設定
//     エンジンオプションで設定した設定値
struct SearchOptions
{
    SearchOptions();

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

} // namespace Search



/*
   やねうら王 Engine(やねうら王の通常探索部)

   📓 Stockfishから拡張して、やねうら王はエンジンを自由に差し替えられるようになっているので、
      自分のEngineを定義するには、Engine classから派生させる。

      このclassがStockfishのEngine classに相当する。
      エンジン共通で必要なものは、IEngine/Engine(これが、それぞれエンジンのinterfaceとエンジン基底class)に移動させた。
*/
class YaneuraOuEngine: public Engine {
   public:
    // 📌 StockfishのEngine classに合わせる 📌

    // 📝 やねうら王ではIEngineの型別名を継承するため、再宣言しない。
#if STOCKFISH
    using InfoShort = Search::InfoShort;
    using InfoFull  = Search::InfoFull;
    using InfoIter  = Search::InfoIteration;
#endif

    YaneuraOuEngine();
    ~YaneuraOuEngine() override { stop(); wait_for_search_finished(); }

    void go(Search::LimitsType& limits) override;

#if !STOCKFISH
    void stop() override { threads.stop = true; }
    void wait_for_search_finished() override {
        // isready前はスレッドがまだ生成されていないことがある。
        if (!threads.empty())
            threads.main_thread()->wait_for_search_finished();
    }

    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override {
        const auto counts = threads.get_bound_thread_count_by_numa_node();
        const auto& cfg = numaContext.get_numa_config();
        std::vector<std::pair<usize, usize>> ratios;
        NumaIndex n = 0;
        for (; n < counts.size(); ++n)
            ratios.emplace_back(counts[n], cfg.num_cpus_in_numa_node(n));
        if (!counts.empty())
            for (; n < cfg.num_numa_nodes(); ++n)
                ratios.emplace_back(0, cfg.num_cpus_in_numa_node(n));
        return ratios;
    }

    std::string thread_allocation_information_as_string() const override {
        const auto count = threads.size();
        auto result = "Using " + std::to_string(count) + (count > 1 ? " threads" : " thread");
        const auto binding = thread_binding_information_as_string();
        return binding.empty() ? result : result + " with NUMA node thread binding: " + binding;
    }
#endif // !STOCKFISH

    // 局面・オプション・NUMA・更新通知は基底Engineが保持する。
    // 起動ディレクトリはCommandLine::gから取得する。
#if STOCKFISH
    Position     pos;

    OptionsMap options;
    ThreadPool threads;
#else
    // 評価関数、置換表とスレッドプールは通常探索エンジンが所有する。
    Eval::NetworkStorage network;
    TranspositionTable tt;
    ThreadPool* get_threads() override { return &threads; }
    const ThreadPool* get_threads() const override { return &threads; }
#endif
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    const Eval::NNUE::Network* get_network() const override { return &*network; }
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

	// historyの集めたやつ。
    std::map<NumaIndex, SharedHistories>  sharedHists;

    // 🌈 やねうら王独自 🌈

    // 思考エンジンの追加オプションを設定する。
    virtual void add_options() override;

    // "isready"のタイミングでの初期化処理。
    virtual void isready() override;

    // "ponderhit"に対するhandler。
    virtual void set_ponderhit(bool b) override;

    // Threadのresizeするときのevent。
    virtual void resize_threads() override;

    // 置換表のresize event。
    virtual void set_tt_size(size_t mb) override;

	// 置換表の使用率を返す。
    virtual int get_hashfull(int maxAge) const override;

    // USI拡張コマンド "qsearch_psv" の実体。
    // .psv(PsvRecord列)の各局面をqsearch PVのleaf nodeで置換して書き出す。
    virtual bool qsearch_psv(const std::string& inputPath,
                             const std::string& outputPath,
                             size_t             workerCount,
                             std::string&       message) override;

	// 現在の局面の評価値の詳細を出力する。
    virtual void trace_eval() const override;

	// 現在の局面の評価値を出力する。
    virtual Value evaluate() const override;

    // 定跡の指し手を選択するモジュール
    Book::BookMoveSelector book;

    // Worker間で共有する探索オプション。
    Search::SearchOptions searchOptions;

   private:
    // Worker間で共有するが、別EngineのSPSA設定とは独立したreductions表。
    std::array<int, MAX_MOVES> reductions{};

    // NUMA/スレッド構成を変更した場合、同サイズのTTも再配置する。
    bool hashNeedsReallocation = false;
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    bool networkNeedsReload = true;
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#if !STOCKFISH
   public:
    // Workerが参照する探索状態より先にWorkerを破棄するため、最後に宣言する。
    ThreadPool threads;
#endif // !STOCKFISH
};


// 従来の名前を使う外部コードとの互換性を維持する。
namespace Search { using YaneuraOuEngine = ::YaneuraOu::YaneuraOuEngine; }

} // namespace YaneuraOu

#endif // defined(YANEURAOU_ENGINE)
#endif // YANEURAOU_ENGINE_H_INCLUDED
