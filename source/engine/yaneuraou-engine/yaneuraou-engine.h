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
    void stop() override;
    void wait_for_search_finished() override;
    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override;
    std::string thread_allocation_information_as_string() const override;
#endif // !STOCKFISH

#if !STOCKFISH
    ThreadPool* get_threads() override { return &threads; }
    const ThreadPool* get_threads() const override { return &threads; }
#endif // !STOCKFISH
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    const Eval::NNUE::Network* get_network() const override { return network.get_if_initialized(); }
    // NUMA複製の状態を確認するための参照専用アクセス。
    const Eval::NetworkStorage& get_network_storage() const { return network; }
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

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
    virtual int get_hashfull(int maxAge = 0) const override;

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

   private:
    // 局面・オプション・NUMA・更新通知は基底Engineが保持する。
    // 起動ディレクトリはCommandLine::gから取得する。
#if STOCKFISH
    Position     pos;

    OptionsMap options;
    ThreadPool threads;
#else
    // 評価関数は通常探索エンジンが所有する。
    Eval::NetworkStorage network;
    // 置換表とスレッドプールは通常探索エンジンが所有する。
    TranspositionTable tt;
#endif

	// historyの集めたやつ。
    std::map<NumaIndex, SharedHistories>  sharedHists;

    // 定跡の指し手を選択するモジュール
    Book::BookMoveSelector book;

    // Worker間で共有する探索オプション。
    Search::SearchOptions searchOptions;

    // Worker間で共有するが、別EngineのSPSA設定とは独立したreductions表。
    std::array<int, MAX_MOVES> reductions{};

    // NUMA/スレッド構成を変更した場合、同サイズのTTも再配置する。
    bool hashNeedsReallocation = false;
    // isready()・resize_threads()では、それぞれの処理末尾でTTを初期化する。
    bool deferHashClear = false;
#if defined(EVAL_NNUE) || defined(EVAL_SFNN)
    bool networkNeedsReload = true;
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#if !STOCKFISH
    // Workerが参照する探索状態より先にWorkerを破棄するため、最後に宣言する。
    ThreadPool threads;
#endif // !STOCKFISH
};


// 従来の名前を使う外部コードとの互換性を維持する。
namespace Search { using YaneuraOuEngine = ::YaneuraOu::YaneuraOuEngine; }

} // namespace YaneuraOu

#endif // defined(YANEURAOU_ENGINE)
#endif // YANEURAOU_ENGINE_H_INCLUDED
