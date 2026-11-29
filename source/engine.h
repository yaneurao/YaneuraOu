#ifndef ENGINE_H_INCLUDED
#define ENGINE_H_INCLUDED

#include <functional>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "misc.h"
#include "history.h"
#include "nnue/network.h"
#if STOCKFISH
#include "nnue/nnue_misc.h"
#endif
#include "numa.h"
#include "position.h"
#include "search.h"
#if STOCKFISH
#include "syzygy/tbprobe.h"  // for Stockfish::Depth
#endif
#include "thread.h"
#include "tt.h"
#include "types.h"
#include "usioption.h"


namespace YaneuraOu {

// --------------------
//       定数
// --------------------

#if STOCKFISH
constexpr int MaxHashMB = Is64Bit ? 33554432 : 2048;
#else
// 最大USI_Hash
#if !defined(__EMSCRIPTEN__)
// Hash上限。32bitモードなら2GB、64bitモードなら32TB
constexpr int MaxHashMB = Is64Bit ? 33554432 : 2048;
#else
// yaneuraou.wasm
// メモリの調整
// stockfish.wasmの数値を基本的に使用している
constexpr int MaxHashMB = 2048;
#endif
#endif

// 最大スレッド数。実体とCPU数の取得はengine.cppの1箇所にまとめる。
extern int    MaxThreads;

// 前方宣言
namespace Book { struct BookMoveSelector; }


// 思考エンジンのinterface
class IEngine
{
public:
	/*
		📌 自作エンジンでoverrideすると良いmethod。📌

		💡 Engineは、思考エンジン1インスタンスにつき、1インスタンス。
		    Worker, Threadは、探索スレッド1つにつき1インスタンス。

		add_options()
			エンジンに追加オプションを設定したいときは、この関数をoverrideする。
			📝 get_options().add()を用いて、Optionを追加する。
			💡 Engine::add_options()で"Threads","NumaPolicy"などのエンジンオプションを生やしているので
			    これらが必要なのであれば、add_options()をoverrideしてEngine::add_options()を呼び出すこと。

		resize_threads()
			ThreadsやNumaPolicyの設定を反映し、スレッドを必要な数だけ再生成するhandler。
			呼び出すタイミングはエンジンによる。やねうら王探索では通常isready()まで遅延する。
			ここでスレッド生成のためにThreadPool::set()を呼び出しており、その時に
			Worker派生classのfactoryを渡す必要がある。
			この部分を変更することによって、生成するWorker派生classを変更することができる。

		set_tt_size()
			options["USI_Hash"]などの置換表サイズを反映するためのhandler。
			呼び出すタイミングはエンジンによる。やねうら王探索ではスレッド再生成時に反映する。
			置換表的なものを使用するときは、これをoverrideすると便利。

		isready()
			"isready"コマンドが送られてきた時の応答。
	        評価関数パラメーターの読み込みや、置換表の初期化など時間のかかる処理はここに書く。

		usinewgame()
			"usinewgame"コマンドが送られてきた時の応答。
			毎局、開始時にGUI側から送られてくるので1局ごとに行う探索部の初期化などはここに書く。

		verify_network()
			評価関数の確認用インターフェース。基底classでは何もしない。
			やねうら王探索部の評価関数はisready()で読み込む。

		save_network()
			評価関数パラメーターを保存する。

	*/

	// 📌 読み筋の表現 📌

    using InfoShort  = Search::InfoShort;
	using InfoFull   = Search::InfoFull;
	using InfoIter   = Search::InfoIteration;

#if STOCKFISH
        // 💡 StockfishではEngineのコンストラクタでは、起動path(main関数で渡されたargv[0])を渡す。
        //     やねうら王では、起動フォルダはCommandLine::gから取得できるので不要。
        IEngine(std::optional<std::filesystem::path> path = std::nullopt);
#else
        IEngine() {}
#endif

	// Cannot be movable due to components holding backreferences to fields
    // フィールドへの逆参照を持つコンポーネントがあるため、ムーブ可能にはできない

    IEngine(const IEngine&)            = delete;
    IEngine(IEngine&&)                 = delete;
    IEngine& operator=(const IEngine&) = delete;
    IEngine& operator=(IEngine&&)      = delete;

	// 💡 interfaceなので仮想デストラクタが必要。
	// デストラクタ内の仮想呼び出しは派生classへ委譲されないため、
	// 探索の終了待ちは派生classのメンバーを破棄する前に行う。
    virtual ~IEngine() = default;

	// "perft"コマンド。perftとは、performance testの略。
	// 成功時はノード数、局面設定に失敗した場合はPositionSetErrorを返す。
#if STOCKFISH
    std::variant<u64, PositionSetError> perft(const std::string& fen, Depth depth, bool isChess960);
#else
    virtual std::variant<u64, PositionSetError> perft(const std::string& fen, Depth depth) = 0;
#endif

	// "go"コマンド。ThreadPoolのmain threadに対して探索を開始(start_searching)する。
    // non blocking call to start searching
    // 探索を開始し、その終了を待たずに返る。
    // Engineの実装は、開始前に前回の探索終了と各Workerの準備完了を待つ。
    virtual void go(Search::LimitsType& limits) = 0;

    // "stop"コマンド。ThreadPoolに対してstop信号を送信する。
    // non blocking call to stop searching
    // 探索を停止させる。(non blocking呼び出し)
    virtual void stop() = 0;

	// blocking call to wait for search to finish
    // 探索の完了を待機する。IEngineの既定実装は空なので、必要なエンジンで実装する。
    // Engineの実装は、スレッドが存在するときmain_threadの完了を待機する。
    virtual void wait_for_search_finished() {};

	// set a new position, moves are in UCI format
    // 新しい局面を設定する。やねうら王では指し手をUSI形式で指定する。
    // 💡 "position"コマンドの下請け。
    //      sfen文字列 + movesのあとに書かれていた(USIの)指し手文字列から、現在の局面を設定する。
    virtual std::optional<PositionSetError> set_position(const std::string& sfen, const std::vector<std::string>& moves) = 0;

    // modifiers

	// NumaConfigをエンジンオプションの"NumaPolicy"から設定する。
	// 値が不正な場合は構成を変更せずfalseを返す。
    virtual bool set_numa_config_from_option(const std::string& o) = 0;

	// ThreadsやNumaPolicyの設定を反映し、スレッドを必要な数だけ再生成するhandler。
    // 呼び出すタイミングはエンジンによる。やねうら王探索では通常isready()まで遅延する。
    //
    // ここでスレッド生成のためにThreadPool::set()を呼び出しており、その時に
    // Worker派生classのfactoryを渡す必要がある。この部分を変更することによって、
    // 生成するWorker派生classを変更することができる。
    //
    // 💡 Engine::resize_threads()とEngine派生クラスの実装を参考にすること。
    //     USER_ENGINEの実装はengine/user-engine/user-search.cppにある。
    virtual void resize_threads() = 0;

	// options["USI_Hash"]などの置換表サイズを反映するhandler。
	// 呼び出すタイミングはエンジンによる。やねうら王探索ではスレッド再生成時に反映する。
    // 置換表的なものを使用するときは、これをoverrideすると便利。
	virtual void set_tt_size(usize mb) = 0;

	// USIの"ponderhit"に対するhandler。引数は変更後のponderフラグ。
	// 通常のponderhitでは、Stockfishと同様にfalseを渡して通常探索へ切り替える。
    // 派生classではponderフラグの更新や、必要に応じて時刻の記録を行う。
    virtual void set_ponderhit(bool b) = 0;

	// Stockfishでは"ucinewgame"に対して置換表とスレッドを初期化する。
	// やねうら王のEngine実装ではisready()を呼び、benchなどから内部的に使用する。
	virtual void search_clear() = 0;

	// 📌 読み筋の出力など、event handlerのsetter
    //     Stockfishではverify_network()からの通知にも使う。
    //     やねうら王のEngine::verify_network()は現在空実装。
    // 📝 InfoShort, InfoFull, InfoIterなどの意味については、search.hにある定義に書いてある。

    virtual void set_on_update_no_moves(std::function<void(const InfoShort&)>&&) {}
    virtual void set_on_update_full(std::function<void(const InfoFull&)>&&) {}
    virtual void set_on_iter(std::function<void(const InfoIter&)>&&) {}
    virtual void set_on_bestmove(std::function<void(std::string_view, std::string_view)>&&) {}
    virtual void set_on_start(std::function<void()>&&) {}
    virtual void set_on_verify_network(std::function<void(std::string_view)>&&) {}

#if !STOCKFISH
    virtual void set_on_update_string(std::function<void(std::string_view)>&&) {}

	// 🌈 待避させたいことがあるので、getterも用意しておく。
    virtual std::function<void(std::string_view, std::string_view)> get_on_bestmove() {
        return [](auto, auto) {};
    }
#endif

    // network related
	// ネットワーク(評価関数)関連

	// 評価関数の確認用インターフェース。基底classでは何もしない。
	// やねうら王探索部では、isready()で評価関数を読み込む。
    virtual void verify_network() const {}

    // 評価関数パラメーターを保存する。
    // "export_net"コマンドに対して呼び出される。
#if !STOCKFISH
    // 評価関数をファイルに保存する。
    virtual void save_network(const std::string& path) = 0;
#endif

    // utility functions
	// ユーティリティ関数

    // "trace"コマンド。現在の局面に対して評価関数を呼び出して評価値の詳細を出力する。
    virtual void trace_eval() const = 0;

    // 🌈 "e"コマンド。現在の局面に対して評価関数を呼び出して評価値を返す。
    virtual Value evaluate() const = 0;
#if defined(EVAL_SFNN) || defined(EVAL_NNUE)
    virtual const Eval::NNUE::Network& get_network() const = 0;
#endif

	// OptionsMap(エンジンオプション)を取得

    virtual const OptionsMap& get_options() const = 0;
    virtual OptionsMap&       get_options()       = 0;

	// 置換表の先頭1000クラスターを標本に、maxAge以内の使用率を千分率で返す。
	// 通常探索以外の基底Engine実装は0を返す。
    virtual int get_hashfull(int maxAge = 0) const = 0;

	// (探索中の)現在の局面のsfen文字列を返す。
    virtual std::string sfen() const = 0;

	// 将棋では盤面を180°回転し、駒の先後・手駒・手番を入れ替える。デバッグ用。
    virtual std::optional<PositionSetError> flip() = 0;

    // 局面を視覚化した文字列を取得する。(デバッグ用)
    virtual std::string visualize() const = 0;

	// スレッド割り当てをした時などのメッセージ出力用handler。

	virtual std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const {
        return std::vector<std::pair<usize, usize>>();
    }
	virtual std::string get_numa_config_as_string() const { return ""; }
    virtual std::string numa_config_information_as_string() const { return ""; }
    virtual std::string thread_allocation_information_as_string() const { return ""; }
    virtual std::string thread_binding_information_as_string() const { return ""; }

#if !STOCKFISH
    // USI拡張コマンド "qsearch_psv" 用のhook。
    // inputPathの.psv(PsvRecord列)を読み、各局面をqsearch PVのleaf nodeで置換して
    // outputPathへ書き出す。対応していないEngine派生classではfalseを返す。
    virtual bool qsearch_psv(const std::string&,
                             const std::string&,
                             usize,
                             std::string&       message) {
        message = "qsearch_psv is not supported by this engine.";
        return false;
    }
#endif

#if STOCKFISH
   private:
    const std::filesystem::path binaryDirectory;
#endif

	// 🌈 エンジンに追加オプションを設定したいときは、この関数をoverrideする。
	//     この関数は、USIEngine::set_engine()のタイミングで呼び出される。
	// 📝 この関数のなかでget_options().add()を用いて、Optionを追加する。
	// 💡 Engine::add_options()で"Threads", "NumaPolicy"などのエンジンオプションを生やしているので
	//     これらが必要なのであれば、add_options()をoverrideしてEngine::add_options()を呼び出すこと。
	virtual void add_options() = 0;

	// 📌 Properties

#if STOCKFISH
	// 📝 やねうら王では、これらはすべてEngineに持つ。

    OptionsMap                                         options;
    ThreadPool                                         threads;
    TranspositionTable                                 tt;
    LazyNumaReplicatedSystemWide<Eval::NNUE::Network> network;

    Search::SearchManager::UpdateContext  updateContext;
    std::function<void(std::string_view)> onVerifyNetwork;
    std::map<NumaIndex, SharedHistories>  sharedHists;
#else
	// スレッドプール(探索用スレッド)の取得
	virtual ThreadPool& get_threads() = 0;
	virtual const ThreadPool& get_threads() const = 0;
#endif

	// 局面の取得
	// 探索開始局面(root)を格納するPositionクラス
	// "position"コマンドで設定された局面が格納されている。
	virtual Position& get_position() = 0;

	// 📌 USIコマンドのhandler(同名のUSIコマンドが送られてきた時のhandler)

	// "usi"コマンド。`id`(エンジン名)と`author`(エンジン作者)を出力する。
	// 💡 出力のされ方を丸ごとカスタマイズしたければ、これをoverrideする。
    virtual void usi() = 0;

	// "isready"コマンド。時間のかかる初期化処理はここで行うこと。
    /*
		📓 将棋(USIプロトコル)では、"isready"と"usinewgame"との両方が
		    対局ごとに送られてくることが保証されている。
			このうち、"isready"は、"readyok"を返すまでGUIに待ってもらえる。
			そこで、時間がかかる初期化も含め、すべての初期化は"isready"で行い、
			"usinewgame"は単に無視をするのが簡単である。

			Stockfishでは"ucinewgame"からsearch_clear()を呼んで探索用の情報を初期化する。
			やねうら王のEngineではusinewgame()の既定実装は空で、
			search_clear()はbenchから使う初期化経路として実装し、isready()を呼ぶ。
			各Engineの初期化内容は派生クラスで定める。
	*/
	virtual void isready() = 0;

	// "usinewgame"コマンド。
	// GUIからはこのコマンドが1局の最初に送られてくることは保証されているので、
	// Engineの既定実装は空。isready()で行う初期化とは別に、必要な処理を派生クラスで定める。
	virtual void usinewgame() = 0;

	// "user"コマンド。ユーザー(エンジン実装者)の実験用。
	virtual void user(std::istringstream& is) = 0;

	// 📌 "usi"コマンドに対して表示するengineのprofile

	virtual std::string get_engine_name() const    = 0;
    virtual std::string get_engine_author() const  = 0;
    virtual std::string get_engine_version() const = 0;
    virtual std::string get_eval_name() const      = 0;
};

// エンジンの基底クラス
// 📝 これを派生させて、自作のエンジンを作成する。
//     USIEngine::set_engine()でその派生クラスを渡して使う。
class Engine: public IEngine {
   public:
#if STOCKFISH
    Engine(std::optional<std::filesystem::path> path = std::nullopt);
#else
    Engine();
#endif

#if STOCKFISH
    std::variant<u64, PositionSetError> perft(const std::string& fen, Depth depth, bool isChess960);
#else
    virtual std::variant<u64, PositionSetError>
    perft(const std::string& fen, Depth depth) override;
#endif

    virtual void go(Search::LimitsType& limits) override;
    virtual void stop() override;

    virtual void wait_for_search_finished() override;
    virtual std::optional<PositionSetError> set_position(const std::string&              sfen,
                                                         const std::vector<std::string>& moves) override;

    virtual bool set_numa_config_from_option(const std::string& o) override;
    virtual void resize_threads() override;
    virtual void set_tt_size(usize mb) override;
    virtual void set_ponderhit(bool b) override;
    virtual void search_clear() override;

    virtual void set_on_update_no_moves(std::function<void(const InfoShort&)>&&) override final;
    virtual void set_on_update_full(std::function<void(const InfoFull&)>&&) override final;
    virtual void set_on_iter(std::function<void(const InfoIter&)>&&) override final;
    virtual void
    set_on_bestmove(std::function<void(std::string_view, std::string_view)>&&) override final;
    virtual void set_on_start(std::function<void()>&&) override final;
    virtual void set_on_verify_network(std::function<void(std::string_view)>&&) override;
    virtual void set_on_update_string(std::function<void(std::string_view)>&&) override final;
    virtual std::function<void(std::string_view, std::string_view)>
    get_on_bestmove() override final;

#if STOCKFISH
    void                                 verify_network() const;
    std::unique_ptr<Eval::NNUE::Network> get_default_network();
    void                                 load_network(const std::filesystem::path& file);
    void save_network(const std::optional<std::filesystem::path>& file);
#else
    virtual void verify_network() const override {}
    virtual void save_network(const std::string&) override {}
#endif

    virtual void              trace_eval() const override;
    virtual Value             evaluate() const override;
#if defined(EVAL_SFNN) || defined(EVAL_NNUE)
    const Eval::NNUE::Network& get_network() const override { return *network; }
#endif
    virtual const OptionsMap& get_options() const override;
    virtual OptionsMap&       get_options() override;

	virtual int get_hashfull(int maxAge = 0) const override;

    virtual std::string sfen() const override;
    virtual std::optional<PositionSetError> flip() override;
    virtual std::string visualize() const override;
	virtual std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override;
    virtual std::string get_numa_config_as_string() const override;
    virtual std::string numa_config_information_as_string() const override;
    virtual std::string thread_allocation_information_as_string() const override;
    virtual std::string thread_binding_information_as_string() const override;

#if !STOCKFISH
    // USI拡張コマンド "qsearch_psv" 用のhook。
    // 標準Engine基底classは未対応扱いとし、標準探索部(YaneuraOuEngine)でoverrideする。
    virtual bool qsearch_psv(const std::string&,
                             const std::string&,
                             usize,
                             std::string&       message) override {
        message = "qsearch_psv is not supported by this engine.";
        return false;
    }
#endif

    virtual void              add_options() override;
    virtual ThreadPool&       get_threads() override { return threads; }
    virtual const ThreadPool& get_threads() const override { return threads; }
    virtual Position&         get_position() override { return pos; }

    virtual void usi() override;
    virtual void isready() override;
    virtual void usinewgame() override {};
    virtual void user(std::istringstream&) override {};

    virtual std::string get_engine_name() const override { return "YaneuraOu"; }
    virtual std::string get_engine_author() const override { return "yaneurao"; }
    virtual std::string get_engine_version() const override { return ENGINE_VERSION; }
    virtual std::string get_eval_name() const override { return EVAL_TYPE_NAME; }

	// 🌈 どのエンジンでも共通で必要なエンジンオプションを生やす。
	// "USI_Ponder", "StochasticPonder", "NumaPolicy","DebugLogFile","DepthLimit", "NodesLimit", "DebugLogFile"
	void add_base_options();

	// 🌈 エンジンオプション"USI_Ponder"の値
    bool usi_ponder        = false;

	// 🌈 エンジンオプション"StochasticPonder"の値
	bool stochastic_ponder = false;

#if STOCKFISH    
   protected:
#endif   
    // 📌 エンジンを実装するために必要な最低限のコンポーネント

    // 設定変更ではリソースを作り直さず、派生エンジンのisready()でまとめて反映する。
    bool deferResourceOptions = false;
    std::optional<NumaConfig> pendingNumaConfig;

    //const std::filesystem::path binaryDirectory;
    // 📝 やねうら王では、CommandLine::gから取得できるので不要。

    // Numaの管理用(どのNumaを使うかというIDみたいなもの)
    NumaReplicationContext numaContext;

    // 探索開始局面(root)を格納するPositionクラス
    // "position"コマンドで設定された局面が格納されている。
    Position pos;


    // 思考エンジンオプション
    OptionsMap options;

    // スレッドプール(探索用スレッド)
    ThreadPool threads;

	// 置換表
	// 💡 ここに持たせないとSharedStateに渡せなくてStockfishとの差分が大きくなってしまう。
	//     置換表を実際に確保しないなら、使用メモリは無視できると思うのでこうしておく。
    TranspositionTable tt;

    Eval::NetworkStorage network;

    // 読み筋を出力するためのlistener
    Search::UpdateContext updateContext;

#if STOCKFISH
    // Stockfishの確認結果の通知先。将棋版はコールバックを保存・呼び出ししない。
    std::function<void(std::string_view)> onVerifyNetwork;
#endif

    std::map<NumaIndex, SharedHistories>  sharedHists;

    // 📌 エンジンで用いるヘルパー関数

    // 🌈 実行に時間がかかるjobを実行する。
    // job : 実行するjob
    //
    // 📝 実行中にkeep aliveのために定期的に改行を標準出力に出力する。
    //     USIで"isready"に対して時間のかかる処理を実行したい時に用いる。
    void run_heavy_job(std::function<void()> job);

	/*
		📓 dlshogi(ふかうら王)では、

		1. "Position"コマンドで1つ目に送られてきた文字列("startpos" or sfen文字列)
		2. "Position"コマンドで"moves"以降にあった、rootの局面からこの局面に至るまでの手順

		が必要なので、これらを用意する。
	*/

	// "Position"コマンドで1つ目に送られてきた文字列("startpos" or sfen文字列)
	std::string game_root_sfen;

	// "Position"コマンドで"moves"以降にあった、rootの局面からこの局面に至るまでの手順
	std::vector<Move> moves_from_game_root;
};

// IEngine派生classを入れておいて、使うためのwrapper
// 📝 これを用意せずにIEngine*を直接用いてもいいのだが
//    そうすると engine-> のように参照型を使う必要があって、
class EngineWrapper: public IEngine {
   public:
    // 🌈 Engine派生classをセットする。
    void set_engine(IEngine& _engine) { engine = &_engine; }

    // Engineのoverride
    // 📌 すべてset_engine()で渡されたengineに委譲する。

    virtual std::variant<u64, PositionSetError>
    perft(const std::string& fen, Depth depth) override {
        return engine->perft(fen, depth);
    }

    virtual void go(Search::LimitsType& limits) override { engine->go(limits); }
    virtual void stop() override { engine->stop(); }

    virtual void wait_for_search_finished() override { engine->wait_for_search_finished(); }
    virtual std::optional<PositionSetError> set_position(const std::string&              sfen,
                                                         const std::vector<std::string>& moves) override {
        return engine->set_position(sfen, moves);
    }

    virtual bool set_numa_config_from_option(const std::string& o) override { return engine->set_numa_config_from_option(o); }
    virtual void resize_threads() override { engine->resize_threads(); }
    virtual void set_tt_size(usize mb) override { engine->set_tt_size(mb); }
    virtual void set_ponderhit(bool b) override { engine->set_ponderhit(b); }
    virtual void search_clear() override { engine->search_clear(); }

    virtual void set_on_update_no_moves(std::function<void(const InfoShort&)>&& f) override final {
        engine->set_on_update_no_moves(std::move(f));
    }
    virtual void set_on_update_full(std::function<void(const InfoFull&)>&& f) override final {
        engine->set_on_update_full(std::move(f));
    }
    virtual void set_on_iter(std::function<void(const InfoIter&)>&& f) override final {
        engine->set_on_iter(std::move(f));
    }
    virtual void
    set_on_bestmove(std::function<void(std::string_view, std::string_view)>&& f) override final {
        engine->set_on_bestmove(std::move(f));
    }
    virtual void set_on_start(std::function<void()>&& f) override final {
        engine->set_on_start(std::move(f));
    }
    virtual void set_on_verify_network(std::function<void(std::string_view)>&& f) override {
        engine->set_on_verify_network(std::move(f));
    }
    virtual void set_on_update_string(std::function<void(std::string_view)>&& f) override final {
        engine->set_on_update_string(std::move(f));
    }
    virtual std::function<void(std::string_view, std::string_view)> get_on_bestmove() override {
        return engine->get_on_bestmove();
    }

    virtual void verify_network() const override { engine->verify_network(); }
    virtual void save_network(const std::string& path) override { engine->save_network(path); }

    virtual void trace_eval() const override { engine->trace_eval(); }
    virtual Value evaluate() const override { return engine->evaluate(); }
#if defined(EVAL_SFNN) || defined(EVAL_NNUE)
    const Eval::NNUE::Network& get_network() const override { return engine->get_network(); }
#endif

    virtual const OptionsMap& get_options() const override { return engine->get_options(); }
    virtual OptionsMap&       get_options() override { return engine->get_options(); }

    virtual int get_hashfull(int maxAge = 0) const override { return engine->get_hashfull(maxAge); }

    virtual std::string sfen() const override { return engine->sfen(); }
    virtual std::optional<PositionSetError> flip() override { return engine->flip(); }
    virtual std::string visualize() const override { return engine->visualize(); }

    virtual std::vector<std::pair<usize, usize>>
    get_bound_thread_count_by_numa_node() const override {
        return engine->get_bound_thread_count_by_numa_node();
    }
    virtual std::string get_numa_config_as_string() const override {
        return engine->get_numa_config_as_string();
    }
    virtual std::string numa_config_information_as_string() const override {
        return engine->numa_config_information_as_string();
    }
    virtual std::string thread_allocation_information_as_string() const override {
        return engine->thread_allocation_information_as_string();
    }
    virtual std::string thread_binding_information_as_string() const override {
        return engine->thread_binding_information_as_string();
    }

#if !STOCKFISH
    virtual bool qsearch_psv(const std::string& inputPath,
                             const std::string& outputPath,
                             usize             workerCount,
                             std::string&       message) override {
        return engine->qsearch_psv(inputPath, outputPath, workerCount, message);
    }
#endif

    virtual void              add_options() override { return engine->add_options(); }
    virtual ThreadPool&       get_threads() override { return engine->get_threads(); }
    virtual const ThreadPool& get_threads() const override { return engine->get_threads(); }
    virtual Position&         get_position() override { return engine->get_position(); }

    virtual void usi() override { engine->usi(); }
    virtual void isready() override { engine->isready(); }
    virtual void usinewgame() override { engine->usinewgame(); }
    virtual void user(std::istringstream& is) override { engine->user(is); }

    virtual std::string get_engine_name() const override { return engine->get_engine_name(); }
    virtual std::string get_engine_author() const override { return engine->get_engine_author(); }
    virtual std::string get_engine_version() const override { return engine->get_engine_version(); }
    virtual std::string get_eval_name() const override { return engine->get_eval_name(); }

   private:
    IEngine* engine;
};


// 🌈 エンジンを登録するヘルパー
// 📝 static EngineFuncRegister reg_a(engine_main_a, "EngineA", 0); のように登録する。
//     引数はエントリーポイント、エンジン名、優先度の順。engine/user-engine/user-search.cppも参照。
//     priorityが一番高いものが実行される。
struct EngineFuncRegister {
	EngineFuncRegister(std::function<void()> f, const std::string& engine_name, int priority);
};

// 登録されたエンジンのうち、priorityが最も高いものを起動する。
void run_engine_entry();

} // namespace YaneuraOu

#endif // #ifndef ENGINE_H_INCLUDED
