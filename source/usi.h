#ifndef USI_H_INCLUDED
#define USI_H_INCLUDED

#include <functional>
#include <iostream>
#include <string>
#include <string_view>

#if !STOCKFISH
#if defined(__EMSCRIPTEN__)
#include <memory>
#endif
#include <queue>
#include <vector>
#endif

#include "engine.h"
#include "misc.h"
#include "search.h"

namespace YaneuraOu {

// --------------------
//     USI関連
// --------------------

#if STOCKFISH
class Position;
class Move;
class Score;
enum Square : u8;
using Value = int;

constexpr auto StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#endif

// USIEngine本体。
// このclassがEngineを内包していて、USIメッセージのハンドラを処理して
// 内包しているEngineに対して司令を送る。
class USIEngine {
   public:

#if STOCKFISH
    // 📝 やねうら王ではCommandLine::gを用い、生成済みのEngineを渡す。
    USIEngine(CommandLine cli);
#else
    // EngineはUSIEngineより長く生存させる。複数エンジンにはそれぞれUSIEngineを用意する。
    // 従来の USIEngine usi; usi.set_engine(engine); は USIEngine usi(engine); に変更する。
    explicit USIEngine(IEngine& engine);
    // "position"を除くUSI局面指定を解析してエンジンに設定する。
    static std::optional<PositionSetError> set_position(IEngine& engine, std::istream& input);
    // Engineとの接続とコマンド処理の状態を別のUSIEngineに複製しない。
    USIEngine(const USIEngine&) = delete;
    USIEngine(USIEngine&&) = delete;
    USIEngine& operator=(const USIEngine&) = delete;
    USIEngine& operator=(USIEngine&&) = delete;
#endif

    // main threadをUSIメッセージの受信のために待機させる。
    // "quit"コマンド、または標準入力のEOFでループを抜ける。
    // 📝 wasmではコンソールを初期化するが、ブラウザのメインスレッドをブロックしないよう
    //     コマンドの受信ループは実行しない。代わりにwasm_pre.jsから
    //     usi_command()経由でexec_command_from_js()が呼び出される。
    void loop();

    // --------------------
    // USI関係の記法変換部
    // --------------------

    // 詰みやそれに類似した特別なスコアの処理なしに、Valueを整数のセントポーン数に変換する。
#if STOCKFISH
    static int         to_cp(Value v, const Position& pos);
    // 📝 やねうら王では、Position&は不要。
#else
    static int   to_cp(Value v);
#endif

    // USIプロトコルで用いるscoreにScore構造体の内容を変換する。
    static std::string format_score(const Score& s);

#if STOCKFISH
    // チェスのマス表記に変換する。将棋では使わない。
    static std::string square(Square s);
#endif

    // USIプロトコルで使う指し手文字列に変換する。
#if STOCKFISH
    static std::string move(Move m, bool chess960 = false);
#else
    static std::string move(Move m);
#endif

#if STOCKFISH
    // 勝率文字列に変換する。
    // 📌 将棋では評価値をcpで出力するので不要。
    static std::string wdl(Value v, const Position& pos);
#endif

#if STOCKFISH
    // string全体を小文字化して返す。将棋の指し手では駒種の大文字を保持する。
    static std::string to_lower(std::string str);
#endif

    // USIの指し手文字列をMove型に変換する。
    // resign、win、null moveの表記も受け付ける。
    // それ以外で合法手に変換できない場合はエラーを出力し、Move::none()を返す。
    static Move to_move(const Position& pos, std::string str);

#if !STOCKFISH
    // USI形式の通常の指し手をMove16に変換する。局面を参照せず、合法性は確認しない。
    // 定跡や棋譜の読み込みにも使う。変換できない場合はMove16::none()を返す。
    static Move16 to_move16(const std::string& str);
#endif

    // "go"の後続文字列を解析して、それを反映させたSearch::LimitsTypeを返す。
    Search::LimitsType parse_limits(std::istream& is);

    // エンジンオプション設定を取得する
    auto& engine_options() { return engine.get_options(); }

#if !STOCKFISH
    // --------------------
    // 🌈 やねうら王独自 🌈
    // --------------------

    // cpからValueへ換算する。通常値はto_cpと逆向きの換算だが、整数除算で丸めが生じる。
    // 詰み領域の値は換算せずそのまま返す。
    static Value cp_to_value(int v);

    // Move16をUSIプロトコルで使う文字列に変換する。
    static std::string move(Move16 m);

    // vector<Move>をUSIプロトコルで使う文字列に変換する。
    static std::string move(const std::vector<Move>& moves);

    // コマンドラインに書かれているUSIコマンドをコマンドキューに積む。
    // マルチインスタンス時に注入先を選べるよう、USIEngine::loop()からは呼び出さない。
    void enqueue_command_line_commands(const CommandLine& cli);

    // startup.txtなどのファイルに書かれているUSIコマンドをコマンドキューに積む。
    void enqueue_startup_file_commands(const std::string& filename);

    // 単一エンジン起動用に、コマンドラインとstartup.txtのUSIコマンドをコマンドキューに積む。
    void enqueue_startup_commands(const CommandLine& cli);

#if defined(__EMSCRIPTEN__)
    // yaneuraou.wasm : USIコマンドを1つ実行し、0を返す。
    // USER_ENGINEでは専用スレッドから呼ばれる。
    // 外側のusi_command()は、未初期化または処理中なら1を返して再送を要求する。
    int exec_command_from_js(const std::string& cmd);
#endif
#endif

   private:

    // 内包している思考エンジン
#if STOCKFISH
    // main関数にコマンドラインから渡された引数
    Engine      engine;

    CommandLine cli;
    // 🌈 やねうら王では、CommandLine::gを用いるから、このclassが保持する必要がない。
#else
    // 参照先のEngineは呼び出し側が所有する。
    IEngine& engine;

    // 先行入力されたUSIコマンド。尽きれば標準入力から入力する。
    std::queue<std::string> pending_commands;

    // キューを優先して1行取得する。標準入力がEOFならquitを返す。
    std::string read_command();

#endif

    std::string currentCmd;

    // string_viewを"\n"で複数行に分割して、それを"info string .."の形で出力する。
    static void print_info_string(std::string_view str);

    // --------------------
    // USI command handlers
    // --------------------

    // USIプロトコルのコマンドに対応するhandler
    // USIプロトコルのコマンド名がそのまま関数名になっている。

    void go(std::istringstream& is);
    void bench(std::istream& args);
    void benchmark(std::istream& args);
    void position(std::istringstream& is);
    void setoption(std::istringstream& is);
    void apply_idle(const std::function<void()>& mutate);
    u64  perft(const Search::LimitsType&);

#if !STOCKFISH
    // 🌈 やねうら王独自拡張 🌈

    void isready();
    void moves();
    void getoption(std::istringstream& is);
    void qsearch_psv(std::istringstream& is);
    void unittest(std::istringstream& is);
#endif

    // 読み筋を出力するevent handler
    // 📝 Engine class(およびその派生class)から、読み筋を出力したいタイミングで
    //     updateContext経由で呼び出される。
    // 🌈 on_update_string()はやねうら王独自拡張。

    static void on_update_no_moves(const Engine::InfoShort& info);
#if STOCKFISH
    static void on_update_full(const Engine::InfoFull& info, bool showWDL);
#else
    static void on_update_full(const Engine::InfoFull& info /*, bool showWDL*/);
#endif

    static void on_iter(const Engine::InfoIter& info);
    static void on_bestmove(std::string_view bestmove, std::string_view ponder);
#if !STOCKFISH
    static void on_update_string(std::string_view info);
#endif

    // すべての読み筋出力listenerを初期化する。
    // 📝 USIEngineの構築時にEngine側のset_on_XXXを呼び出して
    //     上記のhandlerを登録してやる。
    //     engine側は、読み筋の出力を抑制したい時やカスタマイズしたい時に
    //     このlistenerを変更して対応する。
    void init_search_update_listeners();

    // 致命的なエラーが出たときにその内容を出力してプログラムを終了する。
    [[noreturn]] void terminate_on_critical_error(const std::string& message);

#if !STOCKFISH

	// 🌈 やねうら王独自拡張 🌈

    // USIコマンドを1行実行する。
    // "quit"が来たら、trueを返す。
    bool usi_cmdexec(const std::string& cmd);

	// ファイルからUSIコマンドをコマンドキューに積む。
	void enqueue_command_from_file(std::istringstream& is);

	/*
		📓 Stochastic Ponderの実装について

		Stochastic Ponderはdlshogiで最初に実装された機能。
		やねうら王では、以下のように実装している。このため、Stockfishと差異が生じる。

		1. GUIから送られてきた"position"コマンドのコマンドラインを丸ごと保存しておく。
		2. GUIから送られてきた"go ponder"コマンドのコマンドラインを丸ごと保存しておく。
		3. GUIから"go ponder"が送られてきたときに、1.のmoves節にある最後の指し手を除き、その局面から探索する。
		   指し手履歴がない場合は、元の局面で通常のponderを行う。
		4. GUIから"ponderhit"が送られてきたときに、2.で保存しておいたコマンド列から"ponder"の文字列を取り除き(無視して)実行する。
	*/

	// 上記1.
	std::string last_position_cmd_string = "position startpos";

	// 上記2.
	std::string last_go_cmd_string;

    // 今回のponderで実際に1手戻した場合だけ、ponderhit時に元の局面へ戻す。
    bool stochastic_ponder_rewound = false;
    // stop後に同じponderを再開する場合、巻き戻し済みの手順を区別する。
    std::string stochastic_ponder_rewound_history;
#endif
};

#if !STOCKFISH
#if defined(__EMSCRIPTEN__)
// --------------------
// 🌈 yaneuraou.wasm 用のヘルパー 🌈
// --------------------

/*
	📝 wasmではUSIEngine::loop()が即座にreturnするので、起動処理もすぐに抜ける。起動処理はEngineとUSIEngineを
	    std::unique_ptrのlocal変数として持っているため、そのまま抜けると両者が解体され、
	    以後JS側からusi_command()を呼んでも実体が無い。
	    (解体時にThread::~Thread()がjoinするため、メインスレッドが停止する危険もある。)

	    そこでmain()からこの関数にmoveし、プロセス終了までインスタンスを保持する。
*/
void wasm_keep_alive(std::unique_ptr<IEngine> engine, std::unique_ptr<USIEngine> usi);

// wasm_keep_alive()で保持しているUSIEngineを返す。未登録ならnullptr。
USIEngine* wasm_usi_instance();
#endif
#endif

} // namespace YaneuraOu

#endif // #ifndef USI_H_INCLUDED
