#ifndef BOOK_H_INCLUDED
#define BOOK_H_INCLUDED

#include "../types.h"
#include "../score.h"
#include "../misc.h"
#include "../usioption.h"
#include "apery_book.h"

#include <cstdint>
#include <fstream>
#include <functional>
#include <string>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace YaneuraOu {

class IEngine;
class Position;
namespace Search { struct UpdateContext; }
namespace Test { class UnitTester; }
namespace Tools { struct Result; }



struct PackedSfen;

// 定跡処理関連のnamespace
namespace Book
{
#if !STOCKFISH
// OptionsMapを参照で使いたい時に使うproxy。(やねうら王独自拡張)
// 📝 C++ではclass memberの参照型はコンストラクタで初期化(代入)しなければならない。コンストラクタ以外で代入するには、
//     std::reference_wrapperを用いればいいのだが、これを用いる場合、operator[]がうまく処理できない。
//     そこで、operator[]を処理できるOptionsMapを用意する。これにより、コンストラクタ以外で代入できる。
class OptionsMapRef
{
public:
	// 参照のsetter/getter
	void set_ref(OptionsMap& o) { options = &o; }
	OptionsMap& get_ref() const { return *options; }

	// -- 以下のmethodはOptionsMapの同名methodに委譲する。

	const Option& operator[](const std::string& option_name) const { return (*options)[option_name]; };
	void add(const std::string& option_name, const Option& option) { return (*options).add(option_name, option); }
	bool book_options_v2() const { return (*options).book_options_v2(); }

private:
	OptionsMap* options = nullptr;
};
#endif
static const char* BookDBHeader2016_100 = "#YANEURAOU-DB2016 1.00";

// 定跡の指し手を返す時の型
struct ProbeResult {
    // bestmove (定跡にhitしなければMOVE_NONE)
    Move bestmove;
    // 定跡に記録されたcp単位の評価値。
    // Score::from_cp()で、単位を再変換せずに格納する。
    Score bestscore = 0;

    // 選択した定跡手の探索深さ。定跡以外の探索省略では0。
    int depth = 0;

    // pondermove(なければMOVE_NONE)
    Move pondermove;

	// 通常のコンストラクタ
    ProbeResult() :
        bestmove(Move::none()),
        pondermove(Move::none()) {}

	// 引数で渡されたmoveをbestmoveに設定する。
    ProbeResult(Move move) :
        bestmove(move),
        pondermove(Move::none()) {}
};

// 将棋ソフト用の標準定跡ファイルフォーマットの提案 : http://yaneuraou.yaneu.com/2016/02/05/standard-shogi-book-format/

// ある局面における指し手1つ(定跡の局面での指し手を格納するのに用いる)
// これの集合体が、ある局面の指し手集合。その集合体が、定跡ツリー。
struct BookMove
{
	// ここでの指し手表現は32bit型の指し手(Move)ではなく、16bit型の指し手(Move16)なので、
	// Position::do_move()などにはPosition::to_move()を用いて32bit化してから用いること。

	Move16 move;   // この局面での指し手
	Move16 ponder; // その指し手を指したときの予想される相手の指し手(指し手が無いときはnoneと書くことになっているので、このとMOVE_NONEになっている)

	// ↓定跡DBに以下は書かれているとは限らない。optionalな項目

	int value;     // moveを指したときの局面の評価値
	int depth;     // moveの探索深さ

	uint64_t move_count; // 何らかの棋譜集において、この指し手が採択された回数。

	// ----------------------------------------------------------------------------

	BookMove(Move16 move_, Move16 ponder_, int value_, int depth_, uint64_t move_count_)
		: move(move_), ponder(ponder_), value(value_), depth(depth_), move_count(move_count_){}

	// 定跡フォーマットの、ある局面の指し手を書いてある一行を引数lineに渡して、
	// BookMoveのオブジェクトを構築するbuilder。
	static BookMove from_string(std::string line);

	// このoperatorは、bestMoveが等しいかを判定して返す。
	bool operator == (const BookMove& rhs) const
	{
		return move == rhs.move;
	}

	// std::sort()で出現回数に対して降順ソートされて欲しいのでこう定義する。
	// また出現回数が同じ時は、評価値順に降順ソートされて欲しいので…。
	bool operator < (const BookMove& rhs) const {
		return (move_count != rhs.move_count) ? (move_count > rhs.move_count ) : (value > rhs.value);
	}
};

std::ostream& operator<<(std::ostream& os, BookMove c);

// BookMovesで返し値などに使いたいのでこれを定義しておく。
typedef std::vector<BookMove>::iterator BookMoveIterator;

// 定跡のある局面での指し手の候補集合
// メモリ上ではこれをshared_ptrでくるんで保持している。
//  → BookMovesPtr
// ある局面が定跡に登録されている局面であるかを調べる関数が
// 指し手を返すときもこのshared_ptrでくるんだものを返す。
//
// ※　このクラスのメンバ関数で、[ASYNC]とコメントに書かれているものは、
// thread safeであることが保証されている。
struct BookMoves
{
	BookMoves() {}

	// copy constructor
	// std::recursive_mutexを持っているので暗黙のコピーは不可。自前でコピーしてやる。
	BookMoves(const BookMoves& bm) { sorted = bm.sorted; moves = bm.moves; }

	// [ASYNC] BookMoveを一つ追加する
	// ただし、その局面ですでに同じmoveの指し手が登録されている場合、
	//   overwrite == true の時は、指し手の情報を上書きし、採用回数を合算する。
	//   overwrite == falseの時は、上書きされない。
	void insert(const BookMove& book_move,bool overwrite);

	// [ASYNC] BookMoveを一つ追加する。
	// 動作はinsert()とほぼ同じだが、この局面に同じ指し手は存在しないことがわかっている時に用いる。
	// こちらのほうが、同一の指し手が含まれるかのチェックをしない分だけ高速。
	void push_back(const BookMove& book_move);

	// [ASYNC] ある指し手と同じBookMoveのエントリーを探して、あればそのポインターを返す。
	std::shared_ptr<BookMove> find_move(const Move16 move) const;

	// この局面に登録されている指し手の数を返す。ロックしないため、同時に変更してはならない。
	// 指し手の数は、MAX_MOVESであるので、intの範囲で十分であるのだが、
	// std::vector.size()とコンパチでないと色んなところで警告が出てうざいのでsize_tにしておく。
	size_t size() const { return moves.size(); }

	// [ASYNC] 指し手を出現回数、評価値順に並び替える。
	// ※　より正確に言うなら、BookMoveのoperator <()で定義されている順。
	// すでに並び替わっているなら、何もしない。
	// 書き出す寸前とか、読み込んで、定跡にhitした直後とかにsort_moves()を呼び出せば良いという考え。
	void sort_moves();

	// [ASYNC] このクラスの持つ指し手集合に対して、それぞれの局面を列挙する時に用いる
	void foreach(std::function<void(BookMove&)> f);

	// -------------------------------------------------------------------

	// 以下、std::vector と同じメンバ。これらは、thread safeではない。
	// シングルスレッドで実行する文脈でだけ使うべし。

	const BookMove& operator[](size_t s) const { return moves[s]; }
	const BookMoveIterator begin() { return moves.begin(); }
	const BookMoveIterator end() { return moves.end(); }
	BookMoveIterator erase(BookMoveIterator start, BookMoveIterator last) { return moves.erase(start, last); }
	void clear() { moves.clear(); }

	// -------------------------------------------------------------------

private:
	// 候補となる指し手の集合
	std::vector<BookMove> moves;

	// ↑のmovesがsort済みであるかのフラグ。insertなどに対してfalseに変更しておき、
	// sort()を呼び出されたら、sort()して、このフラグをtrueに変更する。
	// なるべく遅延してsortしたいため。
	bool sorted = false;

	// このrecordを操作するときのrecursive_mutex
	std::recursive_mutex mutex_;
};

typedef std::shared_ptr<BookMoves> BookMovesPtr;

// sfen文字列からBookMovesPtrへの写像。(これが定跡データがメモリ上に存在するときの構造)
typedef std::unordered_map<std::string /* sfen */, BookMovesPtr > BookType;

// メモリ上にある定跡ファイル
// ・sfen文字列をkeyとして、局面の指し手へ変換するのが主な役割。(このとき重複した指し手は除外するものとする)
// ・on the flyが指定されているときは実際はメモリ上にはないがこれを透過的に扱う。
struct MemoryBook
{
    // このclassの初期化としてOptionsMapを渡してやる必要がある。
    void set_options(OptionsMap& o);

	// [ASYNC] 定跡として登録されているかを調べて返す。
	// ・見つからなかった場合、nullptrが返る。
	// ・read_book()のときにon_the_flyが指定されていれば実際にはメモリ上には定跡データが存在しないので
	// ファイルを調べに行き、BookMovesPtrをメモリ上に作って、それをくるんだBookMovesPtrを返す。
	BookMovesPtr find(const Position& pos);

	// [ASYNC] 定跡を内部に読み込む。
	// ・Aperyの定跡ファイルは"book/book.bin"だと仮定。(これはon the fly読み込みに非対応なので丸読みする)
	// ・やねうら王の定跡ファイルは、on_the_flyが指定されているとメモリに丸読みしない。
	//      Options["BookOnTheFly"]がtrueのときはon the flyで読み込むのでそれ用。
	// 　　定跡作成時などはこれをtrueにしてはいけない。(メモリに読み込まれないため)
	// ・同じファイルを二度目は読み込み動作をskipする。
	// ・filenameはpathとして"book/"を補完しないので生のpathを指定する。
	Tools::Result read_book(const std::string& filename, bool on_the_fly = false);

	// [ASYNC] 定跡ファイルの書き出し
	// ・sort = 書き出すときにsfen文字列で並び替えるのか。(書き出しにかかる時間増)
	// →　必ずソートするように変更した。
	// ・ファイルへの書き出しは、*thisを書き換えないという意味においてconst性があるので関数にconstを付与しておく。
	// また、事前にis_ready()は呼び出されているものとする。
	Tools::Result write_book(const std::string& filename /*, bool sort = false*/) const;

	// --------------------------------------------------------------------------
	//   以下のメンバは、普段は外部から普段は直接アクセスすべきではない。
	//
	//   定跡を書き換えてwrite_book()で書き出すような作業を行なうときだけアクセスする。
	// --------------------------------------------------------------------------

	// [ASYNC] book_body.find()のwrapper。book_body.find()ではなく、こちらのfindを呼び出して用いること。
	BookMovesPtr find(const std::string& sfen) const;

	// [ASYNC] メモリに保持している定跡に局面を一つ追加する。
	//   book_body[sfen] = ptr;
	// と等価。すでに登録されているとしたら、それは置き換わる。
	void append(const std::string& sfen, const Book::BookMovesPtr ptr);

	// [ASYNC] book_bodyの局面sfenに対してBookMoveを一つ追加するヘルパー関数。
	// 同じ局面に対して繰り返し、この関数を呼ぶぐらいなら、BookMovesに直接push_back()してから、このクラスのappend()を呼ぶべき。
	// overwrite : このフラグがtrueならば、その局面ですでに同じmoveの指し手が登録されている場合は上書き動作。(このとき採択回数num,win,loseは合算する)
	//             このフラグがfalseならば、その局面ですでに同じmoveの指し手が登録されている場合は何もしない。
	void insert(const std::string& sfen, const BookMove& bp , bool overwrite = true);

	// [ASYNC] 他のbookをmergeする。
	void merge(MemoryBook& book2);

	// [ASYNC] このクラスの持つ定跡DBに対して、それぞれの局面を列挙する時に用いる
	void foreach(std::function<void(const std::string& /*sfen*/, const Book::BookMovesPtr)> f);

	// 保持している局面数を返す。これは、on the flyではない状態でread_book()した時にのみ有効。
	size_t size() const { return ybb_memory_book ? static_cast<size_t>(ybb_record_count) : book_body.size(); }

protected:

	// メモリ上に読み込まれた定跡本体
	// book_body.find()の直接呼び出しは禁止
	// (Options["IgnoreBookPly"]==trueのときにplyの部分を削ってメモリに読み込んでいるため、一致しないから)
	// このクラス(MemoryBookクラス)のfind()メソッドを用いること。
	BookType book_body;

	// Apery形式の定跡も、このMemoryBookごとに独立して保持する。
	std::unique_ptr<AperyBook> apery_book;

	// ↑を操作するときのmutex
	std::recursive_mutex mutex_;

	// 末尾のスペース、"\t","\r","\n"を除去する。
	// Options["IgnoreBookPly"] == trueのときは、さらに数字も除去する。
	// sfen文字列の末尾にある手数を除去する目的。
	std::string trim(std::string input) const;

	// sfenで指定された局面の情報を定跡DBファイルにon the flyで探して、それを返すヘルパー関数。
	BookMovesPtr find_bookmoves_on_the_fly(std::string sfen);
	BookMovesPtr find_ybb_bookmoves_on_the_fly(const Position& pos);
	BookMovesPtr find_ybb_bookmoves_on_the_fly(const PackedSfen& target, uint16_t game_ply);
	BookMovesPtr find_ybb_bookmoves_in_memory(const PackedSfen& target, uint16_t game_ply);

	// メモリに丸読みせずにfind()のごとにファイルを調べにいくのか。
	// これは思考エンジン設定のOptions["BookOnTheFly"]の値を反映したもの。
	// ただし、read_book()のタイミングで定跡ファイルのopenに失敗したならfalseのままである。
	// このフラグがtrueのときは、定跡ファイルのopen自体には成功していることが保証される。
	bool on_the_fly = false;

	// 前回読み込み時のOptions["IgnoreBookPly"]の値を格納しておく。
	// これが異なるならファイルの読み直しが必要になる。
	bool ignoreBookPly = false;

	// 上のon_the_fly == trueのときに、開いている従来形式(.db)の定跡ファイルハンドル。
	std::fstream fs;

	// ybb_book == trueのときに開いている、やねうら王 バイナリ定跡DBのindex領域読み込み用file。
	// 同じ .ybb を index / moves 用に2つ開く。
	std::fstream ybb_index_fs;

	// ybb_book == trueのときに開いている、やねうら王 バイナリ定跡DBのmoves領域読み込み用file。
	// 同じ .ybb を index / moves 用に2つ開く。
	std::fstream ybb_moves_fs;

	// ybb_memory_book == trueのときに、.ybb 全体を丸読みして保持するバッファ。
	std::vector<unsigned char> ybb_index_data;

	// moves record の先頭位置。
	// .ybb の index 領域の直後。
	uint64_t ybb_moves_base = 0;

	// .ybbのindex file headerに書かれている局面レコード数。
	uint64_t ybb_record_count = 0;

	// .ybbのindex file headerに書かれているflags。
	// bit0が立っているなら、moves fileの各指し手recordにdepth(uint16)が含まれる。
	uint64_t ybb_flags = 0;

	// BookOnTheFly=trueで.ybbを開いている状態ならtrue。
	bool ybb_book = false;

	// BookOnTheFly=falseで.ybbをメモリに丸読みしている状態ならtrue。
	bool ybb_memory_book = false;

	// 開いている/丸読みしている.ybb名。エラー表示やデバッグ用。
	std::string ybb_moves_name;

	// read_book()のときに読み込んだbookの名前
	// ・on_the_fly == trueのときは、読み込む予定のファイルの名前。
	// ・二度目のread_book()の呼び出しのときにすでに読み込んである(or ファイルをopenしてある)かどうかの
	// 判定のためにファイル名を内部的に保持してある。
	std::string book_name;
	std::string pure_book_name; // book_nameからフォルダ名を取り除いたもの。

	// init()で渡されたOptionsMap
	OptionsMapRef options;
};

// 思考エンジンにおいて定跡の指し手の選択をする部分を切り出したもの。
struct BookMoveSelector
{
    // このprobe()の時に使うエンジンオプションを追加する。
	void add_options(OptionsMap& o);

    // 💡 add_options()を呼び出す場合はこのmethodの呼び出しは不要。
    void set_options(OptionsMap& options);

	// 定跡ファイルの読み込み。
	// ・各Engineのisreadyに対する初期化処理から呼び出す。
	// ・BookOnTheFlyの現在値を読み、メモリへの読み込みか都度読み込みかを選ぶ。
	// ・定跡ファイルや読み込み設定が変わっていなければ、再読み込みを省略する。
	void read_book();

	// 定跡の指し手の選択
    /*
		📓 現在の局面が定跡に登録されているかを調べる。
			・Options["USI_OwnBook"]がfalseなら、bestmoveがMove::none()のProbeResultを返す。
			・定跡の指し手の選択は、思考エンジンのオプション設定に従う。
			・戻り値はProbeResult。定跡にhitしなければbestmoveはMove::none()のまま。
			・定跡候補のPVや選択に関する情報をupdatesのコールバックへ通知する。
			・read_book()後、並列探索を開始する前に探索の制御スレッドから呼び出す。
			・同じBookMoveSelectorに対して、複数スレッドから同時に呼び出してはならない。
	*/
    ProbeResult probe(Position& pos, const Search::UpdateContext& updates);

protected:
	// メモリに読み込んだ定跡ファイル。
	// user_book1-000.db, user_book1-001.ybb, user_book1.db のように、
	// 優先定跡を複数持つことがあるので優先順に保持する。
	std::vector<std::unique_ptr<MemoryBook>> memory_books;

	// 読み込んだ定跡ファイル名。memory_books と同じ順番。
	std::vector<std::string> book_names;

	// read_book()の再読み込み判定用。
	bool book_on_the_fly = false;
	bool ignoreBookPly = false;

	// 定跡ファイル名を返す。
	// Option["BookDir"]が定跡ファイルの入っているフォルダなのでこれを連結した定跡ファイルのファイル名を返す。
	std::string get_book_name() const;

	// 優先定跡を含む定跡ファイル名を返す。先頭ほど優先度が高い。
	std::vector<std::string> get_book_names() const;

	// 優先度の高い定跡から順にprobeする。
	BookMovesPtr find_in_books(Position& pos);

	// probe()の下請け
	// forceHit == trueのときは、設定オプションの値を無視して強制的に定跡にhitさせる。(BookPvMovesの実装で用いる)
	// 注意)
	// bestMoveが合法手であることは保証される。
	// GenerateAllLegalMovesがfalseの時、歩の不成の指し手を返さないことも保証する。
	// 但し、ponderMoveが合法手であることは保証しない。
	//
	// 以下の出力引数は、この関数がtrueを返した時のみ有効。
	// isRoot     : rootPosは、最初に渡されたrootPosと同じrootの局面。
	// bestMove   : 今回選択された指し手
	// ponderMove : bestMoveの次の定跡の指し手 
	// value      : bestMoveの評価値。
	// depth      : bestMoveの定跡に記録された探索深さ。
    bool probe_impl(Position&                    rootPos,
                    bool                         isRoot,
                    const Search::UpdateContext& updates,
                    Move16&                      bestMove,
                    Move16&                      ponderMove,
                    Value&                       value,
                    int&                         depth,
                    bool                         forceHit = false);

	// 定跡のpv文字列を生成して返す。
	// m        : 局面posをこの指し手で進める
	// rest_ply : 残り出力するPVの手数
    std::string pv_builder(Position& pos, const Search::UpdateContext& updates, Move16 m, int rest_ply);

	PRNG prng;

	// init()で渡されたOptionsMap
	OptionsMapRef options;
};

// 定跡部のUnitTest
void UnitTest(Test::UnitTester& tester, IEngine& engine);
}

// 定跡関係の処理のための補助ツール群
namespace BookTools
{
// USIの"position"コマンドに設定できる文字列で、局面を初期化する。
// 例)
// "startpos"
// "startpos moves xxx ..."
// "sfen xxx"
// "sfen xxx moves yyy ..."
// また、局面を1つ進めるごとにposition_callback関数が呼び出される。
// 辿った局面すべてに対して何かを行いたい場合は、これを利用すると良い。
// 
// position_callbackは、その局面と、その局面での指し手が引数にセットされて呼び出される。
// 与えたsfenの最後の局面では、MoveはMove::none()が入って呼び出される。
void feed_position_string(Position& pos, const std::string& root_sfen,
	const std::function<void(Position&, Move)>& position_callback = [](Position&, Move) {});

// 平手、駒落ちの開始局面集
// ここで返ってきた配列の、[0]は平手のsfenであることは保証されている。
// 先頭に"sfen "とついているのでこれはPosition::set()では設定できないから注意。
// Position::set()を用いるなら先頭の"sfen"の文字列を削るか、さもなくばfeed_position_string()を用いること。
std::vector<std::string> get_start_sfens();

// "position"コマンドに設定できるsfen文字列を渡して、そこから全合法手で１手進めたsfen文字列を取得する。
// 先頭に"sfen "とついているので注意。
std::vector<std::string> get_next_sfens(std::string root_sfen);

} // namespace Book
} // namespace YaneuraOu

#endif // #ifndef INCLUDED_
