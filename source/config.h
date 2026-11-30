#ifndef CONFIG_H_INCLUDED
#define CONFIG_H_INCLUDED

// NUMAなどで使うWindows 7以降のAPIを、最初のWindowsヘッダーから宣言させる。
// ヘッダーを読み込んだ後で対象バージョンを上げても、宣言は追加されない。
#if defined(_WIN32) && (!defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0601)
    #undef _WIN32_WINNT
    #define _WIN32_WINNT 0x0601
#endif

// ============================================================
//
//  やねうら王プロジェクト
//  公式ブログ : http://yaneuraou.yaneu.com/
//  GitHub     : https://github.com/yaneurao/YaneuraOu
//  Wiki       : https://github.com/yaneurao/YaneuraOu/wiki
//
// ============================================================

// 思考エンジンのバージョンとしてUSIプロトコルの"usi"コマンドに応答するときの文字列。
// ただし、この値を数値として使用することがあるので数値化できる文字列にしておく必要がある。
#if !defined(ENGINE_VERSION)

#define ENGINE_VERSION "9.96git"

#endif
// USE_LAZY_EVALUATE: 未指定なら無効、-Dのみなら1（従来動作）。
// 2以上なら、対応するNNUE特徴量で計算済み累積器を最大その手数まで遡る。
// 従来型評価関数では、値によらず従来どおり有効・無効だけを切り替える。
#if defined(USE_LAZY_EVALUATE) && USE_LAZY_EVALUATE < 1
    #error USE_LAZY_EVALUATE must be a positive integer; omit it to disable lazy evaluation
#endif

// --------------------
//  思考エンジンの種類
// --------------------


// やねうら王の思考エンジンとしてリリースする場合、以下から選択。(どれか一つは必ず選択しなければならない)
// ここに書かれていないエンジンもあるのでMakefileを見ること。
// オリジナルの思考エンジンをユーザーが作成する場合は、USER_ENGINE を defineして 他のエンジンのソースコードを参考に
//  engine/user-engine/ フォルダの中身を書くべし。

//#define YANEURAOU_ENGINE_DEEP            // ふかうら王
//#define YANEURAOU_ENGINE_NNUE            // やねうら王 通常探索部 NNUE評価関数
//#define YANEURAOU_ENGINE_KPPT            // やねうら王 通常探索部 KPPT評価関数
//#define YANEURAOU_ENGINE_KPP_KKPT        // やねうら王 通常探索部 KPP_KKPT評価関数
//#define YANEURAOU_ENGINE_MATERIAL        // やねうら王 通常探索部 駒得評価関数
//#define TANUKI_MATE_ENGINE               // tanuki- 詰め将棋solver  (2017/05/06～)
//#define YANEURAOU_MATE_ENGINE            // やねうら王 詰将棋solver (2020/12/29～)
//#define USER_ENGINE                      // ユーザーの思考エンジン


// --------------------
//  CPUの種類、CPU拡張命令の使用の有無
// --------------------


// USE_AVX512VNNI : TARGET_CPUの表示とUSE_AVX512の有効化に使う。
//                  VNNI命令を使うには別途USE_VNNIとコンパイラーの対応設定が必要。
// USE_AVX512     : AVX-512(サーバー向けSkylake以降)でサポートされた命令を使うか。
// USE_AVX2       : AVX2(Haswell以降)でサポートされた命令を使うか。
// USE_SSE42      : SSE4.2でサポートされた命令を使うか。
// USE_SSE41      : SSE4.1でサポートされた命令を使うか。_mm_testz_si128など。
// USE_SSE2       : SSE2  でサポートされた命令を使うか。
// NO_SSE         : SSEは使用しない。
// (Windowsの64bit環境だと自動的にSSE2は使えるはず)
// POPCNTはSSE4.2とは別のCPU機能なので、コンパイラーのターゲット設定でも確認すること。
// noSSE ⊂ SSE2 ⊂ SSE4.1 ⊂ SSE4.2 ⊂ AVX2 ⊂  AVX-512

// Visual Studioのプロジェクト設定で「構成のプロパティ」→「C / C++」→「コード生成」→「拡張命令セットを有効にする」
// のところの設定の変更も忘れずに。

// ターゲットCPUのところだけdefineしてください。(残りは自動的にdefineされます。)

//#define USE_AVX512VNNI
//#define USE_AVX512
//#define USE_AVX2 1
//#define USE_SSE42
//#define USE_SSE41
//#define USE_SSSE3
//#define USE_SSE2 1
//#define NO_SSE

// BMI2命令を使う/使わない

// AVX2環境でBMI2が使えるときに、BMI2対応命令を使うのか(ZEN/ZEN2ではBMI2命令は使わないほうが速い)
// AMDのRyzenシリーズ(ZEN1/ZEN2)では、BMI2命令遅いので、これを定義しないほうが速い。
//#define USE_BMI2


// ---------------------
//  探索に関する設定
// ---------------------

// やねうら王の基本探索部(Stockfishを参考に書いたもの)を用いる。
// #define YANEURAOU_ENGINE


// Timerクラスに、今回の思考時間を計算する機能を追加するか。
// #define USE_TIME_MANAGEMENT


// Position classにcorrection historyで用いるような
// materialKey,pawnKey,minorPieceKey,nonPawnKeyが追加される。
// #define USE_PARTIAL_KEY


// ---------------------
//  評価関数関連の設定
// ---------------------


// 評価関数を使う構成で定義する。
// 必要なインターフェースは評価関数の種類によって異なる。宣言はevaluate.hを参照。
//#define USE_EVAL


// 協力詰め用思考エンジンなどで評価関数を使わないときにまで評価関数用のテーブルを
// 確保するのはもったいないので、そのテーブルを確保するかどうかを選択するためのオプション。
// 評価関数を用いるなら、どれか一つを選択すべし。

// 「○」がついているもの..実装済み
// 「△」がついているもの..参考実装。
// 「×」がついているもの..実装予定なし
// 「？」がついているもの..実装するかも
// 「！」がついているもの..かつて実装していたがサポートを終了したもの。

// #define EVAL_MATERIAL  // ○  駒得のみの評価関数 ※4
// #define EVAL_PP        // ×  ツツカナ型 2駒関係(開発予定なし)
// #define EVAL_KPP       // ！  Bonanza型 3駒関係、手番なし
// #define EVAL_KPPT      // ○  Bonanza型 3駒関係、手番つき(Apery WCSC26相当)
// #define EVAL_KPP_KKPT  // ○  KK手番あり + KKP手番あり + KPP手番なし(Ponanza WCSC26相当？)
// #define EVAL_NNUE      // ○  従来NNUE
// #define EVAL_SFNN      // ○  SFNN
// #define EVAL_KPP_PPT   // ×  PP手番あり + KKP手番あり + KPP手番なし(実装、途中まで)※1
// #define EVAL_KPPP_KKPT // ！  KKP手番あり + KPP手番なし + KPPP(4駒関係)手番なし。→　※2,※3
// #define EVAL_KPPPT     // ！  KPPP(4駒関係)手番あり。→　※2,※3
// #define EVAL_PPET      // ×  技巧型 2駒+利き+手番(実装予定なし)
// #define EVAL_KKPPT     // ！  KKPP型 4駒関係 手番あり。※3
// #define EVAL_KKPP_KKPT // ！  KKPP型 4駒関係 手番はKK,KKPTにのみあり。※3

// ※1 : KPP_PPTは、差分計算が面倒で割に合わないことが判明したのでこれを使うぐらいならKPP_KKPTで十分だという結論。
// ※2 : 旧実装では差分計算がなく遅かった。現在はサポートしていない。
// ※3 : 旧実装では、シンボルの値に対象とする玉の升数を指定していた。現在はサポートしていない。
// ※4 : MATERIAL_LEVELというシンボルで評価関数のタイプを選択できる。
//       #define MATERIAL_LEVEL 1 なら、駒得のみの評価関数
//       #define MATERIAL_LEVEL 2 なら…
//       → eval/material/evaluate_material.cppに定義があるのでそちらを見ること。

// CLASSIC_EVAL(Material,KPPT,KPP_KKPT,CLASSIC NNUE)を使う時には、これをdefineすること。
// EVAL_SFNNを使うときはdefineしてはならない。
// #define USE_CLASSIC_EVAL

// StateInfoに駒割り評価値を保持し、局面設定時の計算とdo_move()時の差分更新を行う。
// 駒価値テーブル・SEE・MovePickerは、この指定によらず利用できる。
// #define USE_MATERIAL_VALUE

// 従来の評価関数ファイルと互換のBonaPiece入力番号を使う構成。
// 着手差分はWorkerのDirtyPieceに記録し、入力番号の生成は評価側で行う。
//#define USE_BONA_PIECE

// 評価関数で金と小駒の成りを区別する
// 駒の特徴量はBonaPiece。これはBonanzaに倣っている。
// このオプションを有効化すると、金と小駒の成りを区別する。(Bonanzaとは異なる特徴量になる)
// #define DISTINGUISH_GOLDS

// エンジンオプションをコンパイル時に指定したい時に用いる。
// ";"で区切って複数指定できる。
// #define ENGINE_OPTIONS "FV_SCALE=24;BookFile=no_book"

// ---------------------
//  置換表絡みの設定
// ---------------------

// HASH_KEY_BITSで、Position::key()などが返すHASH_KEYの幅を64/128/256bitから選ぶ。
// 定跡生成など、局面が厳密に合致しているかを調べる用途で拡張キーを使う。
// TTのキー型Keyはこの設定によらず64bit固定で、拡張キーからは下位64bitを渡す。
// 注意 : ふかうら王で、スーパーテラショック定跡の生成を行う時は、HASH_KEY_BITSを128に設定すること。
//#define HASH_KEY_BITS 64

// TTのClusterはtt.cppで定義された固定レイアウトで、3個のTTEntryとキーを32バイトに収める。
// TT_CLUSTER_SIZEによるエントリー数の切り替えはサポートしていない。

// ---------------------
//  詰将棋ルーチン関係の設定
// ---------------------

// 1手詰め判定ルーチンを用いるか。
// LONG_EFFECT_LIBRARYが有効なときは、利きを利用した高速な一手詰め。
// LONG_EFFECT_LIBRARYが無効なときは、Bonanza6風の一手詰め。
//#define USE_MATE_1PLY


// MateSolver(奇数手詰めルーチン)を用いるか。
// これをdefineするとMateSolverが使えるようになる。
// ※　同時にUSE_MATE_1PLYがdefineされていないといけない。
//#define USE_MATE_SOLVER


// df-pn詰将棋ルーチンを用いるか。
// これをdefineするとMate::Dfpnクラスが使えるようになる。(開発中)
// ※　同時にUSE_MATE_1PLYがdefineされていないといけない。
//#define USE_MATE_DFPN


// ---------------------
//  定跡に関する設定
// ---------------------


// 定跡を作るコマンド("makebook")を有効にする。
// #define ENABLE_MAKEBOOK_CMD


// ---------------------
//  高速化に関する設定
// ---------------------

// トーナメント(大会)用のビルド。テストコマンドとASSERTを無効化する。対象CPUは別途ビルド設定で選ぶ。
// #define FOR_TOURNAMENT

// ---------------------
// ふかうら王(dlshogi互換エンジン)に関する設定。
// ---------------------


// ふかうら王で、ONNXRUNTIMEを用いて推論を行うときは、これをdefineすること。
// ※　GPUがなくても動作する。
//#define ONNXRUNTIME

// ふかうら王でTensorRTを使う時はこちら。
//#define TENSOR_RT

// ふかうら王でCore MLを使う時はこちら。
// ※　Mac専用。
//#define COREML

// ---------------------
// デバッグに関する設定
// ---------------------


// assertのレベルを6段階で。
//  ASSERT_LV 0 : assertなし(全体的な処理が速い)
//  ASSERT_LV 1 : 軽量なassert
//  　　　…
//  ASSERT_LV 5 : 重度のassert(全体的な処理が遅い)
// あまり重度のassertにすると、探索性能が落ちるので時間当たりに調べられる局面数が低下するから
// そのへんのバランスをユーザーが決めれるようにこの仕組みを導入。

//#define ASSERT_LV 3

// ASSERTのリダイレクト
// ASSERTに引っかかったときに、それを"Error : x=1"のように標準出力に出力する。

//#define USE_DEBUG_ASSERT


// USI拡張コマンドの"test"コマンドを有効にする。
// 非常にたくさんのテストコードが書かれているのでコードサイズが膨らむため、
// 思考エンジンとしてリリースするときはコメントアウトしたほうがいいと思う。

//#define ENABLE_TEST_CMD


// ---------------------
// その他、オプション機能
// ---------------------


// 長い利き(遠方駒の利き)のライブラリを用いるか。
// 超高速1手詰め判定などではこのライブラリが必要。
// do_move()のときに利きの差分更新を行なうので、do_move()は少し遅くなる。(その代わり、利きが使えるようになる)
// #define LONG_EFFECT_LIBRARY


// PVの出力時の千日手に関する出力をすべて"rep_draw"に変更するオプション。
// GUI側が、何らかの都合で"rep_draw"のみしか処理できないときに用いる。
// #define PV_OUTPUT_DRAW_ONLY


// 千日手検出を簡略化する
// 💡同一局面の4回目の出現ではなく、2回目の出現で千日手として扱う。
//    これを無効化するとR5～10程度弱くなるが、これをオンにすると優等局面で評価値31111が出力されたりするので、
//    検討目的なら、これをオンにするのは好ましくないかも知れない。
// #define ENABLE_QUICK_DRAW

// PolicyBookを使うのか？
// TODO : ⇨ PolicyBookについて、記事を書く。
// #define USE_POLICY_BOOK

// PolicyBookの局後学習を有効化するのか？
// TODO : ⇨ PolicyBookの局後学習について、記事を書く。
// #define ENABLE_POLICY_BOOK_LEARN

// NNUE評価関数の実行ファイルへの埋め込み(incbinを用いる)
// ⚠ ビルドするときにsourceフォルダ直下に"nn.bin"を配置すること。
// ENABLE_SFNN_16BIT_WEIGHTを指定する場合は、代わりに"nn16.bin"を配置する。
// #define NNUE_EMBEDDING

// このシンボルはStockfishの元のコードを示すのに用いる。
// 定義してもビルドエラーになる。
// #define STOCKFISH

// SFNN_XXXはEVAL_SFNN、NNUE_XXXはEVAL_NNUEとして排他的に構成する。

// ===============================================================
// ここ以降では、↑↑↑で設定した内容に基づき必要なdefineを行う。
// ===============================================================

// 最大探索深さとPositionが保持するStateInfoの数（初期局面・過去の履歴を含む）。
// 詰将棋では2000手の探索と詰み判定用の補助着手を収める固定長領域、
// 通常探索では246手と512枠のリングバッファを使う。
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
constexpr int MAX_PLY_NUM = 2000;
constexpr int POSITION_HISTORY_SIZE = 2048;
#else
constexpr int MAX_PLY_NUM = 246;
constexpr int POSITION_HISTORY_SIZE = 512;
#endif

// デバッグ時の標準出力への局面表示などに日本語文字列を用いる。
#define PRETTY_JP

// --------------------
// release configurations
// --------------------



// --- 通常の思考エンジンとして実行ファイルを公開するとき用の設定集

#if defined(YANEURAOU_ENGINE_MATERIAL) || defined(YANEURAOU_ENGINE_KPPT) || defined(YANEURAOU_ENGINE_KPP_KKPT) || defined(YANEURAOU_ENGINE_NNUE) || defined(YANEURAOU_ENGINE_SFNN)

	#define YANEURAOU_ENGINE
	#if !defined(YANEURAOU_ENGINE_SFNN)
		#define USE_CLASSIC_EVAL
	#endif
	#define USE_PARTIAL_KEY
	#define USE_MATERIAL_VALUE
	#define USE_BONA_PIECE
	#define USE_MATE_1PLY
	#define USE_MATE_SOLVER
	#define USE_MATE_DFPN
	#define USE_TIME_MANAGEMENT
	#define USE_EVAL

	// 定跡関連コマンド
	#define ENABLE_MAKEBOOK_CMD

	#if (defined(YANEURAOU_ENGINE_NNUE) || defined(YANEURAOU_ENGINE_SFNN)) && !defined(NNUE_EMBEDDING)
		// NNUE_EMBEDDING_OFFは評価関数データの実行ファイルへの埋め込みを無効にする。
		// 外部ファイルからの読み込みを有効化するための指定ではない。
		// Stockfishもやねうら王も、埋め込みの有無にかかわらず外部ファイルを読み込める。
		#define NNUE_EMBEDDING_OFF
	#endif

	// デバッグ絡み
	//#define ASSERT_LV 3
	//#define USE_DEBUG_ASSERT

	#define ENABLE_TEST_CMD

	//#define LONG_EFFECT_LIBRARY

	// -- 各評価関数ごとのconfiguration

	#if defined(YANEURAOU_ENGINE_MATERIAL)
		#define EVAL_MATERIAL

		#if !defined(MATERIAL_LEVEL)
			#define MATERIAL_LEVEL 001
		#endif

		// 実験用評価関数
		// 駒得評価関数の拡張扱いをする。
		#if MATERIAL_LEVEL >= 002
			// evaluate()のために利きが必要。
			#define LONG_EFFECT_LIBRARY
		#endif
	#endif

	#if defined(YANEURAOU_ENGINE_KPPT)
		#define EVAL_KPPT
	#endif

	#if defined(YANEURAOU_ENGINE_KPP_KKPT)
		#define EVAL_KPP_KKPT
	#endif

	#if (defined(YANEURAOU_ENGINE_NNUE) || defined(YANEURAOU_ENGINE_SFNN))
		#if defined(YANEURAOU_ENGINE_SFNN)
			#define EVAL_SFNN
		#else
			#define EVAL_NNUE
		#endif

		// NNUEの使いたい評価関数アーキテクチャの選択
		//
		// EVAL_NNUE_HALFKP256  : 標準NNUE型(評価関数ファイル60MB程度)
		// EVAL_NNUE_KP256      : KP256(評価関数1MB未満)
		// EVAL_NNUE_HALFKPE9   : 標準NNUE型のおよそ9倍(540MB程度)

		//#undef EVAL_NNUE_KP256
		//#define EVAL_NNUE_HALFKPE9

		// #define EVAL_NNUE_HALFKP256
		// #define EVAL_NNUE_KP256
		// #define EVAL_NNUE_HALFKPE9
	#endif

#endif // defined(YANEURAOU_ENGINE_KPPT) || ...

// --- Deep Learning系のエンジン ふかうら王(dlshogi互換エンジン)

#if defined(YANEURAOU_ENGINE_DEEP)

	#define EVAL_DEEP "DL"
	#define USE_EVAL
	#define USE_TIME_MANAGEMENT
	#define USE_MATE_1PLY
	#define USE_MATE_SOLVER
	#define USE_MATE_DFPN
	#define ENABLE_TEST_CMD

	// 勝率の集計を行う型としてdouble型を用いる。
	#define WIN_TYPE_DOUBLE

	 //#define ASSERT_LV 3
#endif

// --- tanuki-詰将棋エンジンとして実行ファイルを公開するとき用の設定集

#if defined(TANUKI_MATE_ENGINE)
	#define USE_CLASSIC_EVAL
	#define USE_MATE_1PLY
	//#define LONG_EFFECT_LIBRARY
	#define ENABLE_TEST_CMD
#endif

// --- やねうら王詰将棋エンジンとして実行ファイルを公開するとき用の設定集

#if defined(YANEURAOU_MATE_ENGINE)
	#define USE_CLASSIC_EVAL
	#define USE_MATE_1PLY
	//#define LONG_EFFECT_LIBRARY
	#define USE_MATE_SOLVER
	#define USE_MATE_DFPN
	#define ENABLE_TEST_CMD
#endif


// --- ユーザーの自作エンジンとして実行ファイルを公開するとき用の設定集

#if defined(USER_ENGINE)
	//#define USE_EVAL
	//#define EVAL_MATERIAL
#endif

// --------------------
//   for tournament
// --------------------

// トーナメント(大会)用に、対局に不要なものをすべて削ぎ落とす。
#if defined(FOR_TOURNAMENT)
	#undef ASSERT_LV
	#undef ENABLE_TEST_CMD

	// 千日手検出を簡略化する
	#define ENABLE_QUICK_DRAW
#endif

// ふかうら王のネイティブビルドは汎用プールを使用する。
// 旧実装との比較にはYANEURAOU_LEGACY_DEEPを指定する。
#if defined(YANEURAOU_ENGINE_DEEP) && !defined(__EMSCRIPTEN__) && !defined(YANEURAOU_LEGACY_DEEP) && !defined(YANEURAOU_GENERIC_DEEP)
#define YANEURAOU_GENERIC_DEEP
#endif

// やねうら王詰将棋エンジンもネイティブでは汎用プールを使用する。
// 従来版との比較にはYANEURAOU_LEGACY_MATEを指定する。
#if defined(YANEURAOU_MATE_ENGINE) && !defined(__EMSCRIPTEN__) && !defined(YANEURAOU_LEGACY_MATE) && !defined(YANEURAOU_GENERIC_MATE)
#define YANEURAOU_GENERIC_MATE
#endif

// tanuki-詰将棋エンジンのネイティブビルドも汎用プールを使用する。
#if defined(TANUKI_MATE_ENGINE) && !defined(__EMSCRIPTEN__) && !defined(YANEURAOU_LEGACY_TANUKI) && !defined(YANEURAOU_GENERIC_TANUKI)
#define YANEURAOU_GENERIC_TANUKI
#endif

// 通常探索は専用Workerを直接生成する。Wasmと旧ふかうら王同時ビルドは従来経路を使用する。
#if defined(YANEURAOU_ENGINE) && !defined(__EMSCRIPTEN__) && !defined(YANEURAOU_LEGACY_DEEP)
#define YANEURAOU_DIRECT_WORKER
#endif

// --------------------
//      configure
// --------------------

// --- assertion tools

// DEBUGビルドでないとassertが無効化されてしまうので無効化されないASSERT
// 故意にメモリアクセス違反を起こすコード。
// USE_DEBUG_ASSERTが有効なときには、ASSERTの内容を出力したあと、3ミリ秒待ってから
// アクセス違反になるようなコードを実行する。
#if !defined (USE_DEBUG_ASSERT)
#define ASSERT(X) { if (!(X)) *(int*)1 = 0; }
#else
#include <iostream>
#include <chrono>
#include <thread>
#define ASSERT(X) { if (!(X)) { std::cout << "\nError : ASSERT(" << #X << "), " << __FILE__ << "(" << __LINE__ << "): " << __func__ << std::endl; \
 std::this_thread::sleep_for(std::chrono::microseconds(3000)); *(int*)1 =0;} }
#endif

// ASSERT LVに応じたassert
#if !defined(ASSERT_LV)
#define ASSERT_LV 0
#endif

#define ASSERT_LV_EX(L, X) { if (L <= ASSERT_LV) ASSERT(X); }
#define ASSERT_LV1(X) ASSERT_LV_EX(1, X)
#define ASSERT_LV2(X) ASSERT_LV_EX(2, X)
#define ASSERT_LV3(X) ASSERT_LV_EX(3, X)
#define ASSERT_LV4(X) ASSERT_LV_EX(4, X)
#define ASSERT_LV5(X) ASSERT_LV_EX(5, X)

// memoryがalignされているかのassert
#define ASSERT_ALIGNED(ptr, alignment) assert(reinterpret_cast<uintptr_t>(ptr) % alignment == 0)

// --- output for Japanese notation

// PRETTY_JPが定義されているかどうかによって三項演算子などを使いたいので。
#if defined (PRETTY_JP)
constexpr bool pretty_jp = true;
#else
constexpr bool pretty_jp = false;
#endif

// --- PolicyBook

// PolicyBookを使うときは、hash keyを128bitにする。局面のhash keyが衝突してしまうとまずいので…。
#if defined(USE_POLICY_BOOK)
#define HASH_KEY_BITS 128
#endif

// --- hash key bits

// HASH_KEY および HASH_KEY_BITSの定義。
#if !defined(HASH_KEY_BITS)
#define HASH_KEY_BITS 64
#endif

// ----------------------------
//      CPU environment
// ----------------------------

// ターゲットが64bitOSかどうか
#if (defined(_WIN64) && defined(_MSC_VER)) || (defined(__GNUC__) && defined(__x86_64__)) || defined(IS_64BIT)
	constexpr bool Is64Bit = true;
	#ifndef IS_64BIT
		#define IS_64BIT
	#endif
#else
	constexpr bool Is64Bit = false;
#endif

// TARGET_CPU、Makefileのほうで"ZEN2"のようにダブルコーテーション有りの文字列として定義されているはずだが、
// それが定義されていないならここでUSE_XXXオプションから推定する。
#if !defined(TARGET_CPU)
	#if defined(USE_BMI2)
	#define BMI2_STR "BMI2"
	#else
	#define BMI2_STR ""
	#endif

	#if defined(USE_AVX512VNNI)
	#define TARGET_CPU "AVX512VNNI" BMI2_STR
	#elif defined(USE_AVX512)
	#define TARGET_CPU "AVX512" BMI2_STR
	#elif defined(USE_AVX2)
	#define TARGET_CPU "AVX2" BMI2_STR
	#elif defined(USE_SSE42)
	#define TARGET_CPU "SSE4.2"
	#elif defined(USE_SSE41)
	#define TARGET_CPU "SSE4.1"
	#elif defined(USE_SSSE3)
	#define TARGET_CPU "SSSE3"
	#elif defined(USE_SSE2)
	#define TARGET_CPU "SSE2"
	#elif defined(USE_NEON_DOTPROD)
	#define TARGET_CPU "ARMV8_DOTPROD"
	#elif defined(USE_NEON)
	#define TARGET_CPU "ARMV8"
	#else
	#define TARGET_CPU "noSSE"
	#endif
#endif

#if defined(EVAL_NNUE) && defined(EVAL_SFNN)
#error EVAL_NNUE and EVAL_SFNN are mutually exclusive.
#endif

// 上位のCPUをターゲットとするなら、その下位CPUの命令はすべて使えるはずなので…。

#if defined (USE_AVX512VNNI)
#define USE_AVX512
#endif

#if defined (USE_AVX512)
#ifndef USE_AVX2
#define USE_AVX2 1
#endif
#endif

#if defined (USE_AVX2)
#define USE_SSE42
#endif

#if defined (USE_SSE42)
#define USE_SSE41
#endif

#if defined (USE_SSE41)
#define USE_SSSE3
#endif

#if defined (USE_SSSE3)
#ifndef USE_SSE2
#define USE_SSE2 1
#endif
#endif

// ----------------------------
//     evaluate function
// ----------------------------

// -- 評価関数の種類によりエンジン名に使用する文字列を変更する。
#if defined(EVAL_MATERIAL)
	#if defined(MATERIAL_LEVEL)
		// MATERIAL_LEVELの番号を"Level"として出力してやる。
		#define EVAL_TYPE_NAME "MaterialLv" + std::to_string(MATERIAL_LEVEL)
	#else
		// 適切な評価関数がないので単にEVAL_MATERIALを指定しているだけだから、EVAL_TYPE_NAMEとしては空欄でいいかと。
		#define EVAL_TYPE_NAME ""
	#endif
#elif defined(EVAL_KPPT)
	#define EVAL_TYPE_NAME "KPPT"
#elif defined(EVAL_KPP_KKPT)
	#define EVAL_TYPE_NAME "KPP_KKPT"
#elif defined(EVAL_NNUE_KP256)
	#define EVAL_TYPE_NAME "NNUE KP256"
#elif defined(EVAL_NNUE_HALFKPE9)
	#define EVAL_TYPE_NAME "NNUE halfKPE9"
	// hafeKPE9には利きが必要
	#define LONG_EFFECT_LIBRARY
	#define USE_BOARD_EFFECT_PREV
#elif defined(EVAL_SFNN)
	#define EVAL_TYPE_NAME "SFNN"
#elif defined(EVAL_NNUE) // それ以外のNNUEなので標準NNUE halfKP256だと思われる。
	#define EVAL_TYPE_NAME "NNUE"
#elif defined(EVAL_DEEP)
	#if defined(ONNXRUNTIME)
		#if defined(ORT_CPU)
			#define EVAL_TYPE_NAME "ORT_CPU-" EVAL_DEEP
		#elif defined(ORT_DML)
			#define EVAL_TYPE_NAME "ORT_DML-" EVAL_DEEP
		#else
			#define EVAL_TYPE_NAME "ORT-" EVAL_DEEP
		#endif
	#elif defined(TENSOR_RT)
		// TensorRT、長いのでTRTにしておく。TRTのバージョン、長いのでくっつけるのやめておく。
		// #define EVAL_TYPE_NAME "TRT" + std::to_string(getInferLibVersion()) + "-" EVAL_DEEP
		#define EVAL_TYPE_NAME "TRT-" EVAL_DEEP
	#elif defined(COREML)
		#define EVAL_TYPE_NAME "CoreML-" EVAL_DEEP
	#endif

#else
	#define EVAL_TYPE_NAME ""
#endif


// 盤面上の利きの数を更新するマクロ。いずれもboard_effectを加減算する。
// 着手時と巻き戻し時は別名を使うが、現在の処理は同じ。

// color = 手番 , sq = 升 , e = 利きの加算量
#define ADD_BOARD_EFFECT(color_,sq_,e1_) { board_effect[color_].e[sq_] += (uint8_t)e1_; }
// e1 = color側の利きの加算量 , e2 = ~color側の利きの加算量
#define ADD_BOARD_EFFECT_BOTH(color_,sq_,e1_,e2_) { board_effect[color_].e[sq_] += (uint8_t)e1_; board_effect[~color_].e[sq_] += (uint8_t)e2_; }

// undo_move()での巻き戻し時用。
#define ADD_BOARD_EFFECT_REWIND(color_,sq_,e1_) { board_effect[color_].e[sq_] += (uint8_t)e1_; }
#define ADD_BOARD_EFFECT_BOTH_REWIND(color_,sq_,e1_,e2_) { board_effect[color_].e[sq_] += (uint8_t)e1_; board_effect[~color_].e[sq_] += (uint8_t)e2_; }

#endif // if !defined(CONFIG_H_INCLUDED)
