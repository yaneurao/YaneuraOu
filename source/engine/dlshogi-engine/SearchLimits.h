#ifndef DLSHOGI_SEARCH_LIMITS_H_INCLUDED
#define DLSHOGI_SEARCH_LIMITS_H_INCLUDED

#include "../../config.h"

#if defined(YANEURAOU_ENGINE_DEEP)
#include <atomic>

#include "../../timeman.h"
#include "../../types.h"
#include "dlshogi_types.h"

namespace dlshogi {

struct Node;
using YaneuraOu::Color;
using YaneuraOu::TimeManagement;
using YaneuraOu::TimePoint;

	// 探索したノード数など探索打ち切り条件を保持している。
	// ※　dlshogiのstruct po_info_t。
	//     dlshogiではglobalになっていた探索条件に関する変数もこの構造体に含めている。
	struct SearchLimits
	{
		// --- ↓今回のgoコマンド後に決定した値

		// 探索を打ち切る探索ノード数
		// 探索したノード数
		// 0 なら制限されていない。これが0以外の時は、↓↓の項目が有効。
		NodeCountType nodes_limit = 0;

		// 探索している時間を計測する用のtimer
		// 探索開始時にresetされる。
		// →　やねうら王ではtime_managerで行うので削除。
		//Timer begin_time;

		// 持ち時間制御用
		TimeManagement time_manager;

		// 思考時間の延長が可能なのか。
		// ※　思考時間が固定ではなく、ノード数固定でもないなら、探索の状況によっては時間延長してもよい。
		//bool extend_time;
		// →　やねうら王のtime managerを用いるので不要。

		// 思考時間固定
		// movetimeが反映される。これはgoコマンドの時に付与されているmovetimeの値。
		// 0なら、movetimeによる思考時間制限はない。
		TimePoint movetime;

		// "go infinite"されているか。("stop"がくるまで思考を継続する)
		bool infinite;

		// -- 探索開始局面の情報

		// 今回の探索のrootColor
		// ※　draw_valueなどの実装のためにこここに持っておく必要がある。
		Color root_color;

		// 探索開始局面
		// hashfullの計測用にここに持っておく必要がある。
		Node* current_root;

		// --- ↓これだけ探索中に書き換える。(増えていく) 
		
		// 現在の探索ノード数
		// これは"go","go ponder"に対してゼロに初期化される。
		// 前回、rootの局面に対して訪問していた回数は考慮されない。
		std::atomic<NodeCountType> nodes_searched{0};

		// 探索停止フラグ。これがtrueになれば探索は強制打ち切り。
		// →　やねうら王では使わない。Threads.stopかsearch_limits.interruptionを使う。
		//std::atomic<bool> uct_search_stop;

		// 最後にPVを出力した時刻(begin_time相対)
		TimePoint last_pv_print;

		// ponder mode("go ponder"コマンド)でsearch()が呼び出されているかのフラグ。
		// これがtrueのときは探索は"bestmove"を返すのを"stop"が来るまで待機しなければならない。
		// →　やねうら王では、Threads.main()->ponderを用いるのでこのフラグは使わない。
		//bool pondering;

		// 中断用フラグ
		// これがtrueになると全スレッドは探索を終了する。
		// この停止のためのチェックは、SearchInterruptionCheckerが行う。
		std::atomic<bool> interruption;

		// 現在のrootの対局開始からの手数
		int game_ply;

		// "go ponder"中であるか。
		std::atomic_bool ponder;
	};


} // namespace dlshogi

#endif // defined(YANEURAOU_ENGINE_DEEP)
#endif // DLSHOGI_SEARCH_LIMITS_H_INCLUDED
