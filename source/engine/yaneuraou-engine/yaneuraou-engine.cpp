#include "../../config.h"

#if defined(YANEURAOU_ENGINE)
#if !STOCKFISH

#include "yaneuraou-engine.h"

#include "../../evaluate.h"
#include "../../usi.h"

namespace YaneuraOu {

YaneuraOuEngine::YaneuraOuEngine() :
    network(numaContext) {}

void YaneuraOuEngine::go(Search::LimitsType& limits) {
    ASSERT_LV3(limits.perft == 0);
    verify_network();
    threads.start_thinking(options, pos, limits);
}

// 🌈 "ponderhit"に対する処理。
void YaneuraOuEngine::set_ponderhit(bool b) {

	// 📝 ponderhitしたので、やねうら王では、
    //     現在時刻をtimer classに保存しておく必要がある。
	// 💡 ponderフラグを変更する前にこちらを先に実行しないと
	//     ponderフラグを見てponderhitTimeを参照して間違った計算をしてしまう。
    if (!threads.empty())
    {
        auto* manager = threads.main_manager();
        manager->tm.ponderhitTime = now();
        manager->ponder = b;
    }
}

// 置換表の割り当て
void YaneuraOuEngine::set_tt_size(usize mb){
	wait_for_search_finished();
	tt.resize(mb, threads, hashNeedsReallocation);
    hashNeedsReallocation = false;
}

// 置換表の使用率を返す。
// 🌈 やねうら王では派生class側でget_hashfull()を実装する。
int YaneuraOuEngine::get_hashfull(int maxAge) const
{
	return tt.hashfull(maxAge);
}

// utility functions
// 補助関数

/* // STOCKFISH
void Engine::trace_eval() const {
    std::unique_ptr<Position> p = std::make_unique<Position>();
    p->set(pos.fen(), options["UCI_Chess960"]);

    verify_network();

    sync_cout << "\n" << Eval::trace(*p, *network) << sync_endl;
}
*/
void YaneuraOuEngine::trace_eval() const {
    Position p;
    p.set(pos.sfen());

    verify_network();

    //sync_cout << "\n" << Eval::trace(p, *network) << sync_endl;
	// TODO あとで
}

// 現在の局面の評価値を出力する。
Value YaneuraOuEngine::evaluate() const {
	verify_network();
    return Eval::evaluate(*network, pos);
}

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<YaneuraOuEngine>();
}

} // namespace YaneuraOu

#endif // !STOCKFISH
#endif // defined(YANEURAOU_ENGINE)
