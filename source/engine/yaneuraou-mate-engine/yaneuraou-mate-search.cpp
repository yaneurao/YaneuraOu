#include "../../config.h"
#include "../../extra/tools.h"

#if defined(YANEURAOU_MATE_ENGINE)

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>

#include "../../usi.h"
#include "../../search.h"
#include "../../misc.h"
#include "../../mate/mate.h"
#include "../../mate/gps_dfpn/replay_history.h"
#include "../../mate/gps_dfpn/history_proof.h"
#include "../../mate/gps_dfpn/history_solver.h"
#include "../../mate/gps_dfpn/history_dfpn_solver.h"
#include "../../mate/gps_dfpn/history_gps_solver.h"
#include "../../mate/gps_dfpn/parallel_engine_solver.h"
#include "../../mate/gps_dfpn/recursive_witness_solver.h"
#include "../../extra/generic_numa.h"
#include "../../extra/generic_worker.h"

using namespace std;
namespace YaneuraOu {

#if defined(GPS_MOVE_COUNT_STUDY)
extern std::atomic<std::uint64_t> gps_move_count;
#endif

using namespace Mate::Dfpn;

namespace {
// Solverの種類(エンジンオプションに使う文字列)
const string position_parallel_name = "GPSdfpn";
const vector<string> solver_list = {"32bitNodeSolver", "64bitNodeSolver", "GPSExperimental", "GPSStagedExperimental",
                                    "GPSStaged3Experimental", "GPSDagExperimental", "GPSOracleExperimental",
                                    "GPSDagOracleExperimental", "GPSDagOracleTreeExperimental", "GPSDagOracleCycleExperimental",
                                    "GPSPreciseExperimental", "HistoryProofExperimental", "HistoryProofSfenExperimental",
                                    "HistoryGuidedExperimental", "HistoryGuidedSfenExperimental",
                                    "HistoryDfpnExperimental", "HistoryDfpnSfenExperimental",
                                    "HistoryDfpnFrontierExperimental", "HistoryDfpnFrontierSfenExperimental",
                                    "RecursiveWitnessExperimental", "RecursiveWitnessSfenExperimental",
                                    "HistoryDfpnIterativeExperimental", "HistoryDfpnIterativeSfenExperimental"
#if defined(GPS_DFPN_REFUTATION_STUDY)
                                    , "HistoryDfpnPairedExperimental", "HistoryDfpnPairedSfenExperimental"
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
                                    , "HistoryDfpnPairedFlatExperimental", "HistoryDfpnPairedFlatSfenExperimental"
#endif
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
                                    , position_parallel_name
#endif
                                    , "GPSHistoryExperimental"
};
const vector<string> mate_goal_list = {"AnyMate", "PreferShort", "OptimalLine"};
const string history_gps_name = "GPSHistoryExperimental";
#if !defined(GPS_DFPN_RESEARCH_OPTIONS)
const vector<string> public_solver_list = {solver_list[0], solver_list[1], position_parallel_name};
#endif
}

namespace Search {

class YaneuraOuMateWorker: public Generic::Worker {
   public:
    YaneuraOuMateWorker(Generic::ThreadPool& threads, OptionsMap& options, MateDfpnSolverInterface& solver,
                        std::mutex& completionMutex, std::condition_variable& completionCv, std::size_t index,
                        MateGoal goal, bool configurableGoal, bool configurableDfpnGoal, bool gpsGoal) :
        threads(threads), options(options), solver(solver), completionMutex(completionMutex), completionCv(completionCv),
        index(index), goal(goal), configurableGoal(configurableGoal), configurableDfpnGoal(configurableDfpnGoal), gpsGoal(gpsGoal) {}

    ~YaneuraOuMateWorker() override {
        if (searchThread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(searchMutex);
                searchShutdown = true;
            }
            searchCv.notify_one();
            searchThread.join();
        }
    }

    std::uint64_t nodes_searched() const override {
        return index == 0 && hasSearched && !rejectNullHistory ? solver.get_nodes_searched() : 0;
    }

    Position rootPos;
    LimitsType limits;
    std::atomic_bool rejectNullHistory{false};

   private:
    Generic::ThreadPool& threads;
    OptionsMap& options;
    MateDfpnSolverInterface& solver;
    std::mutex& completionMutex;
    std::condition_variable& completionCv;
    std::size_t index;
    MateGoal goal;
    bool configurableGoal;
    bool configurableDfpnGoal;
    bool gpsGoal;
    std::atomic_bool hasSearched{false};
    std::mutex searchMutex;
    std::condition_variable searchCv;
    std::function<void()> searchJob;
    bool searchBusy = false;
    bool searchShutdown = false;
    std::thread searchThread;

    // searchMutexで保護。pvPeriod == 0 は途中PVの予約なし。
    ElapsedTimer pvTimer{0};
    TimePoint pvPeriod = 0;
    TimePoint nextPv = 0;

    void print_pv(const ElapsedTimer& time) {
        auto elapsed        = std::max(TimePoint(1), time.elapsed());
        u64  nodes_searched = solver.get_nodes_searched();

        // nps算出
        u64 nps = nodes_searched * 1000 / elapsed;

        sync_cout << "info time " << elapsed << " nodes " << nodes_searched << " nps " << nps
                  << " hashfull " << solver.hashfull() << " pv"
                  << USIEngine::move(solver.get_current_pv()) << sync_endl;
    }

    void ensure_search_thread() {
        if (!searchThread.joinable())
            searchThread = std::thread([this] { search_loop(); });
    }

    void start_periodic_pv(const ElapsedTimer& time, TimePoint interval) {
        ensure_search_thread();
        std::lock_guard<std::mutex> lock(searchMutex);
        pvTimer = time;
        pvPeriod = interval;
        const auto deadline = now() + interval;
        // 以前の予約で先に起床するなら、その時に新しい予定を確認すればよい。
        if (!nextPv || deadline < nextPv)
            searchCv.notify_one();
        nextPv = deadline;
    }

    // 時間制限付き等では探索ジョブを実行し、GPSdfpnの無制限探索では
    // 途中PVだけを担当する。短い探索のたびに起床・完了待ちを繰り返さない。
    void search_loop() {
        std::unique_lock<std::mutex> lock(searchMutex);
        for (;;) {
            while (!searchShutdown && !searchBusy) {
                if (!pvPeriod) {
                    nextPv = 0;
                    searchCv.wait(lock);
                    continue;
                }
                auto remaining = nextPv - now();
                if (remaining > 0)
                    searchCv.wait_for(lock, std::chrono::milliseconds(remaining));
                else {
                    print_pv(pvTimer);
                    nextPv = now() + pvPeriod;
                }
            }
            if (searchShutdown) return;
            auto job = std::move(searchJob);
            lock.unlock();
            job();
            lock.lock();
            searchBusy = false;
            searchCv.notify_all();
        }
    }

    void start_search_job(std::function<void()> job) {
        ensure_search_thread();
        {
            std::lock_guard<std::mutex> lock(searchMutex);
            searchJob = std::move(job);
            searchBusy = true;
        }
        searchCv.notify_one();
    }

    void wait_search_job() {
        std::unique_lock<std::mutex> lock(searchMutex);
        searchCv.wait(lock, [this] { return !searchBusy; });
    }

   public:

    // このworker(探索用の1つのスレッド)の初期化
    // 📝 スレッドプールの生成・再作成後などに、ThreadPool::clear()から各スレッド上で呼ばれる。
    virtual void clear() override {}
	
    // Workerによる探索の開始
    // 📝　メインスレッドに対して呼び出される。
    //     そのあと非メインスレッドに対してstart_searching()を呼び出すのは、threads.start_searching()を呼び出すと良い。
    virtual void start_searching() override {
        hasSearched = true;
        if (rejectNullHistory.load(std::memory_order_relaxed)) {
            sync_cout << "info time 1 nodes 0 nps 0 hashfull 0 pv" << sync_endl;
            sync_cout << "info string GPS mate search with null move history is unsupported" << sync_endl;
            sync_cout << "checkmate none" << sync_endl;
            return;
        }
        // 思考エンジンからの返し値
        // 詰将棋ルーチンからMove::resign()が返ってくることはないので、この値が変化していたら返し値があったことを意味する。
        atomic<Move> move = Move::resign();

        // 探索ノード数制限
        u64 nodes_limit = limits.nodes;

        auto activeGoal = goal;
        if (gpsGoal)
            activeGoal = std::string(options["MateGoal"]) == "OptimalLine" ? MateGoal::OptimalLine : MateGoal::AnyMate;
        else if (configurableGoal || configurableDfpnGoal) {
            const auto selected = std::string(options[configurableGoal ? "RecursiveWitnessGoal" : "HistoryDfpnGoal"]);
            activeGoal = selected == mate_goal_list[1] ? MateGoal::PreferShort
                       : selected == mate_goal_list[2] ? MateGoal::OptimalLine : MateGoal::AnyMate;
        }
        MateConfig config;
        // GPSdfpn は position の全指し手を反映した現局面を詰将棋の開始局面とする。
        // 千日手はここから先だけ判定する。他のソルバーの履歴方針は変更しない。
        config.history = gpsGoal ? MateHistoryPolicy::FromRoot : MateHistoryPolicy::Legacy;
        config.max_nodes = nodes_limit;
        // 従来の履歴付きUSI試験では深さ未指定時を11手としていた。
        config.max_depth = limits.depth ? int(limits.depth)
                                      : activeGoal == MateGoal::OptimalLine && !configurableGoal && !gpsGoal
                                          ? Mate::GpsDfpn::HistoryProofSolver::DefaultProofPlies : 0;
        // このWorkerが時間切れを監視してdfpn_stop()を呼ぶ。
        // 共通APIの監視スレッドを探索ごとに重複して起動しない。
        config.max_time_ms = 0;
        config.goal = activeGoal;
        solver.set_config(config);

        // GPSdfpnの停止解除はgo()でジョブを投入する前に済ませる。
        // ここで解除すると、投入直後に届いたstopを取り消してしまう。
        if (!gpsGoal) solver.dfpn_stop(false);

#if defined(GPS_MOVE_COUNT_STUDY)
        gps_move_count.store(0, std::memory_order_relaxed);
#endif

        ElapsedTimer time;
        time.reset();                                    // 探索開始からの経過時間を記録しておく。
        TimePoint completedAt = 0;

        TimePoint lastPvOutput = 0;                      // 前回のPV出力時刻
        TimePoint pvInterval   = options["PvInterval"];  // PV出力間隔

        // USIの無制限指定はINT32_MAX。GPSdfpnは外部stopが直接届くため、
        // 時間制限がなければ途中PVの有無にかかわらずメインワーカーで探索できる。
        const bool direct = gpsGoal && (!limits.mate || limits.mate == INT32_MAX);
        if (direct)
        {
            if (pvInterval)
                start_periodic_pv(time, pvInterval);
            move = solver.mate_dfpn(rootPos);
            if (pvInterval)
            {
                // 出力中なら完了を待ち、次の局面に古いPVを出さない。
                std::lock_guard<std::mutex> lock(searchMutex);
                pvPeriod = 0;
            }
        }
        else
        {
            // 探索完了を監視側へ通知する。完了時刻は探索ジョブ終了後に参照する。
            start_search_job([&]() {
                auto result = solver.mate_dfpn(rootPos);
                {
                    std::lock_guard<std::mutex> lock(completionMutex);
                    completedAt = time.elapsed();
                    move = result;
                }
                completionCv.notify_one();
            });

            // 時間切れ判定するヘルパ
            // 将棋ではgo mateのあとmateに使う秒数が入ってきている。
            auto time_up = [&]() { return limits.mate && time.elapsed() >= limits.mate; };

            // 探索の終了を待つ
            while (!threads.stop && !time_up() && move.load() == Move::resign())
            {
                {
                    std::unique_lock<std::mutex> lock(completionMutex);
                    const auto remaining = limits.mate ? std::max(TimePoint(0), limits.mate - time.elapsed()) : 100;
                    completionCv.wait_for(lock, std::chrono::milliseconds(std::min(TimePoint(100), remaining)),
                                          [&] { return threads.stop || move.load() != Move::resign(); });
                }

                auto elapsed = time.elapsed();
                if (pvInterval && elapsed > lastPvOutput + pvInterval)
                {
                    print_pv(time);
                    lastPvOutput = time.elapsed();
                }
            }

            if (threads.stop || time_up())
                solver.dfpn_stop(true);
            wait_search_job();
        }

#if defined(GPS_MOVE_COUNT_STUDY)
        sync_cout << "info string GPS_MOVE_COUNT " << gps_move_count.load(std::memory_order_relaxed) << sync_endl;
#endif

        // 最後に必ず1回PVを出力する。
        print_pv(time);

        if (limits.mate && completedAt >= limits.mate)
        {
            sync_cout << "checkmate timeout" << sync_endl;
        }
        else if (move.load() == Move::none())
        {
            if (solver.is_out_of_memory())
            {
                sync_cout << "info string Out Of Memory." << sync_endl;
                if (const char* reason = solver.incomplete_reason())
                    sync_cout << "info string " << reason << sync_endl;
            }
            else if (const char* reason = solver.config_error())
                sync_cout << "info string " << reason << sync_endl;
            else if (const char* reason = solver.incomplete_reason())
                sync_cout << "info string " << reason << sync_endl;
            else if (nodes_limit && solver.get_nodes_searched() >= nodes_limit)
                sync_cout << "info string Exceeded NodesLimit." << sync_endl;

            sync_cout << "checkmate none" << sync_endl;  // 不明
        }
        else if (move.load() == Move::null())
        {
            // 不詰が証明された
            sync_cout << "checkmate nomate" << sync_endl;
        }
        else
        {
            auto pv = solver.get_pv();
            sync_cout << "checkmate" << USIEngine::move(pv) << sync_endl;
        }
    }
};

class YaneuraOuMateEngine: public Engine {
   public:
    ~YaneuraOuMateEngine() override { stop(); mateThreads.shutdown(); }

    std::optional<PositionSetError> set_position(const std::string& sfen,
                                                  const std::vector<std::string>& moves) override {
        startposOrigin = false;
        validatedSfenRoot = false;
        auto error = Engine::set_position(sfen, moves);
        if (!error && moves.empty()) validatedSfenRoot = true;
        return error;
    }

    std::optional<PositionSetError> set_position_from_startpos(const std::vector<std::string>& moves) override {
        startposOrigin = false;
        validatedSfenRoot = false;
        auto error = Engine::set_position(StartSFEN, moves);
        if (!error) startposOrigin = true;
        return error;
    }

    std::optional<PositionSetError> flip() override {
        startposOrigin = false;
        validatedSfenRoot = false;
        return Engine::flip();
    }

    // 由来だけを示す。null moveや千日手など手順自体の検証は別途必要。
    bool has_startpos_origin() const { return startposOrigin; }

    template<typename Solver>
    void configure_history_solver(Solver& solver, bool assumeSfenRoot = false) const {
        solver.set_history(startposOrigin, game_root_sfen, moves_from_game_root, assumeSfenRoot);
    }

    // 試験用。通常の探索ではまだ使用しない。
    Mate::GpsDfpn::ReplayHistoryStatus prepare_startpos_history(
        Position& destination, std::size_t history_limit, std::size_t future_states,
        std::vector<Mate::GpsDfpn::ExactHistoryPosition>& trace, const std::atomic<bool>* stop = nullptr) const {
        return Mate::GpsDfpn::prepare_startpos_history(startposOrigin, game_root_sfen, moves_from_game_root,
                                                       pos, destination, history_limit, future_states, trace, stop);
    }

    Mate::GpsDfpn::HistoryProofResult run_startpos_history_proof(
        int max_plies, std::uint64_t node_limit, std::size_t history_limit,
        const std::atomic<bool>* stop = nullptr, std::atomic<std::uint64_t>* progress = nullptr) const {
        return Mate::GpsDfpn::run_history_proof(startposOrigin, game_root_sfen, moves_from_game_root,
                                               pos, max_plies, node_limit, history_limit, stop, progress);
    }

    void go(LimitsType& limits) override {
        wait_for_search_finished();
        if (useHistoryGps) {
            configure_history_solver(historyGpsSolver, true);
            if (validatedSfenRoot) historyGpsSolver.set_validated_sfen_root(pos);
        }
        else if (useRecursiveWitness) configure_history_solver(recursiveWitnessSolver, assumeSfenRoot);
        else if (useHistoryDfpn) configure_history_solver(historyDfpnSolver, assumeSfenRoot);
        else if (useHistorySolver) configure_history_solver(historySolver, assumeSfenRoot);
        const bool rejectNull = rejectGpsNullMoves
            && std::find(moves_from_game_root.begin(), moves_from_game_root.end(), Move::null()) != moves_from_game_root.end();
        if (usePositionParallel) {
            // 冒頭で全ワーカーの停止を確認済み。GPSdfpnは補助スレッドに
            // ソルバー内で局面を渡し、このWorkerのpre_start_searching()は空。
            // 根の準備と空の処理のために起床・完了待ちを繰り返さない。
            auto& worker = static_cast<YaneuraOuMateWorker&>(mateThreads.worker(0));
            const bool copied = worker.rootPos.copy_mate_root_from(pos, 0);
            ASSERT_LV3(copied);
            (void) copied;
            worker.rejectNullHistory.store(rejectNull, std::memory_order_relaxed);
            worker.limits = limits;
            positionParallelSolver.dfpn_stop(false);
            mateThreads.stop = false;
            mateThreads.run_on_thread(0, [&worker] { worker.start_searching(); });
            return;
        }
        const auto rootsToPrepare = useHistoryGps ? std::size_t(1) : mateThreads.num_threads();
        for (std::size_t i = 0; i < rootsToPrepare; ++i)
            mateThreads.run_on_thread(i, [&, i] {
                auto& worker = static_cast<YaneuraOuMateWorker&>(mateThreads.worker(i));
                if (!useHistorySolver || !worker.rootPos.copy_mate_history_from(
                        pos, Mate::GpsDfpn::ValidatedHistoryLimit,
                        useRecursiveWitness ? Mate::GpsDfpn::RecursiveWitnessSolver::MaxPlies
                                            : std::max(Mate::GpsDfpn::HistoryProofSolver::MaxProofPlies,
                                                       Mate::GpsDfpn::HistoryDfpnPrototype::FrontierTestMaxPlies)))
                    worker.rootPos.copy_from(pos);
                worker.rejectNullHistory.store(rejectNull, std::memory_order_relaxed);
                worker.limits = limits;
            });
        mateThreads.wait_for_search_finished();
        mateThreads.start_thinking(!useHistoryGps);
    }

    void stop() override {
        {
            std::lock_guard<std::mutex> lock(completionMutex);
            mateThreads.stop = true;
            if (usePositionParallel) positionParallelSolver.dfpn_stop(true);
        }
        completionCv.notify_all();
    }
    void wait_for_search_finished() override { mateThreads.wait_for_search_finished(); }
    Generic::ThreadPool* get_generic_threads() override { return &mateThreads; }
    const Generic::ThreadPool* get_generic_threads() const override { return &mateThreads; }

    std::vector<std::pair<usize, usize>> get_bound_thread_count_by_numa_node() const override {
        return Generic::bound_thread_counts(numaContext.get_numa_config(), boundNodes);
    }

    std::string thread_allocation_information_as_string() const override {
        return Generic::thread_allocation_information(mateThreads.num_threads(),
                                                      thread_binding_information_as_string());
    }

   private:
    bool startposOrigin = false;
    // Engine::set_position()でSFENを検証し、指し手なしで設定できた場合に限る。
    bool validatedSfenRoot = false;
    // Workerより先に生成し、Workerを破棄した後まで保持する。
    MateDfpnSolver solver{DfpnSolverType::None};
    Mate::GpsDfpn::HistoryProofSolver historySolver;
    Mate::GpsDfpn::HistoryDfpnSolver historyDfpnSolver;
    Mate::GpsDfpn::HistoryGpsSolver historyGpsSolver;
    Mate::GpsDfpn::ParallelPositionEngineSolver positionParallelSolver;
    Mate::GpsDfpn::RecursiveWitnessSolver recursiveWitnessSolver;
    bool useHistorySolver = false;
    bool useHistoryDfpn = false;
    bool useHistoryGps = false;
    bool usePositionParallel = false;
    bool useRecursiveWitness = false;
    bool useFrontier = false;
    bool assumeSfenRoot = false;
    bool rejectGpsNullMoves = false;
    std::mutex completionMutex;
    std::condition_variable completionCv;
    Generic::ThreadPool mateThreads;
    std::vector<NumaIndex> boundNodes;

    // エンジン名
    virtual std::string get_engine_name() const override { return "YaneuraOuMateEngine"; }

    // "isready"のタイミングのcallback。時間のかかる初期化処理はここで行う。
    virtual void isready() override {
        // ソルバーを設定し直す前に、参照しているWorkerを停止・破棄する。
        stop();
        mateThreads.shutdown();
        // Sovler種別
        auto solver_type = (string) options["SolverType"];
        useHistoryGps = solver_type == history_gps_name;
        usePositionParallel = solver_type == position_parallel_name;
        if (!useHistoryGps) historyGpsSolver.release();
        if (!usePositionParallel) positionParallelSolver.alloc(0);
        assumeSfenRoot = solver_type == solver_list[12] || solver_type == solver_list[14]
                      || solver_type == solver_list[16] || solver_type == solver_list[18] || solver_type == solver_list[20]
                      || solver_type == solver_list[22];
#if defined(GPS_DFPN_REFUTATION_STUDY)
        const bool usePaired = solver_type == solver_list[23] || solver_type == solver_list[24];
        assumeSfenRoot |= solver_type == solver_list[24];
        historyDfpnSolver.set_paired_test(usePaired);
#else
        constexpr bool usePaired = false;
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
        const bool useFlatPaired = solver_type == solver_list[25] || solver_type == solver_list[26];
        assumeSfenRoot |= solver_type == solver_list[26];
        historyDfpnSolver.set_flat_paired_test(useFlatPaired);
#else
        constexpr bool useFlatPaired = false;
#endif
        const bool useGuided = solver_type == solver_list[13] || solver_type == solver_list[14];
        const bool useIterative = solver_type == solver_list[21] || solver_type == solver_list[22];
        useFrontier = solver_type == solver_list[17] || solver_type == solver_list[18] || useIterative || usePaired || useFlatPaired;
        useHistoryDfpn = solver_type == solver_list[15] || solver_type == solver_list[16] || useFrontier;
        useRecursiveWitness = solver_type == solver_list[19] || solver_type == solver_list[20];
        useHistorySolver = useHistoryGps || solver_type == solver_list[11] || solver_type == solver_list[12] || useGuided
                        || useHistoryDfpn || useRecursiveWitness;
        historySolver.set_guided(useGuided);
        historyDfpnSolver.set_frontier_test(useFrontier);
        historyDfpnSolver.set_iterative_test(useIterative);
        rejectGpsNullMoves = std::find(solver_list.begin() + 2, solver_list.begin() + 11, solver_type) != solver_list.begin() + 11;
        if (solver_type == solver_list[0])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::Node32bit);
        else if (solver_type == solver_list[1])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::Node64bit);
        else if (solver_type == solver_list[2])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsExperimental);
        else if (solver_type == solver_list[3])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsStagedExperimental);
        else if (solver_type == solver_list[4])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsStaged3Experimental);
        else if (solver_type == solver_list[5])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsDagExperimental);
        else if (solver_type == solver_list[6])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsOracleExperimental);
        else if (solver_type == solver_list[7])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsDagOracleExperimental);
        else if (solver_type == solver_list[8])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsDagOracleTreeExperimental);
        else if (solver_type == solver_list[9])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsDagOracleCycleExperimental);
        else if (solver_type == solver_list[10])
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::GpsPreciseExperimental);
        else
            solver.ChangeSolverType(Mate::Dfpn::DfpnSolverType::None);

        u64 mem = options["USI_Hash"];
        if (usePositionParallel)
            sync_cout << "info string USI_Hash limits GPS table arenas; repetition is checked from the current position" << sync_endl;
        else if (useHistoryGps)
            sync_cout << "info string USI_Hash limits GPS record table; SFEN roots have no earlier history" << sync_endl;
        else if (useRecursiveWitness)
            sync_cout << "info string RecursiveWitnessExperimental does not use USI_Hash" << sync_endl;
        else if (useHistoryDfpn)
            sync_cout << "info string USI_Hash limits history dfpn tree memory" << sync_endl;
        else if (useHistorySolver && !useGuided)
            sync_cout << "info string " << solver_type << " does not use USI_Hash" << sync_endl;
        else if (useGuided)
            sync_cout << "info string USI_Hash is used for GPS move ordering" << sync_endl;
        else
            sync_cout << "info string DfPn memory allocation , USI_Hash = " << mem << " [MB]" << sync_endl;
        if (usePaired)
            sync_cout << "info string Paired certificate memory is outside USI_Hash (experimental)" << sync_endl;
        if (useFlatPaired)
            sync_cout << "info string Bounded paired shortest-line search splits USI_Hash between tree and certificates; history and temporary memory are outside USI_Hash (experimental)" << sync_endl;
        if (assumeSfenRoot)
            sync_cout << "info string SFEN roots are treated as having no prior history" << sync_endl;
        if (usePositionParallel) positionParallelSolver.alloc(mem);
        else if (useHistoryGps) historyGpsSolver.alloc(mem);
        else if (useRecursiveWitness) recursiveWitnessSolver.alloc(mem);
        else if (useHistoryDfpn)
        {
            const auto treeNodes = std::size_t(int(options["HistoryDfpnTreeNodes"]));
            historyDfpnSolver.set_tree_node_limit(treeNodes);
            sync_cout << "info string HistoryDfpnTreeNodes = " << treeNodes << sync_endl;
            historyDfpnSolver.alloc(mem);
        }
        else if (useHistorySolver) historySolver.alloc(mem);
        else solver.alloc(mem);

        // Engine classのisready()でスレッド数の反映処理などがあるので、そちらに委譲してやる。
        Engine::isready();
    }

    // エンジンに追加オプションを設定したいときは、この関数を定義する。
    virtual void add_options() override {
        // 基底classのadd_options()を呼び出して"Threads", "NumaPolicy"など基本的なオプションを生やす。
        Engine::add_options();

        // 置換表のサイズ。[MB]で指定。
        options.add(  //
          "USI_Hash", Option(1024, 1, MaxHashMB, [](const Option&) {
              // set_tt_size();
              // ⇨  どうせisready()で確保するので、handlerを呼び出して反映させる必要はない。
              return std::nullopt;
          }));

        //  PVの出力の抑制のために前回出力時間からの間隔を指定できる。
        //  0なら出力なし。
        options.add("PvInterval", Option(1000, 0, 100000));

#if defined(GPS_DFPN_RESEARCH_OPTIONS)
        options.add("SolverType", Option(solver_list, position_parallel_name));
#else
        options.add("SolverType", Option(public_solver_list, position_parallel_name));
#endif

        // GPSdfpn 専用。旧ソルバーの探索目標は従来どおり。
        options.add("MateGoal", Option(vector<string>{"AnyMate", "OptimalLine"}, "AnyMate"));

        // 試験solver専用。無駄合も含めた通常の合法手数を数える。
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
        options.add("RecursiveWitnessGoal", Option(mate_goal_list, mate_goal_list[0]));

        // 履歴付きdf-pn試験solver専用。既定は従来どおり最善手順を要求する。
        options.add("HistoryDfpnGoal", Option(mate_goal_list, mate_goal_list[2]));

        // 履歴付き試験探索の木ノード上限。一時領域を含むメモリ使用量の上限ではない。
        options.add("HistoryDfpnTreeNodes", Option(100000, 1, 10000000));
#endif

		// 詰みの手数制限。0を指定すると手数制限なし。
		// 💡 UCIだと"go mate [手数]"だが、USIでは"go mate [秒数]"なので
		//    手数は別途オプションを設定しないといけない。
        //options.add("DepthLimit", Option(0, 0, 100000));
		// 📝 Engine classですでに追加されている。

        // 探索ノード制限。0なら無制限。
        //options.add("NodesLimit", Option(0, 0, INT64_MAX));
		// 📝 Engine.add_options()ですでに追加されている。
    }

    // USI拡張コマンド"user"が送られてくるとこの関数が呼び出される。実験に使う。
    virtual void user(std::istringstream&) override {
        sync_cout << "UserEngine::user_cmd" << sync_endl;
    }

    // スレッド数を反映させる関数
    virtual void resize_threads() override {
        stop();
        const auto count = std::size_t(options["Threads"]);
        historyGpsSolver.set_parallel_executor(count, [this](std::size_t workers, const Mate::GpsDfpn::HistoryGpsSolver::ParallelTask& task) {
            for (std::size_t i = 1; i < workers; ++i)
                mateThreads.run_on_thread(i, [&, i] { task(i); });
            task(0);
            mateThreads.wait_for_helpers();
        });
        positionParallelSolver.set_parallel_executor(count, [this](std::size_t workers, const Mate::GpsDfpn::PositionParallelTask& task) {
            for (std::size_t i = 1; i < workers; ++i)
                mateThreads.run_on_thread(i, [&, i] { task(i); });
            task(0);
            mateThreads.wait_for_helpers();
        });
        if (usePositionParallel && (!positionParallelSolver.prepare_workers() || !positionParallelSolver.prepare_storage()))
            sync_cout << "info string GPSdfpn worker allocation failed" << sync_endl;
        Generic::resize_with_numa(mateThreads, numaContext.get_numa_config(),
                                  std::string(options["NumaPolicy"]), count, boundNodes);
        mateThreads.set_workers([&](std::size_t i) {
            MateDfpnSolverInterface& selected = usePositionParallel
                ? static_cast<MateDfpnSolverInterface&>(positionParallelSolver)
                : useHistoryGps
                ? static_cast<MateDfpnSolverInterface&>(historyGpsSolver)
                : useRecursiveWitness
                ? static_cast<MateDfpnSolverInterface&>(recursiveWitnessSolver)
                : useHistoryDfpn
                ? static_cast<MateDfpnSolverInterface&>(historyDfpnSolver)
                : useHistorySolver
                ? static_cast<MateDfpnSolverInterface&>(historySolver)
                : static_cast<MateDfpnSolverInterface&>(solver);
            const auto goal = useHistorySolver && !useRecursiveWitness && !useHistoryGps ? MateGoal::OptimalLine : MateGoal::AnyMate;
            return std::make_unique<YaneuraOuMateWorker>(mateThreads, options, selected, completionMutex, completionCv,
                                                        i, goal, useRecursiveWitness, useHistoryDfpn, usePositionParallel);
        });
    }
};
} // namespace Search

namespace Eval {
/*
	📓 StateInfo classの旧メンバーを用いているので、
        USE_CLASSIC_EVALをdefineせざるを得ない。

		これをdefineすると、初期化のためのEval::add_options()を
		用意しなければならない。

		しかしYaneuraOuWorker::add_options()でエンジンオプションの
		追加をしているので、空のEval::add_options()を用意しておく。
*/
void add_options(OptionsMap&) {}

} // namespace Eval
} // namespace YaneuraOu

namespace YaneuraOu {

std::unique_ptr<IEngine> make_engine() {
    return std::make_unique<Search::YaneuraOuMateEngine>();
}

} // namespace YaneuraOu

#endif // YANEURAOU_MATE_ENGINE
