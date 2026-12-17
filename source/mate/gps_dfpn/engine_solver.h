// Experimental adapter to the existing mate solver interface.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ENGINE_SOLVER_H_INCLUDED
#define GPS_DFPN_ENGINE_SOLVER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "../mate.h"
#include "engine_search.h"
#include "history_proof.h"

#if defined(USE_MATE_DFPN)
namespace YaneuraOu::Mate::GpsDfpn {

enum class ExperimentalEngineMode { Standard, Staged, StagedThree, Dag, Oracle, DagOracle, DagOracleTree, DagOracleCycle, Precise };

// 試験用。詰将棋エンジンのGPSExperimentalから選択できる。
// 設定・完了後のPV参照は探索中に行わない。進捗、停止とhashfullは別スレッドから呼べる。
class ExperimentalEngineSolver : public Dfpn::MateDfpnSolverInterface {
   public:
    using Dfpn::MateDfpnSolverInterface::mate_dfpn;
    bool supports_goal(Dfpn::MateGoal goal) const override {
        return goal == Dfpn::MateGoal::AnyMate || goal == Dfpn::MateGoal::PreferShort
            || (goal == Dfpn::MateGoal::OptimalLine && mode_ == ExperimentalEngineMode::Precise);
    }
    bool supports_history_policy(Dfpn::MateHistoryPolicy policy) const override {
        return policy == Dfpn::MateHistoryPolicy::Legacy || policy == Dfpn::MateHistoryPolicy::FromRoot;
    }
    explicit ExperimentalEngineSolver(ExperimentalEngineMode mode = ExperimentalEngineMode::Standard) : mode_(mode) {}
    // 比較用。本家型の局面表を共有可能な実装にして、同じ単一探索を実行する。
    // 探索木の並列分割や根以前の履歴への対応を有効にするものではない。
    // 探索中に設定を変更しない。
    void set_shared_position_table(bool enabled) { shared_position_table_ = enabled; }
    // 表用のバイト数を設定し、実際の領域は各探索で確保する。
    void alloc(std::size_t size_mb) override {
        constexpr std::size_t MB = 1024 * 1024;
        table_bytes_ = size_mb > std::numeric_limits<std::size_t>::max() / MB
                     ? std::numeric_limits<std::size_t>::max() : size_mb * MB;
    }
    void alloc_by_nodes_limit(std::size_t nodes_limit) override {
        // 実験用の概算。ノード数から表領域を決めるが、保存できる記録数の保証ではない。
        constexpr std::size_t BytesPerNode = 512;
        table_bytes_ = nodes_limit > std::numeric_limits<std::size_t>::max() / BytesPerNode
                     ? std::numeric_limits<std::size_t>::max() : nodes_limit * BytesPerNode;
    }
    void set_hash_table(MateHashTable*) override {} // 共通ハッシュには未対応。
    void set_max_game_ply(int max_game_ply) override { max_game_ply_ = max_game_ply; }
    // 次の探索を別スレッドから監視する前に呼ぶ。探索中は呼ばない。
    void reset_node_progress() {
        progress_.store(0, std::memory_order_relaxed);
        refinement_progress_.store(0, std::memory_order_relaxed);
    }

    Move mate_dfpn(const Position& root, u64 nodes_limit) override {
        return mate_dfpn_with_stop(root, nodes_limit, stop);
    }

    // 複数段階の探索で停止フラグを共有するための試験用入口。
    // 呼び出し中は外部フラグを有効に保ち、他の探索とこのインスタンスを共有しない。
    // この入口はdfpn_stop()でなく外部フラグを監視する。
    Move mate_dfpn_with_stop(const Position& root, u64 nodes_limit, const std::atomic<bool>& external_stop) {
        cycle_progress_.reset();
        progress_.store(0, std::memory_order_relaxed);
        refinement_progress_.store(0, std::memory_order_relaxed);
        memory_progress_.reset();
        pv_progress_.clear();
        out_of_memory_.store(false, std::memory_order_relaxed);
        incomplete_reason_ = nullptr;
        pv_.clear();
        config_error_ = nullptr;
        if (external_stop.load(std::memory_order_relaxed))
            return Move::none();
        if (config_set_ && !config_is_supported()) {
            config_error_ = "unsupported mate configuration";
            incomplete_reason_ = config_error_;
            return Move::none();
        }
        // 根以前の履歴を伴う千日手判定はGPS df-pnの試験版では未対応。
        // 詰みだけでなく不詰も断定しない。
        const bool from_root = config_set_ && config_.history == Dfpn::MateHistoryPolicy::FromRoot;
        if (!from_root && root.rep_window() != 0)
        {
            incomplete_reason_ = mode_ == ExperimentalEngineMode::Precise
                               ? "GPS shortest mate search with prior history is unsupported"
                               : "GPS mate search with prior history is unsupported";
            return Move::none();
        }
        // 0は無制限に変換されるため、全領域に正のサイズが必要。
        const std::size_t unit = table_bytes_ / 8;
        if (!unit)
        {
            out_of_memory_.store(true, std::memory_order_relaxed);
            return Move::none();
        }
        // copy_fromが使用する状態を初期化するため、全履歴のゼロ埋めを避ける。
        auto pos = std::unique_ptr<Position>(new (std::nothrow) Position);
        if (!pos)
        {
            out_of_memory_.store(true, std::memory_order_relaxed);
            return Move::none();
        }
        if (from_root) {
            // 根以前の履歴だけを捨て、探索中の循環は本家型の経路表で判定する。
            if (!pos->copy_mate_root_from(root, 0)) {
                incomplete_reason_ = "GPS root copy failed";
                return Move::none();
            }
        } else
            pos->copy_from(root);
        EngineSearchConfig config;
        config.nodes_limit = nodes_limit;
        if (mode_ == ExperimentalEngineMode::StagedThree)
            config.short_search = staged_three_ply_config();
        else if (mode_ == ExperimentalEngineMode::Oracle)
            config.short_search = staged_oracle_config();
        else if (mode_ == ExperimentalEngineMode::DagOracle || mode_ == ExperimentalEngineMode::DagOracleTree
                 || mode_ == ExperimentalEngineMode::DagOracleCycle || mode_ == ExperimentalEngineMode::Precise)
            config.short_search = staged_dag_oracle_config();
        else
        {
            config.short_search.osl_partial_defense = mode_ != ExperimentalEngineMode::Standard;
            config.short_search.osl_dag_tracing = mode_ == ExperimentalEngineMode::Dag;
        }
        if (mode_ == ExperimentalEngineMode::DagOracleTree)
        {
            config.proof_tree_node_limit = 100000;
            config.short_search.three_ply_root = true;
            config.short_search.shorten_proof_tree = true;
            config.short_search.proof_tree_five_ply_root = true;
        }
        const bool preferShort = config_set_ && config_.goal == Dfpn::MateGoal::PreferShort;
        if (mode_ == ExperimentalEngineMode::Precise && !preferShort)
        {
            config.proof_tree_node_limit = 3000000;
            config.short_search.three_ply_root = true;
            config.short_search.shorten_proof_tree = true;
            config.short_search.cache_proof_short_mate = true;
            config.short_search.proof_tree_five_ply_root = true;
            config.short_search.proof_tree_seven_ply_root = true;
            config.short_search.proof_tree_nine_ply_root = true;
            config.short_search.proof_tree_eleven_ply_root = true;
            config.short_search.proof_tree_require_shortest = true;
            config.short_search.proof_tree_prefer_proof_move = true;
        }
        if (mode_ == ExperimentalEngineMode::DagOracleCycle)
            // 両玉がある合法な根を前提とする。構造チェックは必要条件の一部に限る。
            config.cycle_fallback = {20000, 20000, true, 256, table_bytes_, true, true};
        if (max_game_ply_ > 0)
        {
            const auto remaining = std::int64_t(max_game_ply_) - std::int64_t(root.game_ply()) + 1;
            if (remaining <= 0)
            {
                incomplete_reason_ = "GPS depth limit reached";
                return Move::none();
            }
            config.depth_limit = static_cast<int>(std::min<std::int64_t>(remaining, MAX_PLY - 1));
        }
        // 表用領域は合計で設定バイト数を超えない。探索作業領域や共有の固定表は別。
        config.table_limits.position_record_bytes = unit * 4;
        config.table_limits.path_record_bytes = unit * 3;
        config.table_limits.path_twin_bytes = table_bytes_ - unit * 7;
        config.path_collection = {std::max<std::size_t>(1, config.table_limits.path_record_bytes / 512), 64};
        config.record_collection = {std::max<std::size_t>(1, config.table_limits.position_record_bytes / 512), 64, 10};
        EngineSearchResult result;
        if (shared_position_table_) {
            BoundedArena position_arena(config.table_limits.position_record_bytes, &memory_progress_.position);
            ConcurrentPositionRecordTable records(position_arena);
            if (!records.available()) {
                out_of_memory_.store(true, std::memory_order_relaxed);
                return Move::none();
            }
            BasicExperimentalSolver<SharedPositionRecordView> shared_solver(&records);
            result = run_engine_search(*pos, shared_solver, config, &external_stop, &progress_, &memory_progress_, &pv_progress_,
                                       mode_ == ExperimentalEngineMode::DagOracleCycle ? &cycle_progress_ : nullptr);
        } else
            result = run_engine_search(*pos, solver_, config, &external_stop, &progress_, &memory_progress_, &pv_progress_,
                                       mode_ == ExperimentalEngineMode::DagOracleCycle ? &cycle_progress_ : nullptr);
        pv_progress_.clear();
        if (result.search.status == ExperimentalStatus::TableLimit)
            out_of_memory_.store(true, std::memory_order_relaxed);
        if (result.result.status == EngineResultStatus::NoMate)
            return Move::null();
        if (result.result.status != EngineResultStatus::Mate || result.result.line.empty())
        {
            if (result.result.status == EngineResultStatus::Unknown)
                incomplete_reason_ = unknown_reason(result, mode_ == ExperimentalEngineMode::Precise);
            return Move::none();
        }
        pv_ = std::move(result.result.line);
        pv_progress_.publish(pv_);
        // 先に得た詰む手を保持したまま、残りの制限で最短手順を確認する。
        // 元の手順は最長の応手を表すとは限らないため、手順の長さだけで優劣を決めない。
        if (preferShort && !external_stop.load(std::memory_order_relaxed))
        {
            const auto used = get_nodes_searched();
            if (!nodes_limit || used < nodes_limit)
            {
                constexpr int MaxRefinementPlies = 13;
                const int depth = config.depth_limit ? std::min(config.depth_limit, MaxRefinementPlies)
                                                     : MaxRefinementPlies;
                const auto remaining = nodes_limit ? nodes_limit - used : std::numeric_limits<u64>::max();
                // FromRootでは元のrootに以前の履歴が残るため、探索に使った局面を渡す。
                auto refined = run_history_proof(false, pos->sfen(), {}, *pos, depth, remaining, 128,
                                                 &external_stop, &refinement_progress_, true, pv_.front());
                if (refined.history == ReplayHistoryStatus::Complete
                    && refined.line.status == ProofLineStatus::Complete && !refined.line.moves.empty())
                {
                    pv_ = std::move(refined.line.moves);
                    pv_progress_.publish(pv_);
                }
            }
        }
        return pv_.front();
    }

    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return pv_progress_.snapshot(); }
    u64 get_nodes_searched() const override {
        const u64 searched = progress_.load(std::memory_order_relaxed);
        const auto expanded = mode_ == ExperimentalEngineMode::DagOracleCycle
                            ? cycle_progress_.expanded.load(std::memory_order_relaxed) : 0;
        const auto total = searched + std::min<u64>(expanded, std::numeric_limits<u64>::max() - searched);
        const auto refined = refinement_progress_.load(std::memory_order_relaxed);
        return total + std::min<u64>(refined, std::numeric_limits<u64>::max() - total);
    }
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_.load(std::memory_order_relaxed); }
    const char* incomplete_reason() const override { return incomplete_reason_; }
    int hashfull() const override {
        if (!table_bytes_)
            return 0;
        // 各領域は独立に更新されるため、取得値は探索中のおおよその使用率。
        const long double used = static_cast<long double>(memory_progress_.position.load(std::memory_order_relaxed))
                               + memory_progress_.path.load(std::memory_order_relaxed)
                               + memory_progress_.twin.load(std::memory_order_relaxed)
                               + cycle_progress_.arena_used.load(std::memory_order_relaxed);
        return static_cast<int>(std::min<long double>(1000, used * 1000 / table_bytes_));
    }

   private:
    static const char* unknown_reason(const EngineSearchResult& result, bool require_shortest) {
        switch (result.search.status)
        {
        case ExperimentalStatus::DepthLimit: return "GPS depth limit reached";
        case ExperimentalStatus::NodeLimit: return "GPS node limit reached";
        case ExperimentalStatus::TableLimit: return "GPS table limit reached";
        case ExperimentalStatus::Threshold: return "GPS proof threshold reached";
        case ExperimentalStatus::Unsupported: return "GPS position or search condition unsupported";
        case ExperimentalStatus::Stopped: return nullptr;
        case ExperimentalStatus::Restart: return "GPS restart escaped the root";
        case ExperimentalStatus::Refresh: return "GPS refresh escaped the node";
        case ExperimentalStatus::Complete: break;
        }
        if (result.search.record.proof_disproof.is_loop_detection())
        {
            if (result.cycle_node_limit)
                return "GPS node limit reached";
            if (result.cycle_root_status != CycleRootStatus::Unchecked
                && result.cycle_root_status != CycleRootStatus::Plausible)
                return "GPS cycle root structure unsupported";
            if (result.cycle_attempted && result.cycle_shared_limit)
                return "GPS cycle graph limit reached";
            return "GPS repetition requires further analysis";
        }
        if (result.search.record.proof_disproof.is_checkmate_success())
        {
            switch (result.search.line.status)
            {
            case ProofLineStatus::NodeLimit: return "GPS proof reconstruction node limit reached";
            case ProofLineStatus::PlyLimit: return "GPS proof reconstruction depth limit reached";
            case ProofLineStatus::Cycle: return "GPS proof reconstruction encountered repetition";
            case ProofLineStatus::HistoryUnsupported: return "GPS shortest mate search with prior history is unsupported";
            case ProofLineStatus::MissingProof:
                return require_shortest ? "GPS shortest mate line not verified within 11 plies"
                                        : "GPS proof reconstruction needs more records";
            case ProofLineStatus::InvalidMove: return "GPS proof reconstruction found an invalid move";
            case ProofLineStatus::Stopped: return nullptr;
            case ProofLineStatus::Complete: return "GPS proof line validation failed";
            case ProofLineStatus::NotMate: break;
            }
        }
        return "GPS result is not conclusive";
    }

    ExperimentalSolver solver_;
    std::atomic<std::uint64_t> progress_{0};
    std::atomic<std::uint64_t> refinement_progress_{0};
    std::atomic<bool> out_of_memory_{false};
    TableMemoryProgress memory_progress_;
    CycleGraphProgress cycle_progress_;
    PvProgress pv_progress_;
    std::size_t table_bytes_ = 0;
    ExperimentalEngineMode mode_;
    bool shared_position_table_ = false;
    int max_game_ply_ = 0;
    const char* incomplete_reason_ = nullptr; // 探索終了後のみ読む。文字列は静的に生存する。
    std::vector<Move> pv_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(USE_MATE_DFPN)
#endif // GPS_DFPN_ENGINE_SOLVER_H_INCLUDED
