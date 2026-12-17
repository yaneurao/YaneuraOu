// Experimental ordinary-mate adapter; available only by explicit solver selection.
#ifndef GPS_DFPN_RECURSIVE_WITNESS_SOLVER_H_INCLUDED
#define GPS_DFPN_RECURSIVE_WITNESS_SOLVER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../mate.h"
#include "pv_progress.h"
#include "recursive_root_study.h"

#if defined(USE_MATE_DFPN)
namespace YaneuraOu::Mate::GpsDfpn {

// 初手の試験証明だけでは成功を返さず、通常の合法手順を終局まで復元する。
// PreferShort / OptimalLine も通常の合法手数であり、柿木の手数ではない。
// 設定、履歴、完了後のPVは探索中に変更・参照しない。
class RecursiveWitnessSolver : public Dfpn::MateDfpnSolverInterface {
   public:
    static constexpr int MaxPlies = 19;
    using Dfpn::MateDfpnSolverInterface::mate_dfpn;
    bool supports_goal(Dfpn::MateGoal goal) const override {
        return goal == Dfpn::MateGoal::AnyMate || goal == Dfpn::MateGoal::PreferShort
            || goal == Dfpn::MateGoal::OptimalLine;
    }

    void set_history(bool origin, std::string sfen, std::vector<Move> moves, bool assume_sfen_root = false) {
        origin_ = origin;
        sfen_ = std::move(sfen);
        moves_ = std::move(moves);
        assume_sfen_root_ = assume_sfen_root;
    }
    void alloc(std::size_t) override {}
    void alloc_by_nodes_limit(std::size_t) override {}
    void set_hash_table(MateHashTable*) override {}
    void set_max_game_ply(int ply) override { max_game_ply_ = ply; }

    Move mate_dfpn(const Position& root, u64 limit) override {
        pv_.clear();
        progress_.clear();
        nodes_.store(0, std::memory_order_relaxed);
        witness_nodes_.store(0, std::memory_order_relaxed);
        fallback_nodes_.store(0, std::memory_order_relaxed);
        refinement_nodes_.store(0, std::memory_order_relaxed);
        out_of_memory_ = false;
        reason_ = nullptr;
        config_error_ = nullptr;
        if (stop.load(std::memory_order_relaxed)) return Move::none();
        if (config_set_ && !config_is_supported()) {
            config_error_ = "unsupported mate configuration";
            reason_ = config_error_;
            return Move::none();
        }
        int depth = MaxPlies;
        if (max_game_ply_ > 0) {
            const auto remaining = std::int64_t(max_game_ply_) - root.game_ply() + 1;
            if (remaining <= 0) { reason_ = "recursive witness depth limit reached"; return Move::none(); }
            depth = static_cast<int>(std::min<std::int64_t>(depth, remaining));
        }
        auto result = run_recursive_root_with_ordinary_witness(
            origin_, sfen_, moves_, root, depth, depth, limit, ValidatedHistoryLimit, &stop, assume_sfen_root_,
            Move::none(), &nodes_, &witness_nodes_);
        out_of_memory_ = result.proof.history == ReplayHistoryStatus::AllocationFailure
                      || result.witness_history == ReplayHistoryStatus::AllocationFailure;
        // 試験証明が未確定、または証明した初手の通常手順が未確定なら、
        // 残りのノードで全初手を通常の履歴付き探索で調べる。
        const bool proofUnknown = result.proof.status == ZeroPrefixStatus::Unknown
                               && result.proof.history == ReplayHistoryStatus::Complete
                               && !result.proof.no_root_checks;
        const bool witnessUnknown = result.proof.status == ZeroPrefixStatus::MateWithinBound
                                 && result.witness.status == OrdinaryWitnessStatus::Unknown
                                 && result.witness_history == ReplayHistoryStatus::Complete;
        if ((proofUnknown || witnessUnknown)
            && !stop.load(std::memory_order_relaxed)) {
            const auto used = result.proof.nodes + result.witness.nodes;
            if (limit && used >= limit) {
                reason_ = "recursive witness node limit reached";
                return Move::none();
            }
            auto fallback = run_history_proof(origin_, sfen_, moves_, root, depth,
                limit ? limit - used : std::numeric_limits<u64>::max(), ValidatedHistoryLimit,
                &stop, &fallback_nodes_, assume_sfen_root_, Move::none(), true);
            out_of_memory_ = out_of_memory_ || fallback.history == ReplayHistoryStatus::AllocationFailure;
            if (fallback.line.status == ProofLineStatus::Complete && !fallback.line.moves.empty()) {
                return finish(root, depth, limit, std::move(fallback.line.moves));
            }
            if (!stop.load(std::memory_order_relaxed)) {
                if (fallback.line.status == ProofLineStatus::NodeLimit)
                    reason_ = "recursive witness node limit reached";
                else if (fallback.history != ReplayHistoryStatus::Complete)
                    reason_ = "recursive witness could not validate history for reconstruction";
                else
                    reason_ = "recursive witness line not completed within depth limit";
            }
            return Move::none();
        }
        if (result.witness.status != OrdinaryWitnessStatus::Complete || result.witness.moves.empty()
            || result.witness.moves.front() != result.proof.first_move) {
            if (!stop.load(std::memory_order_relaxed)) {
                if (result.proof.history != ReplayHistoryStatus::Complete)
                    reason_ = "recursive witness could not validate input history";
                else if (result.proof.status == ZeroPrefixStatus::Limit
                         || result.witness.status == OrdinaryWitnessStatus::Limit)
                    reason_ = "recursive witness node limit reached";
                else if (result.proof.status != ZeroPrefixStatus::MateWithinBound)
                    reason_ = "recursive witness first move not proven within depth limit";
                else if (result.witness_history != ReplayHistoryStatus::Complete)
                    reason_ = "recursive witness could not validate history for reconstruction";
                else
                    reason_ = "recursive witness line not completed within depth limit";
            }
            return Move::none();
        }
        return finish(root, depth, limit, std::move(result.witness.moves));
    }
    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return progress_.snapshot(); }
    u64 get_nodes_searched() const override {
        return nodes_.load(std::memory_order_relaxed) + witness_nodes_.load(std::memory_order_relaxed)
             + fallback_nodes_.load(std::memory_order_relaxed) + refinement_nodes_.load(std::memory_order_relaxed);
    }
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_; }
    const char* incomplete_reason() const override { return reason_; }
    int hashfull() const override { return 0; }

   private:
    // AnyMate retains its complete witness. PreferShort can retain a verified
    // candidate when refinement stops; OptimalLine requires the full proof.
    Move finish(const Position& root, int depth, u64 limit, std::vector<Move> candidate) {
        const auto goal = config_set_ ? config_.goal : Dfpn::MateGoal::AnyMate;
        if (goal != Dfpn::MateGoal::AnyMate) {
            const auto used = get_nodes_searched();
            bool optimal = false;
            if (!stop.load(std::memory_order_relaxed) && (!limit || used < limit)) {
                auto refined = run_history_proof(origin_, sfen_, moves_, root, depth,
                    limit ? limit - used : std::numeric_limits<u64>::max(), ValidatedHistoryLimit,
                    &stop, &refinement_nodes_, assume_sfen_root_, candidate.front(), false);
                out_of_memory_ = out_of_memory_ || refined.history == ReplayHistoryStatus::AllocationFailure;
                if (refined.line.status == ProofLineStatus::Complete && !refined.line.moves.empty()) {
                    candidate = std::move(refined.line.moves);
                    optimal = true;
                } else if (goal == Dfpn::MateGoal::PreferShort && !refined.best_proven.empty()
                           && refined.best_proven.size() < candidate.size()) {
                    candidate = std::move(refined.best_proven);
                }
            }
            if (goal == Dfpn::MateGoal::OptimalLine && !optimal) {
                if (!stop.load(std::memory_order_relaxed)) reason_ = "recursive witness optimal line not verified";
                return Move::none();
            }
        }
        pv_ = std::move(candidate);
        progress_.publish(pv_);
        return pv_.front();
    }
    PvProgress progress_;
    std::atomic<u64> nodes_{0}, witness_nodes_{0}, fallback_nodes_{0}, refinement_nodes_{0};
    bool origin_ = false, assume_sfen_root_ = false, out_of_memory_ = false;
    int max_game_ply_ = 0;
    std::string sfen_;
    std::vector<Move> moves_, pv_;
    const char* reason_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(USE_MATE_DFPN)
#endif // GPS_DFPN_RECURSIVE_WITNESS_SOLVER_H_INCLUDED
