// Experimental adapter for history-aware full-width proof, optionally ordered by GPS.
#ifndef GPS_DFPN_HISTORY_SOLVER_H_INCLUDED
#define GPS_DFPN_HISTORY_SOLVER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../mate.h"
#include "pv_progress.h"
#include "history_proof.h"
#include "history_guided_proof.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(USE_MATE_DFPN)
// 設定とget_pv()/incomplete_reason()の参照は探索していない時に限る。
// 既定は11手、深さを明示した場合は最大17手まで最短手順を確認する。
// 不詰は証明しない。
// 全幅探索に置換表は使わない。guided時のみGPSの候補取得にhashを使う。
// assume_sfen_rootは明示的な試験設定であり、SFEN以前の履歴は分からない。
class HistoryProofSolver : public Dfpn::MateDfpnSolverInterface {
   public:
    using Dfpn::MateDfpnSolverInterface::mate_dfpn;
    bool supports_goal(Dfpn::MateGoal goal) const override {
        return goal == Dfpn::MateGoal::AnyMate || goal == Dfpn::MateGoal::PreferShort
            || goal == Dfpn::MateGoal::OptimalLine;
    }
    static constexpr int DefaultProofPlies = 11;
    static constexpr int MaxProofPlies = 17;
    static constexpr std::size_t HistoryLimit = ValidatedHistoryLimit;
    void set_history(bool origin, std::string sfen, std::vector<Move> moves, bool assume_sfen_root = false) {
        origin_ = origin;
        assume_sfen_root_ = assume_sfen_root;
        sfen_ = std::move(sfen);
        moves_ = std::move(moves);
    }
    // 探索中に設定を変更しない。GPSは候補手の順序付けだけに使う。
    void set_guided(bool enabled) { guided_ = enabled; }
    void alloc(std::size_t size_mb) override { if (guided_) guided_proof_.alloc(size_mb); }
    void alloc_by_nodes_limit(std::size_t nodes) override {
        if (guided_) guided_proof_.alloc_by_nodes_limit(nodes);
    }
    void set_hash_table(MateHashTable*) override {}
    void set_max_game_ply(int ply) override { max_game_ply_ = ply; }

    Move mate_dfpn(const Position& root, u64 nodes_limit) override {
        progress_.store(0, std::memory_order_relaxed);
        if (guided_) guided_proof_.reset_progress();
        out_of_memory_.store(false, std::memory_order_relaxed);
        pv_.clear();
        pv_progress_.clear();
        reason_ = nullptr;
        config_error_ = nullptr;
        if (config_set_ && !config_is_supported()) {
            config_error_ = "unsupported mate configuration";
            reason_ = config_error_;
            return Move::none();
        }
        // 設定された深さが0ならユーザー側の手数制限はないが、試験実装の上限17手は残る。
        int depth = config_set_ && !config_.max_depth && !config_.max_game_ply ? MaxProofPlies : DefaultProofPlies;
        if (max_game_ply_ > 0)
        {
            const auto remaining = std::int64_t(max_game_ply_) - root.game_ply() + 1;
            if (remaining <= 0) { reason_ = "history proof depth limit reached"; return Move::none(); }
            depth = static_cast<int>(std::min<std::int64_t>(remaining, MaxProofPlies));
        }
        const auto limit = nodes_limit ? nodes_limit : std::numeric_limits<u64>::max();
        const bool firstMate = config_set_ && config_.goal == Dfpn::MateGoal::AnyMate;
        auto result = guided_ ? guided_proof_.run(origin_, sfen_, moves_, root, depth, limit, HistoryLimit, stop,
                                                  assume_sfen_root_, nullptr, nullptr, firstMate).proof
                              : run_history_proof(origin_, sfen_, moves_, root, depth, limit, HistoryLimit, &stop, &progress_,
                                                  assume_sfen_root_, Move::none(), firstMate);
        if (result.history == ReplayHistoryStatus::AllocationFailure)
            out_of_memory_.store(true, std::memory_order_relaxed);
        if (result.history != ReplayHistoryStatus::Complete)
        {
            if (result.history != ReplayHistoryStatus::Stopped)
                reason_ = assume_sfen_root_ ? "history proof could not validate input history"
                                            : "history proof could not validate startpos history";
            return Move::none();
        }
        if (result.line.status != ProofLineStatus::Complete || result.line.moves.empty())
        {
            const auto status = result.line.status;
            if (config_.goal == Dfpn::MateGoal::PreferShort && !result.best_proven.empty()
                && (status == ProofLineStatus::Stopped || status == ProofLineStatus::NodeLimit
                    || status == ProofLineStatus::PlyLimit || status == ProofLineStatus::Cycle))
            {
                pv_ = std::move(result.best_proven);
                pv_progress_.publish(pv_);
                return pv_.front();
            }
            if (result.line.status != ProofLineStatus::Stopped)
                reason_ = result.line.status == ProofLineStatus::NodeLimit ? "history proof node limit reached"
                                                                          : "history proof not resolved within depth limit";
            return Move::none();
        }
        pv_ = std::move(result.line.moves);
        pv_progress_.publish(pv_);
        return pv_.front();
    }

    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return pv_progress_.snapshot(); }
    u64 get_nodes_searched() const override {
        return guided_ ? guided_proof_.nodes_searched() : progress_.load(std::memory_order_relaxed);
    }
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_.load(std::memory_order_relaxed); }
    const char* incomplete_reason() const override { return reason_; }
    int hashfull() const override { return 0; }

   private:
    bool origin_ = false;
    bool assume_sfen_root_ = false;
    bool guided_ = false;
    std::string sfen_;
    std::vector<Move> moves_, pv_;
    int max_game_ply_ = 0;
    const char* reason_ = nullptr;
    std::atomic<u64> progress_{0};
    std::atomic<bool> out_of_memory_{false};
    PvProgress pv_progress_;
    HistoryGuidedProof guided_proof_;
};
#endif // defined(USE_MATE_DFPN)

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_HISTORY_SOLVER_H_INCLUDED
