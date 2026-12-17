// Experimental solver adapter for the history-aware proof-number prototype.
#ifndef GPS_DFPN_HISTORY_DFPN_SOLVER_H_INCLUDED
#define GPS_DFPN_HISTORY_DFPN_SOLVER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "../mate.h"
#include "history_dfpn_prototype.h"
#include "history_dfpn_iterative.h"
#if defined(GPS_DFPN_REFUTATION_STUDY)
#include "history_dfpn_paired.h"
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
#include "history_dfpn_paired_flat.h"
#endif
#include "history_proof.h"
#include "pv_progress.h"

#if defined(USE_MATE_DFPN)
namespace YaneuraOu::Mate::GpsDfpn {

// 試験用。設定・完了後のPV参照は探索中に行わない。
// 全探索経路に独立の木を使う。バイト数制限は木の領域だけで、一時領域を含まない。
class HistoryDfpnSolver : public Dfpn::MateDfpnSolverInterface {
   public:
    static constexpr std::size_t HistoryLimit = ValidatedHistoryLimit;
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
    void set_tree_node_limit(std::size_t limit) { tree_limit_ = limit; }
    // 比較試験用。探索していないときに設定する。
    void set_frontier_test(bool enabled) { frontier_test_ = enabled; }
    // 試験用。設定は探索していないときに変更する。
    void set_iterative_test(bool enabled) { iterative_test_ = enabled; }
#if defined(GPS_DFPN_REFUTATION_STUDY)
    // 検証済みの詰み・反証の両証明木から最善手順を作る試験経路。
    void set_paired_test(bool enabled) { paired_test_ = enabled; }
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
    void set_flat_paired_test(bool enabled) { flat_paired_test_ = enabled; }
#endif
    // 木の領域はUSI_Hashなどのバイト数と木ノード数の双方で制限する。
    void alloc(std::size_t size_mb) override {
        constexpr std::size_t MiB = 1024 * 1024;
        tree_bytes_ = size_mb > std::numeric_limits<std::size_t>::max() / MiB
                    ? std::numeric_limits<std::size_t>::max() : size_mb * MiB;
    }
    void alloc_by_nodes_limit(std::size_t limit) override {
        tree_limit_ = limit;
        tree_bytes_ = std::numeric_limits<std::size_t>::max();
    }
    void set_hash_table(MateHashTable*) override {}
    void set_max_game_ply(int ply) override { max_game_ply_ = ply; }

    Move mate_dfpn(const Position& root, u64 nodes_limit) override {
        prototype_.reset_progress();
        iterative_.reset_progress();
#if defined(GPS_DFPN_REFUTATION_STUDY)
        paired_.reset_progress();
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
        flat_paired_.reset_progress();
#endif
        const auto goal = config_set_ ? config_.goal : Dfpn::MateGoal::AnyMate;
#if defined(GPS_DFPN_REFUTATION_STUDY)
        active_paired_.store(paired_test_ && goal != Dfpn::MateGoal::AnyMate, std::memory_order_relaxed);
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
        active_flat_paired_.store(flat_paired_test_ && goal != Dfpn::MateGoal::AnyMate, std::memory_order_relaxed);
#endif
        active_iterative_.store(iterative_test_ && goal != Dfpn::MateGoal::AnyMate, std::memory_order_relaxed);
        pv_.clear();
        pv_progress_.clear();
        reason_ = nullptr;
        out_of_memory_ = false;
        config_error_ = nullptr;
        if (stop.load(std::memory_order_relaxed)) return Move::none();
        if (config_set_ && !config_is_supported()) {
            config_error_ = "unsupported mate configuration";
            reason_ = config_error_;
            return Move::none();
        }
        const bool frontier = frontier_test_ || iterative_test_
#if defined(GPS_DFPN_REFUTATION_STUDY)
                           || paired_test_
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
                           || flat_paired_test_
#endif
                           ;
        const int maxDepth = frontier ? HistoryDfpnPrototype::FrontierTestMaxPlies : HistoryDfpnPrototype::MaxPlies;
        int depth = frontier ? HistoryDfpnPrototype::FrontierTestDefaultPlies : maxDepth;
        if (max_game_ply_ > 0)
        {
            const auto remaining = std::int64_t(max_game_ply_) - root.game_ply() + 1;
            if (remaining <= 0) { reason_ = "history dfpn depth limit reached"; return Move::none(); }
            depth = static_cast<int>(std::min<std::int64_t>(remaining, maxDepth));
        }
        auto copy = std::unique_ptr<Position>(new (std::nothrow) Position());
        if (!copy) { out_of_memory_ = true; return Move::none(); }
        std::vector<ExactHistoryPosition> trace;
        const auto history = prepare_history_proof(origin_, sfen_, moves_, root, *copy, HistoryLimit,
                                                    static_cast<std::size_t>(depth), trace, &stop, assume_sfen_root_);
        if (history != ReplayHistoryStatus::Complete)
        {
            if (history == ReplayHistoryStatus::AllocationFailure) out_of_memory_ = true;
            else if (history != ReplayHistoryStatus::Stopped) reason_ = "history dfpn could not validate input history";
            return Move::none();
        }
        const auto limit = nodes_limit ? nodes_limit : std::numeric_limits<u64>::max();
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
        if (active_flat_paired_.load(std::memory_order_relaxed))
        {
            // USI_Hashを探索木と証明・反証領域に半分ずつ割り当てる試験。
            // 履歴、手順などはこの上限外。
            // ノード数だけで割り当てられた場合、SIZE_MAXをそのままarenaに要求しない。
            const bool node_only = tree_bytes_ == std::numeric_limits<std::size_t>::max();
            const auto certificate_bytes = node_only ? BoundedCertificateScratch::paired_arena_bytes(tree_limit_)
                                                     : tree_bytes_ / 2;
            const auto search_bytes = node_only ? tree_bytes_ : tree_bytes_ - certificate_bytes;
            BoundedArena certificate_arena(certificate_bytes);
            auto paired = flat_paired_.run(*copy, trace, depth, limit, tree_limit_, HistoryLimit,
                                           search_bytes, certificate_arena, tree_limit_, tree_limit_, &stop);
            if (paired.verification.line_status == PairedLineStatus::Complete
                && !paired.verification.line.empty())
                pv_ = std::move(paired.verification.line);
            else if (goal != Dfpn::MateGoal::OptimalLine
                     && paired.mate.status == HistoryDfpnStatus::Mate && !paired.mate.witness.empty())
                pv_ = std::move(paired.mate.witness);
            else {
                if (paired.mate.status == HistoryDfpnStatus::AllocationFailure)
                    out_of_memory_ = true;
                else if (paired.mate.status == HistoryDfpnStatus::TreeLimit
                         || paired.refutation.status == HistoryDfpnStatus::TreeLimit)
                    reason_ = "history paired dfpn tree limit reached";
                else if (paired.mate.status == HistoryDfpnStatus::MemoryLimit
                         || paired.refutation.status == HistoryDfpnStatus::MemoryLimit)
                    reason_ = "history paired dfpn tree memory limit reached";
                else if (paired.mate.status == HistoryDfpnStatus::NodeLimit
                         || paired.refutation.status == HistoryDfpnStatus::NodeLimit || paired.nodes == limit)
                    reason_ = "history paired dfpn node limit reached";
                else if (paired.mate_certificate.status == HistoryFlatCertificateStatus::MemoryLimit
                         || paired.refutation_certificate.status == HistoryFlatCertificateStatus::MemoryLimit
                         || paired.candidate_status == CertificateCandidateStatus::MemoryLimit
                         || paired.verification.refutation_status == HistoryMateCertificateStatus::MemoryLimit)
                    reason_ = "bounded paired dfpn certificate memory limit reached";
                else if (paired.mate_certificate.status == HistoryFlatCertificateStatus::NodeLimit
                         || paired.refutation_certificate.status == HistoryFlatCertificateStatus::NodeLimit)
                    reason_ = "bounded paired dfpn certificate node limit reached";
                else if (!stop.load(std::memory_order_relaxed) && paired.mate.status != HistoryDfpnStatus::Stopped)
                    reason_ = "bounded paired dfpn did not verify an optimal line";
                return Move::none();
            }
            pv_progress_.publish(pv_);
            return pv_.front();
        }
#endif
#if defined(GPS_DFPN_REFUTATION_STUDY)
        if (active_paired_.load(std::memory_order_relaxed))
        {
            // 木ノードと候補検査の上限は設けるが、証明木等の確保はUSI_Hash外。
            // この経路は明示ビルド・明示選択時のみ使う。
            auto paired = paired_.run(*copy, trace, depth, limit, tree_limit_, HistoryLimit,
                                      tree_bytes_, tree_limit_, tree_limit_, &stop,
                                      nullptr, nullptr, tree_bytes_);
            if (paired.verification.line_status == PairedLineStatus::Complete
                && !paired.verification.line.empty())
                pv_ = std::move(paired.verification.line);
            else if (goal != Dfpn::MateGoal::OptimalLine
                     && paired.mate.status == HistoryDfpnStatus::Mate && !paired.mate.witness.empty())
                pv_ = std::move(paired.mate.witness);
            else {
                if (paired.mate.status == HistoryDfpnStatus::AllocationFailure)
                    out_of_memory_ = true;
                else if (paired.mate.status == HistoryDfpnStatus::NodeLimit || paired.nodes == limit)
                    reason_ = "history paired dfpn node limit reached";
                else if (paired.mate.status == HistoryDfpnStatus::TreeLimit)
                    reason_ = "history paired dfpn tree limit reached";
                else if (paired.mate.status == HistoryDfpnStatus::MemoryLimit)
                    reason_ = "history paired dfpn tree memory limit reached";
                else if (paired.mate.status != HistoryDfpnStatus::Stopped)
                    reason_ = paired.mate.status == HistoryDfpnStatus::Mate
                            ? "history paired dfpn optimal line not verified"
                            : "history paired dfpn not resolved within depth limit";
                return Move::none();
            }
            pv_progress_.publish(pv_);
            return pv_.front();
        }
#endif
        auto result = active_iterative_.load(std::memory_order_relaxed)
            ? iterative_.run(*copy, trace, depth, limit, tree_limit_, HistoryLimit, &stop, tree_bytes_)
            : prototype_.run(*copy, trace, depth, limit, tree_limit_, HistoryLimit, &stop,
                             goal != Dfpn::MateGoal::AnyMate, frontier, tree_bytes_);
        if (result.status != HistoryDfpnStatus::Mate)
        {
            if (result.status == HistoryDfpnStatus::NodeLimit) reason_ = "history dfpn node limit reached";
            else if (result.status == HistoryDfpnStatus::TreeLimit) reason_ = "history dfpn tree limit reached";
            else if (result.status == HistoryDfpnStatus::MemoryLimit) reason_ = "history dfpn tree memory limit reached";
            else if (result.status == HistoryDfpnStatus::AllocationFailure) out_of_memory_ = true;
            else if (result.status != HistoryDfpnStatus::Stopped) reason_ = "history dfpn not resolved within depth limit";
            // RefutedWithinDepthは手数内で詰まないだけで、将棋全体の不詰ではない。
            return Move::none();
        }
        if (goal == Dfpn::MateGoal::OptimalLine && !result.optimal)
        {
            reason_ = "history dfpn optimal line not verified";
            return Move::none();
        }
        pv_ = result.optimal && goal != Dfpn::MateGoal::AnyMate
            ? std::move(result.optimal_line) : std::move(result.witness);
        if (pv_.empty()) { reason_ = "history dfpn proof line missing"; return Move::none(); }
        pv_progress_.publish(pv_);
        return pv_.front();
    }
    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return pv_progress_.snapshot(); }
    u64 get_nodes_searched() const override {
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
        if (active_flat_paired_.load(std::memory_order_relaxed)) return flat_paired_.nodes_searched();
#endif
#if defined(GPS_DFPN_REFUTATION_STUDY)
        if (active_paired_.load(std::memory_order_relaxed)) return paired_.nodes_searched();
#endif
        return active_iterative_.load(std::memory_order_relaxed) ? iterative_.nodes_searched() : prototype_.nodes_searched();
    }
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_; }
    const char* incomplete_reason() const override { return reason_; }
    int hashfull() const override { return 0; }

   private:
    HistoryDfpnPrototype prototype_;
    HistoryDfpnIterative iterative_;
#if defined(GPS_DFPN_REFUTATION_STUDY)
    HistoryDfpnPairedSearch paired_;
    bool paired_test_ = false;
    std::atomic<bool> active_paired_{false};
#endif
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
    HistoryDfpnPairedFlatSearch flat_paired_;
    bool flat_paired_test_ = false;
    std::atomic<bool> active_flat_paired_{false};
#endif
    PvProgress pv_progress_;
    bool origin_ = false, assume_sfen_root_ = false, frontier_test_ = false, iterative_test_ = false;
    std::atomic<bool> active_iterative_{false};
    std::atomic<bool> out_of_memory_{false};
    std::string sfen_;
    std::vector<Move> moves_, pv_;
    std::size_t tree_limit_ = 100000;
    std::size_t tree_bytes_ = std::numeric_limits<std::size_t>::max();
    int max_game_ply_ = 0;
    const char* reason_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(USE_MATE_DFPN)
#endif // GPS_DFPN_HISTORY_DFPN_SOLVER_H_INCLUDED
