// Experimental common-interface adapter for history-scoped GPS search.
#ifndef GPS_DFPN_HISTORY_GPS_SOLVER_H_INCLUDED
#define GPS_DFPN_HISTORY_GPS_SOLVER_H_INCLUDED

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
#include "history_gps_search.h"
#include "history_proof.h"
#include "pv_progress.h"

#if defined(USE_MATE_DFPN)
namespace YaneuraOu::Mate::GpsDfpn {

// 試験的な公開ソルバー。指定手数以内の不詰を無制限の不詰に変換しない。
// 表の領域だけをバイト数で制限する。履歴・局面・手順・再帰の一時領域は上限外。
// 設定と完了後のPV・理由の参照は、探索していない間に限る。
class HistoryGpsSolver : public Dfpn::MateDfpnSolverInterface {
   public:
    static constexpr int MaxPlies = 19;
    using Dfpn::MateDfpnSolverInterface::mate_dfpn;

    bool supports_goal(Dfpn::MateGoal goal) const override { return goal == Dfpn::MateGoal::AnyMate; }
    void set_history(bool origin, std::string sfen, std::vector<Move> moves, bool assume_sfen_root = false) {
        origin_ = origin;
        sfen_ = std::move(sfen);
        moves_ = std::move(moves);
        assume_sfen_root_ = assume_sfen_root;
    }
    void alloc(std::size_t size_mb) override {
        constexpr std::size_t MiB = 1024 * 1024;
        arena_.reset();
        allocation_failed_ = false;
        table_bytes_ = size_mb > std::numeric_limits<std::size_t>::max() / MiB
                     ? std::numeric_limits<std::size_t>::max() : size_mb * MiB;
        if (!table_bytes_) return;
        arena_.reset(new (std::nothrow) BoundedArena(table_bytes_, nullptr, &record_peak_));
        if (!arena_ || !arena_->capacity()) {
            arena_.reset();
            allocation_failed_ = true;
        }
    }
    void release() { arena_.reset(); table_bytes_ = 0; allocation_failed_ = false; }
    // 設定・探索を停止した状態で参照する。
    std::size_t record_table_capacity() const { return arena_ ? arena_->capacity() : 0; }
    // 既定またはalloc()で設定した表のバイト上限も維持する。
    void alloc_by_nodes_limit(std::size_t limit) override { record_limit_ = limit; }
    void set_hash_table(MateHashTable*) override {}
    void set_max_game_ply(int ply) override { max_game_ply_ = ply; }

    Move mate_dfpn(const Position& root, u64 nodes_limit) override {
        progress_.store(0, std::memory_order_relaxed);
        out_of_memory_.store(false, std::memory_order_relaxed);
        pv_.clear();
        pv_progress_.clear();
        reason_ = nullptr;
        if (stop.load(std::memory_order_relaxed)) return Move::none();
        if (config_set_ && !supports_goal(config_.goal)) {
            reason_ = "history GPS goal not supported";
            return Move::none();
        }
        int depth = MaxPlies;
        if (max_game_ply_ > 0) {
            const auto remaining = std::int64_t(max_game_ply_) - root.game_ply() + 1;
            if (remaining <= 0) { reason_ = "history GPS depth limit reached"; return Move::none(); }
            depth = static_cast<int>(std::min<std::int64_t>(remaining, MaxPlies));
        }
        if (allocation_failed_) {
            out_of_memory_.store(true, std::memory_order_relaxed);
            return Move::none();
        }
        if (!arena_ || !record_limit_) {
            reason_ = "history GPS record limit reached";
            return Move::none();
        }
        auto copy = std::unique_ptr<Position>(new (std::nothrow) Position());
        if (!copy) { out_of_memory_.store(true, std::memory_order_relaxed); return Move::none(); }
        std::vector<ExactHistoryPosition> trace;
        const auto history = prepare_history_proof(origin_, sfen_, moves_, root, *copy, ValidatedHistoryLimit,
                                                    static_cast<std::size_t>(depth), trace, &stop, assume_sfen_root_);
        if (history != ReplayHistoryStatus::Complete) {
            if (history == ReplayHistoryStatus::AllocationFailure) out_of_memory_.store(true, std::memory_order_relaxed);
            else if (history != ReplayHistoryStatus::Stopped) reason_ = "history GPS could not validate input history";
            return Move::none();
        }
        const auto limit = nodes_limit ? nodes_limit : std::numeric_limits<u64>::max();
        HistoryGpsSearch search;
        const auto result = search.run(*copy, trace, depth, limit, record_limit_, ValidatedHistoryLimit, &stop,
                                       0, 4096, true, true, &progress_, arena_.get(), &record_peak_);
        if (result.outcome() != HistoryGpsOutcome::MateWithinDepth || result.mate_line().empty()) {
            if (result.status() == HistoryGpsStatus::NodeLimit) reason_ = "history GPS node limit reached";
            else if (result.status() == HistoryGpsStatus::TableLimit) reason_ = "history GPS record limit reached";
            else if (result.status() == HistoryGpsStatus::AllocationFailure)
                out_of_memory_.store(true, std::memory_order_relaxed);
            else if (result.status() != HistoryGpsStatus::Stopped) reason_ = "history GPS not resolved within depth limit";
            return Move::none();
        }
        pv_ = result.mate_line();
        pv_progress_.publish(pv_);
        return pv_.front();
    }
    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return pv_progress_.snapshot(); }
    u64 get_nodes_searched() const override { return progress_.load(std::memory_order_relaxed); }
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_.load(std::memory_order_relaxed); }
    const char* incomplete_reason() const override { return reason_; }
    int hashfull() const override { return 0; }

   private:
    std::atomic<std::uint64_t> progress_{0};
    std::atomic<bool> out_of_memory_{false};
    std::atomic<std::size_t> record_peak_{0};
    std::unique_ptr<BoundedArena> arena_;
    PvProgress pv_progress_;
    bool origin_ = false, assume_sfen_root_ = false;
    std::string sfen_;
    std::vector<Move> moves_, pv_;
    std::size_t table_bytes_ = 0;
    // 件数未指定時はarenaのバイト上限で管理する。
    std::size_t record_limit_ = std::numeric_limits<std::size_t>::max();
    bool allocation_failed_ = false;
    int max_game_ply_ = 0;
    const char* reason_ = nullptr;
};
} // namespace YaneuraOu::Mate::GpsDfpn
#endif // defined(USE_MATE_DFPN)
#endif // GPS_DFPN_HISTORY_GPS_SOLVER_H_INCLUDED
