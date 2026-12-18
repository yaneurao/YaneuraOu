// Experimental bounded GPS df-pn recursion with exact per-path records.
#ifndef GPS_DFPN_HISTORY_GPS_SEARCH_H_INCLUDED
#define GPS_DFPN_HISTORY_GPS_SEARCH_H_INCLUDED

#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "attack_iteration.h"
#include "child_update.h"
#include "defense_iteration.h"
#include "osl_attack_estimate.h"
#include "osl_check_raw_order.h"
#include "osl_escape_phase.h"
#include "osl_delay_history.h"
#include "shared_mate_table.h"
#include "short_mate.h"
#include "study_path_presence.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class HistoryGpsStatus { Complete, Unknown, NodeLimit, TableLimit, AllocationFailure, Stopped, Invalid, Restart };
enum class HistoryGpsOutcome { MateWithinDepth, NoMateWithinDepth, Unresolved };

// 履歴と手数に依存する内部Recordを外へ出さない。
class HistoryGpsResult {
   public:
    HistoryGpsResult() = default;
    HistoryGpsStatus status() const { return status_; }
    std::uint64_t nodes() const { return nodes_; }
    int plies() const { return plies_; }
    std::size_t record_bytes_peak() const { return record_bytes_peak_; }
    HistoryGpsOutcome outcome() const {
        if (status_ != HistoryGpsStatus::Complete) return HistoryGpsOutcome::Unresolved;
        if (record_.proof_disproof.is_checkmate_success()) return HistoryGpsOutcome::MateWithinDepth;
        if (record_.proof_disproof.is_checkmate_fail() && !record_.proof_disproof.is_loop_detection())
            return HistoryGpsOutcome::NoMateWithinDepth;
        return HistoryGpsOutcome::Unresolved;
    }
    Move mate_move() const {
        return outcome() == HistoryGpsOutcome::MateWithinDepth ? record_.best_move : Move::none();
    }
    // 要求され、かつ全手の復元が完了した場合のみ非空。最短手順ではない。
    const std::vector<Move>& mate_line() const { return line_; }

   private:
    friend class HistoryGpsSearch;
    HistoryGpsResult(HistoryGpsStatus status, Record record, std::uint64_t nodes = 0)
        : status_(status), record_(std::move(record)), nodes_(nodes) {}
    HistoryGpsStatus status_ = HistoryGpsStatus::Unknown;
    Record record_;
    std::uint64_t nodes_ = 0;
    int plies_ = -1;
    std::size_t record_bytes_peak_ = 0;
    std::vector<Move> line_;
};

// 研究用。結果は常に指定手数以内の判定。資源上限と分類できない循環は未確定。
// 履歴の合法性と根局面は呼び出し側が検証する。record_bytes指定時は局面表の所有領域にバイト上限を適用する。
// 履歴、探索中の局面・手・一時Recordなどはその上限外。0なら表のバイト上限なし。
// 合流、持駒優越、oracle、最短手順復元には対応しない。
// 詰将棋エンジンのGPSHistoryExperimentalからHistoryGpsSolverを介して使用する。
// 指定時に詰み手順の一例を復元する。手順は表と別領域で、復元もノード上限を共有する。
// adjudicate_fourfoldは実験用で、攻方の連続王手と通常の千日手だけを不詰として扱う。
class HistoryGpsSearch {
    friend struct HistoryGpsSearchTestAccess;
   public:
    void set_twofold_search(bool enabled) { twofold_search_ = enabled; }
    // OSL順の部分応手探索。利用条件は呼び出し元で選ぶ。
    void set_osl_partial_study(bool enabled) { osl_partial_study_ = enabled; }
    // 小さな探索では部分応手の準備費用が支配的になるため、指定ノード以降に使う。
    void set_osl_activation_nodes(std::uint64_t nodes) { osl_activation_nodes_ = nodes; }
    // 部分応手の全幅化で一旦親へ戻る、本家GPSの制御順を調べる。
    void set_osl_full_width_return_study(bool enabled) { osl_full_width_return_study_ = enabled; }
    void set_d2_study(bool enabled) { d2_study_ = enabled; }
    // 本家との呼び出し比較用。王手なしをD2で確定せず、通常探索に回す。
    void set_d2_defer_no_checks_study(bool enabled) { d2_defer_no_checks_study_ = enabled; }
    // 本家のgrandparent delayを履歴付き探索で比較する研究設定。
    void set_grandparent_delay_study(bool enabled) { grandparent_delay_study_ = enabled; }
    // 別履歴の詰み候補を、全応手と現在の履歴を確認してからのみ使う研究設定。
    void set_verified_short_mate_study(bool enabled) { verified_short_mate_study_ = enabled; }
    // 研究用。各runの手順記録に別途確保する容量。0なら無効。
    // 成・不成の組の判定には部分応手の研究設定も必要。
    void set_dag_presence_study(std::size_t bytes) { dag_presence_bytes_ = bytes; }
    // 別履歴の正の有限値を未確定子の初期値として試す。集計・閾値にも影響する研究設定。
    // 確定結果は共有しないが、履歴依存値を使う場合の一般的な安全性は未検証。
    void set_cross_history_frontier_study(bool enabled) { cross_history_frontier_study_ = enabled; }
    // 一致する履歴の未確定値より別履歴のキャッシュを優先する比較実験。安全性は未検証。
    void set_cross_history_refresh_study(bool enabled) { cross_history_refresh_study_ = enabled; }
    // 異なる持駒・残り手数の未確定値を初期値として試す。一般的な正しさは未検証。
    void set_dominance_frontier_study(bool enabled) { dominance_frontier_study_ = enabled; }
    // 本家の長い王手の集計を試す研究設定。訪問表の履歴依存性と正しさは未検証。
    void set_long_check_study(bool enabled) { long_check_study_ = enabled; }
    std::uint64_t dag_presence_failures() const { return dag_presence_failures_; }
    std::uint64_t dag_presence_groups() const { return dag_presence_groups_; }
    std::size_t dag_presence_used_bytes() const { return dag_presence_used_bytes_; }
    std::size_t dag_presence_collections() const { return dag_presence_collections_; }
    std::size_t dag_presence_collected() const { return dag_presence_collected_; }
    std::size_t dag_presence_refreshes() const { return dag_presence_refreshes_; }
    std::uint64_t dag_mask_hits() const { return dag_mask_hits_; }
    std::uint64_t dag_mask_store_failures() const { return dag_mask_store_failures_; }
    std::uint64_t cross_history_frontier_hits() const { return cross_history_frontier_hits_; }
    std::uint64_t cross_history_refresh_hits() const { return cross_history_refresh_hits_; }
    std::uint64_t dominance_frontier_hits() const { return dominance_frontier_hits_; }
    std::uint64_t long_check_study_groups() const { return long_check_study_groups_; }
    std::uint64_t d2_study_calls() const { return d2_study_calls_; }
    std::uint64_t d2_study_estimates() const { return d2_study_estimates_; }
    std::uint64_t d2_study_no_checks() const { return d2_study_no_checks_; }
    std::uint64_t grandparent_delay_nodes() const { return grandparent_delay_nodes_; }
    std::uint64_t verified_short_mate_hits() const { return verified_short_mate_hits_; }
    std::uint64_t verified_short_mate_attempts() const { return verified_short_mate_attempts_; }
    std::uint64_t partial_study_nodes() const { return partial_study_nodes_; }
    std::uint64_t partial_study_widenings() const { return partial_study_widenings_; }
    std::uint64_t partial_study_thresholds() const { return partial_study_thresholds_; }
    std::uint64_t partial_study_revisits() const { return partial_study_revisits_; }
    HistoryGpsResult run(Position& pos, const std::vector<ExactHistoryPosition>& trace, int plies,
                         std::uint64_t node_limit, std::size_t record_limit, std::size_t history_limit,
                         const std::atomic<bool>* stop = nullptr, std::size_t record_bytes = 0,
                         std::size_t record_index_slots = 4096, bool need_line = false,
                         bool adjudicate_fourfold = false, std::atomic<std::uint64_t>* progress = nullptr,
                         BoundedArena* external_arena = nullptr, std::atomic<std::size_t>* external_peak = nullptr,
                         SharedMateTable* shared_hints = nullptr,
                         ConcurrentHistoryRecordTable* shared_records = nullptr,
                         std::atomic<std::uint64_t>* shared_nodes = nullptr,
                         const std::atomic<bool>* parallel_done = nullptr, unsigned worker_id = 0,
                         // 非共有カウンター使用時、呼び出し前に消費したノード数。
                         std::uint64_t initial_nodes = 0) {
        nodes_ = 0;
        study_ancestry_.clear();
        dag_presence_ = nullptr;
        dag_presence_failures_ = dag_presence_groups_ = 0;
        dag_presence_used_bytes_ = 0;
        dag_presence_collections_ = dag_presence_collected_ = dag_presence_refreshes_ = 0;
        dag_mask_hits_ = dag_mask_store_failures_ = 0;
        cross_history_frontier_hits_ = 0;
        cross_history_refresh_hits_ = 0;
        dominance_frontier_hits_ = 0;
        long_check_study_groups_ = 0;
        grandparent_delay_nodes_ = 0;
        verified_short_mate_hits_ = verified_short_mate_attempts_ = 0;
        partial_study_nodes_ = 0;
        partial_study_widenings_ = 0;
        partial_study_thresholds_ = 0;
        partial_study_revisits_ = 0;
        d2_study_calls_ = 0;
        d2_study_estimates_ = 0;
        d2_study_no_checks_ = 0;
#if defined(GPS_DFPN_COUNT_DIAGNOSTIC)
        diagnostic_attack_calls_ = diagnostic_defense_calls_ = diagnostic_d2_calls_ = 0;
#endif
        initial_nodes_ = initial_nodes;
        limit_ = node_limit;
        stop_ = stop;
        parallel_done_ = parallel_done;
        shared_nodes_ = shared_nodes;
        progress_ = progress;
        if (progress_ && !shared_nodes_) progress_->store(initial_nodes_, std::memory_order_relaxed);
        adjudicate_fourfold_ = adjudicate_fourfold;
        shared_hints_ = shared_hints;
        Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (plies < 0 || plies >= MAX_PLY || !node_limit || initial_nodes_ > node_limit || trace.empty()
            || ((cross_history_frontier_study_ || long_check_study_) && !dag_presence_bytes_)
            || (dominance_frontier_study_ && !cross_history_frontier_study_)
            || (cross_history_refresh_study_ && !cross_history_frontier_study_)
            || (grandparent_delay_study_ && !osl_partial_study_)
            || (verified_short_mate_study_ && (!d2_study_ || !dag_presence_bytes_))
            || history_limit > std::numeric_limits<std::size_t>::max() - std::size_t(plies) - 1)
            return {HistoryGpsStatus::Invalid, initial, nodes_};
        // 反復処理が受け取るnodes_はこのrun()内の局所値。
        iteration_limit_ = shared_nodes_ ? limit_ : limit_ - initial_nodes_;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() < std::size_t(plies) + 1)
            return {HistoryGpsStatus::Invalid, initial, nodes_};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        const auto attacker = pos.side_to_move();
        attacker_ = attacker;
        // 利き表は元の履歴の駒番号を持つ。探索根から振り直した番号と
        // 盤上・持駒とも一致する場合だけ、以後の差分更新を共用する。
        use_effect_piece_numbers_ = false;
        piece_numbers_ = osl_partial_study_ ? OslPieceNumbers::from_position(pos) : std::nullopt;
#if defined(GPS_PACKED_EFFECT_STUDY)
        if (piece_numbers_ && osl_effect_piece_numbers_match(pos, *piece_numbers_)) {
            use_effect_piece_numbers_ = true;
            piece_numbers_.reset();
        }
#endif
        std::atomic<std::size_t> record_peak{0};
        BoundedArena record_arena(external_arena ? 0 : record_bytes, nullptr, &record_peak);
        auto* arena = shared_records ? nullptr : external_arena ? external_arena : record_bytes ? &record_arena : nullptr;
        if (!shared_records && external_arena && (!external_arena->capacity() || external_arena->used() || !external_peak
                               || !external_arena->observes_peak(external_peak)))
            return {HistoryGpsStatus::Invalid, initial, nodes_};
        if (!shared_records && external_arena) external_peak->store(0, std::memory_order_relaxed);
        if (!shared_records && !external_arena && record_bytes && !record_arena.capacity())
            return {record_bytes < BoundedArena::minimum_capacity() ? HistoryGpsStatus::TableLimit
                                                                   : HistoryGpsStatus::AllocationFailure,
                    initial, nodes_};
        HistorySearchContext context(record_limit, history_limit + std::size_t(plies) + 1,
                                     arena, arena ? std::min(record_limit, record_index_slots) : 0,
                                     arena != nullptr || shared_records != nullptr, arena != nullptr, shared_records, worker_id);
        context.set_twofold_search(twofold_search_);
        if (dag_presence_bytes_) context.set_digest_tracking(true);
        if (context.start(pos, trace, attacker, history_limit, std::size_t(plies)) != HistoryStatus::Ready)
            return {HistoryGpsStatus::Invalid, initial, nodes_};
        std::optional<StudyPathPresence> presence;
        if (dag_presence_bytes_) {
            presence.emplace(attacker, dag_presence_bytes_, cross_history_frontier_study_, dominance_frontier_study_,
                             verified_short_mate_study_);
            dag_presence_ = &*presence;
        }
        RecordTable records(attacker);
        PathTable paths(attacker);
        const PathEncoding path(attacker);
        auto result = attack(pos, context, records, paths, path, plies,
                             ProofDisproof(RootProofThreshold, RootDisproofThreshold), Move::none(), PIECE_NB);
        if (need_line && result.status_ == HistoryGpsStatus::Complete && result.record_.proof_disproof.is_checkmate_success())
        {
            result.status_ = reconstruct(pos, context, attacker, plies, Move::none(), PIECE_NB, result.line_);
            if (result.status_ != HistoryGpsStatus::Complete) result.line_.clear();
        }
        result.nodes_ = nodes_;
        result.plies_ = plies;
        result.record_bytes_peak_ = shared_records ? shared_records->peak_bytes()
            : (external_arena ? external_peak : &record_peak)->load(std::memory_order_relaxed);
        if (result.status_ == HistoryGpsStatus::Complete && !result.record_.proof_disproof.is_final())
            result.status_ = HistoryGpsStatus::Unknown;
#if defined(GPS_DFPN_COUNT_DIAGNOSTIC)
        // OSLのattack/defense・研究用D2相当の呼び出し数。
        // 未実装のA3や証明シミュレーションは含まない。
        // 手順復元とUSI準備も含まない。探索上限に使うノード数は変更しない。
        sync_cout << "info string gps diagnostic worker " << worker_id
                  << " attack " << diagnostic_attack_calls_ << " defense " << diagnostic_defense_calls_
                  << " d2 " << diagnostic_d2_calls_
                  << sync_endl;
#endif
        if (dag_presence_) {
            dag_presence_used_bytes_ = dag_presence_->used_bytes();
            dag_presence_collections_ = dag_presence_->collections();
            dag_presence_collected_ = dag_presence_->collected();
        }
        dag_presence_ = nullptr;
        return result;
    }

    // 証明済みの共有表から、一人だけが残りのノード予算で手順を復元する。
    // ワーカーはすべて停止済みとし、共有ノード数には先行探索も含める。
    void restore_shared_line(Position& pos, const std::vector<ExactHistoryPosition>& trace, int plies,
                             std::uint64_t node_limit, std::size_t record_limit, std::size_t history_limit,
                             const std::atomic<bool>* stop, ConcurrentHistoryRecordTable& shared_records,
                             std::atomic<std::uint64_t>& shared_nodes, HistoryGpsResult& result) {
        nodes_ = 0;
        limit_ = node_limit;
        iteration_limit_ = node_limit;
        stop_ = stop;
        parallel_done_ = nullptr;
        shared_nodes_ = &shared_nodes;
        progress_ = nullptr;
        result.line_.clear();
        if (result.outcome() != HistoryGpsOutcome::MateWithinDepth || plies < 0 || plies >= MAX_PLY
            || trace.empty() || history_limit > std::numeric_limits<std::size_t>::max() - std::size_t(plies) - 1) {
            result.status_ = HistoryGpsStatus::Invalid;
            return;
        }
        HistorySearchContext context(record_limit, history_limit + std::size_t(plies) + 1,
                                     nullptr, 0, true, false, &shared_records, 0);
        context.set_twofold_search(twofold_search_);
        if (context.start(pos, trace, pos.side_to_move(), history_limit, std::size_t(plies)) != HistoryStatus::Ready) {
            result.status_ = HistoryGpsStatus::Invalid;
            return;
        }
        result.status_ = reconstruct(pos, context, pos.side_to_move(), plies, Move::none(), PIECE_NB, result.line_);
        result.nodes_ += nodes_;
        // 復元中にも共有表を更新するため、探索終了時の最大使用量を取り直す。
        result.record_bytes_peak_ = shared_records.peak_bytes();
        if (result.status_ != HistoryGpsStatus::Complete) result.line_.clear();
    }

   private:
    struct StudyAncestryGuard {
        std::vector<OslHistoryMove>* path;
        StudyAncestryGuard(std::vector<OslHistoryMove>& path_, bool enabled, Move move, Piece captured)
            : path(enabled ? &path_ : nullptr) { if (path) path->push_back({move, captured != NO_PIECE}); }
        ~StudyAncestryGuard() { if (path) path->pop_back(); }
    };
    static std::optional<ProofDisproof> value(std::uint64_t proof, std::uint64_t disproof) {
        if (proof >= ProofDisproof::PROOF_MAX || disproof >= ProofDisproof::DISPROOF_MAX || !(proof || disproof)
            || ((proof == 0) == (disproof < ProofDisproof::DISPROOF_LIMIT))
            || ((disproof == 0) == (proof < ProofDisproof::PROOF_LIMIT))) return std::nullopt;
        return ProofDisproof(static_cast<std::uint32_t>(proof), static_cast<std::uint32_t>(disproof));
    }
    bool stopped() const {
        return (stop_ && stop_->load(std::memory_order_relaxed))
            || (parallel_done_ && parallel_done_->load(std::memory_order_relaxed));
    }
    HistoryGpsStatus enter_node() {
        if (stopped()) return HistoryGpsStatus::Stopped;
        if (shared_nodes_) {
            auto count = shared_nodes_->load(std::memory_order_relaxed);
            do {
                if (count >= limit_) return HistoryGpsStatus::NodeLimit;
            } while (!shared_nodes_->compare_exchange_weak(count, count + 1, std::memory_order_relaxed));
        } else if (nodes_ >= limit_ - initial_nodes_) return HistoryGpsStatus::NodeLimit;
        ++nodes_;
        if (progress_ && !shared_nodes_) progress_->store(initial_nodes_ + nodes_, std::memory_order_relaxed);
        return HistoryGpsStatus::Complete;
    }
    HistoryGpsStatus reconstruct(Position& pos, HistorySearchContext& context, Color attacker, int remaining,
                                 Move incoming, Piece captured, std::vector<Move>& line) {
        const auto entered = enter_node();
        if (entered != HistoryGpsStatus::Complete) return entered;
        Record record;
        if (remaining < 0 || !context.probe(pos, remaining, incoming, captured, record)
            || !record.proof_disproof.is_checkmate_success()) return HistoryGpsStatus::Unknown;
        const bool attacking = pos.side_to_move() == attacker;
        Move selected = Move::none();
        if (attacking)
        {
            if (!remaining || !record.best_move.is_ok()) return HistoryGpsStatus::Unknown;
            const auto checks = generate_check_moves(pos);
            if (std::find(checks.moves.begin(), checks.moves.end(), record.best_move) == checks.moves.end())
                return HistoryGpsStatus::Unknown;
            selected = record.best_move;
        }
        else
        {
            const auto escapes = generate_escape_moves(pos);
            if (!escapes.in_check) return HistoryGpsStatus::Unknown;
            if (escapes.moves.empty()) return HistoryGpsStatus::Complete;
            if (!remaining) return HistoryGpsStatus::Unknown;
            for (Move move : escapes.moves)
            {
                const auto child = context.probe_child(pos, move, remaining - 1, pos.piece_on(move.to_sq()));
                if (child.status == HistoryStatus::Ready && child.found
                    && child.record.proof_disproof.is_checkmate_success()) { selected = move; break; }
            }
            if (!selected.is_ok()) return HistoryGpsStatus::Unknown;
        }
        const auto child = context.probe_child(pos, selected, remaining - 1, pos.piece_on(selected.to_sq()));
        if (child.status != HistoryStatus::Ready || !child.found
            || !(attacking ? result_after_move(child.record.proof_disproof, selected)
                           : child.record.proof_disproof).is_checkmate_success())
            return HistoryGpsStatus::Unknown;
        const auto taken = pos.piece_on(selected.to_sq());
        line.push_back(selected);
        auto result = HistoryGpsStatus::Unknown;
        const auto status = context.visit_child(pos, selected, [&](HistoryStatus state) {
            if (state == HistoryStatus::Ready)
                result = reconstruct(pos, context, attacker, remaining - 1, selected, taken, line);
        });
        return status == HistoryStatus::Ready ? result : HistoryGpsStatus::Unknown;
    }
    void count_subtree(Record& record, std::uint64_t start_nodes) const {
        const auto total = std::uint64_t(record.node_count) + (nodes_ - start_nodes);
        record.node_count = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            total, std::numeric_limits<std::uint32_t>::max()));
    }
    bool save_attack(const Position& pos, HistorySearchContext& context, AttackNode& node, std::uint64_t start_nodes) {
        count_subtree(node.record, start_nodes);
        if (!save_history_attack_node(pos, context, node)) return false;
        if (dag_presence_ && cross_history_frontier_study_ && !node.record.proof_disproof.is_final())
            dag_presence_->store_frontier(pos.key(), attacker_, node.history.remaining, node.record.proof_disproof);
        if (dag_presence_ && dominance_frontier_study_ && !node.record.proof_disproof.is_final())
            dag_presence_->store_dominance(pos.board_key(), attacker_, pos.hand_of(attacker_), node.history.remaining, node.record.proof_disproof);
        if (shared_hints_ && node.record.best_move.is_ok())
            shared_hints_->store(pos.key(), attacker_, node.record.best_move);
        // 攻方の途中局面も、その局面までの完全な履歴が一致する場合に限り、
        // 後のleaf探索の根として再利用できる。証明駒や途中の探索記録は共有しない。
        if (shared_hints_ && adjudicate_fourfold_ && context.below_root() && node.history.remaining > 0
            && node.record.proof_disproof.is_final() && !node.record.proof_disproof.is_loop_detection()) {
            const auto digest = context.path_digest();
            if (node.record.proof_disproof.is_checkmate_success() && node.record.best_move.is_ok())
                shared_hints_->store_history_mate(pos.key(), attacker_, node.history.remaining,
                                                  digest.first, digest.second, context.path_size(), node.record.best_move, twofold_search_);
            else if (node.record.proof_disproof.is_checkmate_fail() && !node.children.empty())
                shared_hints_->store_history_no_mate(pos.key(), attacker_, node.history.remaining,
                                                     digest.first, digest.second, context.path_size(), twofold_search_);
        }
        return true;
    }
    bool save_defense(const Position& pos, HistorySearchContext& context, DefenseNode& node, std::uint64_t start_nodes) {
        count_subtree(node.record, start_nodes);
        if (!save_history_defense_node(pos, context, node)) return false;
        if (dag_presence_ && verified_short_mate_study_ && node.record.proof_disproof.is_checkmate_success())
            dag_presence_->store_mate_hint(pos.key());
        if (dag_presence_ && cross_history_frontier_study_ && !node.record.proof_disproof.is_final())
            dag_presence_->store_frontier(pos.key(), attacker_, node.history.remaining, node.record.proof_disproof);
        if (dag_presence_ && dominance_frontier_study_ && !node.record.proof_disproof.is_final())
            dag_presence_->store_dominance(pos.board_key(), attacker_, pos.hand_of(attacker_), node.history.remaining, node.record.proof_disproof);
        // 反証手は履歴に依存し得るので、確定結果ではなく並べ替え用の候補として共有する。
        if (shared_hints_ && node.record.proof_disproof.is_checkmate_fail()
            && !node.record.proof_disproof.is_loop_detection() && node.record.best_move.is_ok())
            shared_hints_->store(pos.key(), attacker_, node.record.best_move);
        return true;
    }
    // 通常の研究設定では履歴記録のある子を除く。refresh研究を明示した場合のみ未確定値を置き換える。
    // 循環・確定済みの子には使わないが、履歴依存の値の置換は安全性未検証。
    template<typename Node>
    void study_cross_history_frontier(Position& pos, HistorySearchContext& context, Node& node, int remaining) {
        if (!dag_presence_ || !cross_history_frontier_study_ || remaining < 1) return;
        for (auto&& child : node.children) {
            if (child.skipped || child.history_blocked || child.state.record.proof_disproof.is_final()) continue;
            const auto exact = context.probe_child(pos, child.move, remaining - 1, pos.piece_on(child.move.to_sq()));
            if (exact.status != HistoryStatus::Ready || (exact.found && !cross_history_refresh_study_)) continue;
            pos.do_move(child.move);
            ProofDisproof estimate;
            const bool found = dag_presence_->probe_frontier(pos.key(), attacker_, remaining - 1, estimate);
            const bool dominance = !exact.found && !found && dominance_frontier_study_
                && dag_presence_->probe_dominance(pos.board_key(), attacker_, pos.hand_of(attacker_), estimate);
            pos.undo_move(child.move);
            if (found || dominance) {
                child.state.record.proof_disproof = estimate;
                if (dominance) {
                    child.state.record.node_count = std::max<std::uint32_t>(1, child.state.record.node_count);
                    ++dominance_frontier_hits_;
                } else {
                    ++cross_history_frontier_hits_;
                    if (exact.found) ++cross_history_refresh_hits_;
                }
            }
        }
    }
    // 受方の各応手の先にある１手詰めを、現在の履歴と残り手数で検証する。
    // 候補が見つからない場合は不詰とせず、通常のdf-pnで調べる。
    HistoryGpsStatus study_defense_one_ply(Position& pos, HistorySearchContext& context, DefenseNode& node,
                                          std::uint32_t& disproof_average) {
        disproof_average = 1;
        if (!d2_study_ || nodes_ < osl_activation_nodes_ || node.history.remaining < 2) return HistoryGpsStatus::Complete;
        std::uint64_t disproof_sum = 0, frontier_count = 0;
        for (std::size_t i = 0; i < node.children.size(); ++i) {
            auto&& child = node.children[i];
            if (child.skipped || child.history_blocked || node.record.solved.test(i)
                || child.state.record.proof_disproof != ProofDisproof::unknown()) continue;
            const auto entered = enter_node();
            if (entered != HistoryGpsStatus::Complete) return entered;
            ++d2_study_calls_;
#if defined(GPS_DFPN_COUNT_DIAGNOSTIC)
            ++diagnostic_d2_calls_;
#endif
            const Move escape = child.move;
            const Piece escape_capture = pos.piece_on(escape.to_sq());
            bool found = false, stored = true, interrupted = false, context_error = false, estimated = false;
            ProofDisproof estimate = ProofDisproof::unknown();
#if defined(GPS_LAZY_PROBE_STUDY)
            // This fixed-depth probe returns to the current position before
            // searching another child. Queries during it use the board fallback.
            const bool suspended = pos.gps_begin_probe();
#endif
            const auto child_status = context.visit_child(pos, escape, [&](HistoryStatus state) {
                if (state != HistoryStatus::Ready) return;
                const Color attack = pos.side_to_move();
                const auto checks = generate_check_moves(pos);
                // 合法な王手がない攻方局面は、履歴を考慮した後ならその場で反証できる。
                // 玉が存在しない等、終端を確定できない局面は通常探索に任せる。
                if (checks.moves.empty() && !d2_defer_no_checks_study_) {
                    Record refutation(pos.hand_of(BLACK), pos.hand_of(WHITE));
                    if (set_attack_leaf(pos, checks, refutation)) {
                        refutation.set_last_move(escape, escape_capture);
                        stored = context.store(pos, node.history.remaining - 1, escape, escape_capture, refutation);
                        found = stored;
                        if (found) ++d2_study_no_checks_;
                    }
                }
                for (Move move : checks.moves) {
                    if (stopped()) { interrupted = true; break; }
#if defined(GPS_LAZY_PROBE_STUDY)
                    // 玉の逃げ道が確実に残る候補は１手詰めにならない。
                    // 履歴・手数上限で下見が失敗する場合は従来の検査を通す。
                    if (context.uses_hash_history() && check_has_known_king_escape(pos, move)) {
                        const auto skipped = context.skip_nonmate_check(pos, move);
                        if (skipped) {
#if defined(GPS_PACKED_EFFECT_VERIFY)
                            pos.do_move(move, true);
                            const bool mated = pos.is_mated();
                            pos.undo_move(move);
                            if (mated) std::abort();
#endif
                            if (*skipped == HistoryStatus::Fourfold) continue;
                            if (*skipped != HistoryStatus::Ready) { context_error = true; break; }
                            continue;
                        }
                    }
#endif
                    const Piece captured = pos.piece_on(move.to_sq());
                    Record leaf;
                    bool mate = false;
                    const auto check_status = context.visit_child<true>(pos, move, [&](HistoryStatus check_state) {
                        if (check_state != HistoryStatus::Ready) return;
                        leaf = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
                        mate = set_defense_leaf(pos, generate_escape_moves(pos), leaf)
                            && result_after_move(leaf.proof_disproof, move).is_checkmate_success();
                        if (mate) {
                            leaf.set_last_move(move, captured);
                            stored = context.store(pos, node.history.remaining - 2, move, captured, leaf);
                        }
                    });
                    if (check_status == HistoryStatus::Fourfold) continue;
                    if (check_status != HistoryStatus::Ready) { context_error = true; break; }
                    if (!mate) continue;
                    if (!stored) break;
                    Record proof(pos.hand_of(BLACK), pos.hand_of(WHITE));
                    set_checkmate_attack(proof, attack, leaf, move, captured);
                    // D2は攻方の１手詰みを証明したので、受方終端のNoEscapeとは区別する。
                    proof.proof_disproof = ProofDisproof::checkmate();
                    proof.set_last_move(escape, escape_capture);
                    stored = context.store(pos, node.history.remaining - 1, escape, escape_capture, proof);
                    found = stored;
                    break;
                }
                // 未確定の初期値は指し手選択用だけに使い、不詰の証明として保存しない。
                if (!found && stored && !interrupted && !context_error
                    && (!checks.moves.empty() || d2_defer_no_checks_study_) && !pos.checkers()) {
                    estimate = osl_attack_estimate(pos);
                    estimated = true;
                }
            });
#if defined(GPS_LAZY_PROBE_STUDY)
            if (suspended) pos.gps_end_probe();
#endif
            if (interrupted || stopped()) return HistoryGpsStatus::Stopped;
            if (!stored) return HistoryGpsStatus::TableLimit;
            if (context_error) return HistoryGpsStatus::Unknown;
            if (child_status == HistoryStatus::Fourfold) continue;
            if (child_status != HistoryStatus::Ready) return HistoryGpsStatus::Unknown;
            if (!found) {
                if (estimated) {
                    child.state.record.proof_disproof = estimate;
                    ++d2_study_estimates_;
                    disproof_sum += estimate.disproof();
                    ++frontier_count;
                }
                continue;
            }
            const auto updated = update_history_defense_child(pos, node, i, context);
            // 別ワーカーが先に反証を確定していれば、その結果を呼び出し元で保存する。
            if (updated == ChildUpdateStatus::Final) return HistoryGpsStatus::Complete;
            if (updated != ChildUpdateStatus::Continue) return HistoryGpsStatus::Unknown;
        }
        if (frontier_count)
            disproof_average = static_cast<std::uint32_t>(std::max<std::uint64_t>(1, disproof_sum / frontier_count));
        return HistoryGpsStatus::Complete;
    }
    // 別履歴での詰みは候補としてだけ扱う。現在の履歴で受方の全合法応手と
    // 各応手後の１手詰みを再検証し、成功した場合だけ同じ履歴の表に証明を保存する。
    HistoryGpsStatus study_verify_short_mate_hints(Position& pos, HistorySearchContext& context,
                                                    RecordTable& records, PathTable& paths,
                                                    const PathEncoding& path, AttackNode& node, int remaining) {
        if (!verified_short_mate_study_ || !dag_presence_ || remaining < 3) return HistoryGpsStatus::Complete;
        for (std::size_t i = 0; i < node.children.size(); ++i) {
            const auto& candidate = node.children[i];
            if (candidate.skipped || candidate.history_blocked || node.record.solved.test(i)
                || candidate.state.record.proof_disproof.is_final()) continue;
            const Move move = candidate.move;
            const Piece capture = pos.piece_on(move.to_sq());
            pos.do_move(move);
            const bool hinted = dag_presence_->has_mate_hint(pos.key());
            pos.undo_move(move);
            if (!hinted) continue;
            if (stopped()) return HistoryGpsStatus::Stopped;
            const auto entered = enter_node();
            if (entered != HistoryGpsStatus::Complete) return entered;
            ++verified_short_mate_attempts_;
            HistoryGpsStatus verification = HistoryGpsStatus::Complete;
            bool proved = false;
            const auto visited = context.visit_child<true>(pos, move, [&](HistoryStatus status) {
                if (status != HistoryStatus::Ready) return;
                PathEncoding child_path = path;
                child_path.push(move);
                auto defense = prepare_defense_node(pos, records, paths, child_path, false, nullptr, false, nullptr,
                                                    &context, remaining - 1, move, capture, adjudicate_fourfold_);
                if (defense.status == DefenseNodeStatus::Ready) {
                    std::uint32_t average = 1;
                    verification = study_defense_one_ply(pos, context, defense, average);
                    if (verification != HistoryGpsStatus::Complete) return;
                    bool all_solved = !defense.children.empty();
                    for (std::size_t j = 0; j < defense.children.size(); ++j)
                        all_solved = all_solved && defense.record.solved.test(j);
                    if (defense.status == DefenseNodeStatus::Ready && all_solved) {
                        defense.record.proof_disproof = ProofDisproof::checkmate();
                        set_checkmate_defense(defense.record, ~pos.side_to_move(), unblockable_check(pos));
                        defense.status = DefenseNodeStatus::Final;
                    }
                }
                if (defense.status == DefenseNodeStatus::Final
                    && defense.record.proof_disproof.is_checkmate_success()) {
                    if (!save_history_defense_node(pos, context, defense)) verification = HistoryGpsStatus::TableLimit;
                    else proved = true;
                }
            });
            if (verification != HistoryGpsStatus::Complete) return verification;
            if (visited == HistoryStatus::Fourfold) continue;
            if (visited != HistoryStatus::Ready) return HistoryGpsStatus::Unknown;
            if (!proved) continue;
            const auto updated = update_history_attack_child(pos, node, i, context);
            if (updated == ChildUpdateStatus::Final) { ++verified_short_mate_hits_; return HistoryGpsStatus::Complete; }
            if (updated != ChildUpdateStatus::Continue) return HistoryGpsStatus::Unknown;
        }
        return HistoryGpsStatus::Complete;
    }
    // 親の配列は再帰中も使用する。深さごとに確保し、戻る際に容量を返す。
    template<typename Children> struct ChildBufferLease {
        Children& children;
        Children& slot;
        ChildBufferLease(Children& c, Children& s) : children(c), slot(s) {}
        // 全幅への作り直しでも、ノードの代入前に容量を返して再利用する。
        void recycle() { children.clear(); slot.swap(children); }
        ~ChildBufferLease() { recycle(); }
        ChildBufferLease(const ChildBufferLease&) = delete;
        ChildBufferLease& operator=(const ChildBufferLease&) = delete;
    };
    template<typename Children>
    static Children& child_slot(std::deque<Children>& slots, int depth) {
        assert(depth >= 0);
        if (slots.size() <= std::size_t(depth)) slots.resize(std::size_t(depth) + 1);
        return slots[std::size_t(depth)];
    }
    HistoryGpsResult attack(Position& pos, HistorySearchContext& context, RecordTable& records, PathTable& paths,
                            const PathEncoding& path, int remaining, ProofDisproof threshold, Move incoming, Piece captured) {
        StudyAncestryGuard ancestry(study_ancestry_, grandparent_delay_study_, incoming, captured);
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
#if defined(GPS_PACKED_EFFECT_STUDY)
        if (use_effect_piece_numbers_ && !pos.gps_effect_valid()) return {HistoryGpsStatus::Unknown, empty};
#endif
        const auto start_nodes = nodes_;
        const auto entered = enter_node();
        if (entered != HistoryGpsStatus::Complete) return {entered, empty};
        // 子の探索中に閾値を超えても、この局面の生成順と選択方式は揃える。
        const bool osl_this_node = osl_partial_study_ && nodes_ >= osl_activation_nodes_;
        std::optional<StudyPathPresence::Visit> presence_visit;
        if (dag_presence_) {
            presence_visit.emplace(*dag_presence_, pos.board_key(), pos.hand_of(BLACK), nodes_);
            if (!presence_visit->entered()) ++dag_presence_failures_;
        }
#if defined(GPS_DFPN_COUNT_DIAGNOSTIC)
        ++diagnostic_attack_calls_;
#endif
        auto working = context.mark_working();
        CheckMoves checks;
        bool return_generated_checks = false;
        std::vector<Move> ordered;
        const CheckMoves* generated = nullptr;
        const std::vector<Move>* order = nullptr;
        Move hint = Move::none();
        if (shared_hints_) {
            const auto cached = shared_hints_->probe_attack(pos.key(), attacker_);
            const int noChecks = cached.no_checks;
            hint = cached.move;
            if (noChecks >= 0) {
                checks.has_pawn_checkmate = bool(noChecks);
                generated = &checks;
            } else {
                checks = generate_check_moves(pos, false, &check_moves_scratch_);
                return_generated_checks = true;
                generated = &checks;
                // 玉のない局面は詰み・不詰を確定できないので共有しない。
                if (checks.moves.empty() && pos.square<KING>(~pos.side_to_move()) != SQ_NB)
                    shared_hints_->store_no_checks(pos.key(), attacker_, checks.has_pawn_checkmate);
            }
            if (hint.is_ok() && noChecks < 0) {
                const auto it = std::find(checks.moves.begin(), checks.moves.end(), hint);
                if (it != checks.moves.end() && it != checks.moves.begin()) {
                    ordered = checks.moves;
                    std::rotate(ordered.begin(), ordered.begin() + (it - checks.moves.begin()),
                                ordered.begin() + (it - checks.moves.begin()) + 1);
                    generated = &checks;
                    order = &ordered;
                }
            }
        }
        bool return_order_input = false;
        if ((piece_numbers_ || use_effect_piece_numbers_) && osl_this_node) {
            if (!generated) {
                checks = generate_check_moves(pos, false, &check_moves_scratch_);
                generated = &checks;
                return_generated_checks = true;
            }
            auto osl_order = std::move(check_order_input_);
            osl_order = checks.moves;
            // 並べ替えは再帰前に完了し、結果は osl_order が所有する。
            bool ordered_ok = false;
#if defined(GPS_PACKED_EFFECT_STUDY)
            if (use_effect_piece_numbers_) {
                if (!pos.gps_effect_valid()) return {HistoryGpsStatus::Unknown, empty};
                ordered_ok = order_osl_generated_checks(pos, OslEffectPieceNumbers(pos), osl_order, &check_order_scratch_);
            } else
#endif
                ordered_ok = order_osl_generated_checks(pos, *piece_numbers_, osl_order, &check_order_scratch_);
            if (ordered_ok) {
                order_osl_segments(pos, osl_order);
                const auto it = std::find(osl_order.begin(), osl_order.end(), hint);
                if (it != osl_order.end()) std::rotate(osl_order.begin(), it, it + 1);
                ordered = std::move(osl_order);
                order = &ordered;
                return_order_input = true;
            } else {
                osl_order.clear();
                check_order_input_.swap(osl_order);
            }
        }
        auto& child_buffer = child_slot(attack_children_, path.depth());
        auto node = prepare_attack_node(pos, records, paths, path, false, order, generated,
                                        &context, remaining, incoming, captured, adjudicate_fourfold_, &child_buffer);
        // ノードの指し手と順序変換表は独立しているので、再帰の前に配列を返せる。
        if (return_generated_checks) { checks.moves.clear(); check_moves_scratch_.swap(checks.moves); }
        if (return_order_input) { ordered.clear(); check_order_input_.swap(ordered); }
        ChildBufferLease<AttackChildren> child_lease(node.children, child_buffer);
        if (node.status == AttackNodeStatus::Unsupported) return {HistoryGpsStatus::Unknown, empty};
        if (node.status == AttackNodeStatus::Final)
            return {save_attack(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                    node.record};
        const auto verified = study_verify_short_mate_hints(pos, context, records, paths, path, node, remaining);
        if (verified != HistoryGpsStatus::Complete) return {verified, node.record};
        if (node.status == AttackNodeStatus::Final)
            return {save_attack(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                    node.record};
        study_cross_history_frontier(pos, context, node, remaining);
        const auto average = attack_frontier_proof_average(node);
        ChildMask study_visited, study_dag;
        StudyDagContext study_context;
        if (dag_presence_) {
            study_context = {context.path_digest(), context.path_size(), remaining, pos.game_ply(),
                             incoming, captured, attacker_};
            Record flags;
            if (dag_presence_->probe_dag(study_context, flags.dag_moves)
                && (!node.move_order || node.move_order->to_ordered(flags))) {
                study_dag = std::move(flags.dag_moves);
                ++dag_mask_hits_;
            }
        }
        std::uint64_t presence_generation = 0;
        const auto refresh_presence = [&] {
            study_visited.reset();
            for (std::size_t i = 0; i < node.children.size(); ++i) {
                const Move move = node.children[i].move;
                pos.do_move(move);
                if (dag_presence_->contains(pos.board_key(), pos.hand_of(BLACK))) study_visited.set(i);
                pos.undo_move(move);
            }
            presence_generation = dag_presence_->generation();
        };
        if (dag_presence_) refresh_presence();
        bool first = true;
        ChildMask blocked, retried, width_retried;
        for (std::size_t i = 0; i < node.children.size(); ++i)
            if (node.children[i].history_blocked) blocked.set(i);
        while (true)
        {
            if (stopped()) return {HistoryGpsStatus::Stopped, node.record};
            if (dag_presence_ && presence_generation != dag_presence_->generation()) {
                ++dag_presence_refreshes_;
                refresh_presence();
            }
            // 通知された局面まで探索を戻す。対象がすでに経路から外れて
            // いれば、根で通知を捨てて探索を続ける。
            std::uint64_t pending = 0;
            if (context.restart_pending(pending)) {
                if (pending == context.scheduling_key()) {
                    context.clear_restart(pending);
                    Record read;
                    if (context.probe(pos, remaining, incoming, captured, read) && read.proof_disproof.is_final())
                        return {HistoryGpsStatus::Complete, read};
                } else if (context.below_root()) return {HistoryGpsStatus::Restart, node.record};
                else context.clear_restart(pending);
            }
            // OSL: 担当中の子を除外せず、担当人数を証明数/反証数に加える。
            const auto it = select_attack_iteration(pos, node, path, threshold, average, nodes_, iteration_limit_,
                                                    first, 0, &blocked, context.has_shared_records(), osl_this_node,
                                                    dag_presence_ ? &study_visited : nullptr,
                                                    dag_presence_ ? &study_dag : nullptr, long_check_study_);
            if (dag_presence_) {
                study_dag = it.dag_moves;
                dag_presence_groups_ += it.study_grouped;
                long_check_study_groups_ += it.study_long_grouped;
                if (study_dag != 0) {
                    Record flags;
                    flags.dag_moves = study_dag;
                    if ((node.move_order && !node.move_order->to_canonical(flags))
                        || !dag_presence_->store_dag(study_context, flags.dag_moves))
                        ++dag_mask_store_failures_;
                }
            }
            first = false;
            threshold = it.threshold;
            if (it.status == AttackIterationStatus::Unsupported) return {HistoryGpsStatus::Unknown, node.record};
            if (it.status == AttackIterationStatus::Blocked) return {HistoryGpsStatus::Unknown, node.record};
            if (it.status == AttackIterationStatus::NodeLimit) return {HistoryGpsStatus::NodeLimit, node.record};
            if (it.status != AttackIterationStatus::Descend)
            {
                const auto v = value(it.minimum, it.disproof_sum);
                if (!v || v->is_loop_detection()) return {HistoryGpsStatus::Unknown, node.record};
                // 後回しの不成が残る間は、不詰を確定しない。
                if (it.unpromoted_deferred && v->is_checkmate_fail()) return {HistoryGpsStatus::Unknown, node.record};
                node.record.proof_disproof = *v;
                if (v->is_checkmate_fail()) set_no_checkmate_attack(node.record, pos.side_to_move());
                return {save_attack(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                        node.record};
            }
            const auto index = *it.selected;
            const auto move = node.children[index].move;
            const auto old = node.children[index].state.record.proof_disproof;
            const auto old_solved = node.children[index].state.record.solved.count();
            const auto old_width = node.children[index].state.record.need_full_width;
            const Piece captured_child = pos.piece_on(move.to_sq());
            PathEncoding next_path = path;
            next_path.push(move);
            HistoryGpsResult child;
            const auto number_undo = piece_numbers_ ? piece_numbers_->apply(move) : std::optional<OslPieceNumbers::Undo>{};
            if (piece_numbers_ && !number_undo) return {HistoryGpsStatus::Unknown, node.record};
            const auto status = context.visit_child<true>(pos, move, [&](HistoryStatus state) {
                if (state == HistoryStatus::Ready)
                    child = defense(pos, context, records, paths, next_path, remaining - 1,
                                    *it.child_threshold, move, captured_child);
            });
            if (number_undo) piece_numbers_->undo(*number_undo);
            if (dag_presence_ && status == HistoryStatus::Ready) {
                pos.do_move(move);
                if (dag_presence_->contains(pos.board_key(), pos.hand_of(BLACK))) study_visited.set(index);
                pos.undo_move(move);
            }
            if (status == HistoryStatus::Ready && child.status_ == HistoryGpsStatus::Restart) {
                std::uint64_t target = 0;
                if (context.restart_pending(target)) {
                    if (target == context.scheduling_key()) {
                        context.clear_restart(target);
                        Record read;
                        if (context.probe(pos, remaining, incoming, captured, read) && read.proof_disproof.is_final())
                            return {HistoryGpsStatus::Complete, read};
                    } else if (context.below_root()) return {HistoryGpsStatus::Restart, node.record};
                    else context.clear_restart(target);
                }
                continue;
            }
            if (status == HistoryStatus::Fourfold || (status == HistoryStatus::Ready && child.status_ == HistoryGpsStatus::Unknown))
            {
                blocked.set(index);
                continue;
            }
            if (status != HistoryStatus::Ready) return {HistoryGpsStatus::Unknown, node.record};
            if (child.status_ != HistoryGpsStatus::Complete) return {child.status_, node.record};
            const auto updated = update_history_attack_child(pos, node, index, context, &child.record_);
            if (updated == ChildUpdateStatus::Unsupported || updated == ChildUpdateStatus::Loop)
                return {HistoryGpsStatus::Unknown, node.record};
            if (updated == ChildUpdateStatus::Final)
                return {save_attack(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                        node.record};
            if (!node.record.solved.test(index) && node.children[index].state.record.proof_disproof == old
                && !(osl_full_width_return_study_
                     && retry_after_full_width_progress(index, old_width, node.children[index].state.record.need_full_width, width_retried))
                && !retry_after_solved_progress(index, old_solved, node.children[index].state.record.solved, retried))
                blocked.set(index);
        }
    }
    HistoryGpsResult defense(Position& pos, HistorySearchContext& context, RecordTable& records, PathTable& paths,
                             const PathEncoding& path, int remaining, ProofDisproof threshold, Move incoming, Piece captured) {
        StudyAncestryGuard ancestry(study_ancestry_, grandparent_delay_study_, incoming, captured);
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
#if defined(GPS_PACKED_EFFECT_STUDY)
        if (use_effect_piece_numbers_ && !pos.gps_effect_valid()) return {HistoryGpsStatus::Unknown, empty};
#endif
        const auto start_nodes = nodes_;
        const auto entered = enter_node();
        if (entered != HistoryGpsStatus::Complete) return {entered, empty};
        std::optional<StudyPathPresence::Visit> presence_visit;
        if (dag_presence_) {
            presence_visit.emplace(*dag_presence_, pos.board_key(), pos.hand_of(BLACK), nodes_);
            if (!presence_visit->entered()) ++dag_presence_failures_;
        }
#if defined(GPS_DFPN_COUNT_DIAGNOSTIC)
        ++diagnostic_defense_calls_;
#endif
        auto working = context.mark_working();
        EscapeMoves escapes{};
        auto& escape_buffer = child_slot(defense_escape_scratch_, path.depth());
        struct EscapeBufferLease {
            EscapeMoves& escapes;
            std::vector<Move>& buffer;
            bool borrowed = false;
            ~EscapeBufferLease() {
                if (borrowed) {
                    escapes.moves.clear();
                    buffer.swap(escapes.moves);
                }
            }
        } escape_lease{escapes, escape_buffer};
        const auto generate_escapes = [&] {
            escapes = generate_escape_moves(pos, false, &escape_buffer);
            escape_lease.borrowed = true;
        };
        const EscapeMoves* generated = nullptr;
        std::vector<Move> ordered;
        const std::vector<Move>* order = nullptr;
        Move hint = Move::none();
        if (shared_hints_) {
            const auto cached = shared_hints_->probe_defense(pos.key(), attacker_);
            if (cached.no_escapes)
                escapes.in_check = true;
            else {
                generate_escapes();
                if (escapes.in_check && escapes.moves.empty())
                    shared_hints_->store_no_escapes(pos.key(), attacker_);
            }
            generated = &escapes;
            hint = cached.move;
            const auto it = std::find(escapes.moves.begin(), escapes.moves.end(), hint);
            if (it != escapes.moves.end() && it != escapes.moves.begin()) {
                ordered = escapes.moves;
                std::rotate(ordered.begin(), ordered.begin() + (it - escapes.moves.begin()),
                            ordered.begin() + (it - escapes.moves.begin()) + 1);
                order = &ordered;
            }
        }
        bool partial = false;
        std::vector<Move> cheap;
        std::vector<Move> full_order;
        const std::vector<Move>* full_order_ptr = nullptr;
        Square study_last_to = SQ_NB;
        if ((piece_numbers_ || use_effect_piece_numbers_) && nodes_ >= osl_activation_nodes_) {
#if defined(GPS_PACKED_EFFECT_STUDY)
            if (use_effect_piece_numbers_ && !pos.gps_effect_valid())
                return {HistoryGpsStatus::Unknown, empty};
#endif
            if (!generated) { generate_escapes(); generated = &escapes; }
            Record previous(pos.hand_of(BLACK), pos.hand_of(WHITE));
            const bool previous_found = context.probe(pos, remaining, incoming, captured, previous);
            if (grandparent_delay_study_) {
                const Square king = pos.square<KING>(pos.side_to_move());
                study_last_to = osl_recorded_delay_square(king, previous.last_to, study_ancestry_);
            }
            const Square delay = study_last_to == pos.square<KING>(pos.side_to_move()) ? SQ_NB : study_last_to;
            const auto order_escapes = [&](bool full_width, std::vector<Move>* partial_order = nullptr) -> std::optional<std::vector<Move>> {
#if defined(GPS_PACKED_EFFECT_STUDY)
                if (use_effect_piece_numbers_) {
                    if (!pos.gps_effect_valid()) return std::nullopt;
                    return osl_escape_dfpn_order(pos, OslEffectPieceNumbers(pos), escapes.moves, delay, full_width, partial_order);
                }
#endif
                return osl_escape_dfpn_order(pos, *piece_numbers_, escapes.moves, delay, full_width, partial_order);
            };
            const bool need_partial = escapes.in_check && !escapes.moves.empty() && !previous.need_full_width
                                   && !previous.proof_disproof.is_final();
            std::vector<Move> paired_partial;
            bool have_paired_partial = false;
            if (escapes.in_check && !escapes.moves.empty()) {
                auto full = order_escapes(true, need_partial ? &paired_partial : nullptr);
                if (full) {
                    have_paired_partial = need_partial;
                    full_order = std::move(*full);
                    const auto it = std::find(full_order.begin(), full_order.end(), hint);
                    if (it != full_order.end()) std::rotate(full_order.begin(), it, it + 1);
                    full_order_ptr = &full_order;
                    order = full_order_ptr;
                }
            }
            if (need_partial) {
                auto selected = have_paired_partial ? std::optional<std::vector<Move>>(std::move(paired_partial))
                                                    : order_escapes(false);
                // 本家は応手が１手だけ、または簡易応手が全応手と一致しても部分幅として扱う。
                if (selected && !selected->empty() && selected->size() <= escapes.moves.size()) {
                    cheap = std::move(*selected);
                    const auto it = std::find(cheap.begin(), cheap.end(), hint);
                    if (it != cheap.end()) std::rotate(cheap.begin(), it, it + 1);
                    order = &cheap;
                    partial = true;
                    if (delay != SQ_NB && cheap.size() < full_order.size()) ++grandparent_delay_nodes_;
                    ++partial_study_nodes_;
                    if (previous_found && previous.node_count) ++partial_study_revisits_;
                }
            }
        }
        auto& child_buffer = child_slot(defense_children_, path.depth());
        auto node = prepare_defense_node(pos, records, paths, path, false, order, partial, generated,
                                         &context, remaining, incoming, captured, adjudicate_fourfold_,
                                         false, &child_buffer, false, nullptr, &escape_buffer);
        ChildBufferLease<DefenseChildren> child_lease(node.children, child_buffer);
        if (grandparent_delay_study_ && node.record.last_to == SQ_NB) node.record.last_to = study_last_to;
        if (partial && node.status == DefenseNodeStatus::NeedsFullWidth) {
            partial = false;
            child_lease.recycle();
            node = prepare_defense_node(pos, records, paths, path, false, full_order_ptr, false, generated,
                                        &context, remaining, incoming, captured, adjudicate_fourfold_,
                                        false, &child_buffer, false, nullptr, &escape_buffer);
        }
        if (node.status == DefenseNodeStatus::Unsupported || node.status == DefenseNodeStatus::NotInCheck
            || node.status == DefenseNodeStatus::Loop || node.status == DefenseNodeStatus::NeedsFullWidth)
            return {HistoryGpsStatus::Unknown, empty};
        if (node.status == DefenseNodeStatus::Final)
            return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                    node.record};
        study_cross_history_frontier(pos, context, node, remaining);
        std::uint32_t disproof_average = 1;
        const auto d2_status = study_defense_one_ply(pos, context, node, disproof_average);
        if (d2_status != HistoryGpsStatus::Complete) return {d2_status, node.record};
        if (node.status == DefenseNodeStatus::Final)
            return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                    node.record};
        bool first = true;
        ChildMask blocked, retried;
        for (std::size_t i = 0; i < node.children.size(); ++i)
            if (node.children[i].history_blocked) blocked.set(i);
        while (true)
        {
            if (stopped()) return {HistoryGpsStatus::Stopped, node.record};
            std::uint64_t pending = 0;
            if (context.restart_pending(pending)) {
                if (pending == context.scheduling_key()) {
                    context.clear_restart(pending);
                    Record read;
                    if (context.probe(pos, remaining, incoming, captured, read) && read.proof_disproof.is_final())
                        return {HistoryGpsStatus::Complete, read};
                } else if (context.below_root()) return {HistoryGpsStatus::Restart, node.record};
                else context.clear_restart(pending);
            }
            // OSL: 担当中の子を除外せず、担当人数を証明数/反証数に加える。
            const auto it = select_defense_iteration(pos, node, path, 0, threshold, disproof_average, nodes_, iteration_limit_, first, &blocked, context.has_shared_records());
            first = false;
            threshold = it.threshold;
            if (it.status == DefenseIterationStatus::Unsupported || it.status == DefenseIterationStatus::Loop
                || it.status == DefenseIterationStatus::FinalChild) return {HistoryGpsStatus::Unknown, node.record};
            if (it.status == DefenseIterationStatus::Blocked) return {HistoryGpsStatus::Unknown, node.record};
            if (it.status == DefenseIterationStatus::NodeLimit) return {HistoryGpsStatus::NodeLimit, node.record};
            if (it.status != DefenseIterationStatus::Descend)
            {
                const auto v = value(it.proof_sum, it.minimum);
                if (partial && (it.status == DefenseIterationStatus::NoCandidate || (v && v->is_checkmate_success()))) {
                    ++partial_study_widenings_;
                    node.record.need_full_width = 1;
                    node.record.proof_disproof = ProofDisproof::unknown();
                    if (osl_full_width_return_study_)
                        return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                                node.record};
                    if (!save_history_defense_node(pos, context, node)) return {HistoryGpsStatus::TableLimit, node.record};
                    child_lease.recycle();
                    node = prepare_defense_node(pos, records, paths, path, false, full_order_ptr, false, generated,
                                                &context, remaining, incoming, captured, adjudicate_fourfold_,
                                                false, &child_buffer, false, nullptr, &escape_buffer);
                    if (node.status == DefenseNodeStatus::Final)
                        return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete
                                                                             : HistoryGpsStatus::TableLimit, node.record};
                    if (node.status != DefenseNodeStatus::Ready) return {HistoryGpsStatus::Unknown, node.record};
                    partial = false;
                    study_cross_history_frontier(pos, context, node, remaining);
                    const auto widened_d2 = study_defense_one_ply(pos, context, node, disproof_average);
                    if (widened_d2 != HistoryGpsStatus::Complete) return {widened_d2, node.record};
                    if (node.status == DefenseNodeStatus::Final)
                        return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete
                                                                             : HistoryGpsStatus::TableLimit, node.record};
                    blocked.reset(); retried.reset();
                    for (std::size_t i = 0; i < node.children.size(); ++i)
                        if (node.children[i].history_blocked) blocked.set(i);
                    first = true;
                    continue;
                }
                if (!v || v->is_loop_detection()) return {HistoryGpsStatus::Unknown, node.record};
                if (partial && it.status == DefenseIterationStatus::Threshold) ++partial_study_thresholds_;
                node.record.proof_disproof = *v;
                if (v->is_checkmate_success()) set_checkmate_defense(node.record, ~pos.side_to_move(), unblockable_check(pos));
                return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                        node.record};
            }
            const auto index = *it.selected;
            const auto move = node.children[index].move;
            const auto old = node.children[index].state.record.proof_disproof;
            const auto old_solved = node.children[index].state.record.solved.count();
            const Piece captured_child = pos.piece_on(move.to_sq());
            PathEncoding next_path = path;
            next_path.push(move);
            HistoryGpsResult child;
            const auto number_undo = piece_numbers_ ? piece_numbers_->apply(move) : std::optional<OslPieceNumbers::Undo>{};
            if (piece_numbers_ && !number_undo) return {HistoryGpsStatus::Unknown, node.record};
            const auto status = context.visit_child(pos, move, [&](HistoryStatus state) {
                if (state == HistoryStatus::Ready)
                    child = attack(pos, context, records, paths, next_path, remaining - 1,
                                   *it.child_threshold, move, captured_child);
            });
            if (number_undo) piece_numbers_->undo(*number_undo);
            if (status == HistoryStatus::Ready && child.status_ == HistoryGpsStatus::Restart) {
                std::uint64_t target = 0;
                if (context.restart_pending(target)) {
                    if (target == context.scheduling_key()) {
                        context.clear_restart(target);
                        Record read;
                        if (context.probe(pos, remaining, incoming, captured, read) && read.proof_disproof.is_final())
                            return {HistoryGpsStatus::Complete, read};
                    } else if (context.below_root()) return {HistoryGpsStatus::Restart, node.record};
                    else context.clear_restart(target);
                }
                continue;
            }
            if (status == HistoryStatus::Fourfold || (status == HistoryStatus::Ready && child.status_ == HistoryGpsStatus::Unknown))
            {
                blocked.set(index);
                continue;
            }
            if (status != HistoryStatus::Ready) return {HistoryGpsStatus::Unknown, node.record};
            if (child.status_ != HistoryGpsStatus::Complete) return {child.status_, node.record};
            const auto updated = update_history_defense_child(pos, node, index, context, &child.record_);
            if (updated == ChildUpdateStatus::Unsupported || updated == ChildUpdateStatus::Loop)
                return {HistoryGpsStatus::Unknown, node.record};
            if (updated == ChildUpdateStatus::Final)
                return {save_defense(pos, context, node, start_nodes) ? HistoryGpsStatus::Complete : HistoryGpsStatus::TableLimit,
                        node.record};
            if (!node.record.solved.test(index) && node.children[index].state.record.proof_disproof == old
                && !retry_after_solved_progress(index, old_solved, node.children[index].state.record.solved, retried))
                blocked.set(index);
        }
    }
    std::deque<AttackChildren> attack_children_;
    std::deque<DefenseChildren> defense_children_;
    // 部分応手から全幅へ戻るまで親の一覧を保持する。
    std::deque<std::vector<Move>> defense_escape_scratch_;
    OslCheckGeneratedScratch check_order_scratch_;
    std::vector<Move> check_order_input_;
    std::vector<Move> check_moves_scratch_;
    std::uint64_t nodes_ = 0, limit_ = 0, iteration_limit_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
    const std::atomic<bool>* parallel_done_ = nullptr;
    std::uint64_t initial_nodes_ = 0;
    std::atomic<std::uint64_t>* shared_nodes_ = nullptr;
    std::atomic<std::uint64_t>* progress_ = nullptr;
    SharedMateTable* shared_hints_ = nullptr;
    StudyPathPresence* dag_presence_ = nullptr;
    std::size_t dag_presence_bytes_ = 0, dag_presence_used_bytes_ = 0;
    std::size_t dag_presence_collections_ = 0, dag_presence_collected_ = 0, dag_presence_refreshes_ = 0;
    std::uint64_t dag_presence_failures_ = 0, dag_presence_groups_ = 0;
    std::uint64_t dag_mask_hits_ = 0, dag_mask_store_failures_ = 0;
    std::uint64_t cross_history_frontier_hits_ = 0;
    std::uint64_t cross_history_refresh_hits_ = 0;
    std::uint64_t dominance_frontier_hits_ = 0;
    std::uint64_t long_check_study_groups_ = 0;
    std::uint64_t grandparent_delay_nodes_ = 0;
    std::uint64_t verified_short_mate_hits_ = 0, verified_short_mate_attempts_ = 0;
    std::vector<OslHistoryMove> study_ancestry_;
    Color attacker_ = BLACK;
    bool adjudicate_fourfold_ = false;
    bool twofold_search_ = false;
    bool osl_partial_study_ = false;
    bool osl_full_width_return_study_ = false;
    bool d2_study_ = false;
    std::uint64_t osl_activation_nodes_ = 0;
    bool d2_defer_no_checks_study_ = false;
    bool grandparent_delay_study_ = false;
    bool verified_short_mate_study_ = false;
    bool cross_history_frontier_study_ = false;
    bool cross_history_refresh_study_ = false;
    bool dominance_frontier_study_ = false;
    bool long_check_study_ = false;
    std::uint64_t d2_study_calls_ = 0;
    std::uint64_t d2_study_estimates_ = 0;
    std::uint64_t d2_study_no_checks_ = 0;
    std::uint64_t partial_study_nodes_ = 0;
    std::uint64_t partial_study_widenings_ = 0;
    std::uint64_t partial_study_thresholds_ = 0, partial_study_revisits_ = 0;
#if defined(GPS_DFPN_COUNT_DIAGNOSTIC)
    std::uint64_t diagnostic_attack_calls_ = 0, diagnostic_defense_calls_ = 0, diagnostic_d2_calls_ = 0;
#endif
    std::optional<OslPieceNumbers> piece_numbers_;
    bool use_effect_piece_numbers_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_GPS_SEARCH_H_INCLUDED
