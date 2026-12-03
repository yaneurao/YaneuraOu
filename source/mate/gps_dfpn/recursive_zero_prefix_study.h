// Restricted mate-bound experiment with recursive zero terminals.
#ifndef GPS_DFPN_RECURSIVE_ZERO_PREFIX_STUDY_H_INCLUDED
#define GPS_DFPN_RECURSIVE_ZERO_PREFIX_STUDY_H_INCLUDED

#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "kakinoki_zero_terminal_study.h"
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
#include "simple_futility_study.h"
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)

namespace YaneuraOu::Mate::GpsDfpn {

enum class ZeroPrefixStatus { MateWithinBound, Unknown, Limit, Stopped, Invalid };
enum class ZeroPrefixSampleEnd { None, OrdinaryMate, RecursiveZero, ExcludedDefenses };
struct ZeroPrefixSample {
    std::vector<Move> moves;
    ZeroPrefixSampleEnd end = ZeroPrefixSampleEnd::None;
};

// Sufficient proof only, with no PV or shortest-length claim. An attacking
// root can expose the proven first move; it is reset on every run. By default
// all moves before the bound are retained. Optional studies omit only
// separately certified interpositions. Failure is always inconclusive.
class RecursiveZeroPrefixStudy {
   public:
    ZeroPrefixStatus run(Position& root, const std::vector<ExactHistoryPosition>& history,
                         Color attacker, int bound, std::uint64_t node_limit,
                         std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
                         Move root_attack = Move::none(), bool exclude_zero_interpositions = false
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                         , bool exclude_bounded_interpositions = false,
                         bool recursive_virtual_terminal = false, bool reuse_baselines = true
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                         , std::atomic<std::uint64_t>* progress = nullptr, ZeroPrefixSample* sample = nullptr
                         ) {
        nodes_ = 0;
        progress_ = progress;
        if (sample) *sample = {};
        publish_progress();
        proven_root_move_ = Move::none();
        no_root_checks_ = false;
        recursive_terminals_ = 0;
        excluded_interpositions_ = 0;
        root_excluded_.clear();
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        excluded_bounded_interpositions_ = 0;
        exclude_bounded_interpositions_ = exclude_bounded_interpositions;
        recursive_virtual_terminal_ = recursive_virtual_terminal;
        reuse_baselines_ = reuse_baselines;
        excluded_recursive_virtual_ = 0;
        baseline_preparations_ = 0;
        baseline_reuses_ = 0;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        limit_ = node_limit;
        history_limit_ = history_limit;
        attacker_ = attacker;
        stop_ = stop;
        root_attack_ = root_attack;
        exclude_zero_interpositions_ = exclude_zero_interpositions;
        if (stop_ && stop_->load(std::memory_order_relaxed)) return ZeroPrefixStatus::Stopped;
        if (bound < 0 || (attacker != BLACK && attacker != WHITE)
            || root.square<KING>(~attacker) == SQ_NB
            || (root_attack_.is_ok() && root.side_to_move() != attacker)) return ZeroPrefixStatus::Invalid;
        const auto status = path_.start(root, history, history_limit, static_cast<std::size_t>(bound));
        if (status != HistoryStatus::Ready) return ZeroPrefixStatus::Unknown;
        history_ = history;
        ZeroPrefixSample candidate;
        const auto result = search(root, bound, 0, sample ? &candidate : nullptr);
        if (sample && result == ZeroPrefixStatus::MateWithinBound) *sample = std::move(candidate);
        return result;
    }
    std::uint64_t nodes_searched() const { return nodes_; }
    Move proven_root_move() const { return proven_root_move_; }
    bool no_root_checks() const { return no_root_checks_; }
    std::uint64_t recursive_terminals() const { return recursive_terminals_; }
    std::uint64_t excluded_interpositions() const { return excluded_interpositions_; }
    const std::vector<Move>& root_excluded_interpositions() const { return root_excluded_; }
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    std::uint64_t excluded_bounded_interpositions() const { return excluded_bounded_interpositions_; }
    std::uint64_t excluded_recursive_virtual() const { return excluded_recursive_virtual_; }
    std::uint64_t baseline_preparations() const { return baseline_preparations_; }
    std::uint64_t baseline_reuses() const { return baseline_reuses_; }
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)

   private:
    enum class InterpositionProbe { Proven, BoundedProven, RecursiveVirtualProven, Unknown, Limit, Stopped };
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    struct BaselineEntry {
        int bound;
        BaselinePreparationStatus status;
        std::unique_ptr<SimpleFutilityStudy> study;
    };
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    InterpositionProbe probe_interposition(Position& pos, Move move, int remaining
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                           , std::vector<BaselineEntry>& cache
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                           ) {
        auto checkers = pos.checkers();
        const auto king = pos.square<KING>(pos.side_to_move());
        if (!checkers || checkers.more_than_one() || king == SQ_NB
            || !Attacks::between_exclusive_bb(king, checkers.pop_lsb()).test(move.to_sq()))
            return InterpositionProbe::Unknown;
        if (exclude_zero_interpositions_)
            for (const bool promote : {false, true}) {
                if (nodes_ >= limit_) return InterpositionProbe::Limit;
                InterpositionContinuation continuation;
                const auto status = continuation.run(pos, history_, move, promote, 0, limit_ - nodes_,
                                                     history_limit_, stop_, true, true);
                nodes_ += continuation.nodes_searched();
                publish_progress();
                if (status == InterpositionContinuationStatus::RecursiveZeroMate) return InterpositionProbe::Proven;
                if (status == InterpositionContinuationStatus::Limit) return InterpositionProbe::Limit;
                if (status == InterpositionContinuationStatus::Stopped) return InterpositionProbe::Stopped;
            }
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        if (!reuse_baselines_) cache.clear();
        if (exclude_bounded_interpositions_)
            for (int bound = 2; bound <= remaining;) {
                auto entry = std::find_if(cache.begin(), cache.end(), [bound](const BaselineEntry& item) {
                    return item.bound == bound;
                });
                if (entry == cache.end()) {
                    if (nodes_ >= limit_) return InterpositionProbe::Limit;
                    auto study = std::unique_ptr<SimpleFutilityStudy>(new (std::nothrow) SimpleFutilityStudy());
                    if (!study) return InterpositionProbe::Unknown;
                    ++baseline_preparations_;
                    const auto status = study->prepare(pos, history_, bound, limit_ - nodes_, history_limit_, stop_);
                    nodes_ += study->nodes_searched();
                    publish_progress();
                    if (status == BaselinePreparationStatus::Limit) return InterpositionProbe::Limit;
                    if (status == BaselinePreparationStatus::Stopped) return InterpositionProbe::Stopped;
                    if (status == BaselinePreparationStatus::Ready || status == BaselinePreparationStatus::NotExact) {
                        cache.push_back({bound, status, std::move(study)});
                        entry = cache.end() - 1;
                    }
                } else ++baseline_reuses_;
                if (entry != cache.end() && entry->status == BaselinePreparationStatus::Ready) {
                    for (const bool promote : {false, true}) {
                        if (nodes_ >= limit_) return InterpositionProbe::Limit;
                        const auto status = entry->study->check_prepared(pos, history_, move, promote, limit_ - nodes_,
                                                                        history_limit_, stop_, recursive_virtual_terminal_);
                        nodes_ += entry->study->nodes_searched();
                        publish_progress();
                        if (status == SimpleFutilityStatus::CertifiedRestricted) return InterpositionProbe::BoundedProven;
                        if (status == SimpleFutilityStatus::CertifiedRecursiveVirtual) return InterpositionProbe::RecursiveVirtualProven;
                        if (status == SimpleFutilityStatus::Limit) return InterpositionProbe::Limit;
                        if (status == SimpleFutilityStatus::Stopped) return InterpositionProbe::Stopped;
                    }
                }
                if (bound > remaining - 2) break;
                bound += 2;
            }
#else
        (void) remaining;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        return InterpositionProbe::Unknown;
    }

    ZeroPrefixStatus search(Position& pos, int remaining, std::size_t ply, ZeroPrefixSample* sample) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return ZeroPrefixStatus::Stopped;
        if (nodes_ >= limit_) return ZeroPrefixStatus::Limit;
        ++nodes_;
        publish_progress();
        const bool attacking = pos.side_to_move() == attacker_;
        if (!attacking && !pos.checkers()) return ZeroPrefixStatus::Invalid;
        if (!remaining) {
            if (attacking) return ZeroPrefixStatus::Unknown;
            KakinokiZeroTerminalStudy terminal;
            const auto status = terminal.run(pos, history_, limit_ - nodes_, history_limit_, stop_, true);
            nodes_ += terminal.nodes_searched();
            publish_progress();
            if (status == ZeroTerminalStatus::RecursiveReturnedPieceMate) ++recursive_terminals_;
            if (status == ZeroTerminalStatus::OrdinaryMate || status == ZeroTerminalStatus::RecursiveReturnedPieceMate) {
                if (sample) sample->end = status == ZeroTerminalStatus::OrdinaryMate
                                              ? ZeroPrefixSampleEnd::OrdinaryMate : ZeroPrefixSampleEnd::RecursiveZero;
                return ZeroPrefixStatus::MateWithinBound;
            }
            if (status == ZeroTerminalStatus::Limit) return ZeroPrefixStatus::Limit;
            if (status == ZeroTerminalStatus::Stopped) return ZeroPrefixStatus::Stopped;
            return ZeroPrefixStatus::Unknown;
        }
        const MoveList<LEGAL_ALL> moves(pos);
        if (!attacking && !moves.size()) {
            if (sample) sample->end = ZeroPrefixSampleEnd::OrdinaryMate;
            return ZeroPrefixStatus::MateWithinBound;
        }
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (!pos.remaining_state_capacity()) return ZeroPrefixStatus::Unknown;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        bool unresolved = false;
        bool examined = false;
        bool sampled = false;
        ZeroPrefixSample longest;
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        // The cache lives only for this defender node and its exact path.
        std::vector<BaselineEntry> baseline_cache;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        for (const Move move : moves) {
            if (attacking && !ply && root_attack_.is_ok() && move != root_attack_) continue;
            if (attacking && !pos.gives_check(move)) continue;
            examined = true;
            if (!attacking && (exclude_zero_interpositions_
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                               || exclude_bounded_interpositions_
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                               )) {
                const auto probe = probe_interposition(pos, move, remaining
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                                      , baseline_cache
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                                                      );
                if (probe == InterpositionProbe::Proven) {
                    ++excluded_interpositions_;
                    if (!ply) root_excluded_.push_back(move);
                    continue;
                }
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                if (probe == InterpositionProbe::BoundedProven) {
                    ++excluded_bounded_interpositions_;
                    if (!ply) root_excluded_.push_back(move);
                    continue;
                }
                if (probe == InterpositionProbe::RecursiveVirtualProven) {
                    ++excluded_recursive_virtual_;
                    if (!ply) root_excluded_.push_back(move);
                    continue;
                }
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
                if (probe == InterpositionProbe::Limit) return ZeroPrefixStatus::Limit;
                if (probe == InterpositionProbe::Stopped) return ZeroPrefixStatus::Stopped;
            }
            pos.do_move(move);
            const auto entered = path_.enter(pos);
            ZeroPrefixStatus child = ZeroPrefixStatus::Unknown;
            ZeroPrefixSample childSample;
            if (entered == HistoryStatus::Ready) {
                history_.emplace_back(pos);
                child = search(pos, remaining - 1, ply + 1, sample ? &childSample : nullptr);
                history_.pop_back();
                if (!path_.leave()) child = ZeroPrefixStatus::Invalid;
            }
            pos.undo_move(move);
            if (child == ZeroPrefixStatus::Limit || child == ZeroPrefixStatus::Stopped
                || child == ZeroPrefixStatus::Invalid) return child;
            if (attacking && child == ZeroPrefixStatus::MateWithinBound) {
                if (!ply) proven_root_move_ = move;
                if (sample) {
                    childSample.moves.insert(childSample.moves.begin(), move);
                    *sample = std::move(childSample);
                }
                return child;
            }
            if (!attacking && sample && child == ZeroPrefixStatus::MateWithinBound
                && (!sampled || childSample.moves.size() + 1 > longest.moves.size())) {
                childSample.moves.insert(childSample.moves.begin(), move);
                longest = std::move(childSample);
                sampled = true;
            }
            if (child != ZeroPrefixStatus::MateWithinBound) unresolved = true;
        }
        if (!ply && attacking && !examined && !root_attack_.is_ok()) no_root_checks_ = true;
        if (!attacking && examined && !unresolved && sample) {
            if (sampled) *sample = std::move(longest);
            else sample->end = ZeroPrefixSampleEnd::ExcludedDefenses;
        }
        return !attacking && examined && !unresolved ? ZeroPrefixStatus::MateWithinBound : ZeroPrefixStatus::Unknown;
    }
    ExactRepetitionHistory path_;
    std::vector<ExactHistoryPosition> history_;
    std::vector<Move> root_excluded_;
    void publish_progress() const {
        if (progress_) progress_->store(nodes_, std::memory_order_relaxed);
    }
    std::atomic<std::uint64_t>* progress_ = nullptr;
    std::uint64_t nodes_ = 0, limit_ = 0;
    std::size_t history_limit_ = 0;
    Color attacker_ = BLACK;
    Move root_attack_ = Move::none();
    Move proven_root_move_ = Move::none();
    bool no_root_checks_ = false;
    std::uint64_t recursive_terminals_ = 0, excluded_interpositions_ = 0;
    bool exclude_zero_interpositions_ = false;
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    std::uint64_t excluded_bounded_interpositions_ = 0;
    std::uint64_t excluded_recursive_virtual_ = 0;
    bool exclude_bounded_interpositions_ = false;
    bool recursive_virtual_terminal_ = false;
    bool reuse_baselines_ = true;
    std::uint64_t baseline_preparations_ = 0, baseline_reuses_ = 0;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    const std::atomic<bool>* stop_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_RECURSIVE_ZERO_PREFIX_STUDY_H_INCLUDED
