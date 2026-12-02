// Experimental two-stage proof: a GPS move hint followed by full history-aware verification.
#ifndef GPS_DFPN_HISTORY_GUIDED_PROOF_H_INCLUDED
#define GPS_DFPN_HISTORY_GUIDED_PROOF_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#include "engine_solver.h"
#include "history_proof.h"

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(USE_MATE_DFPN)
struct HistoryGuidedResult {
    HistoryProofResult proof;
    std::uint64_t gps_nodes = 0;
    std::size_t line_hint_uses = 0;
};

// run()は同時に1回だけ呼ぶ。nodes_searched()は別スレッドから呼べる。
// GPSの手順は生成済み合法手の順序付けにのみ使い、履歴付き探索が最短性を確認する。
class HistoryGuidedProof {
   public:
    enum class Stage { Gps, Proof };
    // 試験用の通知。探索スレッド上で呼ぶため、通常の探索ではnullptrにする。
    using StageObserver = void (*)(void*, Stage);
    void alloc(std::size_t size_mb) { gps_.alloc(size_mb); }
    void alloc_by_nodes_limit(std::size_t nodes) { gps_.alloc_by_nodes_limit(nodes); }
    // 探索中には呼ばない。
    void reset_progress() {
        phase_.store(0, std::memory_order_release);
        proof_nodes_.store(0, std::memory_order_relaxed);
        gps_nodes_.store(0, std::memory_order_relaxed);
    }

    HistoryGuidedResult run(bool startpos_origin, const std::string& sfen, const std::vector<Move>& moves,
                            const Position& source, int max_plies, std::uint64_t node_limit,
                            std::size_t history_limit, const std::atomic<bool>& stop,
                            bool assume_sfen_root = false, StageObserver observer = nullptr, void* observer_context = nullptr,
                            bool stop_at_first_mate = false) {
        reset_progress();
        HistoryGuidedResult result;
        if (max_plies < 0) { result.proof.line.status = ProofLineStatus::PlyLimit; return result; }
        auto root = std::unique_ptr<Position>(new (std::nothrow) Position());
        if (!root) { result.proof.history = ReplayHistoryStatus::AllocationFailure; return result; }
        std::vector<ExactHistoryPosition> trace;
        result.proof.history = prepare_history_proof(startpos_origin, sfen, moves, source, *root, history_limit,
                                                     static_cast<std::size_t>(max_plies), trace, &stop, assume_sfen_root);
        if (result.proof.history != ReplayHistoryStatus::Complete) return result;
        if (stop.load(std::memory_order_relaxed)) { result.proof.line.status = ProofLineStatus::Stopped; return result; }
        Move hint = Move::none();
        std::vector<Move> line_hint;
        if (node_limit)
        {
            auto fresh = std::unique_ptr<Position>(new (std::nothrow) Position());
            // 候補取得に失敗した場合は履歴付き探索だけで続ける。
            if (fresh && !fresh->set(root->sfen()).has_value())
            {
                gps_.reset_node_progress();
                phase_.store(1, std::memory_order_release);
                if (observer) observer(observer_context, Stage::Gps);
                hint = gps_.mate_dfpn_with_stop(*fresh, std::min<std::uint64_t>(node_limit, 4096), stop);
                result.gps_nodes = gps_.get_nodes_searched();
                if (hint.is_ok()) {
                    line_hint = gps_.get_pv();
                    if (line_hint.empty() || line_hint.front() != hint) line_hint.clear();
                }
            }
        }
        gps_nodes_.store(result.gps_nodes, std::memory_order_relaxed);
        phase_.store(2, std::memory_order_release);
        if (observer) observer(observer_context, Stage::Proof);
        if (stop.load(std::memory_order_relaxed)) { result.proof.line.status = ProofLineStatus::Stopped; return result; }
        if (result.gps_nodes > node_limit) { result.proof.line.status = ProofLineStatus::NodeLimit; return result; }
        HistoryBoundedProof proof;
        result.proof.line = proof.run(*root, max_plies, node_limit - result.gps_nodes, history_limit,
                                      &stop, &trace, true, &proof_nodes_, hint, &result.proof.best_proven, stop_at_first_mate,
                                      line_hint.empty() ? nullptr : &line_hint);
        result.proof.nodes = proof.nodes_searched();
        result.proof.repetitions_adjudicated = proof.repetitions_adjudicated();
        result.proof.root_hint_used = proof.root_hint_used();
        result.line_hint_uses = proof.line_hint_uses();
        return result;
    }

    std::uint64_t nodes_searched() const {
        const int phase = phase_.load(std::memory_order_acquire);
        if (phase == 0) return 0;
        if (phase == 1) return gps_.get_nodes_searched();
        return gps_nodes_.load(std::memory_order_relaxed) + proof_nodes_.load(std::memory_order_relaxed);
    }

   private:
    ExperimentalEngineSolver gps_;
    std::atomic<int> phase_{0};
    std::atomic<std::uint64_t> gps_nodes_{0}, proof_nodes_{0};
};
#endif // defined(USE_MATE_DFPN)

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_GUIDED_PROOF_H_INCLUDED
