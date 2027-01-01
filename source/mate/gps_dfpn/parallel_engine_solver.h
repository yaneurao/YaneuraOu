// Engine adapter for the shared-position GPS worker group.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PARALLEL_ENGINE_SOLVER_H_INCLUDED
#define GPS_DFPN_PARALLEL_ENGINE_SOLVER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "../../memory.h"
#include "../mate.h"
#include "engine_result.h"
#include "history_bounded_proof.h"
#include "parallel_position_search.h"
#include "shared_mate_table.h"
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
#include "engine_search.h"
#elif defined(YANEURAOU_MATE_ENGINE)
#include "bounded_cycle_analysis.h"
#include "cycle_root_check.h"
#endif
#if (defined(YANEURAOU_MATE_ENGINE) || defined(USE_ROOT_DFPN)) && defined(USE_MATE_1PLY)
#include "quick_root_mate.h"
#endif

#if defined(USE_MATE_DFPN) && (defined(YANEURAOU_MATE_ENGINE) || defined(USE_ROOT_DFPN))
namespace YaneuraOu::Mate::GpsDfpn {

// Executorは既存の待機スレッドを使い、全タスクの終了を待って戻る。
// 探索中に設定・破棄しない。根以前の履歴の考慮には対応しない。
class ParallelPositionEngineSolver : public Dfpn::MateDfpnSolverInterface {
#if !STOCKFISH
    friend void YaneuraOu::Position::UnitTest(Test::UnitTester&, IEngine&);
#endif
   public:
    using Dfpn::MateDfpnSolverInterface::mate_dfpn;
    bool supports_goal(Dfpn::MateGoal goal) const override {
        return goal == Dfpn::MateGoal::AnyMate || goal == Dfpn::MateGoal::OptimalLine
            || goal == Dfpn::MateGoal::IntendedLine;
    }
    bool supports_history_policy(Dfpn::MateHistoryPolicy policy) const override {
        return policy == Dfpn::MateHistoryPolicy::Legacy || policy == Dfpn::MateHistoryPolicy::FromRoot;
    }
    bool supports_repetition_policy(Dfpn::MateRepetitionPolicy policy) const override {
        // 探索と証明復元は探索内の二回目の同一局面を循環として扱う。
        // 四回目までの厳密な履歴判定は、この並列ソルバーでは未対応。
        return policy == Dfpn::MateRepetitionPolicy::SolverDefault || policy == Dfpn::MateRepetitionPolicy::Twofold;
    }
    // 共有表は呼び出し元が所有し、探索中は設定・破棄しない。
    bool set_shared_mate_table(SharedMateTable* table) override { shared_table_ = table; return true; }
    void set_parallel_executor(std::size_t count, PositionParallelExecutor executor) {
        workers_ = std::min<std::size_t>(count, 32);
        positions_.trim(workers_);
        executor_ = std::move(executor);
    }
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
    // 試験用。設定・破棄は探索中に行わない。合法な根の保証は呼び出し側の責任。
    // 常に根の構造と合計ノード数を検査し、共有arenaは表予算以下に制限する。
    void set_cycle_fallback_study(CycleFallbackConfig config) { cycle_fallback_ = config; }
#endif
    // isreadyで呼ぶ。Threads変更時も残ったワーカーはそのまま使う。
    bool prepare_workers() {
        group_.workers.reserve(workers_);
        group_.worker_table_limits.reserve(workers_);
        const auto plan = position_parallel_arena_plan(table_bytes_, workers_);
        return positions_.prepare(workers_)
            && shards_.prepare(plan ? plan->position_record_bytes : 0, workers_ > 1);
    }
    void alloc(std::size_t size_mb) override {
        constexpr std::size_t MB = 1024 * 1024;
        const auto bytes = size_mb > std::numeric_limits<std::size_t>::max() / MB
                         ? std::numeric_limits<std::size_t>::max() : size_mb * MB;
        if (bytes && bytes == table_bytes_) return;
        storage_.reset();
        table_bytes_ = bytes;
        if (!bytes) {
            shards_.reset();
            positions_.trim(0);
            group_ = {};
        }
    }
    // USIではisready時に確保する。直接呼び出す場合は初回探索時にも確保可能。
    bool prepare_storage() {
        if (!storage_) {
            const auto alignment = BoundedArena::allocation_alignment();
            const auto bytes = table_bytes_ - table_bytes_ % alignment;
            // 通常探索のTTと同じ大ページ対応を使う。端数の切り上げで
            // USI_Hashを超えないよう、2MiB単位の領域だけを対象にする。
            constexpr std::size_t page = 2 * 1024 * 1024;
            if (bytes && bytes % page == 0 && bytes <= std::numeric_limits<std::size_t>::max() - page)
                storage_.reset(static_cast<unsigned char*>(aligned_large_pages_alloc(bytes)));
            storage_.get_deleter().large = bool(storage_);
            if (!storage_)
                storage_.reset(static_cast<unsigned char*>(std_aligned_alloc(alignment, bytes)));
        }
        return bool(storage_);
    }
    void alloc_by_nodes_limit(std::size_t nodes_limit) override {
        storage_.reset();
        shards_.reset();
        positions_.trim(0);
        group_ = {};
        constexpr std::size_t BytesPerNode = 512;
        table_bytes_ = nodes_limit > std::numeric_limits<std::size_t>::max() / BytesPerNode
                     ? std::numeric_limits<std::size_t>::max() : nodes_limit * BytesPerNode;
    }
    void set_hash_table(MateHashTable*) override {}
    void set_max_game_ply(int max_game_ply) override { max_game_ply_ = max_game_ply; }
    Move mate_dfpn(const Position& root, u64 node_limit) override {
        // 浅い反復は単独。並列探索に進むときだけ残りを初期化する。
        progress_.reset(1);
#if defined(GPS_DFPN_RESEARCH_OPTIONS) || defined(YANEURAOU_MATE_ENGINE)
        cycle_progress_.reset();
#endif
        pv_progress_.clear();
        // 主ワーカーの経路だけを表示する。補助ワーカーの投機手は混ぜない。
        auto* progressPv = config_set_ && config_.report_progress_pv ? &pv_progress_ : nullptr;
        pv_.clear();
        reason_ = nullptr;
        config_error_ = nullptr;
        out_of_memory_.store(false, std::memory_order_relaxed);
        if (stop.load(std::memory_order_relaxed)) return Move::none();
        // ２引数の旧APIから直接呼ばれた場合も、未対応の方針で探索しない。
        if (config_set_ && !config_is_supported()) {
            config_error_ = "unsupported mate configuration";
            reason_ = config_error_;
            return Move::none();
        }
        const bool from_root = config_set_ && config_.history == Dfpn::MateHistoryPolicy::FromRoot;
        if (!from_root && root.rep_window() != 0) {
            reason_ = "GPS parallel position search with prior history is unsupported";
            return Move::none();
        }
        if (!executor_ || !workers_ || !position_parallel_arena_plan(table_bytes_, workers_)) {
            reason_ = "GPS parallel worker configuration unavailable";
            return Move::none();
        }
#if defined(YANEURAOU_MATE_ENGINE)
        const auto capacity = from_root ? Position::MAX_HIST - 1 : root.remaining_state_capacity();
#else
        // 通常探索では必ず根を別のPositionの履歴先頭へコピーする。
        if (!from_root) return Move::none();
        const auto capacity = Position::MAX_HIST - 1;
#endif
        if (capacity < 3) {
            reason_ = "GPS depth limit reached";
            return Move::none();
        }
        int depth = std::min<int>(MAX_PLY - 1, static_cast<int>(capacity - 3));
        if (max_game_ply_ > 0) {
            const auto remaining = std::int64_t(max_game_ply_) - std::int64_t(root.game_ply()) + 1;
            if (remaining <= 0) {
                reason_ = "GPS depth limit reached";
                return Move::none();
            }
            depth = static_cast<int>(std::min<std::int64_t>(depth, remaining));
        }
        // 局面表の証明手には最短性の保証がない。OptimalLine では浅い
        // 手数から全応手を検証し、各反復で停止フラグとノード予算を共有する。
        const bool intended = config_set_ && config_.goal == Dfpn::MateGoal::IntendedLine;
        if (config_set_ && (config_.goal == Dfpn::MateGoal::OptimalLine || intended)) {
            auto* pos = positions_.get(0);
            if (!pos || !pos->copy_mate_root_from(root, depth)) {
                out_of_memory_.store(!pos, std::memory_order_relaxed);
                reason_ = "GPS optimal line root copy failed";
                return Move::none();
            }
            bool boundary = false;
            auto line = shortest_line(root, depth, node_limit, intended, progressPv, boundary);
            if (stop.load(std::memory_order_relaxed)) return Move::none();
            if (line.status == ProofLineStatus::MissingProof && !boundary)
                return Move::null();
            if (line.status != ProofLineStatus::Complete || line.moves.empty()) {
                reason_ = line.status == ProofLineStatus::NodeLimit ? "GPS optimal line node limit reached"
                        : line.status == ProofLineStatus::MissingProof ? "GPS optimal line depth limit reached"
                        : "GPS optimal line not verified";
                return Move::none();
            }
            pv_ = std::move(line.moves);
            if (!config_.need_pv) pv_.resize(1);
            pv_progress_.publish(pv_);
            return pv_.front();
        }
        // 王手候補がないことは根以前の経路や千日手方針によらない。
        // 表の他の詰み・不詰情報はこのソルバーの証明としては使わない。
        if (shared_table_ && root.square<KING>(~root.side_to_move()) != SQ_NB
            && shared_table_->probe_no_checks(root.key(), root.side_to_move()) >= 0
            && !stop.load(std::memory_order_relaxed))
            return Move::null();
        // Node上限はワーカー群全体に分配する。
        ShortSearchConfig search_config;
        search_config.proof_tree_oracle_fallback = true;
        search_config.shared_hints = shared_table_;
        const bool need_pv = !config_set_ || config_.need_pv;
#if defined(USE_MATE_1PLY)
        // ノード制限付き探索は従来の予算配分を維持する。片玉・共有表を
        // 使うleaf探索も従来経路に任せる。根以前の履歴は上で確認済み。
        if (!node_limit && !shared_table_ && need_pv && depth > 0
            && root.square<KING>(BLACK) != SQ_NB && root.square<KING>(WHITE) != SQ_NB) {
            auto* pos = positions_.get(0);
            if (pos && pos->copy_mate_root_from(root, 5)) {
                auto line = QuickRootMate(stop).probe(*pos, depth);
                if (!line.empty()) {
                    DfpnResult proof;
                    proof.status = DfpnStatus::Complete;
                    proof.record.proof_disproof = ProofDisproof::checkmate();
                    proof.line = {ProofLineStatus::Complete, std::move(line)};
                    auto result = make_engine_result(*pos, proof, &stop);
                    if (result.status == EngineResultStatus::Mate) {
                        pv_ = std::move(result.line);
                        pv_progress_.publish(pv_);
                        return pv_.front();
                    }
                }
            }
            if (stop.load(std::memory_order_relaxed)) return Move::none();
        }
#endif
        // 局面表の詰みは、その証明元と現在の経路で循環する応手が異なり得る。
        // 手数制限がない場合も、初手を返す前に現在の根から全応手を確認する。
        // 復元も探索予算に含める。上限なしの場合はワーカーに渡る上限も無制限。
        search_config.proof_tree_uses_search_budget = true;
        search_config.proof_tree_strict_twofold = true;
        search_config.osl_partial_defense = true;
        search_config.native_move_generation = true;
        // USIのhashfullはarena使用量から求める。担当登録・保存のたびに
        // 診断専用の最大件数を求めると、全ワーカーが共有件数を読み直す。
        search_config.track_position_peak = workers_ <= 1;
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
        // 局面表版では固定証明グラフを先に試し、未完成なら従来復元へ戻す。
        search_config.fixed_proof_graph = true;
#if !defined(LONG_EFFECT_LIBRARY) && defined(USE_MATE_1PLY)
        // 片玉の近接1手詰め候補。16は難問集での実験値で、浅い部分の
        // 探索順が変わることによる悪化を抑えるための性能上の閾値。
        search_config.single_king_quick_min_depth = 16;
#endif
        search_config.fixed_proof_alternate_checks = true;
#endif
        // 明示された手数内の反証は無制限の不詰ではない。表は残り手数と
        // 持駒を分け、返却前の経路を考慮した証明確認も引き続き必須とする。
        if (max_game_ply_ > 0) {
            search_config.depth_scoped_records = true;
            search_config.depth_frontier_refutation = true;
        }
        // 表の記録は毎回破棄し、確保済みの領域だけを次の探索にも使う。
        if (!prepare_storage()) {
            out_of_memory_.store(true, std::memory_order_relaxed);
            reason_ = "GPS table storage allocation failed";
            return Move::none();
        }
        group_ = run_position_parallel_with_arena_budget(
          root, table_bytes_, workers_, executor_, node_limit, depth, std::numeric_limits<u64>::max(),
          &stop, search_config, &progress_, from_root, storage_.get(), &positions_, &shards_, std::move(group_),
          progressPv);
        const auto& group = group_;
        if (!group.started) {
            out_of_memory_.store(true, std::memory_order_relaxed);
            reason_ = "GPS parallel worker group could not start";
            return Move::none();
        }
        if (!group.winner) {
            for (const auto& worker : group.workers)
                if (worker.status == DfpnStatus::TableLimit)
                    out_of_memory_.store(true, std::memory_order_relaxed);
            if (!stop.load(std::memory_order_relaxed))
                reason_ = incomplete_search_reason(group.workers, group.position_allocation_failed);
            return Move::none();
        }
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
        // グラフは反復後も探索を許し、未展開を攻方有利として判定する。
        // 循環の未確定時だけ使い、探索ノードとarenaの上限を共有する。
        const auto& winning_worker = group.workers[*group.winner];
        if (winning_worker.record.proof_disproof.is_loop_detection()
            && cycle_fallback_.assume_legal_root && cycle_fallback_.max_states
            && cycle_fallback_.max_edges && cycle_fallback_.shared_arena_bytes
            && check_cycle_root_structure(root) == CycleRootStatus::Plausible
            && !stop.load(std::memory_order_relaxed)
            && (!node_limit || group.total_nodes < node_limit)) {
            const auto remaining = node_limit ? node_limit - group.total_nodes
                                              : std::numeric_limits<u64>::max();
            const auto max_expanded = static_cast<std::size_t>(
              std::min<u64>(cycle_fallback_.max_states, remaining));
            const auto bytes = std::min(table_bytes_, cycle_fallback_.shared_arena_bytes);
            storage_.reset(); // 研究用グラフと表の領域を二重に確保しない。
            CycleGraphStatus cycle_status;
            {
                BoundedArena arena(bytes, &cycle_progress_.arena_used, &cycle_progress_.arena_peak);
                const auto graph = analyze_bounded_cycle_graph(
                  root, arena, cycle_fallback_.max_states, cycle_fallback_.max_edges,
                  &stop, &cycle_progress_, cycle_fallback_.early_check_initial, nullptr, max_expanded);
                cycle_status = graph.status;
            }
            cycle_progress_.arena_capacity.store(0, std::memory_order_relaxed);
            cycle_progress_.arena_usage_available.store(false, std::memory_order_relaxed);
            if (cycle_status == CycleGraphStatus::NoMate && !stop.load(std::memory_order_relaxed))
                return Move::null();
        }
#endif
        EngineResult result;
        {
            // executorは全ワーカーの終了を待つ。検証前に根をコピーし直す。
            auto* validation_pos = positions_.get(0);
            if (!validation_pos) {
                out_of_memory_.store(true, std::memory_order_relaxed);
                reason_ = "GPS result validation could not allocate a position";
                return Move::none();
            }
            if (from_root) {
                if (!validation_pos->copy_mate_root_from(root, 0)) {
                    reason_ = "GPS parallel root copy failed";
                    return Move::none();
                }
            } else
                validation_pos->copy_from(root);
            const auto& winner = group.workers[*group.winner];
            result = make_engine_result(*validation_pos, winner, &stop);
            if (result.status == EngineResultStatus::Unknown && winner.status == DfpnStatus::Complete
                && winner.record.proof_disproof.is_loop_detection() && depth >= 2
                && root.square<KING>(~root.side_to_move()) != SQ_NB)
            {
                if (verify_immediate_refutations(*validation_pos, node_limit))
                    return Move::null();
#if defined(YANEURAOU_MATE_ENGINE) && !defined(GPS_DFPN_RESEARCH_OPTIONS)
                // 根からの詰将棋だけを対象とし、通常探索のleafや手数制限付き探索には使わない。
                // 全ワーカー終了後の局面表領域を再利用する。未展開の王手と逆王手は
                // 攻方有利に扱っても不詰と証明できた場合に限って結果を返す。
                const auto used = get_nodes_searched();
                if (need_pv && !shared_table_ && max_game_ply_ <= 0 && !stop.load(std::memory_order_relaxed)
                    && (!node_limit || used < node_limit)
                    && check_cycle_root_structure(root) == CycleRootStatus::Plausible)
                {
                    constexpr std::size_t max_states = 20000, max_edges = 100000;
                    const auto remaining = node_limit ? std::min<u64>(max_states, node_limit - used) : max_states;
                    BoundedArena arena(std::min<std::size_t>(table_bytes_, 32 * 1024 * 1024),
                                       &cycle_progress_.arena_used, &cycle_progress_.arena_peak, storage_.get());
                    const auto graph = analyze_bounded_cycle_graph(root, arena, max_states, max_edges,
                      &stop, &cycle_progress_, 256, nullptr, remaining, validation_pos);
                    if (graph.status == CycleGraphStatus::NoMate && !stop.load(std::memory_order_relaxed))
                        return Move::null();
                }
#endif
            }
        }
        if (result.status == EngineResultStatus::NoMate) {
            // 詰みと違い、ここでは根から全王手に対する独立した反証を再構築していない。
            // 内部の局面表は経路依存の記録を区別できず、一般の不詰結果の安全性は未確証。
            if (shared_table_ && !stop.load(std::memory_order_relaxed)) {
                // 一般の不詰は経路非依存の証明が未確認なので共有しない。
                const auto checks = generate_check_moves(root);
                if (checks.moves.empty())
                    shared_table_->store_no_checks(root.key(), root.side_to_move(), checks.has_pawn_checkmate);
            }
            return Move::null();
        }
        if (result.status != EngineResultStatus::Mate || result.line.empty()) {
            if (result.status != EngineResultStatus::Stopped)
                reason_ = incomplete_line_reason(group.workers[*group.winner]);
            return Move::none();
        }
        pv_ = std::move(result.line);
        if (!need_pv) pv_.resize(1);
        if (shared_table_)
            shared_table_->store(root.key(), root.side_to_move(), pv_.front());
        pv_progress_.publish(pv_);
        return pv_.front();
    }
    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return pv_progress_.snapshot(); }
    u64 get_nodes_searched() const override {
        const auto nodes = progress_.nodes();
#if defined(GPS_DFPN_RESEARCH_OPTIONS) || defined(YANEURAOU_MATE_ENGINE)
        return nodes + std::min<u64>(cycle_progress_.expanded.load(std::memory_order_relaxed),
                                      std::numeric_limits<u64>::max() - nodes);
#else
        return nodes;
#endif
    }
    // need_pv=falseでは初手だけを保存するため、手数として使用しない。
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_.load(std::memory_order_relaxed); }
    const char* incomplete_reason() const override { return reason_; }
    // 表arenaの使用率。固定管理領域・Position等は含まない。
    int hashfull() const override {
        if (!table_bytes_) return 0;
        long double used = static_cast<long double>(progress_.arena_bytes());
#if defined(GPS_DFPN_RESEARCH_OPTIONS) || defined(YANEURAOU_MATE_ENGINE)
        used += static_cast<long double>(cycle_progress_.arena_used.load(std::memory_order_relaxed));
#endif
        return static_cast<int>(std::min<long double>(1000, used * 1000 / table_bytes_));
    }

   private:
    ProofLine shortest_line(const Position& root, int depth, u64 node_limit, bool intended,
                            PvProgress* pv, bool& boundary) {
        // ノード上限指定時は全反復の厳密な予算と探索順を維持する。
        const auto limit = node_limit ? node_limit : std::numeric_limits<u64>::max();
        const auto checks = generate_fixed_check_moves(positions_[0]);
        if (checks.overflow) return {ProofLineStatus::HistoryUnsupported, {}};
        const auto count = node_limit ? std::size_t(1) : std::min(workers_, checks.size());
        // 長手数の反復では反証表をUSI_Hashから分割する。短い問題は
        // 各ワーカーの初期化を小さく抑え、深い反復に入ったら拡張する。
        const auto alignment = BoundedArena::allocation_alignment();
        const auto slice = table_bytes_ / std::max<std::size_t>(1, count) / alignment * alignment;
        // 7手までは初手が一つ詰めば、残る初手の探索を省ける利点が大きい。
        constexpr int SplitDepth = 9;
        HistoryBoundedProof main;
        std::vector<HistoryBoundedProof> helpers;
        std::vector<ProofLine> lines;
        ProofLine best{ProofLineStatus::MissingProof, {}};
        for (int plies = 1; plies <= depth; plies += 2) {
            if (plies == 7 && count && !prepare_storage()) {
                out_of_memory_.store(true, std::memory_order_relaxed);
                return {ProofLineStatus::HistoryUnsupported, {}};
            }
            if (plies == SplitDepth && count > 1) {
                helpers.resize(count - 1);
                lines.resize(checks.size());
                for (std::size_t i = 1; i < count; ++i) {
                    auto* pos = positions_.get(i);
                    if (!pos || !pos->copy_mate_root_from(root, depth)) {
                        out_of_memory_.store(!pos, std::memory_order_relaxed);
                        return {ProofLineStatus::HistoryUnsupported, {}};
                    }
                }
                const auto progressBeforeSplit = progress_.nodes();
                progress_.reset_workers(count);
                progress_.slot(0)->store(progressBeforeSplit, std::memory_order_relaxed);
            }
            if (plies == 7 || plies == SplitDepth || plies == 15) {
                const auto bytes = std::min<std::size_t>(slice, plies == 15 ? 64 * 1024 * 1024 : 512 * 1024);
                if (plies != SplitDepth && count) main.set_refutation_storage(storage_.get(), bytes);
                for (std::size_t i = 0; i < helpers.size(); ++i)
                    helpers[i].set_refutation_storage(storage_.get() + (i + 1) * slice, bytes);
            }
            if (count < 2 || plies < SplitDepth) {
                best = main.shortest_iteration(positions_[0], plies, limit, &stop, progress_.slot(0), intended, pv);
                boundary = main.reached_boundary();
            } else {
                std::atomic<std::size_t> next{0};
                std::atomic<bool> hitLimit{false};
                auto worker = [&](std::size_t i) {
                    auto& proof = i ? helpers[i - 1] : main;
                    while (!stop.load(std::memory_order_relaxed)) {
                        const auto j = next.fetch_add(1, std::memory_order_relaxed);
                        if (j >= checks.size()) break;
                        lines[j] = proof.shortest_iteration(positions_[i], plies, limit, &stop,
                                                           progress_.slot(i), intended, i ? nullptr : pv, checks[j]);
                        if (proof.reached_boundary()) hitLimit.store(true, std::memory_order_relaxed);
                    }
                };
                executor_(count, std::ref(worker));
                if (stop.load(std::memory_order_relaxed)) return {ProofLineStatus::Stopped, {}};
                boundary = hitLimit.load(std::memory_order_relaxed);
                // 完了順によらず生成順で選ぶ。短い反復では全初手を反証済み。
                for (auto& line : lines) {
                    if (line.status == ProofLineStatus::MissingProof) continue;
                    if (line.status != ProofLineStatus::Complete) return std::move(line);
                    if (best.status != ProofLineStatus::Complete
                        || (intended && line.no_surplus && !best.no_surplus))
                        best = std::move(line);
                }
            }
            if (best.status != ProofLineStatus::MissingProof || !boundary) break;
        }
        return best;
    }

    // 循環を見つけた受方は、他の応手を調べずに戻ることがある。
    // 循環自体を反証に使わず、全合法王手に対して次の王手を断つ合法応手が
    // ある場合だけ不詰とする。局面表は使わず、終了済みワーカーの残り予算を使う。
    bool verify_immediate_refutations(Position& pos, u64 node_limit) {
        const auto limit = node_limit ? node_limit : std::numeric_limits<u64>::max();
        const auto available = [&] {
            return !stop.load(std::memory_order_relaxed) && get_nodes_searched() < limit;
        };
        for (Move check : MoveList<LEGAL_ALL>(pos)) {
            if (!pos.gives_check(check)) continue;
            if (!available()) return false;
            progress_.slot(0)->fetch_add(1, std::memory_order_relaxed);
            pos.do_move(check, true);
            bool refuted = false;
            for (Move reply : MoveList<LEGAL_ALL>(pos)) {
                if (!available()) break;
                progress_.slot(0)->fetch_add(1, std::memory_order_relaxed);
                pos.do_move(reply);
                const MoveList<LEGAL_ALL> moves(pos);
                refuted = std::none_of(moves.begin(), moves.end(), [&](Move m) { return pos.gives_check(m); });
                pos.undo_move(reply);
                if (refuted) break;
            }
            pos.undo_move(check);
            if (!refuted) return false;
        }
        return !stop.load(std::memory_order_relaxed);
    }

#if defined(GPS_DFPN_RESEARCH_OPTIONS)
    CycleFallbackConfig cycle_fallback_{};
#endif
#if defined(GPS_DFPN_RESEARCH_OPTIONS) || defined(YANEURAOU_MATE_ENGINE)
    CycleGraphProgress cycle_progress_{};
#endif
    // 複数ワーカーで異なる理由が混ざった場合、単一の原因と断定しない。
    static const char* incomplete_search_reason(const std::vector<DfpnResult>& workers,
                                                bool position_allocation_failed = false) {
        unsigned causes = 0;
        for (const auto& worker : workers) {
            switch (worker.status) {
            case DfpnStatus::NodeLimit: causes |= 1; break;
            case DfpnStatus::DepthLimit: causes |= 2; break;
            case DfpnStatus::TableLimit: causes |= 4; break;
            case DfpnStatus::Unsupported: causes |= 8; break;
            case DfpnStatus::Stopped: break;
            default: causes |= 16; break;
            }
        }
        switch (causes) {
        case 1: return workers.size() > 1
                       ? "GPS parallel worker node limit reached (budget split between workers)"
                       : "GPS parallel search node limit reached";
        case 2: return "GPS parallel search depth limit reached";
        case 4: {
            // GCで回復した確保失敗も含むので、最終的な停止原因とは断定しない。
            unsigned failed = position_allocation_failed ? 1 : 0;
            for (const auto& worker : workers) {
                if (worker.path_allocation_failed) failed |= 2;
                if (worker.twin_allocation_failed) failed |= 4;
            }
            static constexpr const char* reasons[] = {
                "GPS parallel search table limit reached",
                "GPS table limit reached; allocation failures observed in position",
                "GPS table limit reached; allocation failures observed in path",
                "GPS table limit reached; allocation failures observed in position, path",
                "GPS table limit reached; allocation failures observed in twin",
                "GPS table limit reached; allocation failures observed in position, twin",
                "GPS table limit reached; allocation failures observed in path, twin",
                "GPS table limit reached; allocation failures observed in position, path, twin",
            };
            return reasons[failed];
        }
        case 8: return "GPS parallel search encountered an unsupported case";
        case 0:
        case 16: return "GPS parallel search did not resolve the position";
        default: return "GPS parallel search did not resolve the position (multiple causes)";
        }
    }
    static const char* incomplete_line_reason(const DfpnResult& result) {
        if (result.record.proof_disproof.is_loop_detection())
            return "GPS parallel repetition requires further analysis";
        if (result.record.proof_disproof.is_checkmate_success()) {
            switch (result.line.status) {
            case ProofLineStatus::NodeLimit: return "GPS parallel proof reconstruction node limit reached";
            case ProofLineStatus::PlyLimit: return "GPS parallel proof reconstruction depth limit reached";
            case ProofLineStatus::Cycle: return "GPS parallel proof reconstruction encountered repetition";
            case ProofLineStatus::MissingProof: return "GPS parallel proof reconstruction needs more records";
            case ProofLineStatus::InvalidMove: return "GPS parallel proof reconstruction found an invalid move";
            case ProofLineStatus::HistoryUnsupported: return "GPS parallel proof reconstruction needs history";
            case ProofLineStatus::Stopped: return nullptr;
            case ProofLineStatus::Complete:
            case ProofLineStatus::NotMate: break;
            }
        }
        return "GPS parallel result could not be validated";
    }
    struct StorageDeleter {
        bool large = false;
        void operator()(unsigned char* memory) const {
            if (large) aligned_large_pages_free(memory);
            else std_aligned_free(memory);
        }
    };
    std::unique_ptr<unsigned char, StorageDeleter> storage_{nullptr, StorageDeleter{}};
    WorkerPositions positions_;
    PositionParallelResult group_;
    ConcurrentPositionRecordTable::ShardStorage shards_;
    PositionParallelExecutor executor_;
    SharedMateTable* shared_table_ = nullptr;
    std::size_t workers_ = 0, table_bytes_ = 0;
    int max_game_ply_ = 0;
    PositionParallelProgress progress_;
    std::atomic<bool> out_of_memory_{false};
    PvProgress pv_progress_;
    std::vector<Move> pv_;
    const char* reason_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
#endif // GPS_DFPN_PARALLEL_ENGINE_SOLVER_H_INCLUDED
