// Integration of the GPS/OpenShogiLib df-pn components.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_SOLVER_H_INCLUDED
#define GPS_DFPN_SOLVER_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

#if defined(GPS_DFPN_TRACE_COMPARE)
#include <iostream>
#include "../../usi.h"
#endif

#include "attack_iteration.h"
#include "blocking_oracle.h"
#include "child_update.h"
#include "child_buffers.h"
#include "concurrent_position_record_table.h"
#include "defense_iteration.h"
#include "dag_source.h"
#include "grandparent_oracle.h"
#include "node_visit.h"
#include "osl_attack_estimate.h"
#include "osl_check_raw_order.h"
#if defined(GPS_DIRECT_CHECKS_STUDY)
#if !defined(GPS_DFPN_RESEARCH_OPTIONS) || !defined(GPS_PACKED_EFFECT_STUDY)
#error GPS_DIRECT_CHECKS_STUDY requires GPS_DFPN_RESEARCH_OPTIONS and GPS_PACKED_EFFECT_STUDY
#endif
#include "osl_complete_checks_study.h"
#endif
#if defined(GPS_DIRECT_CHECKS_VERIFY) && !defined(GPS_DIRECT_CHECKS_STUDY)
#error GPS_DIRECT_CHECKS_VERIFY requires GPS_DIRECT_CHECKS_STUDY
#endif
#include "osl_delay_history.h"
#include "osl_escape_phase.h"
#include "proof_line.h"
#include "pv_progress.h"
#include "proof_tree.h"
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
#include "fixed_proof_fallback_study.h"
#endif
#include "shared_mate_table.h"
#include "short_mate.h"

#if defined(USE_MATE_1PLY)
#include "../mate.h"
#endif

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(GPS_DIRECT_CHECKS_VERIFY)
// 検証版専用。テストで実探索中に照合経路を通ったことを確認する。
inline std::atomic<std::uint64_t> direct_checks_verified{0};
enum class DirectChecksDiagnostic : std::size_t {
    Attempts, InvalidEffect, InCheck, MissingKing, LongPiece, OpenCheck, Other, NumberMismatch,
    HasRookDragon, HasBishopHorse, HasLance,
    OnlyRookDragon, OnlyBishopHorse, OnlyLance,
    OnlyRookDragonNoOpen, OnlyBishopHorseNoOpen, OnlyLanceNoOpen, Count
};
inline std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(DirectChecksDiagnostic::Count)>
    direct_checks_diagnostics{};
inline void count_direct_checks(DirectChecksDiagnostic reason) {
    direct_checks_diagnostics[static_cast<std::size_t>(reason)].fetch_add(1, std::memory_order_relaxed);
}
#endif

enum class DfpnStatus { Complete, Threshold, NodeLimit, DepthLimit, Unsupported, Stopped, TableLimit, Restart, Refresh };
struct PathCollectionConfig {
    std::size_t trigger = 0; // 0は回収しない。
    std::uint64_t interval = 64;
};

struct RecordCollectionConfig {
    std::size_t trigger = 0; // 0は回収しない。
    std::uint64_t interval = 64;
    std::size_t node_threshold = 10;
};

// 表ごとの記録数の上限。0は無制限。メモリのバイト数ではない。
struct TableLimits {
    std::size_t path_records = 0;
    std::size_t position_records = 0;
    std::size_t path_twins_per_record = 0; // 各手順記録が保持できる循環手順数。
    std::size_t path_twins = 0; // 手順表全体の循環手順数。
    std::size_t path_twin_bytes = 0; // 循環手順用領域。0は通常の確保。
    std::size_t path_record_bytes = 0; // 手順記録用領域。0は通常の確保。
    std::size_t position_record_bytes = 0; // 局面記録用領域。0は通常の確保。
};

// 各表の使用中ブロックのバイト数。探索中に他スレッドから読める。
struct TableMemoryProgress {
    std::atomic<std::size_t> position{0}, path{0}, twin{0};
    void reset() {
        position.store(0, std::memory_order_relaxed);
        path.store(0, std::memory_order_relaxed);
        twin.store(0, std::memory_order_relaxed);
    }
};

struct RootIterationConfig {
    std::uint64_t initial_nodes = 0; // 0は一回だけ探索する。
};

struct ShortSearchConfig {
    bool exhaustive_root = false;
    bool three_ply_root = false;
    bool defense_children = false;
    bool cache_defense_children = false;
    bool defense_quick_only = false;
    bool shorten_proof_tree = false;
    std::uint64_t blocking_oracle_node_limit = 0; // 0は無効。
    std::uint64_t grandparent_oracle_node_limit = 0; // 0は無効。
    bool defense_three_ply = false; // defense_childrenと併用。深さが足りない場合は1手探索。
    std::uint64_t defense_three_ply_node_limit = 0; // 応手ごとの上限。0は全体の残りを使う。
    std::uint64_t defense_three_ply_total_limit = 0; // 一つの受方局面での短手数探索の合計。0は無制限。
    bool osl_move_order = false; // 試験用。各searchで固定する。
    bool osl_history_order = false; // 試験用。駒番号を着手履歴に同期する。
    bool osl_partial_defense = false; // 試験用。安い応手から開始する。
    bool native_move_generation = false; // 攻方は生成順、受方は生成順を基に応手分類と区間ソートを行う。
    bool osl_dag_tracing = false; // 試験用。子の合流元をたどる。
    bool cache_proof_short_mate = false; // 試験用。手順復元中の短手数の確定結果を再利用する。
    bool proof_tree_oracle_fallback = false; // 試験用。手順復元で同一盤面の証明候補を使う。
    bool proof_tree_five_ply_root = false; // 試験用。根の5手以内を全幅で確認する。
    bool proof_tree_seven_ply_root = false; // 試験用。根の7手以内を全幅で確認する。
    bool proof_tree_nine_ply_root = false; // 試験用。根の9手以内を全幅で確認する。
    bool proof_tree_eleven_ply_root = false; // 試験用。根の11手以内を全幅で確認する。
    bool proof_tree_require_shortest = false; // 試験用。最短と確認できない手順は返さない。
    bool proof_tree_prefer_proof_move = false; // 試験用。証明手を候補の先頭に置く。
    bool proof_tree_uses_search_budget = false; // 復元も探索全体のノード上限に含める。
    bool proof_tree_strict_twofold = false; // 復元中は祖先局面への再訪を認めない。
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
    bool fixed_proof_graph = false; // 研究用。手順表のarenaを再利用してから従来復元へ戻す。
    int single_king_quick_min_depth = -1; // 研究用。-1は無効、非負ならその深さから試す。
    bool fixed_proof_alternate_checks = false; // 研究用。固定手が未完成なら別の王手も検証。
    std::uint64_t fixed_proof_graph_node_limit = 0; // 研究用。0は復元全体の残り予算まで。
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
    FixedDagSink fixed_proof_sink{}; // 未完成の場合の出力は部分証明。
#endif
#endif
    bool osl_fixed_depth_estimate = false; // 試験用。1手探索が未確定の子をOSLの値で初期化。
    bool osl_attack_three_ply_gold = false; // 試験用。OSLの金持ち・端玉の3手探索。
    bool osl_attack_three_ply_immediate_order = false; // 試験用。３手探索末端の１手をOSL順にする。
    bool osl_no_store_attack_leaf = false; // 試験用。王手なしの末端を局面表に保存しない。
    bool osl_no_store_defense_leaf = false; // 試験用。応手なしの末端を局面表に保存しない。
    bool osl_immediate_filter = false; // 試験用。本家1手詰めの候補条件の一部を適用。
    bool oracle_three_ply_fallback = false; // 試験用。オラクル不足時に3手以内を確認。
    bool oracle_osl_immediate_order = false; // 試験用。3手探索の最後の1手をOSL順にする。
    bool oracle_reuse_defense_proof = false; // 試験用。表のNoEscapeを終端確認後に再利用する。
    bool oracle_verify_unmatched_defense = false; // 試験用。証明元にない応手を独立に検証する。
    bool oracle_osl_defense_one_ply = false; // 試験用。応手の対応づけ前に1手詰めを確認。
    bool oracle_record_paths = false; // 試験用。オラクルの訪問を探索スレッドの経路表に記録。
    bool oracle_osl_attack_three_ply_precheck = false; // 試験用。証明元の参照前に3手探索。
    bool oracle_osl_skip_store_short_proof = false; // 試験用。根の短手数証明は子の集約だけに使う。
    bool oracle_osl_continue_after_unresolved = false; // 試験用。未確定後も一部の応手を検証。
    bool oracle_osl_traceable_drops = false; // 試験用。証明元の実局面の持駒で打ち手を検査。
    bool skip_proof_reconstruction = false; // 初手だけが必要な場合、根の証明後に手順を復元しない。
    bool depth_scoped_records = false; // 研究用。共有局面記録を残り手数ごとに分離する。
    bool depth_frontier_refutation = false; // 研究用。残り0手の枝を制限内の反証として扱う。
    bool track_position_peak = true; // 診断用の最大局面記録数。無効時は結果に0を返す。
    SharedMateTable* shared_hints = nullptr; // 終端情報と指し手候補を共有する。
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
    const HASH_KEY* hint_trace_key = nullptr;
    Move hint_trace_move = Move::none();
#endif
#if defined(GPS_DFPN_TRACE_COMPARE)
    // 本家との探索列照合専用。TTには証明手数がないため一般の手数制限探索には使わない。
    bool oracle_store_intermediate = false;
    bool oracle_reuse_unbounded_defense = false;
    bool oracle_reuse_unbounded_attack = false;
    bool oracle_reuse_solved = false;
    bool oracle_proof_budget = false;
    bool osl_defer_terminal = false;
    bool oracle_synthetic_keys = false;
    bool oracle_osl_escape_order = false;
#endif
};

// 合駒と二手前の証明を、各64ノード以内で再検証する試験設定。
inline ShortSearchConfig staged_oracle_config() {
    ShortSearchConfig config;
    config.osl_partial_defense = true;
    config.defense_children = true;
    config.cache_defense_children = true;
    config.defense_quick_only = true;
    config.blocking_oracle_node_limit = 64;
    config.grandparent_oracle_node_limit = 64;
    return config;
}

inline ShortSearchConfig staged_dag_oracle_config() {
    auto config = staged_oracle_config();
    config.osl_dag_tracing = true;
    return config;
}

// 試験用Solverと局面集比較で同じ設定を使う。
inline ShortSearchConfig staged_three_ply_config() {
    ShortSearchConfig config;
    config.osl_partial_defense = true;
    config.defense_children = true;
    config.cache_defense_children = true;
    config.defense_three_ply = true;
    config.defense_three_ply_node_limit = 64;
    config.defense_three_ply_total_limit = 256;
    return config;
}

// 合流追跡・オラクルに、受方応手後の短手数探索を加えた比較用設定。
inline ShortSearchConfig staged_dag_oracle_three_ply_config() {
    auto config = staged_dag_oracle_config();
    config.defense_three_ply = true;
    config.defense_three_ply_node_limit = 64;
    config.defense_three_ply_total_limit = 256;
    return config;
}

struct DfpnResult {
    DfpnStatus status = DfpnStatus::Unsupported;
    Record record;
    std::uint64_t nodes = 0;
    ProofLine line{};
    std::uint64_t path_collections = 0;
    std::size_t path_records_collected = 0;
    std::uint64_t record_collections = 0;
    std::size_t records_collected = 0;
    std::size_t peak_path_records = 0;
    std::size_t peak_position_records = 0;
    std::uint64_t root_iterations = 0;
    std::uint64_t proof_tree_nodes = 0; // 既定ではnodesに含まない。設定時は内数。
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
    std::uint64_t fixed_proof_graph_nodes = 0;
    FixedDagStatus fixed_proof_graph_status = FixedDagStatus::MissingProof; // attemptedがfalseなら未実行。
    bool fixed_proof_graph_attempted = false, fixed_proof_graph_fallback = false;
#endif
    std::uint64_t proof_tree_cache_hits = 0;
    std::uint64_t proof_tree_descendant_orders = 0;
    std::uint64_t proof_tree_oracle_attempts = 0, proof_tree_oracle_moves = 0;
    std::uint64_t short_search_nodes = 0;
    std::uint64_t defense_children_cached = 0;
    std::uint64_t defense_three_ply_calls = 0;
    std::uint64_t defense_three_ply_proven = 0;
    std::uint64_t defense_three_ply_capped = 0;
    std::uint64_t defense_three_ply_total_capped = 0;
    std::uint64_t partial_defense_nodes = 0;
    std::uint64_t partial_defense_widened = 0;
    std::uint64_t partial_defense_empty = 0;
    std::uint64_t defense_loop_saves = 0;
    std::uint64_t dag_trace_attempts = 0;
    std::uint64_t dag_trace_found = 0;
    std::uint64_t dag_final_attempts = 0;
    std::uint64_t dag_final_found = 0;
    std::uint64_t dag_self_attempts = 0;
    std::uint64_t dag_self_found = 0;
    std::uint64_t blocking_oracle_attempts = 0;
    std::uint64_t blocking_oracle_proven = 0;
    std::uint64_t blocking_oracle_nodes = 0;
    std::uint64_t blocking_source_positions = 0;
    std::uint64_t oracle_direct_short_not_stored = 0;
    std::uint64_t grandparent_oracle_attempts = 0;
    std::uint64_t grandparent_oracle_proven = 0;
    std::uint64_t grandparent_oracle_nodes = 0;
    std::uint64_t grandparent_frames = 0, grandparent_frames_skipped = 0;
    std::uint64_t grandparent_position_loads = 0;
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
    std::uint64_t traced_defense_hint_promotions = 0;
#endif
    bool path_allocation_failed = false;
    bool twin_allocation_failed = false;
};

// GPSdfpn の探索本体。並列探索では各ワーカーが共有局面表を参照する。
// 各searchで表を作り直し、異なる初期局面の駒総数を混ぜない。
template<typename Records>
class BasicDfpnSolver {
#if !STOCKFISH
    friend void YaneuraOu::Position::UnitTest(Test::UnitTester&, IEngine&);
#endif
   public:
    // 共有表を使う試験経路では、表とarenaを探索中生存させる。
    // 探索木の協調分割や再開通知は未接続であり、通常は単一探索で使う。
    explicit BasicDfpnSolver(ConcurrentPositionRecordTable* shared_records = nullptr)
        : shared_records_(shared_records) {}
    // 共有局面表を使う試験探索で、探索中の局面に担当ビットを付ける。
    // 複数ワーカーで使う際の探索分担・再開通知は別途必要。
    bool set_worker_id(unsigned worker) {
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
            if (!shared_records_ || !shared_records_->parallel_enabled() || worker >= 32) return false;
            worker_id_ = worker;
            return true;
        }
        return false;
    }
    // 同じ根を探索するワーカーだけで共有する。探索中は変更・破棄しない。
    // 異なる根で局面表を共有する場合も、同時使用するワーカー番号は表内で重複させない。
    void set_restart_signals(PositionRestartSignals* signals) { restart_signals_ = signals; }

    // 探索器と深さ別の作業領域はワーカーに常駐する。共有表・停止通知は
    // １回の探索だけ有効なので、全ワーカー停止後の証明復元を終えてから外す。
    bool bind_parallel_search(ConcurrentPositionRecordTable& records, PositionRestartSignals& signals,
                              unsigned id) {
        ASSERT_LV3(!shared_records_ && !worker_id_);
        shared_records_ = &records;
        restart_signals_ = &signals;
        return !records.parallel_enabled() || set_worker_id(id);
    }
    void release_parallel_search() {
        shared_records_ = nullptr;
        restart_signals_ = nullptr;
        worker_id_.reset();
        stop_ = nullptr;
        group_stop_ = nullptr;
        progress_nodes_ = nullptr;
        pv_progress_ = nullptr;
        short_search_ = {};
        dag_frames_.clear();
        // 長手数の問題で深くなった分は解放する。子配列は通常1段約21KiB。
        constexpr std::size_t retainedPlies = 16;
        if (child_scratch_.size() > retainedPlies) child_scratch_.resize(retainedPlies);
        if (attack_check_scratch_.size() > retainedPlies) attack_check_scratch_.resize(retainedPlies);
        if (attack_move_scratch_.size() > retainedPlies) attack_move_scratch_.resize(retainedPlies);
        if (defense_escape_scratch_.size() > retainedPlies) defense_escape_scratch_.resize(retainedPlies);
    }

    DfpnResult search(Position& pos, std::uint64_t node_limit, int depth_limit,
                              std::uint64_t proof_tree_node_limit = 0,
                              const std::atomic<bool>* stop = nullptr,
                              PathCollectionConfig collection = {},
                              RecordCollectionConfig record_collection = {},
                              TableLimits table_limits = {},
                              ShortSearchConfig short_search = {},
                              std::atomic<std::uint64_t>* progress_nodes = nullptr,
                              TableMemoryProgress* memory_progress = nullptr,
                              PvProgress* pv_progress = nullptr,
                              RootIterationConfig root_iteration = {},
                              std::atomic<bool>* group_stop = nullptr,
                              void* path_storage = nullptr, void* twin_storage = nullptr,
                              std::uint64_t initial_nodes = 0) {
#if defined(GPS_DFPN_TRACE_COMPARE)
        trace_hash_ = 14695981039346656037ULL;
        trace_calls_ = 0;
        oracle_intermediate_proofs_stored_ = 0;
        osl_node_counters = {};
#endif
        pv_progress_ = pv_progress;
        active_line_.clear();
        last_pv_nodes_ = 0;
        if (pv_progress_)
            pv_progress_->clear();
        if (memory_progress)
            memory_progress->reset();
        progress_nodes_ = progress_nodes;
        if (progress_nodes_)
            progress_nodes_->store(initial_nodes, std::memory_order_relaxed);
        stop_ = stop;
        group_stop_ = group_stop;
        collection_ = collection;
        table_limits_ = table_limits;
        short_search_ = short_search;
        move_history_scores_.reset();
        piece_numbers_.reset();
        move_history_.clear();
        // 部分幅で使う直前手の履歴と、OSL生成順の再現用の駒番号を分ける。
        const bool need_numbers = short_search_.osl_history_order
            || (short_search_.osl_partial_defense && (!short_search_.native_move_generation
                || short_search_.osl_fixed_depth_estimate || short_search_.osl_attack_three_ply_gold));
        if (need_numbers)
            piece_numbers_ = OslPieceNumbers::from_position(pos);
        short_search_nodes_ = 0;
        defense_children_cached_ = 0;
        defense_three_ply_calls_ = 0;
        defense_three_ply_proven_ = 0;
        defense_three_ply_capped_ = 0;
        defense_three_ply_total_capped_ = 0;
        partial_defense_nodes_ = partial_defense_widened_ = partial_defense_empty_ = 0;
        defense_loop_saves_ = 0;
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
        loop_events_ = 0;
        shared_defense_hint_promotions_ = 0;
        traced_defense_hint_promotions_ = 0;
#endif
        dag_frames_.clear();
        dag_trace_attempts_ = dag_trace_found_ = 0;
        dag_final_attempts_ = dag_final_found_ = 0;
        dag_self_attempts_ = dag_self_found_ = 0;
        blocking_oracle_attempts_ = blocking_oracle_proven_ = blocking_oracle_nodes_ = 0;
        blocking_source_positions_ = 0;
        oracle_direct_short_not_stored_ = 0;
        grandparent_oracle_attempts_ = grandparent_oracle_proven_ = grandparent_oracle_nodes_ = 0;
        grandparent_frames_ = grandparent_frames_skipped_ = 0;
        grandparent_position_loads_ = 0;
        record_collection_ = record_collection;
        last_record_collection_check_ = 0;
        record_collections_ = 0;
        records_collected_ = 0;
        peak_path_records_ = peak_position_records_ = 0;
        last_collection_check_ = 0;
        path_collections_ = 0;
        path_records_collected_ = 0;
        nodes_ = initial_nodes;
        invalid_shared_move_ = false;
        checked_restart_ = 0;
        limit_ = node_limit;
        depth_limit_ = depth_limit;
        Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
        // 完了通知と外部停止を同一にすると、自分の手順復元も停止してしまう。
        if (group_stop && group_stop == stop)
            return {DfpnStatus::Unsupported, initial, nodes_};
        if (stopped())
            return {DfpnStatus::Stopped, initial, nodes_};
        if (worker_id_ && (!shared_records_ || !shared_records_->parallel_enabled()))
            return {DfpnStatus::Unsupported, initial, nodes_};
        if (depth_limit < 0 || depth_limit >= MAX_PLY || pos.square<KING>(~pos.side_to_move()) == SQ_NB)
            return {DfpnStatus::Unsupported, initial, nodes_};
        if constexpr (std::is_same_v<Records, RecordTable>)
            if (short_search_.depth_scoped_records)
                return {DfpnStatus::Unsupported, initial, nodes_};
        // 別のPositionや祖先のキーを照会するオラクルは、残り手数をまだ渡せない。
        if (short_search_.depth_scoped_records
            && (short_search_.osl_dag_tracing || short_search_.blocking_oracle_node_limit
                || short_search_.grandparent_oracle_node_limit))
            return {DfpnStatus::Unsupported, initial, nodes_};
        if (short_search_.depth_frontier_refutation && !short_search_.depth_scoped_records)
            return {DfpnStatus::Unsupported, initial, nodes_};
        if (need_numbers && !piece_numbers_)
            return {DfpnStatus::Unsupported, initial, nodes_};
#if defined(YANEURAOU_MATE_ENGINE)
        // 子の下見やfalse branch判定が追加で着手するため、余裕を残す。
        if (pos.remaining_state_capacity() < std::size_t(depth_limit) + 3)
            return {DfpnStatus::DepthLimit, initial, nodes_};
#endif
        // 共有表は呼び出し元のarenaを使うため、探索ごとの局面表領域を重複確保しない。
        BoundedArena position_arena(std::is_same_v<Records, RecordTable> ? table_limits_.position_record_bytes : 0,
                                    memory_progress ? &memory_progress->position : nullptr);
        std::optional<Records> record_storage;
        if constexpr (std::is_same_v<Records, RecordTable>)
            record_storage.emplace(pos.side_to_move(), table_limits_.position_record_bytes ? &position_arena : nullptr);
        else {
            if (!shared_records_ || !shared_records_->available())
                return {DfpnStatus::Unsupported, initial, nodes_};
            record_storage.emplace(*shared_records_, pos.side_to_move());
            if (short_search_.depth_scoped_records)
                record_storage->set_depth_scope(pos, depth_limit, short_search_.depth_frontier_refutation);
        }
        auto& records = *record_storage;
        BoundedArena twin_arena(table_limits_.path_twin_bytes, memory_progress ? &memory_progress->twin : nullptr,
                                nullptr, twin_storage);
        BoundedArena path_arena(table_limits_.path_record_bytes, memory_progress ? &memory_progress->path : nullptr,
                                nullptr, path_storage);
        PathTable paths(pos.side_to_move(), table_limits_.path_twin_bytes ? &twin_arena : nullptr,
                        table_limits_.path_record_bytes ? &path_arena : nullptr, true, worker_id_.has_value());
        // 表は反復間で保持し、手順依存の循環記録は毎回クリアする。
        // 各反復の上限とは別に、全反復の合計ノード数をnode_limit以下に抑える。
        std::uint64_t iteration_limit = root_iteration.initial_nodes
                                      ? std::min(root_iteration.initial_nodes, node_limit) : node_limit;
        limit_ = iteration_limit;
        auto result = attack(pos, records, paths, PathEncoding(pos.side_to_move()),
                             ProofDisproof(RootProofThreshold, RootDisproofThreshold), 0);
        std::uint64_t root_iterations = 1;
        while (root_iteration.initial_nodes && result.status == DfpnStatus::NodeLimit
               && nodes_ < node_limit && !stopped())
        {
            paths.clear();
            // cshogiの反復幅を参考にするが、累積ノード数は上限を超えない。
            constexpr std::uint64_t GeometricLimit = 4096;
            constexpr std::uint64_t ArithmeticStep = 262144;
            const auto remaining = node_limit - nodes_;
            if (iteration_limit < GeometricLimit)
                iteration_limit = std::min(iteration_limit * 4, node_limit);
            else if (iteration_limit < ArithmeticStep)
                iteration_limit = std::min(iteration_limit * 2, node_limit);
            else
                iteration_limit += std::min(ArithmeticStep, node_limit - iteration_limit);
            limit_ = nodes_ + std::min(iteration_limit, remaining);
            result = attack(pos, records, paths, PathEncoding(pos.side_to_move()),
                            ProofDisproof(RootProofThreshold, RootDisproofThreshold), 0);
            ++root_iterations;
        }
        if (root_iteration.initial_nodes && stopped())
            result.status = DfpnStatus::Stopped;
        if (invalid_shared_move_) {
            if (result.status != DfpnStatus::Stopped) result.status = DfpnStatus::Unsupported;
            result.record.best_move = Move::none();
        }
        auto status = result.status == DfpnStatus::Complete
                         && !result.record.proof_disproof.is_final()
                          ? DfpnStatus::Threshold : result.status;
        // 境界の反証を含む可能性があるため、根の不詰を無制限の不詰として返さない。
        if (short_search_.depth_frontier_refutation && status == DfpnStatus::Complete
            && result.record.proof_disproof.is_checkmate_fail())
            status = DfpnStatus::DepthLimit;
        DfpnResult output{status, result.record, nodes_};
        output.path_allocation_failed = path_arena.allocation_failed();
        output.twin_allocation_failed = twin_arena.allocation_failed();
        output.path_collections = path_collections_;
        output.path_records_collected = path_records_collected_;
        output.record_collections = record_collections_;
        output.records_collected = records_collected_;
        output.peak_path_records = peak_path_records_;
        output.peak_position_records = peak_position_records_;
        output.root_iterations = root_iterations;
        output.short_search_nodes = short_search_nodes_;
        output.defense_children_cached = defense_children_cached_;
        output.defense_three_ply_calls = defense_three_ply_calls_;
        output.defense_three_ply_proven = defense_three_ply_proven_;
        output.defense_three_ply_capped = defense_three_ply_capped_;
        output.defense_three_ply_total_capped = defense_three_ply_total_capped_;
        output.partial_defense_nodes = partial_defense_nodes_;
        output.partial_defense_widened = partial_defense_widened_;
        output.partial_defense_empty = partial_defense_empty_;
        output.defense_loop_saves = defense_loop_saves_;
        output.dag_trace_attempts = dag_trace_attempts_;
        output.dag_trace_found = dag_trace_found_;
        output.dag_final_attempts = dag_final_attempts_;
        output.dag_final_found = dag_final_found_;
        output.dag_self_attempts = dag_self_attempts_;
        output.dag_self_found = dag_self_found_;
        output.blocking_oracle_attempts = blocking_oracle_attempts_;
        output.blocking_oracle_proven = blocking_oracle_proven_;
        output.blocking_oracle_nodes = blocking_oracle_nodes_;
        output.blocking_source_positions = blocking_source_positions_;
        output.oracle_direct_short_not_stored = oracle_direct_short_not_stored_;
        output.grandparent_oracle_attempts = grandparent_oracle_attempts_;
        output.grandparent_oracle_proven = grandparent_oracle_proven_;
        output.grandparent_oracle_nodes = grandparent_oracle_nodes_;
        output.grandparent_frames = grandparent_frames_;
        output.grandparent_frames_skipped = grandparent_frames_skipped_;
        output.grandparent_position_loads = grandparent_position_loads_;
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
        output.traced_defense_hint_promotions = traced_defense_hint_promotions_;
#endif
        // 本家と同様、根で確定したら先に他ワーカーを停止してから手順を復元する。
        // group_stopは同一の根を探索するワーカーだけで共有し、呼び出し元が初期化する。
        // 手順復元には外部停止stopを渡すため、この通知で自分の復元は中断されない。
        if (group_stop_ && status == DfpnStatus::Complete
            && (result.record.proof_disproof.is_final() || result.record.proof_disproof.is_loop_detection())) {
            bool expected = false;
            if (!group_stop_->compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
                // 既に別ワーカーが確定していれば、手順復元を重複させない。
                output.status = DfpnStatus::Stopped;
            }
        }
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
        // 並列探索の手順復元は全ワーカーの終了後。各ワーカーの専用表は
        // 勝敗にかかわらずここで参照を終えるので、区画ごと返却できる。
        if (group_stop_ && short_search_.skip_proof_reconstruction && !short_search_.proof_tree_require_shortest
            && path_storage && twin_storage)
            paths.retire_for_proof_reuse();
#endif
        if (output.status == DfpnStatus::Complete && result.record.proof_disproof.is_checkmate_success()
            && !(short_search_.skip_proof_reconstruction && !short_search_.proof_tree_require_shortest))
        {
            reconstruct(pos, records, output, node_limit, proof_tree_node_limit, path_arena, &paths);
        }
        return output;
    }

    // 全ワーカーの終了後、探索時の手順表を破棄した領域で勝者だけが復元する。
    // 進捗・停止フラグを引き継ぎ、他ワーカーの消費分を除いた上限で復元する。
    void reconstruct_shared(Position& pos, DfpnResult& output, std::uint64_t node_limit,
                            std::uint64_t proof_tree_node_limit, BoundedArena& arena) {
        static_assert(std::is_same_v<Records, SharedPositionRecordView>);
        SharedPositionRecordView records(*shared_records_, pos.side_to_move());
        if (short_search_.depth_scoped_records)
            records.set_depth_scope(pos, depth_limit_, short_search_.depth_frontier_refutation);
        reconstruct(pos, records, output, node_limit, proof_tree_node_limit, arena, nullptr);
    }

#if defined(GPS_DFPN_TRACE_COMPARE)
    std::uint64_t trace_hash() const { return trace_hash_; }
    std::uint64_t trace_calls() const { return trace_calls_; }
    std::uint64_t oracle_intermediate_proofs_stored() const { return oracle_intermediate_proofs_stored_; }
    void set_trace_log(std::uint64_t limit) { trace_log_limit_ = limit; }
#endif

   private:
#if defined(GPS_DFPN_TRACE_COMPARE)
    // 検証ビルド専用。攻受の局面、閾値、深さ、直前手の順序を比較する。
    // 64-bitハッシュなので、一致しても衝突の可能性は残る。
    void trace_call(const Position& pos, ProofDisproof threshold, int depth, Move incoming, bool defense) {
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
        if (trace_calls_ < trace_log_limit_) {
            std::cerr << "TRACE " << (defense ? 'D' : 'A') << ' ' << depth << ' '
                      << (incoming.is_ok() ? USIEngine::move(incoming) : "root") << '\n';
            std::cerr << "THRESH " << threshold.proof() << ' ' << threshold.disproof() << '\n';
        }
        const auto mix = [&](std::uint64_t v) { trace_hash_ = (trace_hash_ ^ v) * 1099511628211ULL; };
        mix(static_cast<u64>(pos.key()));
        mix(threshold.proof()); mix(threshold.disproof());
        mix(static_cast<unsigned>(depth)); mix(incoming.to_u32()); mix(defense);
        ++trace_calls_;
        osl_node_counters.context = trace_calls_;
        ++(defense ? osl_node_counters.defense : osl_node_counters.attack);
#endif
    }
    std::uint64_t trace_hash_ = 0, trace_calls_ = 0, oracle_intermediate_proofs_stored_ = 0;
    std::uint64_t trace_log_limit_ = 0;
#endif
    void add_nodes(std::uint64_t count) {
        nodes_ += count;
        if (progress_nodes_)
            progress_nodes_->store(nodes_, std::memory_order_relaxed);
        if (pv_progress_ && nodes_ - last_pv_nodes_ >= pv_progress_->interval())
        {
            pv_progress_->publish(active_line_);
            last_pv_nodes_ = nodes_;
        }
    }

    void reconstruct(Position& pos, Records& records, DfpnResult& output, std::uint64_t node_limit,
                     std::uint64_t proof_tree_node_limit, BoundedArena& path_arena, PathTable* paths) {
        const auto depth_limit = depth_limit_;
        const auto* stop = stop_;
        if (proof_tree_node_limit || short_search_.proof_tree_uses_search_budget)
        {
            const auto remaining = node_limit > nodes_ ? node_limit - nodes_ : 0;
            const auto proof_limit = proof_tree_node_limit ? proof_tree_node_limit : node_limit;
            const auto tree_limit = short_search_.proof_tree_uses_search_budget
                                  ? std::min(proof_limit, remaining) : proof_limit;
            const ProofTreeConfig proof_config{
              short_search_.shorten_proof_tree, short_search_.cache_proof_short_mate,
              short_search_.proof_tree_oracle_fallback, short_search_.proof_tree_five_ply_root,
              short_search_.proof_tree_seven_ply_root, short_search_.proof_tree_nine_ply_root,
              short_search_.proof_tree_eleven_ply_root, short_search_.proof_tree_require_shortest,
              short_search_.proof_tree_prefer_proof_move, short_search_.proof_tree_strict_twofold};
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
            if (short_search_.fixed_proof_graph && proof_config.strict_twofold
                && !proof_config.require_shortest_root && path_arena.capacity()
                && (!stop || !stop->load(std::memory_order_relaxed))) {
                // 手順表は探索終了後の復元では使わない。領域を返してグラフに再利用する。
                if (paths) paths->retire_for_proof_reuse();
                const auto make_proof = [&](auto alternate) {
                    return fixed_proof_with_fallback_study<Records, decltype(alternate)::value, true>(
                      pos, records, output.record, depth_limit, tree_limit, path_arena, stop, proof_config,
                      {short_search_.proof_tree_uses_search_budget ? progress_nodes_ : nullptr, nodes_},
                      short_search_.fixed_proof_graph_node_limit
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
                      , short_search_.fixed_proof_sink
#endif
                      );
                };
                auto proof = short_search_.fixed_proof_alternate_checks
                           ? make_proof(std::true_type{}) : make_proof(std::false_type{});
                output.line = std::move(proof.line);
                output.proof_tree_nodes = proof.nodes;
                output.fixed_proof_graph_nodes = proof.graph_nodes;
                output.fixed_proof_graph_status = proof.graph_status;
                output.fixed_proof_graph_attempted = proof.graph_attempted;
                output.fixed_proof_graph_fallback = proof.fallback_attempted;
                output.proof_tree_cache_hits = proof.cache_hits;
                output.proof_tree_descendant_orders = proof.descendant_orders;
                output.proof_tree_oracle_attempts = proof.oracle_attempts;
                output.proof_tree_oracle_moves = proof.oracle_moves;
            } else
#endif
            {
                BasicProofTreeTraversal<Records> traversal;
                output.line = traversal.run(pos, records, output.record, depth_limit, tree_limit, stop, proof_config);
                output.proof_tree_nodes = traversal.nodes_searched();
                output.proof_tree_cache_hits = traversal.short_mate_cache_hits();
                output.proof_tree_descendant_orders = traversal.descendant_proof_orders();
                output.proof_tree_oracle_attempts = traversal.oracle_attempts();
                output.proof_tree_oracle_moves = traversal.oracle_moves();
            }
            if (short_search_.proof_tree_uses_search_budget) {
                add_nodes(output.proof_tree_nodes);
                output.nodes = nodes_;
            }
        }
        else if (short_search_.proof_tree_require_shortest)
            output.line = {ProofLineStatus::MissingProof, {}};
        else
            output.line = reconstruct_proof_line(pos, records, output.record, depth_limit, stop);
    }

    struct Result { DfpnStatus status; Record record; };
    static bool valid_stored_move(const Position& pos, Color attacker, const Record& record) {
        const Move best = record.best_move;
        return best == Move::none() || GpsDfpn::valid_stored_move(pos, best, attacker);
    }
    // 自分の未保存の解決済み情報は、他ワーカーの未確定記録を読んでも失わない。
    // 統合項目は共有局面表の未確定記録のstoreと同じ。
    static void merge_restart_progress(Record& refreshed, const Record& local) {
        refreshed.min_pdp = std::min(refreshed.min_pdp, local.min_pdp);
        refreshed.pieces_candidate = max_pieces(refreshed.pieces_candidate, local.pieces_candidate);
        refreshed.solved.merge_from(local.solved);
        refreshed.dag_moves.merge_from(local.dag_moves);
        refreshed.false_branch |= local.false_branch;
        refreshed.need_full_width = std::max(refreshed.need_full_width, local.need_full_width);
    }
    // 単独探索では通知を受け取らないため、呼び出し側で結果の生成・破棄ごと省く。
    // 更新通知を受けたら該当局面まで戻り、局面表を再照会する。
    // 経路外の通知は深い局面ではその場で、浅い局面では根で捨てる。担当はスコープ終了時に解除される。
    std::optional<Result> poll_restart(const Position& pos, Records& records, const PathTable& paths, int depth,
                                       std::optional<ConcurrentPositionRecordTable::WorkingGuard>& working) {
        if constexpr (!std::is_same_v<Records, SharedPositionRecordView>) return std::nullopt;
        ASSERT_LV3(worker_id_ && restart_signals_);
        const auto signal = restart_signals_->restart_pending(*worker_id_);
        if (!signal) return std::nullopt;
        const int remaining = [&] {
            if constexpr (std::is_same_v<Records, SharedPositionRecordView>)
                return records.depth_scoped() ? records.storage_remaining(pos) : -1;
            else return -1;
        }();
        const PositionRestartSignals::RestartKey here{pos.board_key(), pos.hand_of(BLACK), paths.attack(), remaining};
        if (!(signal->key == here)) {
            // 保存時から通知を受け取る間に、対象局面から既に戻っていることがある。
            // 長手数では経路外の通知で根まで巻き戻さない。祖先へ戻る間の照会は
            // 同じ通知につき一度でよい。手数制限付きは残り手数も区別する。
            if (depth >= 128 && remaining == -1 && signal->sequence != checked_restart_) {
                const auto* target = paths.probe(signal->key.board, signal->key.black);
                if (!target || !target->visiting || signal->key.attacker != paths.attack()
                    || signal->key.remaining != -1) {
                    restart_signals_->clear_restart(*worker_id_, *signal);
                    return std::nullopt;
                }
                checked_restart_ = signal->sequence;
            }
            // 巻き戻し中は親が状態だけを見て再選択する。子の記録や拡張マスクは複製しない。
            if (depth > 0) return Result{DfpnStatus::Restart, {}};
            restart_signals_->clear_restart(*worker_id_, *signal);
            return std::nullopt;
        }
        if (!restart_signals_->clear_restart(*worker_id_, *signal)) return std::nullopt;
        Record found;
        if (!records.probe_exact(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE), found)
            || !valid_stored_move(pos, paths.attack(), found)) return std::nullopt;
        if (!found.proof_disproof.is_final()) return Result{DfpnStatus::Refresh, std::move(found)};
        // 読み出した直後に自分の担当を解除し、そのビットは親に伝えない。
        working.reset();
        found.working_threads &= ~(std::uint32_t(1) << *worker_id_);
        return Result{DfpnStatus::Complete, std::move(found)};
    }
    struct GrandparentFrame {
        const DefenseNode* node = nullptr;
        Move previous_check = Move::none();
        Move defense = Move::none();
        int depth = 0;
        std::uint32_t proof_limit = 0;
    };

    // nodeの子配列は再帰中も生存する。停止・上限など全ての戻り方で祖先を外す。
    class DagFrameVisit {
       public:
        template<typename Node>
        DagFrameVisit(std::vector<DagTraceFrame>& frames, bool enabled, const Position& pos,
                      Node& node, Move incoming) : frames_(enabled ? &frames : nullptr) {
            if (!frames_)
                return;
            frames_->push_back({pos.board_key(), pos.hand_of(BLACK), incoming, &node.record,
                                DagMoveView::from_children(node.children)});
        }
        ~DagFrameVisit() { if (frames_) frames_->pop_back(); }
        DagFrameVisit(const DagFrameVisit&) = delete;
        DagFrameVisit& operator=(const DagFrameVisit&) = delete;
       private:
        std::vector<DagTraceFrame>* frames_;
    };

    // 合流元の追跡が無効なら、呼び出し側で追跡関数への引数の準備も省く。
    template<typename Node>
    DfpnStatus trace_dag_children(Position& pos, Node& node, const Records& records,
                                          std::optional<std::size_t> only_child = std::nullopt) {
        ASSERT_LV3(short_search_.osl_dag_tracing);
        constexpr std::uint32_t InitialDagThreshold = 256;
        const std::size_t first = only_child ? *only_child : 0;
        const std::size_t end = only_child ? first + 1 : node.children.size();
        assert(end <= node.children.size());
        for (std::size_t i = first; i < end; ++i)
        {
#if defined(GPS_DFPN_TRACE_COMPARE)
            // 本家は循環の子で戻るため、その子の合流追跡を行わない。
            // 終了を遅延させる比較経路でも、循環より前だけを追跡する。
            if constexpr (std::is_same_v<Node, DefenseNode>)
                if (node.deferred_loop && i >= *node.deferred_loop)
                    break;
#endif
            auto&& child = node.children[i];
            auto value = child.state.record.proof_disproof;
            if constexpr (std::is_same_v<Node, AttackNode>)
                if (child.state.before_loop)
                    value = *child.state.before_loop;
            if (child.skipped || node.record.solved.test(i) || value.is_final()
                || child.state.record.node_count == 0 || !child.state.record.last_move.is_ok()
                || same_dag_predecessor(child.state.record.last_move, child.state.record.last_captured,
                                        child.move, pos.piece_on(child.move.to_sq()))
                || std::max(value.proof(), value.disproof()) < InitialDagThreshold)
                continue;
            if (stopped())
                return DfpnStatus::Stopped;
            ++dag_trace_attempts_;
            // 手数制限付き表と合流追跡の併用はsearch()入口で拒否している。
            // そのため追跡中の表照会は現在のPositionに依存しない。
            // 本家と同じく、盤面を進めず子のキーから合流元を調べる。
            // 子キーが構成できない場合は、従来どおり実着手して調べる。
            const auto key = child_key_without_move(pos, child.move);
            DagTraceStatus result;
            if (key)
                result = trace_dag_source(key->board, child.state.record.stands, key->turn,
                                          child.state.record, records, dag_frames_, 0,
                                          std::min<std::size_t>(1600, depth_limit_));
            else
            {
                pos.do_move(child.move);
                result = trace_dag_source(pos.board_key(), child.state.record.stands, pos.side_to_move(),
                                          child.state.record, records, dag_frames_, 0,
                                          std::min<std::size_t>(1600, depth_limit_));
                pos.undo_move(child.move);
            }
            if (result == DagTraceStatus::Found)
                ++dag_trace_found_;
            else if (result == DagTraceStatus::InvalidFrame)
                return DfpnStatus::Unsupported;
        }
        return DfpnStatus::Complete;
    }

    // 閾値またはノード上限で戻る前に、選択中の子の以前の経路を調べる。
    template<typename Node>
    DfpnStatus trace_dag_final_child(Position& pos, Node& node, std::size_t index, Records& records) {
        ASSERT_LV3(short_search_.osl_dag_tracing);
        constexpr std::uint32_t FinalDagThreshold = 64;
        auto&& child = node.children[index];
        const auto value = child.state.record.proof_disproof;
        if (child.skipped || node.record.solved.test(index) || value.is_final()
            || !child.state.record.last_move.is_ok()
            || same_dag_predecessor(child.state.record.last_move, child.state.record.last_captured,
                                    child.move, pos.piece_on(child.move.to_sq()))
            || std::max(value.proof(), value.disproof()) < FinalDagThreshold)
            return DfpnStatus::Complete;
        if (stopped())
            return DfpnStatus::Stopped;
        // 本家比較で子の記録全体を保存するときは実局面が必要。
        bool needs_position = false;
#if defined(GPS_DFPN_TRACE_COMPARE)
        needs_position = short_search_.osl_fixed_depth_estimate;
#endif
        const Piece captured = pos.piece_on(child.move.to_sq());
        std::optional<PredecessorKey> key;
        if (!needs_position)
            key = child_key_without_move(pos, child.move);
        if (!key)
            pos.do_move(child.move);
        ++dag_final_attempts_;
        const auto& board = key ? key->board : pos.board_key();
        const Hand black = key ? key->stands[BLACK] : pos.hand_of(BLACK);
        const Color turn = key ? key->turn : pos.side_to_move();
        const auto result = trace_dag_source(board, child.state.record.stands, turn,
                                             child.state.record, records, dag_frames_, 0,
                                             std::min<std::size_t>(1600, depth_limit_));
        if (result == DagTraceStatus::Found)
            ++dag_final_found_;
        if (result != DagTraceStatus::InvalidFrame)
        {
            child.state.record.set_last_move(child.move, captured);
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (short_search_.osl_fixed_depth_estimate)
            {
                // 本家は選択時に保持していた子の記録全体を再保存する。
                // 探索中に同じ局面が更新されていても、その時点の値に戻る。
                if (!store_record(pos, records, child.state.record))
                {
                    pos.undo_move(child.move);
                    return DfpnStatus::TableLimit;
                }
            }
            else
#endif
                records.update_predecessor(board, black, child.move, captured, child.state.record.dag_terminal);
        }
        if (!key)
            pos.undo_move(child.move);
        return result == DagTraceStatus::InvalidFrame ? DfpnStatus::Unsupported
                                                       : DfpnStatus::Complete;
    }

    // 同じ攻方局面を別の手から再訪した場合、現在の経路を一手前からたどる。
    DfpnStatus trace_dag_final_self(Position& pos, Record& record, Move previous_move, Piece previous_capture,
                                             Move incoming_move, const Records& records) {
        ASSERT_LV3(short_search_.osl_dag_tracing);
        if (!previous_move.is_ok()
            || same_dag_predecessor(previous_move, previous_capture, incoming_move, record.last_captured)
            || record.proof_disproof.is_final()
            || std::max(record.proof_disproof.proof(), record.proof_disproof.disproof()) < 64)
            return DfpnStatus::Complete;
        if (stopped())
            return DfpnStatus::Stopped;
        ++dag_self_attempts_;
        const auto result = trace_dag_source(pos.board_key(), record.stands, pos.side_to_move(), record,
                                             records, dag_frames_, 1, std::min<std::size_t>(1600, depth_limit_));
        if (result == DagTraceStatus::Found)
            ++dag_self_found_;
        return result == DagTraceStatus::InvalidFrame ? DfpnStatus::Unsupported
                                                       : DfpnStatus::Complete;
    }

    bool stopped() const {
        return (stop_ && stop_->load(std::memory_order_relaxed))
            || (group_stop_ && group_stop_->load(std::memory_order_relaxed));
    }

    void maybe_collect_paths(PathTable& paths, bool force = false) {
        if (!collection_.trigger || (force && last_collection_check_ == nodes_)
            || (!force && (paths.size() <= collection_.trigger
                           || nodes_ - last_collection_check_ < collection_.interval)))
            return;
        last_collection_check_ = nodes_;
        ++path_collections_;
        path_records_collected_ += paths.collect();
    }

    void maybe_collect_records(Records& records, bool force = false) {
        if (!record_collection_.trigger || (force && last_record_collection_check_ == nodes_)
            || (!force && (records.size() <= record_collection_.trigger
                           || nodes_ - last_record_collection_check_ < record_collection_.interval)))
            return;
        last_record_collection_check_ = nodes_;
        ++record_collections_;
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>)
            records_collected_ += records.collect_if_due(record_collection_.node_threshold, record_collection_.trigger, force);
        else
            records_collected_ += records.collect(record_collection_.node_threshold);
    }

    // 部分GC後の空きは他ワーカーも使う。再試行に失敗した場合に限り、
    // 最後に一度だけ全区画を対象に回収してから登録をやり直す。
    template<typename Retry>
    bool retry_after_collection(Records& records, Retry retry) {
        maybe_collect_records(records, true);
        if (retry()) return true;
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
            if (worker_id_ && record_collection_.trigger) {
                ++record_collections_;
                records_collected_ += shared_records_->collect_if_due(
                  record_collection_.node_threshold, record_collection_.trigger, true, true);
                return retry();
            }
        }
        return false;
    }

    void note_position_records(const Records& records) {
        if (short_search_.track_position_peak)
            peak_position_records_ = std::max(peak_position_records_, records.size());
    }

    static std::optional<ProofDisproof> make_value(std::uint64_t proof, std::uint64_t disproof) {
        if (proof >= ProofDisproof::PROOF_MAX || disproof >= ProofDisproof::DISPROOF_MAX
            || !(proof || disproof)
            || ((proof == 0) == (disproof < ProofDisproof::DISPROOF_LIMIT))
            || ((disproof == 0) == (proof < ProofDisproof::PROOF_LIMIT)))
            return std::nullopt;
        return ProofDisproof(static_cast<std::uint32_t>(proof), static_cast<std::uint32_t>(disproof));
    }

    Result loop_result(NodeVisit& visit, PathTable& paths, const PathEncoding& path, Record record) {
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
        ++loop_events_;
#endif
        if (visit.status() != NodeVisitStatus::AlreadyVisiting)
        {
            if (!visit.has_room_for_loop(path, table_limits_.path_twins_per_record))
                return {DfpnStatus::TableLimit, record};
            if (!visit.has_room_for_loop(path, 0, table_limits_.path_twins))
                maybe_collect_paths(paths, true);
            if (!visit.has_room_for_loop(path, 0, table_limits_.path_twins))
                return {DfpnStatus::TableLimit, record};
            bool memory_exhausted = false;
            if (!visit.remember_loop(path, record, &memory_exhausted))
            {
                if (!memory_exhausted)
                    return {DfpnStatus::Unsupported, record};
                maybe_collect_paths(paths, true);
                if (!visit.remember_loop(path, record, &memory_exhausted))
                    return {memory_exhausted ? DfpnStatus::TableLimit : DfpnStatus::Unsupported,
                            record};
            }
        }
        record.proof_disproof = ProofDisproof::loop_detection();
        return {DfpnStatus::Complete, record};
    }

    static bool contains_path(const PathRecord& record, const PathEncoding& path) {
        return record.twins.contains(path);
    }

    bool can_store_record(const Position& pos, Records& records, const Record& record) {
        // 既存の記録なら上限に達していても更新できる。優越判定ではなく完全一致を使う。
        const auto needs_space = [&] {
            return table_limits_.position_records && records.size() >= table_limits_.position_records
                && !record.proof_disproof.is_loop_detection()
                && !records.contains(pos.board_key(), record.stands[BLACK]);
        };
        if (needs_space())
            maybe_collect_records(records, true);
        return !needs_space();
    }

    bool store_record(const Position& pos, Records& records, const Record& record) {
        // 手順依存の循環は局面表に保存しない。
        if (record.proof_disproof.is_loop_detection())
            return true;
        if (!can_store_record(pos, records, record))
            return false;
        bool stored = records.store(pos.board_key(), record);
        if (!stored)
        {
            stored = retry_after_collection(records, [&] { return records.store(pos.board_key(), record); });
        }
        note_position_records(records);
        return stored;
    }

    bool begin_work(const Position& pos, Records& records, const PathTable& paths,
                    std::optional<ConcurrentPositionRecordTable::WorkingGuard>& working, const Record& initial,
                    int depth) {
        if (!worker_id_ || !shared_records_ || !can_store_record(pos, records, initial)) return false;
        const auto enter = [&] {
            if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
                if (records.depth_scoped()) {
                    const int remaining = records.storage_remaining(pos);
                    if (remaining < 0) return false;
                    working.emplace(*shared_records_, pos.board_key(), remaining, paths.attack(), pos.hand_of(BLACK),
                                    pos.hand_of(WHITE), *worker_id_, &initial, depth);
                } else
                    working.emplace(*shared_records_, pos.board_key(), paths.attack(), pos.hand_of(BLACK),
                                    pos.hand_of(WHITE), *worker_id_, &initial, depth);
            }
            return working->active();
        };
        if (!enter()) {
            working.reset();
            if (!retry_after_collection(records, enter)) return false;
        }
        note_position_records(records);
        return true;
    }

#if defined(GPS_DFPN_TRACE_COMPARE)
    struct OracleStoreContext {
        BasicDfpnSolver* solver;
        Records* records;
        bool failed = false;
    };

    static void trace_oracle_unresolved(void* opaque, const Position& pos, const Record& prior,
                                        const std::vector<OracleDagVisit>& visits) {
        auto& context = *static_cast<OracleStoreContext*>(opaque);
        Record terminal = prior;
        (void) trace_oracle_dag_source(pos, terminal, *context.records, context.solver->dag_frames_, visits,
                                       std::min<std::size_t>(1600, context.solver->depth_limit_));
    }

    static void store_oracle_proof(void* opaque, const Position& pos, const Record& proof,
                                   int max_plies, std::uint64_t nodes) {
        auto& context = *static_cast<OracleStoreContext*>(opaque);
        if (context.failed || max_plies <= 0)
            return;
        Record previous(pos.hand_of(BLACK), pos.hand_of(WHITE));
        const bool exists = context.records->probe_exact(pos.board_key(), pos.hand_of(BLACK),
                                                          pos.hand_of(WHITE), previous);
        // 本家・共有表と同様、既存の確定記録を後の値で上書きしない。
        if (exists && previous.proof_disproof.is_final())
            return;
        Record stored = exists ? previous : proof;
        stored.proof_disproof = proof.proof_disproof;
        stored.best_move = proof.best_move;
        stored.pieces = proof.pieces;
        stored.pieces_type = proof.pieces_type;
        stored.last_move = proof.last_move;
        stored.last_captured = proof.last_captured;
        stored.node_count = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          (exists ? std::uint64_t(previous.node_count) : 0) + nodes,
          std::numeric_limits<std::uint32_t>::max()));
        context.failed = !context.solver->store_record(pos, *context.records, stored);
        if (!context.failed)
            ++context.solver->oracle_intermediate_proofs_stored_;
    }
#endif

    bool save_record(const Position& pos, Records& records, NodeVisit& visit,
                     Record& record, std::uint64_t start, bool clear_mate_path = false,
                     ConcurrentPositionRecordTable::WorkingGuard* working = nullptr,
                     bool notify_unresolved = false) {
        const auto total = std::uint64_t(record.node_count) + (nodes_ - start);
        record.node_count = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(total, std::numeric_limits<std::uint32_t>::max()));
        if (working && !record.proof_disproof.is_loop_detection()) {
            if (!can_store_record(pos, records, record)) return false;
            if (!working->store_and_leave(record)) {
                if (!retry_after_collection(records, [&] { return working->store_and_leave(record); })) return false;
            }
            // 自分がこの局面で読んだ生成手と完全一致する場合だけ再検査を省く。
            // 他ワーカーの確定手など別の手が返った場合は通常の局面表照会と同じ検証が必要。
            if (working->played_move_matches(record.best_move)) {
                ASSERT_LV5(valid_stored_move(pos, working->attacker(), record));
            } else if (!valid_stored_move(pos, working->attacker(), record)) {
                invalid_shared_move_ = true;
                return false;
            }
            // 本家は確定時と、ノード上限で未確定値を返すときに通知する。
            if ((record.proof_disproof.is_final() || notify_unresolved) && record.working_threads && restart_signals_)
                restart_signals_->notify_restart({pos.board_key(), pos.hand_of(BLACK), working->attacker(),
                                                  working->remaining()},
                                                 working->depth(), record.working_threads);
            note_position_records(records);
        } else if (!store_record(pos, records, record))
            return false;
        // OSLでは攻方が詰みの子を見つけた際、手順記録の探索量を消去する。
        visit.set_node_count(clear_mate_path && record.proof_disproof.is_checkmate_success()
                               ? 0 : record.node_count);
        return true;
    }

    bool save_attack_node(const Position& pos, Records& records, NodeVisit& visit,
                          AttackNode& node, std::uint64_t start, bool clear_mate_path = false,
                          ConcurrentPositionRecordTable::WorkingGuard* working = nullptr,
                          bool notify_unresolved = false) {
        if (!node.move_order) {
            if (!save_record(pos, records, visit, node.record, start, clear_mate_path, working, notify_unresolved))
                return false;
            if (short_search_.shared_hints && node.record.best_move.is_ok())
                short_search_.shared_hints->store(pos.key(), pos.side_to_move(), node.record.best_move);
            return true;
        }
        auto stored = node.record_for_table();
        if (!stored || !save_record(pos, records, visit, *stored, start, clear_mate_path, working, notify_unresolved))
            return false;
        if (working) {
            if (!node.move_order->to_ordered(*stored)) return false;
            node.record = std::move(*stored);
        } else node.record.node_count = stored->node_count;
        if (short_search_.shared_hints && node.record.best_move.is_ok())
            short_search_.shared_hints->store(pos.key(), pos.side_to_move(), node.record.best_move);
        return true;
    }

    bool save_defense_node(const Position& pos, Records& records, NodeVisit& visit,
                           DefenseNode& node, std::uint64_t start,
                           ConcurrentPositionRecordTable::WorkingGuard* working = nullptr,
                           bool notify_unresolved = false) {
        if (!node.move_order && !node.move_subset) {
            if (!save_record(pos, records, visit, node.record, start, false, working, notify_unresolved))
                return false;
            // 経路依存の結果でも候補手としては共有できる。利用先で合法応手を確認する。
            if (short_search_.shared_hints && node.record.best_move.is_ok())
                short_search_.shared_hints->store(pos.key(), ~pos.side_to_move(), node.record.best_move);
            return true;
        }
        auto stored = node.record_for_table();
        if (!stored || !save_record(pos, records, visit, *stored, start, false, working, notify_unresolved))
            return false;
        if (working && node.move_subset) {
            auto selected = node.move_subset->select(*stored);
            if (!selected) return false;
            node.canonical_record = std::move(*stored);
            node.record = std::move(*selected);
        } else if (working) {
            if (!node.move_order->to_ordered(*stored)) return false;
            node.record = std::move(*stored);
        } else node.record.node_count = stored->node_count;
        if (short_search_.shared_hints && node.record.best_move.is_ok())
            short_search_.shared_hints->store(pos.key(), ~pos.side_to_move(), node.record.best_move);
        return true;
    }

    // 証明済みの合駒から同じ升の未確定応手を検証する。
    // オラクルの失敗・個別上限は通常探索に戻し、証明済みの子だけを集約する。
    DfpnStatus simulate_blocking(Position& pos, DefenseNode& node, std::size_t source_index,
                                          Records& records, PathTable& paths, int depth, ProofDisproof threshold) {
        const Move source = node.children[source_index].move;
        if (!short_search_.blocking_oracle_node_limit || !source.is_drop())
            return DfpnStatus::Complete;
        // この呼び出し中は親局面と証明元の合駒が固定される。
        std::unique_ptr<Position> source_cache;
        for (std::size_t i = 0; i < node.children.size(); ++i)
        {
            auto&& child = node.children[i];
            if (i == source_index || child.skipped || node.record.solved.test(i)
                || child.state.record.proof_disproof.is_final() || child.move.to_sq() != source.to_sq())
                continue;
            if (stopped())
                return DfpnStatus::Stopped;
            if (nodes_ >= limit_)
                return DfpnStatus::NodeLimit;
            const auto allowance = std::min(short_search_.blocking_oracle_node_limit, limit_ - nodes_);
            ++blocking_oracle_attempts_;
            // 本家のA3事前探索が有効なとき、証明元がない場合の１手探索は行わない。
            OracleVerifierConfig oracle_config{!short_search_.oracle_osl_attack_three_ply_precheck,
                                               &paths, {progress_nodes_, nodes_}};
            oracle_config.three_ply_fallback = short_search_.oracle_three_ply_fallback;
            oracle_config.osl_immediate_order = short_search_.oracle_osl_immediate_order;
            oracle_config.osl_immediate_filter = short_search_.osl_immediate_filter;
            oracle_config.reuse_defense_proof = short_search_.oracle_reuse_defense_proof;
            oracle_config.verify_unmatched_defense = short_search_.oracle_verify_unmatched_defense;
            oracle_config.osl_defense_one_ply = short_search_.oracle_osl_defense_one_ply;
            oracle_config.osl_attack_three_ply_precheck = short_search_.oracle_osl_attack_three_ply_precheck;
            oracle_config.osl_continue_after_unresolved = short_search_.oracle_osl_continue_after_unresolved;
            oracle_config.osl_traceable_drops = short_search_.oracle_osl_traceable_drops;
#if defined(GPS_DFPN_TRACE_COMPARE)
            OracleStoreContext proofStore{this, &records};
            if (short_search_.oracle_store_intermediate)
            {
                oracle_config.proven_context = &proofStore;
                oracle_config.on_proven = &store_oracle_proof;
            }
            if (short_search_.osl_dag_tracing)
            {
                oracle_config.osl_dag_context = &proofStore;
                oracle_config.osl_dag_unresolved = &trace_oracle_unresolved;
            }
            oracle_config.osl_reuse_unbounded_defense = short_search_.oracle_reuse_unbounded_defense;
            oracle_config.osl_reuse_unbounded_attack = short_search_.oracle_reuse_unbounded_attack;
            oracle_config.osl_reuse_unbounded_attack_entry = short_search_.oracle_reuse_unbounded_attack;
            oracle_config.osl_native_path_visits = short_search_.osl_fixed_depth_estimate
                                                   && short_search_.oracle_record_paths;
            oracle_config.osl_follow_pawn_foul = short_search_.osl_fixed_depth_estimate;
            oracle_config.osl_unique_alternate_ray = short_search_.osl_fixed_depth_estimate;
            oracle_config.osl_reuse_solved = short_search_.oracle_reuse_solved;
            oracle_config.osl_canonical_move_order = short_search_.osl_move_order;
            oracle_config.osl_proof_budget = short_search_.oracle_proof_budget;
            oracle_config.osl_proof_limit = threshold.proof();
            oracle_config.osl_synthetic_oracle = short_search_.oracle_synthetic_keys;
            oracle_config.osl_escape_order = short_search_.oracle_osl_escape_order;
            oracle_config.osl_move_history = &move_history_;
            oracle_config.osl_piece_numbers = short_search_.osl_fixed_depth_estimate && piece_numbers_
                                            ? &*piece_numbers_ : nullptr;
#endif
            if (short_search_.oracle_record_paths)
            {
                const auto* parentPath = paths.probe(pos.board_key(), pos.hand_of(BLACK));
                if (!parentPath || parentPath->distance >= PathRecord::MaxDistance - 1)
                    return DfpnStatus::Unsupported;
                oracle_config.visit_paths = &paths;
                oracle_config.max_path_records = table_limits_.path_records;
                oracle_config.initial_distance = parentPath->distance + 1;
            }
            const bool sourceWasReady = bool(source_cache);
            auto proof = verify_blocking_oracle(pos, source, child.move, records, allowance,
                                                depth_limit_ - depth - 1, StopToken{stop_, group_stop_}, oracle_config, &source_cache);
            if (!sourceWasReady && source_cache) ++blocking_source_positions_;
            peak_path_records_ = std::max(peak_path_records_, paths.size());
            add_nodes(proof.nodes);
            blocking_oracle_nodes_ += proof.nodes;
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (proofStore.failed)
                return DfpnStatus::TableLimit;
#endif
            if (proof.status == OracleVerifyStatus::Stopped)
                return DfpnStatus::Stopped;
            if (short_search_.osl_fixed_depth_estimate && proof.status == OracleVerifyStatus::Incomplete
                && proof.nodes)
            {
                // 本家のシミュレーションは未確定でも対象局面の表記録を返す。
                // 検証器のIncompleteのRecordは初期値の場合があるので、直接採用せず
                // 同じ対象局面を参照し、確定値ではない探索優先度だけを反映する。
                pos.do_move(child.move);
                const auto target = records.probe(pos);
                // 合駒シミュレーションが未確定でも、訪問済みの経路は後の
                // 合駒集計と循環判定で使う。経路記録を有効にした設定のみ。
                if (short_search_.oracle_record_paths)
                    child.state.path = paths.probe(pos.board_key(), pos.hand_of(BLACK));
                // 本家は証明元の手を進めた後に未確定で戻った場合だけ
                // 直前手を更新する。途中で諦めた場合は表の記録を保持する。
                if (short_search_.oracle_record_paths && !target.proof_disproof.is_final())
                {
                    const Record& predecessor = proof.record.last_move.is_ok() ? proof.record : target;
                    child.state.record.set_last_move(predecessor.last_move, predecessor.last_captured);
                }
                pos.undo_move(child.move);
                if (!target.proof_disproof.is_final())
                    child.state.record.proof_disproof = target.proof_disproof;
            }
            if (proof.status == OracleVerifyStatus::Proven)
            {
                proof.record.node_count = static_cast<std::uint32_t>(
                  std::min<std::uint64_t>(std::max<std::uint64_t>(proof.nodes, 1),
                                          std::numeric_limits<std::uint32_t>::max()));
                pos.do_move(child.move);
                proof.record.set_last_move(child.move, pos.captured_piece());
                const bool skipStore = short_search_.oracle_osl_skip_store_short_proof && proof.direct_short_proof;
                if (skipStore) ++oracle_direct_short_not_stored_;
                const bool stored = skipStore || store_record(pos, records, proof.record);
                pos.undo_move(child.move);
                if (!stored)
                    return DfpnStatus::TableLimit;
                if (update_defense_child(pos, node, i, proof.record, child.state.path)
                    != ChildUpdateStatus::Continue)
                    return DfpnStatus::Unsupported;
                ++blocking_oracle_proven_;
            }
            if (nodes_ >= limit_)
                return DfpnStatus::NodeLimit;
        }
        return DfpnStatus::Complete;
    }

    DfpnStatus simulate_grandparent(Position& pos, DefenseNode& node, Move incoming_check,
                                             const GrandparentFrame* frame, Records& records,
                                             PathTable& paths, int depth,
                                             std::unique_ptr<Position>& grandparent,
                                             std::optional<std::size_t> only_child = std::nullopt) {
        if (!frame || !frame->node || depth != frame->depth + 2
            || depth >= depth_limit_
            || !well_formed_oracle_move(incoming_check) || incoming_check.is_drop()
            || frame->previous_check.to_sq() != incoming_check.from_sq()
            || frame->defense.to_sq() != incoming_check.to_sq())
            return DfpnStatus::Complete;
        const std::size_t first = only_child ? *only_child : 0;
        const std::size_t end = only_child ? first + 1 : node.children.size();
        assert(end <= node.children.size());
        for (std::size_t i = first; i < end; ++i)
        {
            auto&& child = node.children[i];
            if (child.skipped || node.record.solved.test(i)
                || child.state.record.proof_disproof != ProofDisproof::unknown())
                continue;
            bool source_proven = false;
            for (std::size_t j = 0; j < frame->node->children.size(); ++j)
            {
                const auto& ancestor_child = frame->node->children[j];
                if (ancestor_child.move == child.move
                    && (frame->node->record.solved.test(j)
                        || ancestor_child.state.record.proof_disproof.is_checkmate_success()))
                {
                    if (!grandparent)
                    {
                        // 必要になったときだけ直前２手を戻して祖父局面を復元する。
                        grandparent.reset(new Position);
                        if (!restore_grandparent_from_history(*grandparent, pos, frame->defense, incoming_check))
                            return DfpnStatus::Unsupported;
                        ++grandparent_position_loads_;
                    }
                    if (!same_grandparent_capture(pos, *grandparent, child.move))
                        continue;
                    source_proven = true;
                    break;
                }
            }
            if (!source_proven)
                continue;
            if (stopped())
                return DfpnStatus::Stopped;
            if (nodes_ >= limit_)
                return DfpnStatus::NodeLimit;
            const auto allowance = std::min(short_search_.grandparent_oracle_node_limit, limit_ - nodes_);
            ++grandparent_oracle_attempts_;
            // 本家のA3事前探索が有効なとき、証明元がない場合の１手探索は行わない。
            OracleVerifierConfig oracle_config{!short_search_.oracle_osl_attack_three_ply_precheck,
                                               &paths, {progress_nodes_, nodes_}};
            oracle_config.three_ply_fallback = short_search_.oracle_three_ply_fallback;
            oracle_config.osl_immediate_order = short_search_.oracle_osl_immediate_order;
            oracle_config.osl_immediate_filter = short_search_.osl_immediate_filter;
            oracle_config.reuse_defense_proof = short_search_.oracle_reuse_defense_proof;
            oracle_config.verify_unmatched_defense = short_search_.oracle_verify_unmatched_defense;
            oracle_config.osl_defense_one_ply = short_search_.oracle_osl_defense_one_ply;
            oracle_config.osl_attack_three_ply_precheck = short_search_.oracle_osl_attack_three_ply_precheck;
            oracle_config.osl_continue_after_unresolved = short_search_.oracle_osl_continue_after_unresolved;
            oracle_config.osl_traceable_drops = short_search_.oracle_osl_traceable_drops;
#if defined(GPS_DFPN_TRACE_COMPARE)
            OracleStoreContext proofStore{this, &records};
            if (short_search_.oracle_store_intermediate)
            {
                oracle_config.proven_context = &proofStore;
                oracle_config.on_proven = &store_oracle_proof;
            }
            oracle_config.osl_reuse_unbounded_defense = short_search_.oracle_reuse_unbounded_defense;
            oracle_config.osl_reuse_unbounded_attack = short_search_.oracle_reuse_unbounded_attack;
            oracle_config.osl_reuse_unbounded_attack_entry = short_search_.oracle_reuse_unbounded_attack;
            oracle_config.osl_native_path_visits = short_search_.osl_fixed_depth_estimate
                                                   && short_search_.oracle_record_paths;
            oracle_config.osl_follow_pawn_foul = short_search_.osl_fixed_depth_estimate;
            oracle_config.osl_unique_alternate_ray = short_search_.osl_fixed_depth_estimate;
            oracle_config.osl_reuse_solved = short_search_.oracle_reuse_solved;
            oracle_config.osl_canonical_move_order = short_search_.osl_move_order;
            oracle_config.osl_proof_budget = short_search_.oracle_proof_budget;
            oracle_config.osl_proof_limit = frame->proof_limit;
            oracle_config.osl_synthetic_oracle = short_search_.oracle_synthetic_keys;
            oracle_config.osl_escape_order = short_search_.oracle_osl_escape_order;
            oracle_config.osl_move_history = &move_history_;
            oracle_config.osl_piece_numbers = short_search_.osl_fixed_depth_estimate && piece_numbers_
                                            ? &*piece_numbers_ : nullptr;
#endif
            if (short_search_.oracle_record_paths)
            {
                const auto* parentPath = paths.probe(pos.board_key(), pos.hand_of(BLACK));
                if (!parentPath || parentPath->distance >= PathRecord::MaxDistance - 1)
                    return DfpnStatus::Unsupported;
                oracle_config.visit_paths = &paths;
                oracle_config.max_path_records = table_limits_.path_records;
                oracle_config.initial_distance = parentPath->distance + 1;
            }
            auto proof = verify_grandparent_oracle(pos, *grandparent, frame->previous_check,
                                                    frame->defense, incoming_check, child.move, records,
                                                    allowance, depth_limit_ - depth - 1, StopToken{stop_, group_stop_}, oracle_config);
            peak_path_records_ = std::max(peak_path_records_, paths.size());
            add_nodes(proof.nodes);
            grandparent_oracle_nodes_ += proof.nodes;
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (proofStore.failed)
                return DfpnStatus::TableLimit;
#endif
            if (proof.status == OracleVerifyStatus::Stopped)
                return DfpnStatus::Stopped;
#if defined(GPS_DFPN_TRACE_COMPARE)
            // 本家は祖父局面の証明を再利用できなかった場合にも、オラクルが
            // 作成した子の手順表を後続の合駒集約で参照する。
            if (short_search_.osl_fixed_depth_estimate && short_search_.oracle_record_paths)
            {
                pos.do_move(child.move);
                child.state.path = paths.probe(pos.board_key(), pos.hand_of(BLACK));
                pos.undo_move(child.move);
            }
#endif
            if (proof.status == OracleVerifyStatus::Proven)
            {
                proof.record.node_count = static_cast<std::uint32_t>(
                  std::min<std::uint64_t>(std::max<std::uint64_t>(proof.nodes, 1),
                                          std::numeric_limits<std::uint32_t>::max()));
                pos.do_move(child.move);
                proof.record.set_last_move(child.move, pos.captured_piece());
                const bool skipStore = short_search_.oracle_osl_skip_store_short_proof && proof.direct_short_proof;
                if (skipStore) ++oracle_direct_short_not_stored_;
                const bool stored = skipStore || store_record(pos, records, proof.record);
                pos.undo_move(child.move);
                if (!stored)
                    return DfpnStatus::TableLimit;
                if (update_defense_child(pos, node, i, proof.record, child.state.path)
                    != ChildUpdateStatus::Continue)
                    return DfpnStatus::Unsupported;
                ++grandparent_oracle_proven_;
            }
            if (nodes_ >= limit_)
                return DfpnStatus::NodeLimit;
        }
        return DfpnStatus::Complete;
    }

    Result attack(Position& pos, Records& records, PathTable& paths, const PathEncoding& path,
                  ProofDisproof threshold, int depth, const GrandparentFrame* grandparent = nullptr,
                  Move incoming_move = Move::none(), int path_distance = 0,
                  const PathRecord** parent_path_out = nullptr) {
        if (parent_path_out) *parent_path_out = nullptr;
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (stopped())
            return {DfpnStatus::Stopped, empty};
        if (nodes_ >= limit_)
            return {DfpnStatus::NodeLimit, empty};
        if (depth > depth_limit_)
            return {DfpnStatus::DepthLimit, empty};
        if (short_search_.depth_frontier_refutation && depth == depth_limit_) {
            add_nodes(1);
            empty.set_disproof_pieces(HAND_ZERO);
            empty.proof_disproof = ProofDisproof::no_checkmate();
            return {DfpnStatus::Complete, empty};
        }
        const auto start = nodes_;
        add_nodes(1);
        maybe_collect_paths(paths);
        maybe_collect_records(records);
        const auto needs_path_space = [&] {
            return table_limits_.path_records && paths.size() >= table_limits_.path_records
                && !paths.probe(pos.board_key(), pos.hand_of(BLACK));
        };
        if (needs_path_space())
            maybe_collect_paths(paths, true);
        if (needs_path_space())
            return {DfpnStatus::TableLimit, empty};
        std::optional<NodeVisit> visit_holder;
        visit_holder.emplace(paths, pos.board_key(), pos.hand_of(BLACK), path_distance);
        if (visit_holder->status() == NodeVisitStatus::AllocationFailed)
        {
            visit_holder.reset();
            maybe_collect_paths(paths, true);
            visit_holder.emplace(paths, pos.board_key(), pos.hand_of(BLACK), path_distance);
            if (visit_holder->status() == NodeVisitStatus::AllocationFailed)
                return {DfpnStatus::TableLimit, empty};
        }
        NodeVisit& visit = *visit_holder;
        // 訪問中はGCがこの記録を保持する。復帰直後から親が受け取るまで
        // 同じPathTableでGCやclearは行われない。
        if (parent_path_out) *parent_path_out = &visit.path_record();
        peak_path_records_ = std::max(peak_path_records_, paths.size());
        if (visit.status() != NodeVisitStatus::Ready || contains_path(visit.path_record(), path))
            return loop_result(visit, paths, path, empty);
#if defined(GPS_DFPN_TRACE_COMPARE)
        trace_call(pos, threshold, depth, incoming_move, false);
#endif
#if defined(USE_MATE_1PLY)
        // 既存の1手詰め検出は近接王手のみ。見つからないときは通常のdf-pnを続ける。
        const bool quick_has_own_king = pos.square<KING>(pos.side_to_move()) != SQ_NB;
        if (!pos.checkers() && depth < depth_limit_ && nodes_ < limit_)
        {
            Move mate = Move::none();
            if (quick_has_own_king) {
                const Move candidate = Mate::mate_1ply(pos);
                if (candidate.is_ok() && pos.pseudo_legal(candidate, true)
                    && pos.legal(candidate) && pos.gives_check(candidate))
                    mate = candidate;
            }
#if (defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)) && !defined(LONG_EFFECT_LIBRARY)
            else if (short_search_.single_king_quick_min_depth >= 0
                     && depth >= short_search_.single_king_quick_min_depth)
                mate = single_king_quick_candidate(pos);
#endif
            if (mate.is_ok())
            {
                const Color attack_color = pos.side_to_move();
                const Piece captured = pos.piece_on(mate.to_sq());
                Record parent = records.probe(pos);
                if (!parent.proof_disproof.is_final())
                {
                    pos.do_move(mate);
                    Record child(pos.hand_of(BLACK), pos.hand_of(WHITE));
                    const bool verified = verify_no_escape(pos, child);
                    pos.undo_move(mate);
                    if (stopped())
                        return {DfpnStatus::Stopped, parent};
                    if (verified && result_after_move(child.proof_disproof, mate).is_checkmate_success())
                    {
                        add_nodes(1);
                        set_checkmate_attack(parent, attack_color, child, mate, captured);
                        parent.set_last_move(incoming_move, incoming_move.is_ok() ? pos.captured_piece() : PIECE_NB);
                        if (!save_record(pos, records, visit, parent, start, true))
                            return {DfpnStatus::TableLimit, parent};
                        return {DfpnStatus::Complete, parent};
                    }
                }
            }
        }
#endif // defined(USE_MATE_1PLY)
        // OSLのCHECKMATE_A3_GOLD。局面表が未探索で金を持ち、玉が端か
        // 相手陣3段以内の場合に短手数探索を試す。通常の1手詰めは変更しない。
        if (short_search_.osl_attack_three_ply_gold && depth + 3 <= depth_limit_)
        {
            const Color attacker = pos.side_to_move();
            const Square king = pos.square<KING>(~attacker);
            if (king != SQ_NB && (depth == 0 || (hand_exists(pos.hand_of(attacker), GOLD)
                && (int(file_of(king)) <= 2 || int(file_of(king)) >= 6
                    || (attacker == BLACK ? int(rank_of(king)) <= 2 : int(rank_of(king)) >= 6)))))
            {
                const Record previous = records.probe(pos);
                if (previous.proof_disproof == ProofDisproof::unknown())
                {
#if defined(GPS_DFPN_TRACE_COMPARE)
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                    ++osl_node_counters.attack_a3;
#endif
#endif
                    const PathTable* a3_paths = &paths;
#if defined(GPS_DFPN_TRACE_COMPARE)
                    // 本家の固定深さ探索は祖先の経路表を参照しない。
                    // この比較設定は経路を含む詰み証明として安全とは限らない。
                    if (short_search_.osl_fixed_depth_estimate)
                        a3_paths = nullptr;
#endif
                    const auto proof = find_three_ply_mate(pos, limit_ - nodes_, StopToken{stop_, group_stop_},
                        {progress_nodes_, nodes_}, a3_paths, piece_numbers_ ? &*piece_numbers_ : nullptr, nullptr,
                        short_search_.osl_attack_three_ply_immediate_order, short_search_.osl_immediate_filter);
                    add_nodes(proof.nodes);
                    if (proof.status == ShortMateStatus::Stopped) return {DfpnStatus::Stopped, previous};
                    if (proof.status == ShortMateStatus::NodeLimit) return {DfpnStatus::NodeLimit, previous};
                    if (proof.status == ShortMateStatus::Found)
                    {
                        Record found = proof.record;
                        found.set_last_move(incoming_move, incoming_move.is_ok() ? pos.captured_piece() : PIECE_NB);
                        if (!save_record(pos, records, visit, found, start, true))
                            return {DfpnStatus::TableLimit, found};
                        return {DfpnStatus::Complete, found};
                    }
                }
            }
        }
        // GPS将棋のルート固定深さ探索に向けた試験。探索対象は全合法王手。
        if (depth == 0 && depth < depth_limit_ && nodes_ < limit_
            && (short_search_.exhaustive_root || short_search_.three_ply_root))
        {
            const auto short_result = short_search_.three_ply_root && depth_limit_ >= 3
                                    ? find_three_ply_mate(pos, limit_ - nodes_, StopToken{stop_, group_stop_}, {progress_nodes_, nodes_})
                                    : find_one_ply_mate(pos, limit_ - nodes_, StopToken{stop_, group_stop_}, {progress_nodes_, nodes_});
            add_nodes(short_result.nodes);
            short_search_nodes_ += short_result.nodes;
            if (short_result.status == ShortMateStatus::Stopped)
                return {DfpnStatus::Stopped, empty};
            if (short_result.status == ShortMateStatus::NodeLimit)
                return {DfpnStatus::NodeLimit, empty};
            if (short_result.status == ShortMateStatus::PlyLimit)
                return {DfpnStatus::DepthLimit, empty};
            if (short_result.status == ShortMateStatus::Unsupported)
                return {DfpnStatus::Unsupported, empty};
            if (short_result.status == ShortMateStatus::Found)
            {
                Record parent = short_result.record;
                parent.set_last_move(incoming_move, incoming_move.is_ok() ? pos.captured_piece() : PIECE_NB);
                if (!save_record(pos, records, visit, parent, start, true))
                    return {DfpnStatus::TableLimit, parent};
                return {DfpnStatus::Complete, parent};
            }
            if (nodes_ >= limit_)
                return {DfpnStatus::NodeLimit, empty};
        }
        std::vector<Move> history_order;
        std::optional<CheckMoves> generated_checks;
        auto* reusable_checks = &depth_slot(attack_check_scratch_, depth);
        auto* move_buffers = piece_numbers_ ? &depth_slot(attack_move_scratch_, depth) : nullptr;
        bool hint_checks_borrowed = false;
        const std::vector<Move>* ordered_moves = nullptr;
        std::optional<Record> preprobed_record;
        if (piece_numbers_ || short_search_.osl_partial_defense)
        {
            // 生成・整列中に表が変わらない単独使用時に限り、本家と同じく先に照会する。
            if constexpr (std::is_same_v<Records, RecordTable>)
                preprobed_record = records.probe(pos);
            if constexpr (std::is_same_v<Records, SharedPositionRecordView>)
                if (!records.parallel_enabled())
                    preprobed_record = records.probe(pos);
        }
        Move shared_hint = Move::none();
        if (short_search_.shared_hints) {
            const auto cached = short_search_.shared_hints->probe_attack(pos.key(), pos.side_to_move());
            shared_hint = cached.move;
            if (cached.no_checks >= 0) {
                generated_checks.emplace();
                generated_checks->has_pawn_checkmate = bool(cached.no_checks);
            }
        }
#if defined(GPS_DIRECT_CHECKS_STUDY) && !defined(GPS_DFPN_TRACE_COMPARE)
        // 本家順と通常順の両方を作る。表の子ビットは従来の通常順で保持する。
        // 利き表と履歴側の駒番号が一致しない場合は通常の生成に戻る。
        if (!short_search_.native_move_generation && piece_numbers_ && !generated_checks
            && !(preprobed_record && preprobed_record->proof_disproof.is_final())) {
#if defined(GPS_DIRECT_CHECKS_VERIFY)
            count_direct_checks(DirectChecksDiagnostic::Attempts);
#endif
            auto direct = osl_complete_checks_study(pos);
            bool numbers_match = bool(direct);
            if (direct)
                for (Move move : direct->moves)
                    if (!move.is_drop() && piece_numbers_->number_at(move.from_sq()) != pos.gps_piece_number(move.from_sq())) {
                        numbers_match = false;
                        break;
                    }
#if defined(GPS_DIRECT_CHECKS_VERIFY)
            if (!direct) {
                const Color us = pos.side_to_move();
                const auto reason = !pos.gps_effect_valid() ? DirectChecksDiagnostic::InvalidEffect
                    : pos.checkers() ? DirectChecksDiagnostic::InCheck
                    : pos.square<KING>(~us) == SQ_NB ? DirectChecksDiagnostic::MissingKing
#if defined(GPS_DIRECT_LANCE_OFFFILE_STUDY)
                    : bool(pos.pieces(us, LANCE) & file_bb(pos.square<KING>(~us))) ? DirectChecksDiagnostic::LongPiece
#elif defined(GPS_DIRECT_ROOK_STUDY)
                    : bool(pos.pieces(us, LANCE)) ? DirectChecksDiagnostic::LongPiece
#elif defined(GPS_DIRECT_BISHOP_STUDY)
                    : bool(pos.pieces(us, LANCE, ROOK, DRAGON)) ? DirectChecksDiagnostic::LongPiece
#else
                    : bool(pos.pieces(us, LANCE, BISHOP, ROOK, HORSE, DRAGON)) ? DirectChecksDiagnostic::LongPiece
#endif
                    : bool(pos.blockers_for_king(~us) & pos.pieces(us)) ? DirectChecksDiagnostic::OpenCheck
                    : DirectChecksDiagnostic::Other;
                count_direct_checks(reason);
                if (reason == DirectChecksDiagnostic::LongPiece) {
                    // 複数種を持つ局面はそれぞれに数える。
                    const bool rook = bool(pos.pieces(us, ROOK, DRAGON));
                    const bool bishop = bool(pos.pieces(us, BISHOP, HORSE));
                    const bool lance = bool(pos.pieces(us, LANCE));
                    if (rook) count_direct_checks(DirectChecksDiagnostic::HasRookDragon);
                    if (bishop) count_direct_checks(DirectChecksDiagnostic::HasBishopHorse);
                    if (lance) count_direct_checks(DirectChecksDiagnostic::HasLance);
                    const bool no_open = !(pos.blockers_for_king(~us) & pos.pieces(us));
                    if (rook && !bishop && !lance) {
                        count_direct_checks(DirectChecksDiagnostic::OnlyRookDragon);
                        if (no_open) count_direct_checks(DirectChecksDiagnostic::OnlyRookDragonNoOpen);
                    } else if (bishop && !rook && !lance) {
                        count_direct_checks(DirectChecksDiagnostic::OnlyBishopHorse);
                        if (no_open) count_direct_checks(DirectChecksDiagnostic::OnlyBishopHorseNoOpen);
                    } else if (lance && !rook && !bishop) {
                        count_direct_checks(DirectChecksDiagnostic::OnlyLance);
                        if (no_open) count_direct_checks(DirectChecksDiagnostic::OnlyLanceNoOpen);
                    }
                }
            } else if (!numbers_match)
                count_direct_checks(DirectChecksDiagnostic::NumberMismatch);
#endif
            if (numbers_match) {
#if defined(GPS_DIRECT_CHECKS_VERIFY)
                // 検証版では探索中の各対応局面で、通常順と本家順を両方照合する。
                const auto expected = generate_check_moves(pos);
                auto expected_order = expected.moves;
                if (!order_osl_generated_checks(pos, *piece_numbers_, expected_order)) std::abort();
                order_osl_segments(pos, expected_order);
                auto canonical = direct->moves;
                canonicalize_restricted_checks(canonical);
                if (direct->has_pawn_checkmate != expected.has_pawn_checkmate
                    || canonical != expected.moves || direct->moves != expected_order) std::abort();
                direct_checks_verified.fetch_add(1, std::memory_order_relaxed);
#endif
                history_order = std::move(move_buffers->ordered);
                history_order = direct->moves;
                generated_checks = std::move(*direct);
                canonicalize_restricted_checks(generated_checks->moves);
                ordered_moves = &history_order;
            }
        }
#endif
        if (!short_search_.native_move_generation && piece_numbers_ && !generated_checks
            && !(preprobed_record && preprobed_record->proof_disproof.is_final()))
        {
            generated_checks = generate_check_moves(pos, false, &move_buffers->checks);
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (short_search_.osl_fixed_depth_estimate)
                append_osl_duplicate_open_knight_checks(pos, generated_checks->moves);
#endif
            history_order = std::move(move_buffers->ordered);
            history_order = generated_checks->moves;
            if (order_osl_generated_checks(pos, *piece_numbers_, history_order,
                                           &move_buffers->ordering))
            {
                order_osl_segments(pos, history_order);
                ordered_moves = &history_order;
            }
        }
        // 経路依存の候補は確定値に使わず、合法王手に含まれる場合だけ優先する。
        if (shared_hint.is_ok() && (!generated_checks || !generated_checks->moves.empty())
#if defined(GPS_DFPN_TRACE_COMPARE)
            && !(short_search_.osl_fixed_depth_estimate && short_search_.osl_history_order)
#endif
        ) {
            if (!generated_checks) {
                generated_checks = generate_check_moves(pos, false, reusable_checks);
                hint_checks_borrowed = true;
            }
            const auto& legal = generated_checks->moves;
            if (std::find(legal.begin(), legal.end(), shared_hint) != legal.end()) {
                if (!ordered_moves) {
                    history_order = legal;
                    if (short_search_.osl_move_order) order_osl_segments(pos, history_order);
                }
                if (prioritize_shared_hint(legal, history_order, shared_hint)) {
                    ordered_moves = &history_order;
                }
            }
        }
        auto& buffers = depth_slot(child_scratch_, depth);
        auto& attack_buffer = buffers.attack();
        auto node = prepare_attack_node(pos, records, paths, path, short_search_.osl_move_order, ordered_moves,
                                        generated_checks ? &*generated_checks : nullptr, nullptr, 0,
                                        Move::none(), PIECE_NB, false, &attack_buffer,
#if defined(GPS_DFPN_TRACE_COMPARE)
                                        short_search_.osl_fixed_depth_estimate,
                                        // 本家比較では、履歴により手順が変わっても表のビット位置を変換しない。
                                        short_search_.osl_fixed_depth_estimate && short_search_.osl_history_order,
#else
                                        false, false,
#endif
                                        reusable_checks, preprobed_record ? &*preprobed_record : nullptr,
                                        short_search_.native_move_generation);
        // ノード準備後は、生成・並べ替え用の配列を再帰先が参照しない。
        // 本家のノード内配列と同じく、次にこの深さを使うときに再利用する。
        if (hint_checks_borrowed) {
            generated_checks->moves.clear();
            reusable_checks->swap(generated_checks->moves);
        }
        if (generated_checks && piece_numbers_)
        {
            generated_checks->moves.clear();
            move_buffers->checks.swap(generated_checks->moves);
            history_order.clear();
            move_buffers->ordered.swap(history_order);
        }
        ChildBufferLease<decltype(node.children)> attackBuffer(node.children, attack_buffer);
        if (stopped())
            return {DfpnStatus::Stopped, node.record};
        if (node.status == AttackNodeStatus::Unsupported)
            return {DfpnStatus::Unsupported, node.record};
#if defined(GPS_DFPN_TRACE_COMPARE)
        // 本家は持駒優越を含む表の確定値を、その局面の記録に保存せずに返す。
        if (short_search_.osl_fixed_depth_estimate && node.final_from_table)
            return {DfpnStatus::Complete, node.record};
#endif
        const Move recordedLastMove = node.record.last_move;
        const Piece recordedLastCapture = node.record.last_captured;
        node.record.set_last_move(incoming_move, incoming_move.is_ok() ? pos.captured_piece() : PIECE_NB);
        // 本家は子を列挙する途中で合流を追跡する。後続の子で詰みが確定した
        // 場合も、そこまでに照会した子の追跡を済ませてから戻る。
        DagFrameVisit dagFrame(dag_frames_, short_search_.osl_dag_tracing, pos, node, incoming_move);
        if (short_search_.osl_dag_tracing)
        {
            const auto dagStatus = trace_dag_children(pos, node, records);
            if (dagStatus != DfpnStatus::Complete)
                return {dagStatus, node.record};
        }
        if (node.status == AttackNodeStatus::Final)
        {
            if (node.no_checks && short_search_.shared_hints) {
                short_search_.shared_hints->store_no_checks(pos.key(), pos.side_to_move(),
                    node.record.proof_disproof == ProofDisproof::pawn_checkmate());
#if defined(USE_MATE_DFPN)
                // 直前の受けは別経路でも有望な候補だが、利用先で合法性と終端を再検証する。
                if (incoming_move.is_ok())
                    short_search_.shared_hints->store_predecessor_hint(pos, incoming_move);
#endif
            }
            // OSLは王手がない攻方末端を、その場で返して局面表には保存しない。
            if (short_search_.osl_no_store_attack_leaf && node.no_checks)
                return {DfpnStatus::Complete, node.record};
            if (!save_attack_node(pos, records, visit, node, start, true))
                return {DfpnStatus::TableLimit, node.record};
            return {DfpnStatus::Complete, node.record};
        }
        std::optional<ConcurrentPositionRecordTable::WorkingGuard> working;
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
            if (worker_id_) {
                // 並べ替えがないときは子の印を含む記録全体の複製を省く。
                // 担当登録では表に残っていた直前手を使い、探索には今回の手を戻す。
                bool entered;
                if (!node.move_order) {
                    node.record.last_move = recordedLastMove;
                    node.record.last_captured = recordedLastCapture;
                    entered = begin_work(pos, records, paths, working, node.record, depth);
                    node.record.set_last_move(incoming_move, incoming_move.is_ok() ? pos.captured_piece() : PIECE_NB);
                } else {
                    auto initial = node.record_for_table();
                    if (!initial) return {DfpnStatus::Unsupported, node.record};
                    initial->last_move = recordedLastMove;
                    initial->last_captured = recordedLastCapture;
                    entered = begin_work(pos, records, paths, working, *initial, depth);
                }
                if (!entered)
                    return {DfpnStatus::TableLimit, node.record};
            }
        }
        auto policy = child_search_policy().for_attack(depth);
        if (policy.slack) move_history_scores_.rate<true>(pos, node.children, policy, buffers.ratings, incoming_move);
        const auto average = policy.slack ? 1u : attack_frontier_proof_average(node);
        bool first = true;
        while (true)
        {
            if (stopped())
                return {DfpnStatus::Stopped, node.record};
            if (worker_id_ && restart_signals_ && restart_signals_->has_restart(*worker_id_))
            {
                if (auto restart = poll_restart(pos, records, paths, depth, working)) {
                    if (restart->status != DfpnStatus::Refresh) return std::move(*restart);
                    if (node.move_order && !node.move_order->to_ordered(restart->record))
                        return {DfpnStatus::Unsupported, node.record};
                    merge_restart_progress(restart->record, node.record);
                    node.record = std::move(restart->record);
                }
            }
            // 通常のGPSdfpnでは王手の合流による反証数の膨張を抑える。
            // OSL照合用の探索は従来の合流判定を使う。
            auto select = [&](auto smooth) {
                return select_attack_iteration<true, true, decltype(smooth)::value>(
                  pos, node, path, threshold, average, nodes_, limit_, first,
                  visit.path_record().distance, nullptr, bool(working), false, nullptr, nullptr, false, policy);
            };
            auto it = short_search_.native_move_generation ? select(std::true_type{}) : select(std::false_type{});
            if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
                // 深い投機手だけは選択から着手までに他の担当が入っていないか確認する。
                // 別の投機手がなければ元の手を探索する。再選択は1回で打ち切る。
                if (policy.split_moves && it.alternative && it.status == AttackIterationStatus::Descend
                    && !records.depth_scoped()) {
                    auto child = node.children[it.next_index];
                    const auto key = child_key_without_move(pos, child.move);
                    Record current;
                    if (key && records.probe_exact(key->board, key->stands[BLACK], key->stands[WHITE], current)
                        && current.working_threads && !current.proof_disproof.is_final()) {
                        child.state.working = current.working_thread_count();
                        auto retry = select(std::true_type{});
                        child.state.working = 0;
                        if (retry.alternative && retry.status == AttackIterationStatus::Descend)
                            it = std::move(retry);
                    }
                }
            }
            first = false;
            if (!short_search_.native_move_generation)
                node.record.dag_moves = std::move(it.dag_moves);
            threshold = it.threshold;
            if (it.status == AttackIterationStatus::Unsupported)
                return {DfpnStatus::Unsupported, node.record};
            visit.update_distance(it.max_child_distance);
            if (it.status != AttackIterationStatus::Descend)
            {
                const auto value = make_value(it.minimum, it.disproof_sum);
                if (!value)
                    return {DfpnStatus::Unsupported, node.record};
                if (value->is_loop_detection())
                {
                    // 循環は手順表に残すが、それまでの探索量と解決済みの手は
                    // 未確定の局面記録として保存する。
                    node.record.proof_disproof = ProofDisproof::unknown();
                    if (!save_attack_node(pos, records, visit, node, start, false, working ? &*working : nullptr))
                        return {DfpnStatus::TableLimit, node.record};
                    if (node.record.proof_disproof.is_final())
                        return {DfpnStatus::Complete, node.record};
                    return loop_result(visit, paths, path, node.record);
                }
                node.record.proof_disproof = *value;
                if (value->is_checkmate_fail())
                    set_no_checkmate_attack(node.record, pos.side_to_move());
                else if (short_search_.osl_dag_tracing && !value->is_final())
                {
                    const auto selfDag = trace_dag_final_self(pos, node.record, recordedLastMove, recordedLastCapture,
                                                              incoming_move, records);
                    if (selfDag != DfpnStatus::Complete)
                        return {selfDag, node.record};
                    if (it.next_index < node.children.size())
                    {
                        const auto finalDag = trace_dag_final_child(pos, node, it.next_index, records);
                        if (finalDag != DfpnStatus::Complete)
                            return {finalDag, node.record};
                    }
                }
                if (!save_attack_node(pos, records, visit, node, start, false, working ? &*working : nullptr,
                                      it.status == AttackIterationStatus::NodeLimit))
                    return {DfpnStatus::TableLimit, node.record};
                if (node.record.proof_disproof.is_final())
                    return {DfpnStatus::Complete, node.record};
                return {it.status == AttackIterationStatus::NodeLimit ? DfpnStatus::NodeLimit
                                                                      : DfpnStatus::Complete, node.record};
            }
            const auto index = it.next_index;
            const Move move = node.children[index].move;
            node.record.best_move = move;
            if (working) working->remember_played_move(move);
            PathEncoding next_path = path;
            next_path.push(move);
            const auto path_generation = paths.generation();
            std::optional<OslPieceNumbers::Undo> number_undo;
            if (piece_numbers_ && !(number_undo = piece_numbers_->apply(move)))
                return {DfpnStatus::Unsupported, node.record};
            if (piece_numbers_ || short_search_.osl_partial_defense)
                move_history_.push_back({move, !move.is_drop() && pos.piece_on(move.to_sq()) != NO_PIECE});
            if (pv_progress_) active_line_.push_back(move);
            // 攻方の候補は合法王手として生成済み。
            ASSERT_LV5(pos.gives_check(move));
            pos.do_move(move, true);
            const PathRecord* child_path = nullptr;
            const auto next = defense(pos, records, paths, next_path, *it.child_threshold, depth + 1,
                                      move, grandparent, visit.child_distance(), &child_path);
            invalidate_collected_paths(node.children, path_generation, paths);
            pos.undo_move(move);
            if (number_undo) piece_numbers_->undo(*number_undo);
            if (piece_numbers_ || short_search_.osl_partial_defense) move_history_.pop_back();
            if (pv_progress_) active_line_.pop_back();
            if (next.status == DfpnStatus::Restart) continue;
            if (next.status != DfpnStatus::Complete)
                return {next.status, node.record};
            if (policy.scores)
                move_history_scores_.update(buffers.ratings, index, result_after_move(next.record.proof_disproof, move), true);
            const auto update = update_attack_child(pos, node, index, next.record, child_path);
            if (policy.scores && update == ChildUpdateStatus::Final && node.record.proof_disproof.is_checkmate_success())
                move_history_scores_.remember(buffers.ratings, move);
            if (update == ChildUpdateStatus::Unsupported)
                return {DfpnStatus::Unsupported, node.record};
            if (update == ChildUpdateStatus::Final)
            {
                if (!save_attack_node(pos, records, visit, node, start, true, working ? &*working : nullptr))
                    return {DfpnStatus::TableLimit, node.record};
                return {DfpnStatus::Complete, node.record};
            }
        }
    }

    Result defense(Position& pos, Records& records, PathTable& paths, const PathEncoding& path,
                   ProofDisproof threshold, int depth, Move incoming_check,
                   const GrandparentFrame* grandparent, int path_distance,
                   const PathRecord** parent_path_out = nullptr) {
        if (parent_path_out) *parent_path_out = nullptr;
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (stopped())
            return {DfpnStatus::Stopped, empty};
        if (nodes_ >= limit_)
            return {DfpnStatus::NodeLimit, empty};
        if (depth > depth_limit_)
            return {DfpnStatus::DepthLimit, empty};
        if (short_search_.depth_frontier_refutation && depth == depth_limit_) {
            add_nodes(1);
            if (!pos.checkers()) return {DfpnStatus::Unsupported, empty};
            if (!verify_no_escape(pos, empty)) {
                empty.set_disproof_pieces(HAND_ZERO);
                empty.proof_disproof = ProofDisproof::no_checkmate();
            }
            return {DfpnStatus::Complete, empty};
        }
        const auto start = nodes_;
        add_nodes(1);
        maybe_collect_paths(paths);
        maybe_collect_records(records);
        const auto needs_path_space = [&] {
            return table_limits_.path_records && paths.size() >= table_limits_.path_records
                && !paths.probe(pos.board_key(), pos.hand_of(BLACK));
        };
        if (needs_path_space())
            maybe_collect_paths(paths, true);
        if (needs_path_space())
            return {DfpnStatus::TableLimit, empty};
        std::optional<NodeVisit> visit_holder;
        visit_holder.emplace(paths, pos.board_key(), pos.hand_of(BLACK), path_distance);
        if (visit_holder->status() == NodeVisitStatus::AllocationFailed)
        {
            visit_holder.reset();
            maybe_collect_paths(paths, true);
            visit_holder.emplace(paths, pos.board_key(), pos.hand_of(BLACK), path_distance);
            if (visit_holder->status() == NodeVisitStatus::AllocationFailed)
                return {DfpnStatus::TableLimit, empty};
        }
        NodeVisit& visit = *visit_holder;
        // attack側と同じく、親は次のGCが起きる前にこの参照を受け取る。
        if (parent_path_out) *parent_path_out = &visit.path_record();
        peak_path_records_ = std::max(peak_path_records_, paths.size());
        if (visit.status() != NodeVisitStatus::Ready || contains_path(visit.path_record(), path))
            return loop_result(visit, paths, path, empty);
#if defined(GPS_DFPN_TRACE_COMPARE)
        trace_call(pos, threshold, depth, incoming_check, true);
#endif
        std::optional<std::vector<Move>> history_order;
        std::optional<EscapeMoves> generated_escapes;
        auto* reusable_escapes = &depth_slot(defense_escape_scratch_, depth);
        bool escapes_borrowed = false;
        const auto generate_escapes = [&] {
            generated_escapes = generate_escape_moves(pos, false, reusable_escapes);
            escapes_borrowed = true;
        };
        std::optional<Record> preprobed_record;
        bool partial_defense = false;
        Square record_last_to = SQ_NB;
        if (piece_numbers_ || short_search_.osl_partial_defense)
        {
            // 応手の順序と子の印には同じ照会結果を使う。並列時も照会後にロックは保持しない。
            if constexpr (std::is_same_v<Records, RecordTable> || std::is_same_v<Records, SharedPositionRecordView>)
                if (pos.checkers())
                    preprobed_record = records.probe(pos);
            // 本家と同じく、確定値があれば応手生成前にノード準備へ渡す。
            const bool skip_escapes = preprobed_record && preprobed_record->proof_disproof.is_final();
            if (skip_escapes)
                record_last_to = osl_recorded_delay_square(pos.square<KING>(pos.side_to_move()),
                                                          preprobed_record->last_to, move_history_);
            else
            {
                generate_escapes();
                const auto& escapes = *generated_escapes;
                if (escapes.in_check)
                {
                    std::optional<Record> shared_record;
                    if (!preprobed_record)
                        shared_record = records.probe(pos);
                    const Record& previous = preprobed_record ? *preprobed_record : *shared_record;
                    partial_defense = short_search_.osl_partial_defense && previous.need_full_width == 0
                                   && !previous.proof_disproof.is_final();
                    record_last_to = osl_recorded_delay_square(pos.square<KING>(pos.side_to_move()), previous.last_to,
                                                               move_history_);
                    const Square last_to = record_last_to != pos.square<KING>(pos.side_to_move()) ? record_last_to : SQ_NB;
                    const auto ordered_escapes = [&](bool full) {
                        if (short_search_.native_move_generation)
                            return osl_escape_dfpn_order(pos, nullptr, escapes.moves, last_to, full,
                                                               nullptr, &defense_order_scratch_, &defense_order_result_scratch_);
                        return osl_escape_dfpn_order(pos, *piece_numbers_, escapes.moves, last_to, full,
                                                     nullptr, &defense_order_scratch_, &defense_order_result_scratch_);
                    };
                    history_order = ordered_escapes(!partial_defense);
                    // 合法応手が唯一で部分幅にも入ったなら、後で追加する手はない。
                    // 部分幅の証明を未確定に戻して同じ応手を再探索するのを避ける。
                    // 複数手では全幅への移行時期が探索順に影響するので従来どおり。
                    if (short_search_.native_move_generation && partial_defense && escapes.moves.size() == 1
                        && history_order && *history_order == escapes.moves)
                        partial_defense = false;
                    if (!history_order || (partial_defense && history_order->empty()))
                    {
                        if (partial_defense && history_order && history_order->empty())
                            ++partial_defense_empty_;
                        if (history_order && defense_order_result_scratch_.capacity() < history_order->capacity())
                            defense_order_result_scratch_.swap(*history_order);
                        partial_defense = false;
                        history_order = ordered_escapes(true);
                    }
                }
            }
        }
        // 異なる経路の候補手は評価値として使わない。生成済みの合法応手に
        // 含まれる場合だけ順序を変え、記録の子インデックスは後段で変換する。
        if (short_search_.shared_hints
#if defined(GPS_DFPN_TRACE_COMPARE)
            && !(short_search_.osl_fixed_depth_estimate && short_search_.osl_history_order)
#endif
        ) {
            const Move hint = short_search_.shared_hints->probe(pos.key(), ~pos.side_to_move());
            if (hint.is_ok()) {
                if (!generated_escapes) generate_escapes();
                const auto& legal = generated_escapes->moves;
                if (generated_escapes->in_check && std::find(legal.begin(), legal.end(), hint) != legal.end()) {
                    if (!history_order) history_order = legal;
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
                    const bool changes_order = !history_order->empty() && history_order->front() != hint;
                    if (prioritize_shared_hint(legal, *history_order, hint) && changes_order) {
                        if (depth == 0) ++shared_defense_hint_promotions_;
                        if (short_search_.hint_trace_key && pos.key() == *short_search_.hint_trace_key
                            && hint == short_search_.hint_trace_move)
                            ++traced_defense_hint_promotions_;
                    }
#else
                    prioritize_shared_hint(legal, *history_order, hint);
#endif
                }
            }
        }
        const bool defer_grandparent = short_search_.osl_fixed_depth_estimate && short_search_.defense_children
                                    && !short_search_.defense_three_ply && depth + 2 <= depth_limit_;
#if defined(GPS_DFPN_TRACE_COMPARE)
        const bool sequential_defense = std::is_same_v<Records, RecordTable> && piece_numbers_
                                     && short_search_.osl_defer_terminal && defer_grandparent;
#else
        const bool sequential_defense = false;
#endif
        auto& buffers = depth_slot(child_scratch_, depth);
        auto& defense_buffer = buffers.defense();
        auto node = prepare_defense_node(pos, records, paths, path, short_search_.osl_move_order,
                                         history_order ? &*history_order : nullptr, partial_defense,
                                         generated_escapes ? &*generated_escapes : nullptr,
                                         nullptr, 0, Move::none(), PIECE_NB, false,
#if defined(GPS_DFPN_TRACE_COMPARE)
                                         short_search_.osl_defer_terminal,
#else
                                         false,
#endif
                                         &defense_buffer, sequential_defense,
                                         preprobed_record ? &*preprobed_record : nullptr, reusable_escapes, true);
        // 応手と順序の変換結果はnodeが所有する。再帰前に生成用の領域を戻す。
        if (escapes_borrowed) {
            generated_escapes->moves.clear();
            reusable_escapes->swap(generated_escapes->moves);
        }
        if (history_order && defense_order_result_scratch_.capacity() < history_order->capacity()) {
            history_order->clear();
            defense_order_result_scratch_.swap(*history_order);
        }
        ChildBufferLease<decltype(node.children)> defenseBuffer(node.children, defense_buffer);
        if (record_last_to != SQ_NB && node.record.last_to == SQ_NB)
            node.record.last_to = record_last_to;
        if (partial_defense)
            ++partial_defense_nodes_;
        if (stopped())
            return {DfpnStatus::Stopped, node.record};
        if (node.status == DefenseNodeStatus::Loop)
            return loop_result(visit, paths, path, node.record);
        if (node.status == DefenseNodeStatus::Unsupported || node.status == DefenseNodeStatus::NotInCheck)
            return {DfpnStatus::Unsupported, node.record};
        if (node.status == DefenseNodeStatus::NeedsFullWidth)
        {
            // 部分幅を選んだ直後に別ワーカーが全幅へ移した場合もある。
            // 親へ未確定値を返し、次回は全応手で準備する。
            ++partial_defense_widened_;
            if (!save_defense_node(pos, records, visit, node, start))
                return {DfpnStatus::TableLimit, node.record};
            return {DfpnStatus::Complete, node.record};
        }
#if defined(GPS_DFPN_TRACE_COMPARE)
        // 本家は局面表から得た確定値を、優越適用先の記録として保存しない。
        if (short_search_.osl_fixed_depth_estimate && node.final_from_table)
            return {DfpnStatus::Complete, node.record};
#endif
        node.record.set_last_move(incoming_check, incoming_check.is_ok() ? pos.captured_piece() : PIECE_NB);
        if (node.status == DefenseNodeStatus::Final)
        {
            // OSLは応手なしの末端を返すだけで、その局面を局面表には保存しない。
            if (short_search_.osl_no_store_defense_leaf && node.no_escapes)
                return {DfpnStatus::Complete, node.record};
            if (!save_defense_node(pos, records, visit, node, start))
                return {DfpnStatus::TableLimit, node.record};
            return {DfpnStatus::Complete, node.record};
        }
        DagFrameVisit dagFrame(dag_frames_, short_search_.osl_dag_tracing, pos, node, incoming_check);
        if (short_search_.osl_dag_tracing && !sequential_defense)
        {
            const auto dagStatus = trace_dag_children(pos, node, records);
            if (dagStatus != DfpnStatus::Complete)
                return {dagStatus, node.record};
        }
        // OSLでは各応手の短手数探索と初期値設定の後に、未確定の子だけを検証する。
        // 複数応手で同じ祖父局面を参照する間だけ再利用し、再帰前に解放する。
        std::unique_ptr<Position> grandparent_position;
        if (!defer_grandparent)
        {
            const auto result = simulate_grandparent(pos, node, incoming_check, grandparent, records, paths, depth, grandparent_position);
            if (result != DfpnStatus::Complete)
                return {result, node.record};
        }
        // OSLのCHECKMATE_D2を参考に、応手の先で短手数の詰みを調べる。
        // 本家はここで未解決だった子を、その子の過去の探索ノード数に関係なく
        // 反証数の平均に加える。祖父局面の証明再利用より前の値を使う。
        std::uint64_t d2_disproof_sum = 0, d2_frontier_count = 0;
        if (short_search_.defense_children && depth + 2 <= depth_limit_)
        {
            const bool three_ply = short_search_.defense_three_ply && depth_limit_ - depth >= 4;
            std::uint64_t short_nodes_here = 0;
            for (std::size_t i = 0; i < node.children.size(); ++i)
            {
                auto&& child = node.children[i];
                if (sequential_defense)
                {
                    if (!append_defense_child(pos, records, paths, path, node, child.move, i,
                                              nullptr, 0, false, false, true))
                    {
                        if (node.status == DefenseNodeStatus::Final)
                        {
                            if (!save_defense_node(pos, records, visit, node, start))
                                return {DfpnStatus::TableLimit, node.record};
                            return {DfpnStatus::Complete, node.record};
                        }
                        return {DfpnStatus::Unsupported, node.record};
                    }
                }
#if defined(GPS_DFPN_TRACE_COMPARE)
                // 本家は応手を順に表から照会する。先の応手の祖父局面検証が
                // 後の子を証明した場合、事前展開時の未確定値をそのまま使わない。
                // 未確定値は (1,1) 以外の推定値・探索済みの値の場合もある。
                if (!sequential_defense && defer_grandparent && i && !child.skipped && !node.record.solved.test(i)
                    && !child.state.record.proof_disproof.is_final())
                {
                    const auto refreshed = probe_defense_child(pos, child.move, records, paths);
                    if (refreshed.record.proof_disproof.is_checkmate_success())
                    {
                        if (update_defense_child(pos, node, i, refreshed.record, refreshed.path)
                            != ChildUpdateStatus::Continue)
                            return {DfpnStatus::Unsupported, node.record};
                        continue;
                    }
                }
#endif
                if (child.skipped || node.record.solved.test(i)
                    || child.state.record.proof_disproof != ProofDisproof::unknown())
                {
                    if (sequential_defense)
                    {
                        if (child.state.path && !child.state.record.proof_disproof.is_final())
                        {
                            if (child.state.path->is_loop_after_move(path, child.move))
                            {
                                node.record.proof_disproof = ProofDisproof::unknown();
                                return loop_result(visit, paths, path, node.record);
                            }
                        }
                        if (short_search_.osl_dag_tracing)
                        {
                            const auto status = trace_dag_children(pos, node, records, i);
                            if (status != DfpnStatus::Complete)
                                return {status, node.record};
                        }
                    }
                    continue;
                }
                if (stopped())
                    return {DfpnStatus::Stopped, node.record};
                if (nodes_ >= limit_)
                    return {DfpnStatus::NodeLimit, node.record};
                if (three_ply && short_search_.defense_three_ply_total_limit
                    && short_nodes_here >= short_search_.defense_three_ply_total_limit)
                {
                    ++defense_three_ply_total_capped_;
                    break; // 残る応手は通常のdf-pnで処理する。
                }
                add_nodes(1); // 応手を進めた攻方局面。
#if defined(GPS_DFPN_TRACE_COMPARE)
                if (!three_ply && short_search_.osl_fixed_depth_estimate)
                {
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                    ++osl_node_counters.defense_d2;
#endif
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                    osl_node_event('D', depth);
#endif
                }
#endif
                ++short_search_nodes_;
                if (three_ply)
                {
                    ++short_nodes_here;
                    if (short_search_.defense_three_ply_total_limit
                        && short_nodes_here >= short_search_.defense_three_ply_total_limit)
                    {
                        if (nodes_ >= limit_)
                            return {DfpnStatus::NodeLimit, node.record};
                        ++defense_three_ply_total_capped_;
                        break;
                    }
                }
                pos.do_move(child.move);
                if (three_ply && paths.may_repeat(pos.board_key(), pos.hand_of(BLACK)))
                {
                    pos.undo_move(child.move);
                    continue; // 循環候補は通常のdf-pnで処理する。
                }
                if (three_ply)
                    ++defense_three_ply_calls_;
                auto allowance = limit_ - nodes_;
                if (three_ply && short_search_.defense_three_ply_node_limit)
                    allowance = std::min(allowance, short_search_.defense_three_ply_node_limit);
                if (three_ply && short_search_.defense_three_ply_total_limit)
                    allowance = std::min(allowance, short_search_.defense_three_ply_total_limit - short_nodes_here);
                auto short_result = three_ply
                                  ? find_three_ply_mate(pos, allowance, StopToken{stop_, group_stop_}, {progress_nodes_, nodes_}, &paths)
                                  : short_search_.defense_quick_only
                                    ? find_one_ply_mate_quick(pos, limit_ - nodes_, StopToken{stop_, group_stop_}, {progress_nodes_, nodes_})
                                    : find_one_ply_mate(pos, limit_ - nodes_, StopToken{stop_, group_stop_}, {progress_nodes_, nodes_},
                                                        nullptr, nullptr, nullptr, nullptr,
                                                        short_search_.osl_immediate_filter, nullptr,
                                                        short_search_.osl_attack_three_ply_immediate_order);
                add_nodes(short_result.nodes);
                short_search_nodes_ += short_result.nodes;
                if (three_ply)
                    short_nodes_here += short_result.nodes;
                bool stored = true;
                if (short_result.status == ShortMateStatus::Found)
                {
                    short_result.record.set_last_move(child.move, pos.captured_piece());
                    if (three_ply && short_result.proof_plies == 3)
                        ++defense_three_ply_proven_;
                    short_result.record.node_count = static_cast<std::uint32_t>(
                      std::min<std::uint64_t>(short_result.nodes + 1, std::numeric_limits<std::uint32_t>::max()));
                    // OSLのD2は証明を子の情報に保持するが、局面表には保存しない。
                    // 他の短手数探索設定では従来どおり保存する。
                    if (short_search_.cache_defense_children && (!short_search_.osl_fixed_depth_estimate || three_ply))
                    {
                        stored = store_record(pos, records, short_result.record);
                        if (stored)
                            ++defense_children_cached_;
                    }
                }
                if (!three_ply && short_search_.osl_fixed_depth_estimate
                    && short_result.status == ShortMateStatus::NotFound)
                {
                    child.state.record.proof_disproof = osl_attack_estimate(pos);
                    if (defer_grandparent && !short_search_.native_move_generation)
                    {
                        d2_disproof_sum += child.state.record.proof_disproof.disproof();
                        ++d2_frontier_count;
                    }
                }
                pos.undo_move(child.move);
                if (!stored)
                    return {DfpnStatus::TableLimit, node.record};
                if (short_result.status == ShortMateStatus::Stopped)
                    return {DfpnStatus::Stopped, node.record};
                if (short_result.status == ShortMateStatus::NodeLimit)
                {
                    if (!three_ply || nodes_ >= limit_)
                        return {DfpnStatus::NodeLimit, node.record};
                    ++defense_three_ply_capped_;
                    continue; // 応手ごとの上限なので、通常のdf-pnを続ける。
                }
                if (short_result.status == ShortMateStatus::PlyLimit)
                    return {DfpnStatus::DepthLimit, node.record};
                if (short_result.status == ShortMateStatus::Unsupported)
                    return {DfpnStatus::Unsupported, node.record};
                if (short_result.status == ShortMateStatus::Found)
                {
                    if (update_defense_child(pos, node, i, short_result.record, child.state.path)
                        != ChildUpdateStatus::Continue)
                        return {DfpnStatus::Unsupported, node.record};
                    // OSLのD2ではここで他の合駒を検証しない。全幅へ移った
                    // とき、または通常の再帰探索で子を証明したときに行う。
                    if (short_search_.cache_defense_children && !short_search_.osl_fixed_depth_estimate)
                    {
                        const auto simulation = simulate_blocking(pos, node, i, records, paths, depth, threshold);
                        if (simulation != DfpnStatus::Complete)
                            return {simulation, node.record};
                    }
                }
                if (nodes_ >= limit_)
                    return {DfpnStatus::NodeLimit, node.record};
                if (defer_grandparent)
                {
                    if (sequential_defense && child.state.path && !child.state.record.proof_disproof.is_final())
                    {
                        if (child.state.path->is_loop_after_move(path, child.move))
                        {
                            node.record.proof_disproof = ProofDisproof::unknown();
                            return loop_result(visit, paths, path, node.record);
                        }
                    }
                    const auto result = simulate_grandparent(pos, node, incoming_check, grandparent,
                                                              records, paths, depth, grandparent_position, i);
                    if (result != DfpnStatus::Complete)
                        return {result, node.record};
                }
                if (short_search_.osl_dag_tracing && sequential_defense)
                {
                    const auto status = trace_dag_children(pos, node, records, i);
                    if (status != DfpnStatus::Complete)
                        return {status, node.record};
                }
            }
        }
        grandparent_position.reset();
#if defined(GPS_DFPN_TRACE_COMPARE)
        if (node.deferred_loop)
        {
            node.record.proof_disproof = ProofDisproof::unknown();
            return loop_result(visit, paths, path, node.record);
        }
        if (node.deferred_refutation)
        {
            if (!finalize_deferred_defense(pos, node))
                return {DfpnStatus::Unsupported, node.record};
            if (!save_defense_node(pos, records, visit, node, start))
                return {DfpnStatus::TableLimit, node.record};
            return {DfpnStatus::Complete, node.record};
        }
#endif
        // OSLは部分幅から全幅へ移った直後、すでに証明した合駒を使って、
        // 新たに追加された同じ升への合駒を検証する。2は検証済みの全幅を表す。
        if (!partial_defense && node.record.need_full_width == 1
            && short_search_.osl_fixed_depth_estimate && short_search_.blocking_oracle_node_limit)
        {
            node.record.need_full_width = 2;
            for (std::size_t i = 0; i < node.children.size(); ++i)
            {
                if (!node.record.solved.test(i) || !node.children[i].move.is_drop())
                    continue;
                const auto result = simulate_blocking(pos, node, i, records, paths, depth, threshold);
                if (result != DfpnStatus::Complete)
                    return {result, node.record};
            }
        }
        std::optional<ConcurrentPositionRecordTable::WorkingGuard> working;
        if constexpr (std::is_same_v<Records, SharedPositionRecordView>) {
            if (worker_id_) {
                if (!node.move_order && !node.move_subset) {
                    if (!begin_work(pos, records, paths, working, node.record, depth))
                        return {DfpnStatus::TableLimit, node.record};
                } else {
                    auto initial = node.record_for_table();
                    if (!initial) return {DfpnStatus::Unsupported, node.record};
                    if (!begin_work(pos, records, paths, working, *initial, depth))
                        return {DfpnStatus::TableLimit, node.record};
                }
            }
        }
        auto policy = child_search_policy().for_defense(depth);
        if (policy.slack) move_history_scores_.rate<false>(pos, node.children, policy, buffers.ratings, incoming_check);
        std::uint64_t average_sum = 0, average_count = 0;
        if (!policy.slack && !defer_grandparent)
            for (const auto& child : node.children)
                if (!child.skipped && !child.state.record.proof_disproof.is_final()
                    && child.state.record.node_count == 0)
                {
                    average_sum += child.state.record.proof_disproof.disproof();
                    ++average_count;
                }
        const auto average = static_cast<std::uint32_t>(defer_grandparent
          ? (d2_frontier_count ? d2_disproof_sum / d2_frontier_count : 1)
          : (average_count ? average_sum / average_count : 1));
        bool first = true;
        while (true)
        {
            if (stopped())
                return {DfpnStatus::Stopped, node.record};
            if (worker_id_ && restart_signals_ && restart_signals_->has_restart(*worker_id_))
            {
                if (auto restart = poll_restart(pos, records, paths, depth, working)) {
                    if (restart->status != DfpnStatus::Refresh) return std::move(*restart);
                    // 他のワーカーが全幅へ移行済みなら、親へ戻して全候補を再生成する。
                    if (partial_defense && restart->record.need_full_width > node.record.need_full_width) {
                        if (node.move_subset) {
                            auto selected = node.move_subset->select(restart->record);
                            if (!selected) return {DfpnStatus::Unsupported, node.record};
                            merge_restart_progress(*selected, node.record);
                            auto combined = node.move_subset->merge(restart->record, *selected);
                            if (!combined) return {DfpnStatus::Unsupported, node.record};
                            restart->record = std::move(*combined);
                        }
                        working.reset();
                        restart->record.working_threads &= ~(std::uint32_t(1) << *worker_id_);
                        return {DfpnStatus::Complete, std::move(restart->record)};
                    }
                    if (node.move_subset) {
                        auto selected = node.move_subset->select(restart->record);
                        if (!selected) return {DfpnStatus::Unsupported, node.record};
                        node.canonical_record = std::move(restart->record);
                        merge_restart_progress(*selected, node.record);
                        node.record = std::move(*selected);
                    } else {
                        if (node.move_order && !node.move_order->to_ordered(restart->record))
                            return {DfpnStatus::Unsupported, node.record};
                        merge_restart_progress(restart->record, node.record);
                        node.record = std::move(restart->record);
                    }
                }
            }
            const auto it = select_defense_iteration<true>(pos, node, path, visit.path_record().distance,
                                                     threshold, average, nodes_, limit_, first, nullptr, bool(working), policy);
            first = false;
            node.record.false_branch = it.false_branch;
            threshold = it.threshold;
            if (it.status == DefenseIterationStatus::Loop)
                return loop_result(visit, paths, path, node.record);
            if (it.status == DefenseIterationStatus::Unsupported)
                return {DfpnStatus::Unsupported, node.record};
            if (it.status == DefenseIterationStatus::FinalChild) {
                // 並行ワーカーが子の不詰を確定した後に、未確定の親を再開する場合がある。
                // 通常の子探索から戻った場合と同じ処理で、その不詰を親に伝える。
                if (it.next_index >= node.children.size()) return {DfpnStatus::Unsupported, node.record};
                const auto index = it.next_index;
                const auto& child = node.children[index];
                if (update_defense_child(pos, node, index, child.state.record, child.state.path)
                    != ChildUpdateStatus::Final)
                    return {DfpnStatus::Unsupported, node.record};
                if (!save_defense_node(pos, records, visit, node, start, working ? &*working : nullptr))
                    return {DfpnStatus::TableLimit, node.record};
                return {DfpnStatus::Complete, node.record};
            }
            visit.update_distance(it.max_child_distance);
            if (partial_defense && it.status == DefenseIterationStatus::NoCandidate)
            {
                // 安い応手を全て解決しても、残りの応手を確認するまで詰みとはしない。
                node.record.need_full_width = 1;
                ++partial_defense_widened_;
                node.record.proof_disproof = ProofDisproof::unknown();
                if (!save_defense_node(pos, records, visit, node, start, working ? &*working : nullptr))
                    return {DfpnStatus::TableLimit, node.record};
                return {DfpnStatus::Complete, node.record};
            }
            if (it.status != DefenseIterationStatus::Descend)
            {
                const auto value = make_value(it.proof_sum, it.minimum);
                if (!value)
                    return {DfpnStatus::Unsupported, node.record};
                if (partial_defense && value->is_checkmate_success())
                {
                    node.record.need_full_width = 1;
                    ++partial_defense_widened_;
                    node.record.proof_disproof = ProofDisproof::unknown();
                    if (!save_defense_node(pos, records, visit, node, start, working ? &*working : nullptr))
                        return {DfpnStatus::TableLimit, node.record};
                    return {DfpnStatus::Complete, node.record};
                }
                node.record.proof_disproof = *value;
                if (value->is_checkmate_success())
                    set_checkmate_defense(node.record, ~pos.side_to_move(), unblockable_check(pos));
                else if (short_search_.osl_dag_tracing && !value->is_final() && it.next_index < node.children.size())
                {
                    const auto finalDag = trace_dag_final_child(pos, node, it.next_index, records);
                    if (finalDag != DfpnStatus::Complete)
                        return {finalDag, node.record};
                }
                if (!save_defense_node(pos, records, visit, node, start, working ? &*working : nullptr,
                                       it.status == DefenseIterationStatus::NodeLimit))
                    return {DfpnStatus::TableLimit, node.record};
                if (node.record.proof_disproof.is_final())
                    return {DfpnStatus::Complete, node.record};
                return {it.status == DefenseIterationStatus::NodeLimit ? DfpnStatus::NodeLimit
                                                                       : DfpnStatus::Complete, node.record};
            }
            const auto index = it.next_index;
            const Move move = node.children[index].move;
            node.record.best_move = move;
            if (working) working->remember_played_move(move);
            PathEncoding next_path = path;
            next_path.push(move);
            const auto path_generation = paths.generation();
            GrandparentFrame frame;
            // 証明済み応手がなければ祖父局面シミュレーションは成立しない。
            // このフレームが生存中に祖先のsolvedは変わらない（DAG追跡はdag_movesのみ変更）。
            if (short_search_.grandparent_oracle_node_limit && well_formed_oracle_move(incoming_check)
                && pos.piece_on(move.to_sq()) == NO_PIECE)
            {
                if (node.record.solved == 0)
                    ++grandparent_frames_skipped_;
                else
                {
                    ++grandparent_frames_;
                    frame.node = &node;
                    frame.previous_check = incoming_check;
                    frame.defense = move;
                    frame.depth = depth;
                    frame.proof_limit = threshold.proof();
                }
            }
            if (pv_progress_) active_line_.push_back(move);
            std::optional<OslPieceNumbers::Undo> number_undo;
            if (piece_numbers_ && !(number_undo = piece_numbers_->apply(move)))
            {
                if (pv_progress_) active_line_.pop_back();
                return {DfpnStatus::Unsupported, node.record};
            }
            if (piece_numbers_ || short_search_.osl_partial_defense)
                move_history_.push_back({move, !move.is_drop() && pos.piece_on(move.to_sq()) != NO_PIECE});
            pos.do_move(move);
            const PathRecord* child_path = nullptr;
            const auto next = attack(pos, records, paths, next_path, *it.child_threshold, depth + 1,
                                     frame.node ? &frame : nullptr, move, visit.child_distance(), &child_path);
            invalidate_collected_paths(node.children, path_generation, paths);
            pos.undo_move(move);
            if (number_undo) piece_numbers_->undo(*number_undo);
            if (piece_numbers_ || short_search_.osl_partial_defense) move_history_.pop_back();
            if (pv_progress_) active_line_.pop_back();
            if (next.status == DfpnStatus::Restart) continue;
            if (next.status != DfpnStatus::Complete)
                return {next.status, node.record};
            if (policy.scores)
                move_history_scores_.update(buffers.ratings, index, next.record.proof_disproof, false);
            const auto update = update_defense_child(pos, node, index, next.record, child_path);
            // 千日手や打歩詰めなどは記憶しない。
            if (policy.scores && update == ChildUpdateStatus::Final
                && next.record.proof_disproof == ProofDisproof::no_checkmate())
                move_history_scores_.remember_reply(buffers.ratings, move);
            if (update == ChildUpdateStatus::Unsupported)
                return {DfpnStatus::Unsupported, node.record};
            if (update == ChildUpdateStatus::Loop)
            {
                // OSLでは子の経路表の循環を検出し、親の局面記録を保存せずに戻る。
                // 他の設定は従来の動作を維持する。
                if (!short_search_.osl_fixed_depth_estimate)
                {
                    if (!save_defense_node(pos, records, visit, node, start, working ? &*working : nullptr))
                        return {DfpnStatus::TableLimit, node.record};
                    ++defense_loop_saves_;
                    if (node.record.proof_disproof.is_final())
                        return {DfpnStatus::Complete, node.record};
                }
                return loop_result(visit, paths, path, node.record);
            }
            if (update == ChildUpdateStatus::Final)
            {
                if (!save_defense_node(pos, records, visit, node, start, working ? &*working : nullptr))
                    return {DfpnStatus::TableLimit, node.record};
                return {DfpnStatus::Complete, node.record};
            }
            if (next.record.proof_disproof.is_checkmate_success())
            {
                const auto simulation = simulate_blocking(pos, node, index, records, paths, depth, threshold);
                if (simulation != DfpnStatus::Complete)
                    return {simulation, node.record};
            }
        }
    }

    // 本家の深さ別Node領域と同様、再帰から戻った子配列を次の局面で再利用する。
    // 局面や探索結果は残さず、容量だけを保持する。
    template<typename Children>
    struct ChildBufferLease {
        Children& children;
        Children& slot;
        ChildBufferLease(Children& c, Children& s) : children(c), slot(s) {}
        ~ChildBufferLease() { children.clear(); slot.swap(children); }
        ChildBufferLease(const ChildBufferLease&) = delete;
        ChildBufferLease& operator=(const ChildBufferLease&) = delete;
    };
    // 手数無制限の探索でも、到達した深さまでしか作業領域を用意しない。
    // dequeなら末尾を拡張しても、再帰中の親が保持する参照は有効。
    template<typename T>
    static T& depth_slot(std::deque<T>& slots, int depth) {
        ASSERT_LV3(depth >= 0);
        const auto i = std::size_t(depth);
        if (slots.size() <= i) slots.resize(i + 1);
        return slots[i];
    }
    std::deque<ChildBuffers> child_scratch_;
    // 通常の王手生成用。本家順並べ替え用の領域とは独立して確保する。
    std::deque<std::vector<Move>> attack_check_scratch_;
    struct AttackMoveBuffers {
        std::vector<Move> checks, ordered;
        OslCheckGeneratedScratch ordering;
    };
    std::deque<AttackMoveBuffers> attack_move_scratch_;
    std::deque<std::vector<Move>> defense_escape_scratch_;
    // 並べ替えは再帰呼び出し前に完了するため、探索器ごとに１領域を使い回す。
    OslEscapeOrderScratch defense_order_scratch_;
    // 部分応手の結果も再帰前にノードへ移されるので、容量を再利用できる。
    std::vector<Move> defense_order_result_scratch_;
    ConcurrentPositionRecordTable* shared_records_ = nullptr;
    ChildSearchPolicy child_search_policy() const {
        return short_search_.native_move_generation ? ChildSearchPolicy::native(worker_id_.value_or(0))
                                                    : ChildSearchPolicy{};
    }
    std::optional<unsigned> worker_id_;
    std::uint64_t checked_restart_ = 0;
    PositionRestartSignals* restart_signals_ = nullptr;
    bool invalid_shared_move_ = false;
    TableLimits table_limits_;
    MoveSuccessHistory move_history_scores_;
    ShortSearchConfig short_search_;
    std::optional<OslPieceNumbers> piece_numbers_;
    std::vector<OslHistoryMove> move_history_;
    std::vector<DagTraceFrame> dag_frames_;
    std::uint64_t dag_trace_attempts_ = 0, dag_trace_found_ = 0;
    std::uint64_t dag_final_attempts_ = 0, dag_final_found_ = 0;
    std::uint64_t dag_self_attempts_ = 0, dag_self_found_ = 0;
    std::uint64_t short_search_nodes_ = 0;
    std::uint64_t defense_children_cached_ = 0;
    std::uint64_t defense_three_ply_calls_ = 0;
    std::uint64_t defense_three_ply_proven_ = 0;
    std::uint64_t defense_three_ply_capped_ = 0;
    std::uint64_t defense_three_ply_total_capped_ = 0;
    std::uint64_t partial_defense_nodes_ = 0;
    std::uint64_t defense_loop_saves_ = 0;
    std::uint64_t partial_defense_widened_ = 0;
    std::uint64_t partial_defense_empty_ = 0;
    std::uint64_t blocking_oracle_attempts_ = 0, blocking_oracle_proven_ = 0, blocking_oracle_nodes_ = 0;
    std::uint64_t blocking_source_positions_ = 0;
    std::uint64_t oracle_direct_short_not_stored_ = 0;
    std::uint64_t grandparent_oracle_attempts_ = 0, grandparent_oracle_proven_ = 0, grandparent_oracle_nodes_ = 0;
    std::uint64_t grandparent_frames_ = 0, grandparent_frames_skipped_ = 0;
    std::uint64_t grandparent_position_loads_ = 0;
    PathCollectionConfig collection_;
    RecordCollectionConfig record_collection_;
    std::uint64_t last_record_collection_check_ = 0, record_collections_ = 0;
    std::size_t records_collected_ = 0;
    std::size_t peak_path_records_ = 0, peak_position_records_ = 0;
    std::uint64_t last_collection_check_ = 0, path_collections_ = 0;
    std::size_t path_records_collected_ = 0;
    const std::atomic<bool>* stop_ = nullptr;
    std::atomic<bool>* group_stop_ = nullptr;
    std::atomic<std::uint64_t>* progress_nodes_ = nullptr;
    PvProgress* pv_progress_ = nullptr;
    std::vector<Move> active_line_;
    std::uint64_t last_pv_nodes_ = 0;
    std::uint64_t nodes_ = 0, limit_ = 0;
#if defined(GPS_DFPN_RESEARCH_OPTIONS)
    std::uint64_t loop_events_ = 0; // 研究用テストで循環を実際に通過したことを確認する。
    std::uint64_t shared_defense_hint_promotions_ = 0; // 研究用の受け方根での順序変更。
    std::uint64_t traced_defense_hint_promotions_ = 0;
#endif
    int depth_limit_ = 0;
};

using DfpnSolver = BasicDfpnSolver<RecordTable>;

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_SOLVER_H_INCLUDED
