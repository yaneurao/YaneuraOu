// Experimental proof-oracle verification for the GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, proofOracleAttack/Defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED
#define GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

#include "effect_count.h"
#include "node_result.h"
#include "node_visit.h"
#include "oracle_adjust.h"
#include "path_table.h"
#include "record_table.h"
#include "short_mate.h"
#include "terminal.h"
#if defined(GPS_DFPN_TRACE_COMPARE)
#include "dag_source.h"
#include "osl_delay_history.h"
#include "predecessor.h"
#include "osl_escape_phase.h"
#include "record_move_order.h"
#endif

namespace YaneuraOu::Mate::GpsDfpn {

#if defined(GPS_DFPN_TRACE_COMPARE)
// GPS_DFPN_NO_TRACE_COUNT は本家互換の探索条件を保ち、比較用の
// 計数・ハッシュ・イベント出力だけを外して速度を測るための設定。
// この設定では本家方式のノード数と探索列ハッシュを取得できない。
// 本家のnode_countが増える箇所の比較用。探索上限やUSIのノード数には使用しない。
struct OslNodeCounters {
    std::uint64_t attack = 0, defense = 0, attack_a3 = 0, defense_d2 = 0;
    std::uint64_t oracle_attack = 0, oracle_defense = 0, oracle_a3 = 0, oracle_d2 = 0;
    std::uint64_t context = 0;
};
inline thread_local OslNodeCounters osl_node_counters;
inline void osl_node_event(char kind, int depth) {
    if (std::getenv("GPS_DFPN_OSL_NODE_EVENTS"))
        std::cerr << "OEV " << osl_node_counters.context << ' ' << kind << ' ' << depth << '\n';
}
#endif

enum class OracleVerifyStatus { Proven, Incomplete, NodeLimit, DepthLimit, Stopped, Unsupported };
struct OracleVerifierConfig {
    bool one_ply_fallback = false;
    const PathTable* ancestor_paths = nullptr;
    NodeProgress progress = {};
    Move preferred_last_move = Move::none(); // 証明候補の直前手と照合する手。
    bool three_ply_fallback = false; // 試験用。オラクルが使えないときに3手以内を確認。
    bool osl_immediate_order = false; // 試験用。最後の1手詰めの一部をOSLの順にする。
    bool osl_immediate_filter = false; // 試験用。最後の1手詰めにOSL候補条件の一部を適用。
    // 試験用。受方のNoEscapeを表から再利用する際も合法な応手がないことを確認する。
    // 表には詰み手数がないため、応手を含む証明は残り手数以内とはみなせない。
    bool reuse_defense_proof = false;
    // 試験用。証明元にない応手を、対象局面だけで別途検証する。
    bool verify_unmatched_defense = false;
    bool osl_defense_one_ply = false; // 試験用。応手の対応づけ前に1手詰めを確認する。
    bool osl_attack_three_ply_precheck = false; // 試験用。未探索局面では証明元参照より先に3手探索。
    bool osl_continue_after_unresolved = false; // 試験用。未確定後も一部の応手を検証する。
    // 試験用。証明元の実局面の持駒で検査する近似。本家は合成キーの持駒を使う。
    bool osl_traceable_drops = false;
    // 試験用。内部の攻方局面で再検証した詰みと、その証明の手数上限を通知する。
    // 親が後から未確定になる場合も、すでに確認した子の詰みは通知される。
    // 循環・上限などで未確定の子や、短手数探索の直接結果は通知しない。
    void* proven_context = nullptr;
    void (*on_proven)(void*, const Position&, const Record&, int max_plies, std::uint64_t nodes) = nullptr;
    // 試験用。同じ探索スレッドの経路表へ検証中の訪問を記録する。
    // ancestor_pathsと同じ表を指定し、検証中は表のGC・clearを行わない。
    PathTable* visit_paths = nullptr;
    std::size_t max_path_records = 0; // 0は件数制限なし。確保失敗時は未確定。
    int initial_distance = 0;
#if defined(GPS_DFPN_TRACE_COMPARE)
    // 本家の表参照順との照合専用。詰み手数や現在の経路の妥当性は再検証しない。
    bool osl_reuse_unbounded_defense = false;
    // 受方の応手先でも本家の表参照を再現する。手数・経路の安全性は確認しない。
    bool osl_reuse_unbounded_attack = false;
    // 攻方局面への入場時にも、直前の子の照会とは独立に表を再照会する。
    bool osl_reuse_unbounded_attack_entry = false;
    // 同じ経路表の訪問処理が本家の優越・訪問中判定を担う比較専用設定。
    bool osl_native_path_visits = false;
    // 本家の打歩詰め候補の検証回数を再現する。詰み手としては返さない。
    bool osl_follow_pawn_foul = false;
    // 遠方駒の唯一の別方向候補を本家と照合する。
    bool osl_unique_alternate_ray = false;
    // 手数・経路を検証しない、本家の解決済み応手の比較専用再利用。
    bool osl_reuse_solved = false;
    bool osl_canonical_move_order = false;
    bool osl_proof_budget = false;
    std::int64_t osl_proof_limit = 1024;
    // 本家の合成キーと実局面追跡の差を照合する試験用。
    bool osl_synthetic_oracle = false;
    // 暫定比較。局面から駒番号を再構成し、根からの番号は維持しない。
    bool osl_escape_order = false;
    const std::vector<OslHistoryMove>* osl_move_history = nullptr;
    // 検証対象の局面に同期した本家の駒番号。検証器内ではコピーして追跡する。
    const OslPieceNumbers* osl_piece_numbers = nullptr;
    void* osl_dag_context = nullptr;
    void (*osl_dag_unresolved)(void*, const Position&, const Record&,
                               const std::vector<OracleDagVisit>&) = nullptr;
#endif
};
struct OracleVerifyResult {
    OracleVerifyStatus status = OracleVerifyStatus::Incomplete;
    Record record;
    std::uint64_t nodes = 0;
    std::vector<Move> line{};
    bool line_complete = true; // falseなら証明はあるが、lineは末尾まで復元されていない。
    bool direct_short_proof = false; // 検証の根で短手数探索だけにより証明した。
};

// 同じ盤面の証明オラクルを攻方の候補手として使い、対象局面の全応手を再検証する。
// 手順が不足・循環した場合はIncompleteであり、不詰や詰みとは断定しない。
// 異なる盤面では両局面を合法手で追跡できる範囲に限る。表への保存・並列探索は未接続。
// 比較用ビルドでは、本家の合成キーを使う実験を別途有効にできる。
template<typename Records>
class BasicOracleProofVerifier {
   public:
    OracleVerifyResult verify(Position& pos, const Records& records, std::uint64_t node_limit,
                              int depth_limit, const std::atomic<bool>* stop = nullptr,
                              OracleVerifierConfig config = {}) {
        return run(pos, nullptr, records, node_limit, depth_limit, stop, config);
    }

    // oracle_posは証明元、posは検証対象。双方の局面は呼び出し前後で変わらない。
    OracleVerifyResult verify_guided(Position& pos, Position& oracle_pos, const Records& records,
                                     std::uint64_t node_limit, int depth_limit,
                                     const std::atomic<bool>* stop = nullptr,
                                     OracleVerifierConfig config = {}) {
        if (&pos == &oracle_pos)
            return {OracleVerifyStatus::Unsupported, Record(pos.hand_of(BLACK), pos.hand_of(WHITE)), 0};
        return run(pos, &oracle_pos, records, node_limit, depth_limit, stop, config);
    }

   private:
    OracleVerifyResult run(Position& pos, Position* oracle_pos, const Records& records,
                           std::uint64_t node_limit, int depth_limit, const std::atomic<bool>* stop,
                           OracleVerifierConfig config) {
        records_ = &records;
        oracle_pos_ = oracle_pos;
        config_ = config;
        attack_ = pos.side_to_move();
        limit_ = node_limit;
        depth_limit_ = depth_limit;
        nodes_ = 0;
        stop_ = stop;
        visited_.clear();
        precheck_only_ = false;
#if defined(GPS_DFPN_TRACE_COMPARE)
        synthetic_oracle_.reset();
        piece_numbers_ = config.osl_piece_numbers ? std::optional<OslPieceNumbers>(*config.osl_piece_numbers)
                                                  : std::nullopt;
        move_history_ = config.osl_move_history ? *config.osl_move_history : std::vector<OslHistoryMove>{};
        osl_path_.reset();
        if (config.osl_native_path_visits && !move_history_.empty())
        {
            const Move first = move_history_.front().move;
            if (well_formed_oracle_move(first))
            {
                osl_path_.emplace(color_of(first.moved_after_piece()));
                for (const auto& item : move_history_)
                {
                    if (!well_formed_oracle_move(item.move)
                        || color_of(item.move.moved_after_piece()) != osl_path_->turn())
                    {
                        osl_path_.reset();
                        break;
                    }
                    osl_path_->push(item.move);
                }
                if (osl_path_ && osl_path_->turn() != pos.side_to_move())
                    osl_path_.reset();
            }
        }
        if (config.osl_synthetic_oracle && oracle_pos) {
            synthetic_oracle_ = PredecessorKey{oracle_pos->board_key(),
                {oracle_pos->hand_of(BLACK), oracle_pos->hand_of(WHITE)}, oracle_pos->side_to_move()};
            synthetic_board_.reset(*oracle_pos);
        }
#endif
        Record initial(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (depth_limit < 0 || pos.square<KING>(~attack_) == SQ_NB
            || (config.ancestor_paths && config.ancestor_paths->attack() != attack_)
            || (config.visit_paths && (config.visit_paths != config.ancestor_paths
                                       || config.initial_distance < 0
                                       || config.initial_distance >= PathRecord::MaxDistance
                                       || depth_limit >= PathRecord::MaxDistance - config.initial_distance))
            || (oracle_pos && (oracle_pos->side_to_move() != attack_
                               || oracle_pos->square<KING>(~attack_) == SQ_NB)))
            return {OracleVerifyStatus::Unsupported, initial, 0};
        auto result = walk(pos, config_.preferred_last_move,
#if defined(GPS_DFPN_TRACE_COMPARE)
                           config_.preferred_last_move, 0, config_.osl_proof_limit
#else
                           Move::none(), 0, 1024
#endif
        );
        return {result.status, result.record, nodes_, std::move(result.line), result.line_complete, result.direct_short_proof};
    }

    struct Result {
        OracleVerifyStatus status;
        Record record;
        std::vector<Move> line{};
        bool line_complete = true;
        bool direct_short_proof = false;
#if defined(GPS_DFPN_TRACE_COMPARE)
        bool path_loop = false;
        // 本家が証明元の手を進めた後に未確定で戻り、直前手を更新した。
        bool native_predecessor_updated = false;
#endif
    };
    struct Visit { HASH_KEY board; Hand black; int distance;
#if defined(GPS_DFPN_TRACE_COMPARE)
        Move incoming;
#endif
    };

    // last_moveは証明元を問い合わせる手、target_last_moveは実際の対象局面に至った手。
    Result walk(Position& pos, Move last_move, Move target_last_move, int depth, std::int64_t proof_limit) {
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, empty};
        if (nodes_ >= limit_)
            return {OracleVerifyStatus::NodeLimit, empty};
        if (depth > depth_limit_)
            return {OracleVerifyStatus::DepthLimit, empty};
        const std::uint64_t node_start = nodes_;
        ++nodes_;
        config_.progress.publish(nodes_);
        const HASH_KEY board = pos.board_key();
        const Hand black = pos.hand_of(BLACK);
        bool check_ancestor = true;
#if defined(GPS_DFPN_TRACE_COMPARE)
        if (config_.osl_native_path_visits && config_.visit_paths
            && config_.ancestor_paths == config_.visit_paths)
            check_ancestor = false;
#endif
        if (check_ancestor && config_.ancestor_paths && config_.ancestor_paths->may_repeat(board, black))
            return {OracleVerifyStatus::Incomplete, empty};
        if (std::any_of(visited_.begin(), visited_.end(), [&](const Visit& v) {
                return v.board == board && v.black == black;
            }))
            return {OracleVerifyStatus::Incomplete, empty};
        // GCを呼ばない区間でのみ経路表を変更する。RAIIで停止・上限を含む
        // すべての復帰経路でvisitingを解除し、確保済み記録は表に残す。
        std::optional<NodeVisit> table_visit;
        if (config_.visit_paths)
        {
            if (config_.max_path_records && config_.visit_paths->size() >= config_.max_path_records
                && !config_.visit_paths->probe(board, black))
                return {OracleVerifyStatus::Incomplete, empty};
            // 既存記録により親の距離が短縮されている場合も、その値から進める。
            const int distance = visited_.empty() ? config_.initial_distance : visited_.back().distance + 1;
            table_visit.emplace(*config_.visit_paths, board, black, distance);
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (table_visit->status() == NodeVisitStatus::DominanceLoop
                && config_.osl_native_path_visits && osl_path_)
                table_visit->remember_loop(*osl_path_, empty);
#endif
            if (table_visit->status() != NodeVisitStatus::Ready)
                return {OracleVerifyStatus::Incomplete, empty};
        }
        visited_.push_back({board, black, table_visit ? table_visit->path_record().distance : 0
#if defined(GPS_DFPN_TRACE_COMPARE)
                            , target_last_move
#endif
        });
#if defined(GPS_DFPN_TRACE_COMPARE)
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
        ++(pos.side_to_move() == attack_ ? osl_node_counters.oracle_attack : osl_node_counters.oracle_defense);
#endif
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
        osl_node_event(pos.side_to_move() == attack_ ? 'a' : 'd', depth);
#endif
#endif
#if defined(GPS_DFPN_TRACE_COMPARE)
        bool reused_attack_proof = false;
#endif
        Result result = [&]() -> Result {
#if defined(GPS_DFPN_TRACE_COMPARE)
            // 本家は受方のオラクルに入ってから王手の有無を検査する。
            // 王手でない場合は表の証明を使わず、未確定として戻す。
            if (config_.osl_native_path_visits && pos.side_to_move() != attack_ && !pos.checkers())
                return {OracleVerifyStatus::Incomplete, empty};
            // 本家はオラクルの攻方局面に入るたび表を再照会し、確定済みなら戻る。
            // 受方の子を先読みした後に、別の応手で証明が追加される場合がある。
            if (config_.osl_reuse_unbounded_attack_entry && pos.side_to_move() == attack_)
            {
                const Record cached = records_->probe(pos);
                const Move best = cached.best_move;
                const bool valid_best = !best.is_ok() || (pos.pseudo_legal(best, true) && pos.legal(best)
                                                          && pos.gives_check(best));
                if (valid_best && cached.proof_disproof.is_checkmate_success()
                    && cached.pieces_type == RecordBase::PiecesType::Proof)
                {
                    // 本家は表で確定済みなら即座に戻り、別の持駒に再保存しない。
                    reused_attack_proof = true;
                    return {OracleVerifyStatus::Proven, cached, {}, false};
                }
            }
            if (config_.osl_reuse_unbounded_defense && pos.side_to_move() != attack_)
            {
                const Record cached = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                if (cached.proof_disproof.is_checkmate_success()
                    && cached.pieces_type == RecordBase::PiecesType::Proof)
                    return {OracleVerifyStatus::Proven, cached, {}, false};
            }
#endif
            if (config_.reuse_defense_proof && pos.side_to_move() != attack_)
            {
                const Record cached = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                if (cached.proof_disproof == ProofDisproof::no_escape()
                    && cached.pieces_type == RecordBase::PiecesType::Proof)
                {
                    const auto escapes = generate_escape_moves(pos);
                    Record terminal(pos.hand_of(BLACK), pos.hand_of(WHITE));
                    if (set_defense_leaf(pos, escapes, terminal))
                        return {OracleVerifyStatus::Proven, terminal};
                }
            }
            return pos.side_to_move() == attack_ ? attack(pos, last_move, depth, proof_limit)
                                                : defense(pos, depth, proof_limit);
        }();
#if defined(GPS_DFPN_TRACE_COMPARE)
        if (result.path_loop && table_visit && osl_path_)
            table_visit->remember_loop(*osl_path_, result.record);
        if (result.native_predecessor_updated)
            result.record.set_last_move(target_last_move,
                                        target_last_move.is_ok() ? pos.captured_piece() : PIECE_NB);
        if (config_.osl_proof_budget && result.status == OracleVerifyStatus::Incomplete)
        {
            const Record prior = records_->probe(board, black, pos.hand_of(WHITE));
            if (!prior.proof_disproof.is_final())
                result.record.proof_disproof = prior.proof_disproof;
        }
#endif
        if (depth > 0 && pos.side_to_move() == attack_ && result.status == OracleVerifyStatus::Proven
            && !result.direct_short_proof && config_.on_proven
#if defined(GPS_DFPN_TRACE_COMPARE)
            && !reused_attack_proof
#endif
        )
        {
            result.record.set_last_move(target_last_move,
                                        target_last_move.is_ok() ? pos.captured_piece() : PIECE_NB);
            config_.on_proven(config_.proven_context, pos, result.record, depth_limit_ - depth,
                              nodes_ - node_start);
        }
        visited_.pop_back();
        return result;
    }

#if defined(GPS_DFPN_TRACE_COMPARE)
    void trace_unresolved_oracle(const Position& pos) const {
        if (!config_.osl_dag_unresolved || visited_.empty())
            return;
        const Record prior = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (prior.proof_disproof.is_final() || !prior.last_move.is_ok()
            || same_dag_predecessor(prior.last_move, prior.last_captured,
                                    visited_.back().incoming, pos.captured_piece())
            || std::max(prior.proof_disproof.proof(), prior.proof_disproof.disproof()) < 128)
            return;
        std::vector<OracleDagVisit> frames;
        frames.reserve(visited_.size());
        for (const auto& v : visited_) frames.push_back({v.board, v.black, v.incoming});
        config_.osl_dag_unresolved(config_.osl_dag_context, pos, prior, frames);
    }
#endif

    bool can_move(const Position& pos, int depth) const {
        if (depth >= depth_limit_)
            return false;
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0
            || (oracle_pos_ && oracle_pos_->remaining_state_capacity() == 0
#if defined(GPS_DFPN_TRACE_COMPARE)
                && !synthetic_oracle_
#endif
                ))
            return false;
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        return true;
    }

    Result attack(Position& pos, Move last_move, int depth, std::int64_t proof_limit) {
        Record result(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (config_.osl_attack_three_ply_precheck && depth_limit_ - depth >= 3)
        {
            const Record target = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            if (target.node_count == 0 && !target.proof_disproof.is_final())
            {
#if defined(GPS_DFPN_TRACE_COMPARE)
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                ++osl_node_counters.oracle_a3;
#endif
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                osl_node_event('3', depth);
#endif
#endif
                auto checked = try_one_ply(pos, depth, true);
                if (checked.status != OracleVerifyStatus::Incomplete)
                    return checked;
            }
        }
        // 証明元に対応する応手がない場合は、事前探索だけを行う。
        if (precheck_only_)
            return {OracleVerifyStatus::Incomplete, result};
        const Position& source = oracle_pos_ ? *oracle_pos_ : pos;
        const Record oracle =
#if defined(GPS_DFPN_TRACE_COMPARE)
          synthetic_oracle_ && !synthetic_board_.representable()
            ? Record(synthetic_oracle_->stands[BLACK], synthetic_oracle_->stands[WHITE]) :
          synthetic_oracle_ ? records_->find_proof_oracle(synthetic_oracle_->board, synthetic_oracle_->stands[BLACK],
                                                          synthetic_oracle_->stands[WHITE], last_move,
                                                          pos.captured_piece()) :
#endif
          records_->find_proof_oracle(source.board_key(), source.hand_of(BLACK), source.hand_of(WHITE), last_move,
                                      pos.captured_piece());
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, result};
        const Move source_check = oracle.best_move;
        bool unique_alternate = false;
#if defined(GPS_DFPN_TRACE_COMPARE)
        unique_alternate = config_.osl_unique_alternate_ray;
#endif
        Move check = oracle_pos_ ? adjust_oracle_check(pos, source_check, unique_alternate
#if defined(GPS_DFPN_TRACE_COMPARE)
                                                       , piece_numbers_ ? &*piece_numbers_ : nullptr
#endif
                                                       ) : source_check;
        bool pawn_foul = false;
        bool native_noncheck = false;
#if defined(GPS_DFPN_TRACE_COMPARE)
        // 本家のOracleAdjustは、元の移動元が使える場合、王手でなくても
        // 合法な手を受方検証に渡す。受方側で必ず未確定として戻す。
        if (config_.osl_native_path_visits && !check.is_ok() && well_formed_oracle_move(source_check)
            && pos.pseudo_legal(source_check, true) && pos.legal(source_check) && !pos.gives_check(source_check))
        {
            check = source_check;
            native_noncheck = true;
        }
        // 本家のオラクルは打歩詰め候補も一手進め、応手なしを確認した後に
        // 反則と判定する。通常探索では合法手でないため従来どおり除外する。
        if (config_.osl_follow_pawn_foul && well_formed_oracle_move(source_check)
            && source_check.is_drop() && source_check.move_dropped_piece() == PAWN
            && color_of(source_check.moved_after_piece()) == pos.side_to_move()
            && has_pawn_drop_mate_candidate(pos))
        {
            const auto to = Attacks::pawnEffect(~pos.side_to_move(), pos.square<KING>(~pos.side_to_move()));
            if (to && source_check.to_sq() == to.lsb())
            {
                check = source_check;
                pawn_foul = true;
            }
        }
#endif
        if (!oracle.proof_disproof.is_checkmate_success() || !well_formed_oracle_move(check)
            || (!pawn_foul && (!pos.pseudo_legal(check, true) || !pos.legal(check)
                               || (!native_noncheck && !pos.gives_check(check)))))
            return try_one_ply(pos, depth);
        if (oracle_pos_
#if defined(GPS_DFPN_TRACE_COMPARE)
            && !synthetic_oracle_
#endif
            )
        {
            const auto source_checks = generate_check_moves(*oracle_pos_);
            if (std::find(source_checks.moves.begin(), source_checks.moves.end(), source_check)
                == source_checks.moves.end())
                return try_one_ply(pos, depth);
        }
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, result};
        const Piece captured = pos.piece_on(check.to_sq());
#if defined(GPS_DFPN_TRACE_COMPARE)
        const auto priorSynthetic = synthetic_oracle_;
        if (synthetic_oracle_)
        {
            synthetic_oracle_ = successor_key(synthetic_oracle_->board, synthetic_oracle_->stands,
                                              synthetic_oracle_->turn, check, captured);
            if (!synthetic_oracle_)
            {
                synthetic_oracle_ = priorSynthetic;
                return {OracleVerifyStatus::Incomplete, result};
            }
            synthetic_board_.apply(check, captured, 1);
        }
        move_history_.push_back({check, captured != NO_PIECE});
        if (osl_path_) osl_path_->push(check);
#endif
#if defined(GPS_DFPN_TRACE_COMPARE)
        std::optional<OslPieceNumbers::Undo> number_undo;
        if (piece_numbers_ && !(number_undo = piece_numbers_->apply(check)))
        {
            move_history_.pop_back();
            if (osl_path_) osl_path_->pop(check);
            if (priorSynthetic)
                synthetic_board_.apply(check, captured, -1);
            synthetic_oracle_ = priorSynthetic;
            return {OracleVerifyStatus::Incomplete, result};
        }
#endif
        pos.do_move(check);
        if (oracle_pos_
#if defined(GPS_DFPN_TRACE_COMPARE)
            && !synthetic_oracle_
#endif
            )
            oracle_pos_->do_move(source_check);
#if defined(GPS_DFPN_TRACE_COMPARE)
        std::optional<Result> cached_child;
        if (config_.osl_reuse_unbounded_defense && !native_noncheck)
        {
            const Record cached = records_->probe(pos);
            const Move best = cached.best_move;
            const bool valid_best = !best.is_ok() || (pos.pseudo_legal(best, true) && pos.legal(best));
            const bool repeating = (config_.ancestor_paths
                                    && config_.ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)))
              || std::any_of(visited_.begin(), visited_.end(), [&](const Visit& v) {
                     return v.board == pos.board_key() && v.black == pos.hand_of(BLACK);
                 });
            // 本家の比較設定では、確定済みの子は循環記録より優先する。
            // 通常の検証では従来どおり祖先の循環候補を保守的に扱う。
            const bool native_final_priority = config_.osl_native_path_visits && config_.visit_paths
                                            && config_.visit_paths == config_.ancestor_paths;
            if ((!repeating || native_final_priority) && valid_best && cached.proof_disproof.is_checkmate_success()
                && cached.pieces_type == RecordBase::PiecesType::Proof)
                cached_child = Result{OracleVerifyStatus::Proven, cached, {}, false};
            else if (valid_best && cached.proof_disproof.is_checkmate_fail())
                // 本家は確定した不詰も受方オラクルへ再入場しない。
                // 循環記録があっても、この候補を不成立とするだけで
                // 親局面の不詰や詰みは確定しない。
                cached_child = Result{OracleVerifyStatus::Incomplete, cached};
        }
        // 本家は未確定の子について、訪問中だけでなく同一手順の循環記録も確認する。
        if (!cached_child && config_.osl_native_path_visits && config_.visit_paths && osl_path_)
            if (const auto* child_path = config_.visit_paths->probe(pos.board_key(), pos.hand_of(BLACK)))
                if (child_path->is_loop(*osl_path_, false))
                    cached_child = Result{OracleVerifyStatus::Incomplete, Record(pos.hand_of(BLACK), pos.hand_of(WHITE))};
        auto child = cached_child ? std::move(*cached_child) : walk(pos,
#else
        auto child = walk(pos,
#endif
#if defined(GPS_DFPN_TRACE_COMPARE)
                          synthetic_oracle_ ? check :
#endif
                          oracle_pos_ ? source_check : check, check, depth + 1, proof_limit);
        if (oracle_pos_
#if defined(GPS_DFPN_TRACE_COMPARE)
            && !synthetic_oracle_
#endif
            )
            oracle_pos_->undo_move(source_check);
        pos.undo_move(check);
#if defined(GPS_DFPN_TRACE_COMPARE)
        if (number_undo) piece_numbers_->undo(*number_undo);
        move_history_.pop_back();
        if (osl_path_) osl_path_->pop(check);
        if (priorSynthetic)
            synthetic_board_.apply(check, captured, -1);
        synthetic_oracle_ = priorSynthetic;
#endif
        if (child.status != OracleVerifyStatus::Proven)
        {
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (child.status == OracleVerifyStatus::Incomplete)
                trace_unresolved_oracle(pos);
#endif
            Result incomplete{child.status, result};
#if defined(GPS_DFPN_TRACE_COMPARE)
            incomplete.native_predecessor_updated = config_.osl_native_path_visits
                                                 && child.status == OracleVerifyStatus::Incomplete;
#endif
            return incomplete;
        }
        if (!result_after_move(child.record.proof_disproof, check).is_checkmate_success())
        {
#if defined(GPS_DFPN_TRACE_COMPARE)
            trace_unresolved_oracle(pos);
#endif
            Result incomplete{OracleVerifyStatus::Incomplete, result};
#if defined(GPS_DFPN_TRACE_COMPARE)
            incomplete.native_predecessor_updated = config_.osl_native_path_visits;
#endif
            return incomplete;
        }
        set_checkmate_attack(result, attack_, child.record, check, captured);
        child.line.insert(child.line.begin(), check);
        return {OracleVerifyStatus::Proven, result, std::move(child.line), child.line_complete};
    }

    Result try_one_ply(Position& pos, int depth, bool precheck_three_ply = false) {
        Record empty(pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (!precheck_three_ply && !config_.one_ply_fallback && !config_.three_ply_fallback)
            return {OracleVerifyStatus::Incomplete, empty};
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, empty};
        const bool three_ply = (precheck_three_ply || config_.three_ply_fallback) && depth_limit_ - depth >= 3;
#if defined(GPS_DFPN_TRACE_COMPARE)
        // 本家の固定深さ事前探索は局面履歴を受け取らない。比較設定では
        // 経路依存の除外を行わず、本家と同じ証明を返す。
        const bool native_precheck = precheck_three_ply && config_.osl_native_path_visits;
#else
        constexpr bool native_precheck = false;
#endif
        // 検証器自身の経路も短手数探索に渡し、内部での循環を証明に使わない。
        // visit_pathsを使う場合、visited_の各局面は祖先表で訪問中として保持されている。
        const bool need_local_paths = !config_.visit_paths;
        PathTable local_paths(attack_);
        if (three_ply && need_local_paths)
            for (const auto& visit : visited_)
            {
                LoopToDominance loop;
                local_paths.allocate(visit.board, visit.black, 0, loop).visiting = true;
            }
        // OSL比較時は３手探索の最初の王手も生成順を揃える。
        // 局面からの駒番号再構成なので、全履歴で本家と一致する保証はない。
        const auto numbers = three_ply && config_.osl_immediate_order
#if defined(GPS_DFPN_TRACE_COMPARE)
          ? (piece_numbers_ ? piece_numbers_ : OslPieceNumbers::from_position(pos)) : std::nullopt;
#else
          ? OslPieceNumbers::from_position(pos) : std::nullopt;
#endif
        const auto proof = three_ply
          ? find_three_ply_mate(pos, limit_ - nodes_, stop_,
                                {config_.progress.value, config_.progress.base + nodes_},
                                native_precheck ? nullptr : config_.ancestor_paths,
                                numbers ? &*numbers : nullptr,
                                native_precheck || !need_local_paths ? nullptr : &local_paths,
                                config_.osl_immediate_order, config_.osl_immediate_filter)
          : find_one_ply_mate(pos, limit_ - nodes_, stop_,
                              {config_.progress.value, config_.progress.base + nodes_});
        nodes_ += proof.nodes;
        config_.progress.publish(nodes_);
        if (proof.status == ShortMateStatus::Found)
        {
            if (config_.ancestor_paths && !native_precheck)
            {
                const Move mate = proof.record.best_move;
                pos.do_move(mate);
                const bool repeats = config_.ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK));
                pos.undo_move(mate);
                if (repeats)
                    return {OracleVerifyStatus::Incomplete, empty};
            }
            return {OracleVerifyStatus::Proven, proof.record, proof.line, true, true};
        }
        if (proof.status == ShortMateStatus::NodeLimit)
            return {OracleVerifyStatus::NodeLimit, empty};
        if (proof.status == ShortMateStatus::PlyLimit)
            return {OracleVerifyStatus::DepthLimit, empty};
        if (proof.status == ShortMateStatus::Stopped)
            return {OracleVerifyStatus::Stopped, empty};
        if (proof.status == ShortMateStatus::Unsupported)
            return {OracleVerifyStatus::Unsupported, empty};
        return {OracleVerifyStatus::Incomplete, empty};
    }

    Result defense(Position& pos, int depth, std::int64_t proof_limit) {
        Record result(pos.hand_of(BLACK), pos.hand_of(WHITE));
        auto escapes = generate_escape_moves(pos);
#if defined(GPS_DFPN_TRACE_COMPARE)
        const auto canonical_moves = config_.osl_reuse_solved
          ? generate_escape_moves(pos, config_.osl_canonical_move_order).moves : std::vector<Move>{};
        if (config_.osl_escape_order)
        {
            // 根からの番号を使い、指定がない呼び出しでは局面から再構成する。
            const auto numbers = piece_numbers_ ? piece_numbers_ : OslPieceNumbers::from_position(pos);
            // 保存済みの升がないときは、直近３手が取り返しならその移動先を使う。
            const Record prior = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            const Square king = pos.square<KING>(pos.side_to_move());
            const Square recorded = osl_recorded_delay_square(king, prior.last_to, move_history_);
            const Square last_to = recorded != king ? recorded : SQ_NB;
            if (numbers)
                if (auto ordered = osl_escape_dfpn_order(pos, *numbers, escapes.moves, last_to))
                    escapes.moves = std::move(*ordered);
        }
#endif
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {OracleVerifyStatus::Stopped, result};
        if (!escapes.in_check)
            return {OracleVerifyStatus::Incomplete, result};
        if (escapes.moves.empty())
        {
            if (!set_defense_leaf(pos, escapes, result))
                return {OracleVerifyStatus::Incomplete, result};
            return {OracleVerifyStatus::Proven, result};
        }
        if (escapes.moves.size() > MAX_MOVES)
            return {OracleVerifyStatus::Unsupported, result};
        if (!can_move(pos, depth))
            return {OracleVerifyStatus::DepthLimit, result};
#if defined(GPS_DFPN_TRACE_COMPARE)
        std::vector<bool> previously_solved(escapes.moves.size(), false);
        if (config_.osl_reuse_solved)
        {
            Record prior = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            const auto order = RecordMoveOrder::make(canonical_moves, escapes.moves);
            if (!prior.proof_disproof.is_final() && prior.solved.count() && order && order->to_ordered(prior))
            {
                result = prior;
                for (std::size_t i = 0; i < previously_solved.size(); ++i)
                    previously_solved[i] = prior.solved.test(i);
            }
        }
        // 本家は応手の再帰探索を始める前に全子局面を照会し、その結果を使う。
        // 各応手の直前に照会すると、先に調べた別の応手が追加した証明まで
        // 参照してしまい、本家と探索順やノード数が変わる。
        std::vector<Record> cached_children;
        if (config_.osl_reuse_unbounded_attack)
        {
            cached_children.reserve(escapes.moves.size());
            for (Move escape : escapes.moves)
            {
                pos.do_move(escape);
                cached_children.push_back(records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE)));
                pos.undo_move(escape);
            }
        }
#endif
        std::vector<std::optional<ShortMateResult>> immediate;
        if (config_.osl_defense_one_ply && depth_limit_ - depth >= 2
            && records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE)).node_count == 0)
        {
            immediate.resize(escapes.moves.size());
            PathTable local_paths(attack_);
            const bool need_local_paths = !config_.visit_paths;
            if (need_local_paths)
                for (const auto& visit : visited_)
                {
                    LoopToDominance loop;
                    local_paths.allocate(visit.board, visit.black, 0, loop).visiting = true;
                }
            for (std::size_t i = 0; i < escapes.moves.size(); ++i)
            {
#if defined(GPS_DFPN_TRACE_COMPARE)
                if (previously_solved[i]) continue;
#endif
                if (stop_ && stop_->load(std::memory_order_relaxed))
                    return {OracleVerifyStatus::Stopped, result};
                if (nodes_ >= limit_)
                    return {OracleVerifyStatus::NodeLimit, result};
                pos.do_move(escapes.moves[i]);
#if defined(GPS_DFPN_TRACE_COMPARE)
                // 本家のD2は全応手を下見してから、同一手順の循環を検査する。
                // この比較設定では、下見中に経路候補だけで打ち切らない。
                const bool native_precheck = config_.osl_native_path_visits && config_.visit_paths && osl_path_;
#else
                constexpr bool native_precheck = false;
#endif
                const bool repeats = (need_local_paths && local_paths.may_repeat(pos.board_key(), pos.hand_of(BLACK)))
                  || (config_.ancestor_paths && config_.ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)));
                if (repeats && !native_precheck)
                {
                    pos.undo_move(escapes.moves[i]);
                    return {OracleVerifyStatus::Incomplete, result};
                }
                const Record child_record = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                if (child_record.node_count == 0)
                {
#if defined(GPS_DFPN_TRACE_COMPARE)
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                    ++osl_node_counters.oracle_d2;
#endif
#if !defined(GPS_DFPN_NO_TRACE_COUNT)
                    osl_node_event('2', depth);
#endif
#endif
                    ++nodes_;
                    config_.progress.publish(nodes_);
                    auto proof = find_one_ply_mate(pos, limit_ - nodes_, stop_,
                        {config_.progress.value, config_.progress.base + nodes_}, native_precheck ? nullptr : config_.ancestor_paths,
                        nullptr, nullptr, nullptr, config_.osl_immediate_filter,
                        native_precheck || !need_local_paths ? nullptr : &local_paths,
                        config_.osl_immediate_order);
                    nodes_ += proof.nodes;
                    config_.progress.publish(nodes_);
                    pos.undo_move(escapes.moves[i]);
                    if (proof.status == ShortMateStatus::Stopped) return {OracleVerifyStatus::Stopped, result};
                    if (proof.status == ShortMateStatus::NodeLimit) return {OracleVerifyStatus::NodeLimit, result};
                    if (proof.status == ShortMateStatus::PlyLimit) return {OracleVerifyStatus::DepthLimit, result};
                    if (proof.status == ShortMateStatus::Unsupported) return {OracleVerifyStatus::Unsupported, result};
                    if (proof.status == ShortMateStatus::Found) immediate[i] = std::move(proof);
                }
                else
                    pos.undo_move(escapes.moves[i]);
            }
        }
#if defined(GPS_DFPN_TRACE_COMPARE)
        // 本家の受方オラクルは、全応手の下見を終えた後、同一手順の
        // 循環を検査する。循環した親手順は手順表に記録して未確定で返す。
        if (config_.osl_native_path_visits && config_.visit_paths && osl_path_
            && cached_children.size() == escapes.moves.size())
        {
            for (std::size_t i = 0; i < escapes.moves.size(); ++i)
            {
                if (previously_solved[i]) continue;
                PathEncoding child_path = *osl_path_;
                child_path.push(escapes.moves[i]);
                pos.do_move(escapes.moves[i]);
                const auto* entry = config_.visit_paths->probe(pos.board_key(), pos.hand_of(BLACK));
                const bool final = cached_children[i].proof_disproof.is_final()
                                || (!immediate.empty() && immediate[i].has_value());
                const bool loop = entry && entry->is_loop(child_path, final);
                pos.undo_move(escapes.moves[i]);
                if (loop)
                    return {OracleVerifyStatus::Incomplete, result, {}, false, false, true};
            }
        }
#endif
        std::vector<Move> longest;
        bool longest_complete = true;
#if defined(GPS_DFPN_TRACE_COMPARE)
        bool reused_attack = false;
#endif
        bool unresolved = false;
#if defined(GPS_DFPN_TRACE_COMPARE)
        std::int64_t sum_proof = 0;
        if (config_.osl_proof_budget)
            proof_limit = std::min<std::int64_t>(proof_limit, 1024);
#endif
        for (std::size_t i = 0; i < escapes.moves.size(); ++i)
        {
            const Move escape = escapes.moves[i];
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (previously_solved[i])
            {
                reused_attack = true; // 再利用した証明の手順長は不明。
                continue;
            }
#endif
#if defined(GPS_DFPN_TRACE_COMPARE)
            const bool synthetic = bool(synthetic_oracle_);
#else
            constexpr bool synthetic = false;
#endif
            if (!immediate.empty() && immediate[i])
            {
                if (!add_checkmate_child_in_defense(result, immediate[i]->record, i))
                    return {OracleVerifyStatus::Incomplete, result};
                auto line = immediate[i]->line;
                line.insert(line.begin(), escape);
                if (line.size() > longest.size())
                {
                    longest = std::move(line);
                    longest_complete = true;
                }
                continue;
            }
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (config_.osl_reuse_unbounded_attack)
            {
                // 本家は証明元の追跡可能性を判定する前に、対象の子を局面表で照会する。
                pos.do_move(escape);
                const Record& cached = cached_children[i];
                const Move best = cached.best_move;
                const bool valid_best = !best.is_ok() || (pos.pseudo_legal(best, true) && pos.legal(best)
                                                           && pos.gives_check(best));
                const bool repeating = (config_.ancestor_paths
                                        && config_.ancestor_paths->may_repeat(pos.board_key(), pos.hand_of(BLACK)))
                  || std::any_of(visited_.begin(), visited_.end(), [&](const Visit& v) {
                         return v.board == pos.board_key() && v.black == pos.hand_of(BLACK);
                     });
                pos.undo_move(escape);
                if (!repeating && valid_best && cached.proof_disproof.is_checkmate_success()
                    && cached.pieces_type == RecordBase::PiecesType::Proof)
                {
                    if (!add_checkmate_child_in_defense(result, cached, i))
                        return {OracleVerifyStatus::Incomplete, result};
                    reused_attack = true;
                    continue;
                }
            }
#endif
            // 本家は短手数探索の後、証明元で打てない応手を未確定とする。
            // ここは実局面を使う近似であり、捕獲駒が異なる経路では本家と異なり得る。
            if (config_.osl_traceable_drops && oracle_pos_ && escape.is_drop()
                && !hand_exists(
#if defined(GPS_DFPN_TRACE_COMPARE)
                    synthetic ? synthetic_oracle_->stands[~attack_] :
#endif
                    oracle_pos_->hand_of(~attack_), escape.move_dropped_piece()))
            {
                if (!config_.osl_continue_after_unresolved)
                    return {OracleVerifyStatus::Incomplete, result};
                unresolved = true;
#if defined(GPS_DFPN_TRACE_COMPARE)
                if (config_.osl_proof_budget) ++sum_proof;
#endif
                continue;
            }
            // OSLでは未確定が出た後、攻方が利かせている一部の応手を省く。
            // 省いた場合もunresolvedは残るため、この局面を詰みとはしない。
            if (unresolved && effect_count(pos, attack_, escape.to_sq()))
            {
                const int defenders = effect_count(pos, ~attack_, escape.to_sq());
                if (defenders == 0 || (defenders == 1 && !escape.is_drop()))
                    continue;
            }
            Move source_escape = escape;
            if (oracle_pos_ && !synthetic)
            {
                source_escape = Move::none();
                for (Move candidate : MoveList<LEGAL_ALL>(*oracle_pos_))
                    if (candidate.to_sq() == escape.to_sq() && candidate.is_drop() == escape.is_drop()
                        && candidate.moved_after_piece() == escape.moved_after_piece()
                        && (candidate.is_drop() ? candidate.move_dropped_piece() == escape.move_dropped_piece()
                                                : candidate.from_sq() == escape.from_sq()
                                                    && candidate.is_promote() == escape.is_promote()))
                    {
                        source_escape = candidate;
                        break;
                    }
                if (!source_escape.is_ok() && !config_.verify_unmatched_defense
                    && !config_.osl_attack_three_ply_precheck)
                {
                    if (!config_.osl_continue_after_unresolved)
                        return {OracleVerifyStatus::Incomplete, result};
                    unresolved = true;
#if defined(GPS_DFPN_TRACE_COMPARE)
                    if (config_.osl_proof_budget) ++sum_proof;
#endif
                    continue;
                }
            }
#if defined(GPS_DFPN_TRACE_COMPARE)
            const auto priorSynthetic = synthetic_oracle_;
            const Piece synthetic_captured = pos.piece_on(escape.to_sq());
            if (synthetic)
            {
                synthetic_oracle_ = successor_key(synthetic_oracle_->board, synthetic_oracle_->stands,
                                                  synthetic_oracle_->turn, escape, pos.piece_on(escape.to_sq()));
                if (!synthetic_oracle_)
                {
                    synthetic_oracle_ = priorSynthetic;
                    if (!config_.osl_continue_after_unresolved)
                        return {OracleVerifyStatus::Incomplete, result};
                    unresolved = true;
                    if (config_.osl_proof_budget) ++sum_proof;
                    continue;
                }
                synthetic_board_.apply(escape, synthetic_captured, 1);
            }
            move_history_.push_back({escape, !escape.is_drop() && pos.piece_on(escape.to_sq()) != NO_PIECE});
            if (osl_path_) osl_path_->push(escape);
#endif
#if defined(GPS_DFPN_TRACE_COMPARE)
            std::optional<OslPieceNumbers::Undo> number_undo;
            if (piece_numbers_ && !(number_undo = piece_numbers_->apply(escape)))
            {
                move_history_.pop_back();
                if (osl_path_) osl_path_->pop(escape);
                if (priorSynthetic)
                    synthetic_board_.apply(escape, synthetic_captured, -1);
                synthetic_oracle_ = priorSynthetic;
                return {OracleVerifyStatus::Incomplete, result};
            }
#endif
            pos.do_move(escape);
            Position* saved_oracle = oracle_pos_;
            const bool unmatched = oracle_pos_ && !synthetic && !source_escape.is_ok();
            const bool saved_precheck_only = precheck_only_;
            if (unmatched)
            {
                oracle_pos_ = nullptr;
                precheck_only_ = !config_.verify_unmatched_defense;
            }
            else if (oracle_pos_ && !synthetic)
                oracle_pos_->do_move(source_escape);
            auto child = walk(pos, (unmatched || synthetic) ? escape : source_escape, escape, depth + 1,
#if defined(GPS_DFPN_TRACE_COMPARE)
                              config_.osl_proof_budget ? proof_limit - sum_proof : proof_limit
#else
                              proof_limit
#endif
            );
            if (unmatched)
            {
                oracle_pos_ = saved_oracle;
                precheck_only_ = saved_precheck_only;
            }
            else if (oracle_pos_ && !synthetic)
                oracle_pos_->undo_move(source_escape);
            pos.undo_move(escape);
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (number_undo) piece_numbers_->undo(*number_undo);
            move_history_.pop_back();
            if (osl_path_) osl_path_->pop(escape);
            if (priorSynthetic)
                synthetic_board_.apply(escape, synthetic_captured, -1);
            synthetic_oracle_ = priorSynthetic;
#endif
            if (child.status != OracleVerifyStatus::Proven)
            {
                if (child.status != OracleVerifyStatus::Incomplete || !config_.osl_continue_after_unresolved)
                    return {child.status, result};
                unresolved = true;
#if defined(GPS_DFPN_TRACE_COMPARE)
                if (config_.osl_proof_budget)
                {
                    sum_proof += child.record.proof_disproof.proof();
                    if (sum_proof > proof_limit) break;
                }
#endif
                continue;
            }
            if (!add_checkmate_child_in_defense(result, child.record, i))
                return {OracleVerifyStatus::Incomplete, result};
            child.line.insert(child.line.begin(), escape);
            if (child.line.size() > longest.size())
            {
                longest = std::move(child.line);
                longest_complete = child.line_complete;
            }
#if defined(GPS_DFPN_TRACE_COMPARE)
            // 打てない合駒で上限を超えた後、本家は次の応手が証明済みでも戻る。
            if (config_.osl_proof_budget && sum_proof > proof_limit)
                break;
#endif
        }
        if (unresolved)
        {
#if defined(GPS_DFPN_TRACE_COMPARE)
            trace_unresolved_oracle(pos);
#endif
            return {OracleVerifyStatus::Incomplete, result};
        }
        result.proof_disproof = ProofDisproof::checkmate();
        set_checkmate_defense(result, attack_, unblockable_check(pos));
#if defined(GPS_DFPN_TRACE_COMPARE)
        longest_complete &= !reused_attack;
#endif
        return {OracleVerifyStatus::Proven, result, std::move(longest), longest_complete};
    }

    const Records* records_ = nullptr;
    Position* oracle_pos_ = nullptr;
    bool precheck_only_ = false;
    OracleVerifierConfig config_;
#if defined(GPS_DFPN_TRACE_COMPARE)
    std::optional<PredecessorKey> synthetic_oracle_;
    SyntheticOracleBoard synthetic_board_;
    std::vector<OslHistoryMove> move_history_;
    std::optional<OslPieceNumbers> piece_numbers_;
    std::optional<PathEncoding> osl_path_;
#endif
    const std::atomic<bool>* stop_ = nullptr;
    Color attack_ = BLACK;
    std::uint64_t limit_ = 0, nodes_ = 0;
    int depth_limit_ = 0;
    std::vector<Visit> visited_;
};

using OracleProofVerifier = BasicOracleProofVerifier<RecordTable>;

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ORACLE_VERIFIER_H_INCLUDED
