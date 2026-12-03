// Experimental, conservative full-width proof reconstruction with retained history.
#ifndef GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
#define GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
#include "../../attacks.h"
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
#include "check_moves.h"
#include "exact_repetition_history.h"
#include "proof_line.h"
#include "repetition_history.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 同一の履歴・同一の指し手列について検証された証明木のみを渡す。
// mate_boundはその枝の全応手を含む詰み手数の上限。未証明なら負値を返す。
// refutedは証明木の探索深さ以内では詰まないことを示す。
struct HistoryProofReuse {
    const void* root = nullptr;
    Move (*preferred)(const void* node) = nullptr;
    const void* (*child)(const void* node, Move move) = nullptr;
    int (*mate_bound)(const void* node) = nullptr;
    bool (*refuted)(const void* node) = nullptr;
    int proof_depth = -1;
};

// 両者が連続王手の場合や、玉方だけが連続王手の場合は未確定とする。
inline bool fourfold_definitely_not_mate(FourfoldCheck checking, Color attacker) {
    return checking == FourfoldCheck::Neither
        || (checking == FourfoldCheck::BlackOnly && attacker == BLACK)
        || (checking == FourfoldCheck::WhiteOnly && attacker == WHITE);
}

// 試験用の全幅探索。履歴から確実に詰みでないと判定できない循環は未確定にする。
// 履歴の切り詰めを検出できないため、Solverから呼ぶときは事前に履歴を再生・検証する。
class HistoryBoundedProof {
   public:
    ProofLine run(Position& pos, int max_plies, std::uint64_t node_limit,
                  std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
                  const std::vector<ExactHistoryPosition>* replayed_history = nullptr,
                  bool adjudicate_repetition = false, std::atomic<std::uint64_t>* progress = nullptr,
                  Move root_hint = Move::none(), std::vector<Move>* best_proven = nullptr,
                  bool stop_at_first_mate = false, const std::vector<Move>* line_hint = nullptr,
                  const HistoryProofReuse* tree_hint = nullptr
#if defined(GPS_DFPN_RESERVE_STUDY)
                  , PieceType reserved_piece = NO_PIECE_TYPE
#endif // defined(GPS_DFPN_RESERVE_STUDY)
                  , bool restrict_root_to_hint = false
                  ) {
        nodes_ = 0;
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        nested_interposition_seen_ = false;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        root_plies_ = max_plies;
        root_hint_ = root_hint;
        restrict_root_to_hint_ = restrict_root_to_hint;
        root_hint_used_ = false;
        line_hint_ = line_hint;
        line_hint_uses_ = 0;
        tree_hint_ = tree_hint;
#if defined(GPS_DFPN_RESERVE_STUDY)
        reserved_piece_ = reserved_piece;
        // 通常探索の証明木が予約中の駒を消費する可能性があるため、結果の省略に使わない。
        if (reserved_piece_ != NO_PIECE_TYPE) tree_hint_ = nullptr;
#endif // defined(GPS_DFPN_RESERVE_STUDY)
        tree_hint_uses_ = 0;
        proven_defenses_skipped_ = 0;
        refuted_attacks_skipped_ = 0;
        best_proven_ = best_proven;
        stop_at_first_mate_ = stop_at_first_mate;
        if (best_proven_) best_proven_->clear();
        progress_ = progress;
        if (progress_) progress_->store(0, std::memory_order_relaxed);
        adjudicated_ = 0;
        limit_ = node_limit;
        stop_ = stop;
        exact_history_ = replayed_history != nullptr;
        adjudicate_ = adjudicate_repetition;
        attack_ = pos.side_to_move();
#if defined(GPS_DFPN_RESERVE_STUDY)
        if (reserved_piece_ != NO_PIECE_TYPE
            && (reserved_piece_ < PAWN || reserved_piece_ > GOLD || !hand_count(pos.hand_of(attack_), reserved_piece_)))
            return {ProofLineStatus::HistoryUnsupported, {}};
#endif // defined(GPS_DFPN_RESERVE_STUDY)
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, {}};
        if (adjudicate_ && !exact_history_) return {ProofLineStatus::HistoryUnsupported, {}};
        if (max_plies < 0) return {ProofLineStatus::PlyLimit, {}};
        if (restrict_root_to_hint_ && !root_hint_.is_ok()) return {ProofLineStatus::InvalidMove, {}};
        if (pos.square<KING>(~attack_) == SQ_NB) return {ProofLineStatus::InvalidMove, {}};
        const auto initial = exact_history_
                           ? exactHistory_.start(pos, *replayed_history, history_limit, static_cast<std::size_t>(max_plies))
                           : history_.start(pos, history_limit, static_cast<std::size_t>(max_plies));
        if (initial == HistoryStatus::Fourfold) return {ProofLineStatus::Cycle, {}};
        if (initial != HistoryStatus::Ready) return {ProofLineStatus::HistoryUnsupported, {}};
        return search(pos, max_plies, 0, line_hint_ != nullptr, tree_hint_ ? tree_hint_->root : nullptr);
    }

    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t repetitions_adjudicated() const { return adjudicated_; }
    bool root_hint_used() const { return root_hint_used_; }
    std::size_t line_hint_uses() const { return line_hint_uses_; }
    std::size_t tree_hint_uses() const { return tree_hint_uses_; }
    std::size_t proven_defenses_skipped() const { return proven_defenses_skipped_; }
    std::size_t refuted_attacks_skipped() const { return refuted_attacks_skipped_; }
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    bool nested_interposition_seen() const { return nested_interposition_seen_; }
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)

   private:
    ProofLine search(Position& pos, int remaining, std::size_t ply, bool follows_hint, const void* tree_node) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return {ProofLineStatus::Stopped, {}};
        if (nodes_ >= limit_) return {ProofLineStatus::NodeLimit, {}};
        ++nodes_;
        if (progress_) progress_->store(nodes_, std::memory_order_relaxed);
        const bool attacking = pos.side_to_move() == attack_;
        if (!attacking && !pos.checkers()) return {ProofLineStatus::InvalidMove, {}};
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        // 末端も含めて合法な合駒が1手でもあれば、通常の基準を柿木の基準と同一視しない。
        if (!attacking && !nested_interposition_seen_) {
            auto checkers = pos.checkers();
            const auto king = pos.square<KING>(pos.side_to_move());
            if (checkers && !checkers.more_than_one() && king != SQ_NB) {
                const auto between = Attacks::between_exclusive_bb(king, checkers.pop_lsb());
                if (between) {
                    const MoveList<LEGAL_ALL> defenses(pos);
                    for (const Move move : defenses)
                        if (between.test(move.to_sq())) { nested_interposition_seen_ = true; break; }
                }
            }
        }
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
        // 残り0手では指し手列は使わない。玉方だけ合法応手の有無を調べる。
        // is_mated()は不成を省くが、合法応手が存在するかどうかは変わらない。
        if (remaining == 0)
            return {!attacking && pos.is_mated() ? ProofLineStatus::Complete : ProofLineStatus::MissingProof, {}};
        std::vector<Move> attack_moves;
        std::array<Move, MAX_MOVES> defense_moves;
        Move *first, *last;
        if (attacking)
        {
            attack_moves = generate_check_moves(pos).moves;
            first = attack_moves.empty() ? defense_moves.data() : attack_moves.data();
            last = first + attack_moves.size();
        }
        else
        {
            const MoveList<LEGAL_ALL> moves(pos);
            first = defense_moves.data();
            last = std::copy(moves.begin(), moves.end(), first);
        }
        const bool has_line_hint = follows_hint && ply < line_hint_->size();
        const bool has_tree_hint = !has_line_hint && tree_node && tree_hint_ && tree_hint_->preferred;
        const Move hint_move = has_line_hint ? (*line_hint_)[ply]
                             : has_tree_hint ? tree_hint_->preferred(tree_node)
                             : attacking && ply == 0 ? root_hint_ : Move::none();
        if (hint_move.is_ok())
        {
            // 候補は実際に生成された合法手だけ。前の手が異なれば以降の候補は使わない。
            const auto hint = std::find(first, last, hint_move);
            if (hint != last && hint != first)
            {
                std::rotate(first, hint, hint + 1);
                if (ply == 0) root_hint_used_ = true;
                if (has_line_hint) ++line_hint_uses_;
                if (has_tree_hint) ++tree_hint_uses_;
            }
        }
        if (!attacking && first == last) return {ProofLineStatus::Complete, {}};
#if defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0) return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE) || defined(TANUKI_MATE_ENGINE)
        ProofLine best{ProofLineStatus::MissingProof, {}};
        // 循環候補の勝敗は決めず、残る候補で結論が出せるか調べる。
        bool unresolvedCycle = false;
        for (auto it = first; it != last; ++it)
        {
            const Move move = *it;
            if (attacking && ply == 0 && restrict_root_to_hint_ && move != root_hint_) continue;
            if (stop_ && stop_->load(std::memory_order_relaxed)) return {ProofLineStatus::Stopped, {}};
#if defined(GPS_DFPN_RESERVE_STUDY)
            // 予約した合駒を1枚残せる場合だけ、同種の駒を打つ。
            if (attacking && reserved_piece_ != NO_PIECE_TYPE && move.is_drop()
                && move.move_dropped_piece() == reserved_piece_
                && hand_count(pos.hand_of(attack_), reserved_piece_) <= 1) continue;
#endif // defined(GPS_DFPN_RESERVE_STUDY)
            const void* child_node = tree_node && tree_hint_ && tree_hint_->child
                                   ? tree_hint_->child(tree_node, move) : nullptr;
            // この攻方候補が同じ履歴で必要手数以内に詰まないと確認済みなら、再探索しない。
            // 元の証明深さが現在の探索手数以上であることも確認する。
            if (attacking && exact_history_ && adjudicate_ && child_node && tree_hint_->refuted
                && tree_hint_->proof_depth > 0 && ply < std::size_t(tree_hint_->proof_depth)
                && remaining - 1 <= tree_hint_->proof_depth - int(ply) - 1
                && tree_hint_->refuted(child_node))
            {
                ++refuted_attacks_skipped_;
                continue;
            }
            // 同一履歴の証明木がこの応手の詰みを保証し、その上限が既知の最長応手以下なら、
            // 最善手順には影響しない。未証明の枝は従来どおり全幅探索する。
            if (!attacking && exact_history_ && adjudicate_ && best.status == ProofLineStatus::Complete
                && child_node && tree_hint_->mate_bound)
            {
                const int bound = tree_hint_->mate_bound(child_node);
                if (bound >= 0 && std::size_t(bound) + 1 <= best.moves.size())
                {
                    ++proven_defenses_skipped_;
                    continue;
                }
            }
            pos.do_move(move);
            const auto historyStatus = exact_history_ ? exactHistory_.enter(pos) : history_.enter(pos);
            if (historyStatus != HistoryStatus::Ready)
            {
                pos.undo_move(move);
                if (historyStatus == HistoryStatus::Fourfold)
                {
                    if (adjudicate_ && fourfold_definitely_not_mate(exactHistory_.last_fourfold_check(), attack_))
                    {
                        ++adjudicated_;
                        // 玉方が千日手にできれば、指定手数では詰まない。
                        if (!attacking) return {ProofLineStatus::MissingProof, {}};
                        continue;
                    }
                    unresolvedCycle = true;
                    continue;
                }
                return {ProofLineStatus::HistoryUnsupported, {}};
            }
            int childRemaining = remaining - 1;
            if (attacking && best.status == ProofLineStatus::Complete)
            {
                // 同じ長さの別解は不要。既に得た手順より短い詰みだけを探す。
                // 1手詰めは下で即時返却するため、ここで負にはならない。
                childRemaining = std::min(childRemaining, static_cast<int>(best.moves.size()) - 2);
            }
            auto child = search(pos, childRemaining, ply + 1, has_line_hint && move == hint_move, child_node);
            const bool left = exact_history_ ? exactHistory_.leave() : history_.leave();
            assert(left);
            (void) left;
            pos.undo_move(move);
            if (child.status == ProofLineStatus::Cycle)
            {
                unresolvedCycle = true;
                continue;
            }
            if (child.status != ProofLineStatus::Complete && child.status != ProofLineStatus::MissingProof)
                return child;
            if (child.status == ProofLineStatus::MissingProof)
            {
                // 玉方に残り手数では詰まない応手があれば、他の未確定応手は不要。
                if (!attacking) return child;
                continue;
            }
            child.moves.insert(child.moves.begin(), move);
            if (best.status != ProofLineStatus::Complete
                || (attacking ? child.moves.size() < best.moves.size() : child.moves.size() > best.moves.size()))
            {
                best = std::move(child);
                // 根の各候補は玉方の全応手を確認済み。より短い別解の確認前でも詰む初手として保持できる。
                if (best_proven_ && attacking && remaining == root_plies_)
                    *best_proven_ = best.moves;
                if (stop_at_first_mate_ && attacking && remaining == root_plies_)
                    return best;
            }
            // 1手より短い詰みはないため、他の未確定候補を待たずに最短と確定できる。
            if (attacking && best.moves.size() == 1) return best;
        }
        return unresolvedCycle ? ProofLine{ProofLineStatus::Cycle, {}} : best;
    }

#if defined(GPS_DFPN_RESERVE_STUDY)
    PieceType reserved_piece_ = NO_PIECE_TYPE;
#endif // defined(GPS_DFPN_RESERVE_STUDY)
#if defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    bool nested_interposition_seen_ = false;
#endif // defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
    RepetitionHistory history_;
    ExactRepetitionHistory exactHistory_;
    bool exact_history_ = false;
    bool adjudicate_ = false;
    const std::atomic<bool>* stop_ = nullptr;
    std::atomic<std::uint64_t>* progress_ = nullptr;
    Color attack_ = BLACK;
    int root_plies_ = 0;
    Move root_hint_ = Move::none();
    bool restrict_root_to_hint_ = false;
    const std::vector<Move>* line_hint_ = nullptr;
    std::size_t line_hint_uses_ = 0;
    const HistoryProofReuse* tree_hint_ = nullptr;
    std::size_t tree_hint_uses_ = 0;
    std::size_t proven_defenses_skipped_ = 0;
    std::size_t refuted_attacks_skipped_ = 0;
    bool root_hint_used_ = false;
    std::vector<Move>* best_proven_ = nullptr;
    bool stop_at_first_mate_ = false;
    std::uint64_t limit_ = 0;
    std::uint64_t nodes_ = 0;
    std::uint64_t adjudicated_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
