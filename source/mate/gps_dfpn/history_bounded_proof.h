// Experimental, conservative full-width proof reconstruction with retained history.
#ifndef GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED
#define GPS_DFPN_HISTORY_BOUNDED_PROOF_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../attacks.h"
#include "check_moves.h"
#include "exact_repetition_history.h"
#include "proof_line.h"
#include "pv_progress.h"
#include "repetition_history.h"
#include "short_mate.h"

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
    // ワーカー専用領域。探索ごとに有効ビットだけを消し、使用する
    // スロットに限って構築する。通常のdf-pn表とは同時に使わない。
    void set_refutation_storage(unsigned char* memory, std::size_t bytes) {
        static_assert(std::is_trivially_destructible_v<Refutation>);
        if (bytes < sizeof(Refutation) + 1) return;
        std::size_t count = 1;
        while (count <= bytes / (sizeof(Refutation) + 1) / 2) count *= 2;
        slots_ = memory;
        mask_ = count - 1;
        valid_ = memory + count * sizeof(Refutation);
        std::fill_n(valid_, (count + 7) / 8, 0);
    }

    // 同じ問題の反復間でのみ反証を再利用する。初手を分担する場合も
    // 根を履歴に含め、他の初手や経路に依存する反証を表に残さない。
    ProofLine shortest_iteration(Position& pos, int plies, std::uint64_t limit,
                                 const std::atomic<bool>* stop, std::atomic<std::uint64_t>* progress,
                                 bool intended, PvProgress* pv, Move first = Move::none()) {
        pv_ = pv;
        intended_ = intended;
        twofold_ = true;
        exactHistory_.set_twofold_search(true);
        const std::vector<ExactHistoryPosition> root{ExactHistoryPosition(pos)};
        auto line = run(pos, plies, limit - base_, 0, stop, &root, false, progress,
                        first, nullptr, true, nullptr, nullptr,
#if defined(GPS_DFPN_RESERVE_STUDY)
                        NO_PIECE_TYPE,
#endif
                        first.is_ok());
        base_ += nodes_;
        exactHistory_.set_twofold_search(false);
        pv_ = nullptr;
        intended_ = false;
        twofold_ = false;
        return line;
    }

    bool reached_boundary() const { return reached_boundary_; }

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
        reached_boundary_ = false;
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
        if (progress_) progress_->store(base_, std::memory_order_relaxed);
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
    ProofLineStatus visit() {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return ProofLineStatus::Stopped;
        if (nodes_ >= limit_) return ProofLineStatus::NodeLimit;
        ++nodes_;
        if (progress_) progress_->store(base_ + nodes_, std::memory_order_relaxed);
        if (pv_ && !path_.empty() && (base_ + nodes_) % pv_->interval() == 0)
            pv_->publish(path_);
        return ProofLineStatus::Complete;
    }

    // 玉と王手の移動元が縦・横・斜めに並ぶと、取り返す駒も動いたときに
    // 飛び駒の利きが通る場合がある。その場合は着手前のピンだけでは判定しない。
    bool has_known_recapture(const Position& pos, Move move) const {
        const Color us = ~attack_;
        const Square king = pos.square<KING>(us);
        if (!move.is_drop()
            && (Attacks::bishopStepEffect(king) | Attacks::rookStepEffect(king)).test(move.from_sq()))
            return false;
        return bool(pos.attackers_to(us, move.to_sq()) & ~pos.blockers_for_king(us) & ~pos.pieces(KING));
    }

    // 駒打ちは既存の利きを開かないので、玉をどけた盤面での逃げ道を
    // 同じ親局面の駒打ち候補で共有できる。盤上の駒を動かす手には使わない。
    bool has_drop_reply(const Position& pos, Move move, std::optional<Bitboard>& liberties) const {
        const Color us = ~attack_;
        const Square king = pos.square<KING>(us);
        const Square to = move.to_sq();
        const Hand hand = pos.hand_of(us);
        // 離して打つ王手には、打つ段に制限のない持駒があれば合駒できる。
        if ((hand_exists(hand, GOLD) || hand_exists(hand, SILVER)
             || hand_exists(hand, BISHOP) || hand_exists(hand, ROOK))
            && Attacks::between_exclusive_bb(king, to))
            return true;

        if (!liberties) {
            Bitboard free(ZERO);
            auto candidates = Attacks::kingEffect(king) & ~pos.pieces(us) & ~pos.pieces(KING);
            while (candidates) {
                const Square sq = candidates.pop_lsb();
                if (!pos.effected_to(attack_, sq, king)) free |= sq;
            }
            liberties = free;
        }
        // 空盤での利きで広めに除外する。打った升自体は玉で取れる可能性がある。
        return bool(*liberties & ~Attacks::attacks_bb(move.moved_after_piece(), to));
    }

    // 最終王手で合法な応手が残る場合だけ着手を省く。
    // 再訪の可能性があれば通常の盤面照合へ戻し、千日手判定とノード予算を維持する。
    bool can_skip_final_check(const Position& pos, Move move, std::optional<Bitboard>& liberties) const {
        const bool reply = move.is_drop() ? has_drop_reply(pos, move, liberties)
                                          : check_has_known_king_escape(pos, move);
        if (!reply && !has_known_recapture(pos, move)) return false;
        const auto& path = exactHistory_.positions();
        if (path.size() < 4) return true;
        const auto key = pos.key_after(move);
        // 根以前の履歴はなく、同じ手番の同一局面に戻るには最低4手必要。
        for (auto i = path.size(); i >= 4; i -= 2)
            if (path[i - 4].key == key) return false;
        return true;
    }

    ProofLine search(Position& pos, int remaining, std::size_t ply, bool follows_hint, const void* tree_node) {
        const auto status = visit();
        if (status != ProofLineStatus::Complete) return {status, {}};
        // 初手を限定した根の反証は、根全体の反証ではない。
        if (twofold_ && ply && remaining > 0 && slots_) {
            const auto key = static_cast<u64>(pos.key());
            const auto index = (key ^ (key >> 32)) & mask_;
            auto& flags = valid_[index / 8];
            const auto bit = static_cast<unsigned char>(1u << (index % 8));
            auto* slot = slots_ + index * sizeof(Refutation);
            auto& entry = *(flags & bit ? std::launder(reinterpret_cast<Refutation*>(slot))
                                        : ::new (slot) Refutation);
            flags |= bit;
            if (entry.depth == remaining && entry.position.matches_position(pos)) {
                reached_boundary_ |= entry.boundary;
                return {ProofLineStatus::MissingProof, {}};
            }
            // 同じ残り手数で千日手に頼らず全候補を反証できた場合だけ再利用する。
            // 別経路で新たに千日手になる枝も不詰なので反証は有効。詰みにはこの性質がない。
            const auto before = adjudicated_;
            const bool previous = reached_boundary_;
            reached_boundary_ = false;
            auto result = expand(pos, remaining, ply, follows_hint, tree_node);
            if (result.status == ProofLineStatus::MissingProof && before == adjudicated_
                && remaining >= entry.depth) {
                entry.position = exactHistory_.positions().back();
                entry.depth = remaining;
                entry.boundary = reached_boundary_;
            }
            reached_boundary_ |= previous;
            return result;
        }
        return expand(pos, remaining, ply, follows_hint, tree_node);
    }

    ProofLine expand(Position& pos, int remaining, std::size_t ply, bool follows_hint, const void* tree_node) {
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
        if (remaining == 0) {
            // 玉が逃げられれば、合駒などを列挙せずに反証できる。
            // 逃げられないときは王手駒を取る手や合駒も含めて判定する。
            if (!attacking && twofold_) {
                const Color us = pos.side_to_move();
                const Square king = pos.square<KING>(us);
                auto targets = Attacks::kingEffect(king) & ~pos.pieces(us);
                while (targets)
                    if (pos.legal(make_move(king, targets.pop_lsb(), us, KING))) {
                        reached_boundary_ = true;
                        return {ProofLineStatus::MissingProof, {}};
                    }
            }
            if (!attacking && pos.is_mated())
                return {ProofLineStatus::Complete, {}, intended_ && pos.hand_of(attack_) == HAND_ZERO};
            reached_boundary_ = true;
            return {ProofLineStatus::MissingProof, {}};
        }
        // 王手と応手で同じバッファを使う。打歩詰め候補の有無は証明に不要。
        FixedCheckMoves moves;
        if (attacking) {
            for_each_legal_check(pos, [&](Move move) { moves.push_back(move); });
            order_promotion_pairs_view(moves);
        } else {
            moves.count = generate<LEGAL_ALL>(pos, moves.begin()) - moves.begin();
        }
        if (moves.overflow) return {ProofLineStatus::HistoryUnsupported, {}};
        auto first = moves.begin();
        auto last = moves.end();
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
        if (!attacking && first == last)
            return {ProofLineStatus::Complete, {}, intended_ && pos.hand_of(attack_) == HAND_ZERO};
#if defined(YANEURAOU_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0) return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE)
        ProofLine best{ProofLineStatus::MissingProof, {}};
        // 循環候補の勝敗は決めず、残る候補で結論が出せるか調べる。
        bool unresolvedCycle = false;
        [[maybe_unused]] std::optional<Bitboard> dropLiberties;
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
#if !defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
            // 合駒を記録する研究版では末端の応手生成も必要。
            if (twofold_ && attacking && remaining == 1 && can_skip_final_check(pos, move, dropLiberties)) {
                const auto status = visit();
                if (status != ProofLineStatus::Complete) return {status, {}};
                reached_boundary_ = true;
                continue;
            }
#endif // !defined(GPS_DFPN_SIMPLE_FUTILITY_STUDY)
            if (attacking) pos.do_move(move, true);
            else pos.do_move(move);
            const auto historyStatus = exact_history_ ? exactHistory_.enter(pos) : history_.enter(pos);
            if (historyStatus != HistoryStatus::Ready)
            {
                pos.undo_move(move);
                if (historyStatus == HistoryStatus::Fourfold)
                {
                    // 2回目の同一局面への再訪は、この枝では詰みにならない。
                    if (twofold_) {
                        ++adjudicated_;
                        if (!attacking) return {ProofLineStatus::MissingProof, {}};
                        continue;
                    }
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
                // 駒余りなら、同じ長さで持駒を使い切れる別解も調べる。
                const int reduction = intended_ && !best.no_surplus ? 1 : 2;
                childRemaining = std::min(childRemaining, static_cast<int>(best.moves.size()) - reduction);
            }
            if (pv_) path_.push_back(move);
            auto child = search(pos, childRemaining, ply + 1, has_line_hint && move == hint_move, child_node);
            if (pv_) path_.pop_back();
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
            // 同手数・同じ駒余り条件なら、玉方は王手駒を取る応手を優先する。
            // それ以外は生成順を維持する。作意そのものを保証する規則ではない。
            const auto takes_checker = [&](Move m) { return pos.checkers().test(m.to_sq()); };
            const bool prefer = intended_ && child.moves.size() == best.moves.size()
                && (child.no_surplus != best.no_surplus ? child.no_surplus
                    : !attacking && takes_checker(move) && !takes_checker(best.moves.front()));
            if (best.status != ProofLineStatus::Complete
                || (attacking ? child.moves.size() < best.moves.size() : child.moves.size() > best.moves.size())
                || prefer)
            {
                best = std::move(child);
                // 根の各候補は玉方の全応手を確認済み。より短い別解の確認前でも詰む初手として保持できる。
                if (best_proven_ && attacking && remaining == root_plies_)
                    *best_proven_ = best.moves;
                if (stop_at_first_mate_ && attacking && remaining == root_plies_ && (!intended_ || best.no_surplus))
                    return best;
            }
            // 1手より短い詰みはないため、他の未確定候補を待たずに最短と確定できる。
            if (attacking && best.moves.size() == 1 && (!intended_ || best.no_surplus)) return best;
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
    struct Refutation {
        ExactHistoryPosition position{HASH_KEY{}, BLACK, false};
        int depth = 0;
        bool boundary = false;
    };
    unsigned char* slots_ = nullptr;
    unsigned char* valid_ = nullptr;
    std::size_t mask_ = 0;
    bool intended_ = false;
    bool twofold_ = false, reached_boundary_ = false;
    std::uint64_t base_ = 0;
    bool exact_history_ = false;
    bool adjudicate_ = false;
    const std::atomic<bool>* stop_ = nullptr;
    PvProgress* pv_ = nullptr;
    std::vector<Move> path_;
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
