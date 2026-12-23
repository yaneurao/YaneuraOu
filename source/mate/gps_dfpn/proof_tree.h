// Proof-tree traversal for the experimental GPS df-pn port.
// Based on OpenShogiLib std/osl/checkmate/proofTreeDepthDfpn.cc.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_TREE_H_INCLUDED
#define GPS_DFPN_PROOF_TREE_H_INCLUDED

#include <algorithm>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "proof_line.h"
#include "check_moves.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct ProofTreeConfig {
    bool prefer_short_mate = false;
    bool cache_short_mate = false; // 試験用。1手・3手以内の確定結果を再利用する。
    bool proof_oracle_fallback = false; // 試験用。同じ盤面の証明候補を全応手で再確認する。
    bool prefer_five_ply_root = false; // 試験用。根で5手以内を全幅確認する。
    bool prefer_seven_ply_root = false; // 試験用。根で7手以内を全幅確認する。
    bool prefer_nine_ply_root = false; // 試験用。根で9手以内を全幅確認する。
    bool prefer_eleven_ply_root = false; // 試験用。根で11手以内を全幅確認する。
    bool require_shortest_root = false; // 試験用。最短手順を確認できなければ未確定とする。
    bool prefer_proof_move_order = false; // 試験用。表の証明手を候補の先頭に置く。
    bool strict_twofold = false; // 現在の根からの同一局面再訪を認めない。
};

// 攻方は原則として証明に記録された手を使い、受方は全合法応手のうち最長の手順を選ぶ。
// 全応手の証明をたどれない場合はCompleteにしない。OSLのオラクル復元と
// 3手詰めの補完は限定的で、証明済みでも復元できないことがある。
template<typename Records, bool PublishProgress = false>
class BasicProofTreeTraversal {
#if !STOCKFISH
    friend void YaneuraOu::Position::UnitTest(Test::UnitTester&, IEngine&);
#endif
   public:
    ProofLine run(Position& pos, const Records& records, const Record& root,
                  int max_plies, std::uint64_t node_limit,
                  const std::atomic<bool>* stop = nullptr, ProofTreeConfig config = {}, NodeProgress progress = {}) {
        nodes_ = 0;
        short_mate_cache_hits_ = 0;
        three_ply_cache_hits_ = 0;
        descendant_proof_orders_ = 0;
        oracle_attempts_ = oracle_moves_ = 0;
        visited_.clear();
        short_mate_cache_.clear();
        three_ply_cache_.clear();
        if (!root.proof_disproof.is_checkmate_success())
            return {};
        if (stop && stop->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, {}};
        // 短手数の全幅確認とそのキャッシュは根以前の履歴を考慮しない。
        // 最短手順を保証する設定では、履歴付きの根を未対応とする。
        if (config.require_shortest_root && pos.rep_window() != 0)
            return {ProofLineStatus::HistoryUnsupported, {}};
        records_ = &records;
        stop_ = stop;
        progress_ = progress;
        config_ = config;
        attack_ = pos.side_to_move();
        max_plies_ = max_plies;
        limit_ = node_limit;
        if (max_plies < 0)
            return {ProofLineStatus::PlyLimit, {}};
#if defined(GPS_LAZY_PROBE_STUDY)
        // 復元は通常の盤面から合法手や利きを求められる。すべての着手を
        // 取り消してから利き表を再開し、呼び出し元の保留状態は変更しない。
        struct SuspendEffect {
            Position& pos;
            bool suspended;
            explicit SuspendEffect(Position& p) : pos(p), suspended(p.gps_begin_probe()) {}
            ~SuspendEffect() { if (suspended) pos.gps_end_probe(); }
        } suspend_effect(pos);
#endif
        return walk(pos, root, 0, Move::none());
    }

    // このrunでたどった局面と短手数確認のノード数。
    std::uint64_t nodes_searched() const { return nodes_; }
    std::uint64_t short_mate_cache_hits() const { return short_mate_cache_hits_; }
    std::uint64_t three_ply_cache_hits() const { return three_ply_cache_hits_; }
    std::uint64_t descendant_proof_orders() const { return descendant_proof_orders_; }
    std::uint64_t oracle_attempts() const { return oracle_attempts_; }
    std::uint64_t oracle_moves() const { return oracle_moves_; }

   private:
    struct Visit {
        ProofLineVisit state;
        Move last_move;
        bool operator==(const Visit& other) const { return state == other.state && last_move == other.last_move; }
    };

    bool is_ancestor_position(const Position& pos) const {
        return std::any_of(visited_.begin(), visited_.end(), [&](const Visit& previous) {
            return previous.state.board == pos.board_key() && previous.state.black == pos.hand_of(BLACK)
                && previous.state.white == pos.hand_of(WHITE);
        });
    }

    ProofLine walk(Position& pos, const Record& record, int ply, Move last_move) {
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, {}};
        if (nodes_ >= limit_)
            return {ProofLineStatus::NodeLimit, {}};
        ++nodes_;
        if constexpr (PublishProgress) progress_.publish(nodes_);
        if (pos.square<KING>(~attack_) == SQ_NB)
            return {ProofLineStatus::InvalidMove, {}};
        const bool attacking = pos.side_to_move() == attack_;
        if (!attacking)
        {
            if (!pos.checkers())
                return {ProofLineStatus::InvalidMove, {}};
            const MoveList<LEGAL_ALL> escapes(pos);
            if (escapes.size() == 0)
                return {ProofLineStatus::Complete, {}};
            return walk_nonterminal(pos, record, ply, last_move, &escapes);
        }
        return walk_nonterminal(pos, record, ply, last_move, nullptr);
    }

    // 受方の合法応手は末端判定と全応手の復元で共用する。
    ProofLine walk_nonterminal(Position& pos, const Record& record, int ply, Move last_move,
                               const MoveList<LEGAL_ALL>* escapes) {
        if (ply >= max_plies_)
            return {ProofLineStatus::PlyLimit, {}};
#if defined(YANEURAOU_MATE_ENGINE)
        if (pos.remaining_state_capacity() == 0)
            return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE)
        // 根の記録と表から取得した記録は異なり得る。
        // オラクル候補の選択は直前手にも依存する。
        const Visit visit{proof_line_visit(pos, record), config_.proof_oracle_fallback ? last_move : Move::none()};
        const bool repeated = config_.strict_twofold
            ? is_ancestor_position(pos)
            : std::find(visited_.begin(), visited_.end(), visit) != visited_.end();
        if (repeated)
            return {ProofLineStatus::Cycle, {}};
        visited_.push_back(visit);

        ProofLine result;
        if (escapes)
            result = defense_line(pos, ply, *escapes);
        else
            result = attack_line(pos, record, ply, last_move);
        visited_.pop_back();
        return result;
    }

    ProofLine attack_line(Position& pos, const Record& record, int ply, Move last_move) {
        bool checked_one = false;
        std::optional<ProofLineStatus> checked_three;
        std::vector<Move> checks;
        if (config_.prefer_short_mate && !config_.strict_twofold)
        {
            // OSLの手順復元と同じく、記録された手より短い詰みを優先する。
            const auto [one_status, one_move] = mate_in_one(pos, &checks);
            if (one_status != ProofLineStatus::Complete)
                return {one_status, {}};
            if (one_move.is_ok())
                return {ProofLineStatus::Complete, {one_move}};
            if (ply == 0 && config_.prefer_proof_move_order)
            {
                // 証明手も候補の順序に使うだけで、より短い詰みと全応手を省略しない。
                const auto it = std::find(checks.begin(), checks.end(), record.best_move);
                if (it != checks.end()) std::rotate(checks.begin(), it, it + 1);
            }
            checked_one = true;
            if (max_plies_ - ply >= 3)
            {
                auto short_line = mate_in_three(pos, ply, checks);
                if (short_line.status == ProofLineStatus::Complete
                    || short_line.status == ProofLineStatus::NodeLimit
                    || short_line.status == ProofLineStatus::Stopped)
                    return short_line;
                checked_three = short_line.status;
            }
            if (config_.prefer_five_ply_root && ply == 0 && max_plies_ >= 5
                && checked_three == ProofLineStatus::MissingProof)
            {
                const auto five_line = mate_in_five(pos, ply, checks);
                if (five_line.status == ProofLineStatus::Complete
                    || five_line.status == ProofLineStatus::NodeLimit
                    || five_line.status == ProofLineStatus::Stopped
                    || five_line.status == ProofLineStatus::PlyLimit)
                    return five_line;
                if (config_.prefer_seven_ply_root && max_plies_ >= 7
                    && five_line.status == ProofLineStatus::MissingProof)
                {
                    const auto seven_line = mate_in_long(pos, ply, checks, 7);
                    if (seven_line.status != ProofLineStatus::MissingProof)
                        return seven_line;
                    if (config_.prefer_nine_ply_root && max_plies_ >= 9)
                    {
                        const auto nine_line = mate_in_long(pos, ply, checks, 9);
                        if (nine_line.status != ProofLineStatus::MissingProof)
                            return nine_line;
                        if (config_.prefer_eleven_ply_root && max_plies_ >= 11)
                        {
                            const auto eleven_line = mate_in_long(pos, ply, checks, 11);
                            if (eleven_line.status != ProofLineStatus::MissingProof)
                                return eleven_line;
                        }
                    }
                }
            }
        }
        if (ply == 0 && config_.require_shortest_root)
            return {ProofLineStatus::MissingProof, {}};
        Move move = record.proof_disproof.is_checkmate_success() ? record.best_move : Move::none();
        const auto valid_check = [&](Move candidate) {
            return well_formed_oracle_move(candidate) && type_of(pos.piece_on(candidate.to_sq())) != KING
                && pos.pseudo_legal(candidate, true) && pos.legal(candidate) && pos.gives_check(candidate);
        };
        bool oracle_tried = false;
        const auto oracle_check = [&](Move exclude) {
            oracle_tried = true;
            ++oracle_attempts_;
            const Record oracle = records_->find_proof_oracle(pos.board_key(), pos.hand_of(BLACK),
                                                               pos.hand_of(WHITE), last_move);
            if (!oracle.proof_disproof.is_checkmate_success() || oracle.best_move == exclude
                || !valid_check(oracle.best_move))
                return Move::none();
            ++oracle_moves_;
            return oracle.best_move;
        };
        bool valid = valid_check(move);
        if (config_.proof_oracle_fallback && !valid)
        {
            const Move candidate = oracle_check(Move::none());
            if (candidate.is_ok())
            {
                move = candidate;
                valid = true;
            }
        }
        if (!valid)
        {
            if (stop_ && stop_->load(std::memory_order_relaxed))
                return {ProofLineStatus::Stopped, {}};
            const bool had_move = move.is_ok();
            // 証明や有効な指し手がない場合、全応手を確認した1手詰めを使う。
            if (!checked_one)
            {
                const auto [one_status, one_move] = mate_in_one(pos, &checks);
                if (one_status != ProofLineStatus::Complete)
                    return {one_status, {}};
                if (one_move.is_ok())
                    return {ProofLineStatus::Complete, {one_move}};
            }
            // GPS将棋と同様、3手詰めを探す前に全ての1手詰めを調べる。
            auto short_line = checked_three ? ProofLine{*checked_three, {}} : mate_in_three(pos, ply, checks);
            if (short_line.status != ProofLineStatus::MissingProof)
                return short_line;
            // 王手の記録だけが欠けても、王手後の受方局面に証明が残ることがある。
            // 表の詰みは候補の絞り込みにだけ使い、現在の経路で全応手を再検証する。
            // 欠落の補完を入れ子にして探索が膨らまないよう、同じ経路で一度に限る。
            if (!had_move && config_.strict_twofold && config_.proof_oracle_fallback
                && !recovering_check_ && max_plies_ - ply >= 5)
            {
                for (Move check : checks)
                {
                    const auto status = take_short_node();
                    if (status != ProofLineStatus::Complete) return {status, {}};
                    pos.do_move(check);
                    const auto child = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                    if (!child.proof_disproof.is_checkmate_success())
                    {
                        pos.undo_move(check);
                        continue;
                    }
                    recovering_check_ = true;
                    auto line = walk(pos, child, ply + 1, check);
                    recovering_check_ = false;
                    pos.undo_move(check);
                    if (line.status == ProofLineStatus::Complete)
                    {
                        line.moves.insert(line.moves.begin(), check);
                        return line;
                    }
                    if (line.status == ProofLineStatus::Stopped || line.status == ProofLineStatus::NodeLimit)
                        return line;
                }
            }
            return {had_move ? ProofLineStatus::InvalidMove : ProofLineStatus::MissingProof, {}};
        }
        pos.do_move(move);
        // ２回目の同一局面で反復とする場合、受方局面ではレコードを使わない。
        // 従来の反復判定は記録手も比較するため、その場合は照会が必要。
        const Record child = config_.strict_twofold ? Record{}
          : records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        auto line = walk(pos, child, ply + 1, move);
        pos.undo_move(move);
        const bool first_was_cycle = line.status == ProofLineStatus::Cycle;
        // 記録の王手が合法でも、その先の証明が不足している場合がある。
        // 別の候補は同じ残りノード数と深さで、全応手を改めて確認する。
        if (config_.proof_oracle_fallback && !oracle_tried && line.status != ProofLineStatus::Complete
            && line.status != ProofLineStatus::NodeLimit && line.status != ProofLineStatus::Stopped)
        {
            if (stop_ && stop_->load(std::memory_order_relaxed))
                return {ProofLineStatus::Stopped, {}};
            const Move candidate = oracle_check(move);
            if (candidate.is_ok())
            {
                move = candidate;
                pos.do_move(move);
                const Record alternate = config_.strict_twofold ? Record{}
                  : records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
                line = walk(pos, alternate, ply + 1, move);
                pos.undo_move(move);
            }
        }
        // 記録手が循環した場合や、その先の証明が欠けた場合に限り、
        // 残り予算で別の王手による短い詰みを調べる。
        // 厳密な反復判定では祖先を除外し、3手詰めは全応手について確認する。
        if (config_.proof_oracle_fallback
            && (first_was_cycle || line.status == ProofLineStatus::Cycle
                || (config_.strict_twofold && line.status == ProofLineStatus::MissingProof))
            && line.status != ProofLineStatus::Complete && line.status != ProofLineStatus::NodeLimit
            && line.status != ProofLineStatus::Stopped)
        {
            const bool retry_three = config_.strict_twofold && max_plies_ - ply >= 3;
            const auto [status, mate] = mate_in_one(pos, retry_three ? &checks : nullptr);
            if (status != ProofLineStatus::Complete) return {status, {}};
            if (mate.is_ok()) return {ProofLineStatus::Complete, {mate}};
            if (retry_three) {
                auto alternate = mate_in_three(pos, ply, checks);
                if (alternate.status != ProofLineStatus::MissingProof)
                    return alternate;
            }
        }
        if (line.status == ProofLineStatus::Complete)
            line.moves.insert(line.moves.begin(), move);
        return line;
    }

    // 根の全合法王手と全応手、その先の3手以内を確認する。
    // 見つからなくても一般の不詰とはしない。
    ProofLine mate_in_five(Position& pos, int ply, const std::vector<Move>& checks) {
#if defined(YANEURAOU_MATE_ENGINE)
        if (pos.remaining_state_capacity() < 5)
            return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE)
        for (Move check : checks)
        {
            const auto status = take_short_node();
            if (status != ProofLineStatus::Complete) return {status, {}};
            pos.do_move(check);
            const auto escapes = MoveList<LEGAL_ALL>(pos);
            if (escapes.size() == 0)
            {
                pos.undo_move(check);
                return {ProofLineStatus::Complete, {check}};
            }
            std::vector<Move> longest;
            bool all_mated = true;
            for (Move escape : escapes)
            {
                const auto next_status = take_short_node();
                if (next_status != ProofLineStatus::Complete)
                {
                    pos.undo_move(check);
                    return {next_status, {}};
                }
                pos.do_move(escape);
                std::vector<Move> replies;
                const auto [one_status, one_move] = mate_in_one(pos, &replies);
                ProofLine reply;
                if (one_status != ProofLineStatus::Complete)
                    reply.status = one_status;
                else if (one_move.is_ok())
                    reply = {ProofLineStatus::Complete, {one_move}};
                else
                {
                    order_descendant_proof(pos, replies);
                    reply = mate_in_three(pos, ply + 2, replies);
                }
                pos.undo_move(escape);
                if (reply.status == ProofLineStatus::NodeLimit || reply.status == ProofLineStatus::Stopped
                    || reply.status == ProofLineStatus::PlyLimit)
                {
                    pos.undo_move(check);
                    return {reply.status, {}};
                }
                if (reply.status != ProofLineStatus::Complete)
                {
                    all_mated = false;
                    break;
                }
                reply.moves.insert(reply.moves.begin(), escape);
                if (reply.moves.size() > longest.size()) longest = std::move(reply.moves);
            }
            pos.undo_move(check);
            if (all_mated)
            {
                longest.insert(longest.begin(), check);
                return {ProofLineStatus::Complete, std::move(longest)};
            }
        }
        return {ProofLineStatus::MissingProof, {}};
    }

    // 7手・9手・11手以内の全候補を調べ、受方の最長応手を返す。
    ProofLine mate_in_long(Position& pos, int ply, const std::vector<Move>& checks, int plies) {
        assert(plies == 7 || plies == 9 || plies == 11);
#if defined(YANEURAOU_MATE_ENGINE)
        if (pos.remaining_state_capacity() < static_cast<usize>(plies))
            return {ProofLineStatus::PlyLimit, {}};
#endif // defined(YANEURAOU_MATE_ENGINE)
        for (Move check : checks)
        {
            const auto status = take_short_node();
            if (status != ProofLineStatus::Complete) return {status, {}};
            pos.do_move(check);
            const auto escapes = MoveList<LEGAL_ALL>(pos);
            std::vector<Move> longest;
            bool all_mated = true;
            for (Move escape : escapes)
            {
                const auto next_status = take_short_node();
                if (next_status != ProofLineStatus::Complete)
                {
                    pos.undo_move(check);
                    return {next_status, {}};
                }
                pos.do_move(escape);
                std::vector<Move> replies;
                const auto [one_status, one_move] = mate_in_one(pos, &replies);
                ProofLine reply;
                if (one_status != ProofLineStatus::Complete)
                    reply.status = one_status;
                else if (one_move.is_ok())
                    reply = {ProofLineStatus::Complete, {one_move}};
                else
                {
                    order_descendant_proof(pos, replies);
                    reply = mate_in_three(pos, ply + 2, replies);
                    if (reply.status == ProofLineStatus::MissingProof)
                        reply = mate_in_five(pos, ply + 2, replies);
                    if (plies >= 9 && reply.status == ProofLineStatus::MissingProof)
                        reply = mate_in_long(pos, ply + 2, replies, 7);
                    if (plies == 11 && reply.status == ProofLineStatus::MissingProof)
                        reply = mate_in_long(pos, ply + 2, replies, 9);
                }
                pos.undo_move(escape);
                if (reply.status != ProofLineStatus::Complete)
                {
                    if (reply.status != ProofLineStatus::MissingProof)
                    {
                        pos.undo_move(check);
                        return reply;
                    }
                    all_mated = false;
                    break;
                }
                reply.moves.insert(reply.moves.begin(), escape);
                if (reply.moves.size() > longest.size()) longest = std::move(reply.moves);
            }
            pos.undo_move(check);
            if (all_mated)
            {
                longest.insert(longest.begin(), check);
                return {ProofLineStatus::Complete, std::move(longest)};
            }
        }
        return {ProofLineStatus::MissingProof, {}};
    }

    // 全合法王手と全合法応手を確認する。打歩詰めは合法王手に含まない。
    // 見つからない場合は3手以内の候補についてだけの結果であり、一般の不詰を意味しない。
    ProofLine mate_in_three(Position& pos, int ply, const std::vector<Move>& checks) {
        // 祖先が異なれば同じ局面でも3手以内の詰みが変わる。
        bool use_cache = config_.cache_short_mate && !config_.strict_twofold && max_plies_ - ply >= 3;
#if defined(YANEURAOU_MATE_ENGINE)
        use_cache = use_cache && pos.remaining_state_capacity() >= 3;
#endif // defined(YANEURAOU_MATE_ENGINE)
        const auto key = pos.key();
        if (use_cache)
        {
            const auto it = three_ply_cache_.find(key);
            if (it != three_ply_cache_.end())
            {
                const auto status = take_short_node();
                if (status != ProofLineStatus::Complete) return {status, {}};
                ++three_ply_cache_hits_;
                return it->second;
            }
        }
        auto line = mate_in_three_uncached(pos, ply, checks);
        if (use_cache && three_ply_cache_.size() < 4096
            && (line.status == ProofLineStatus::Complete || line.status == ProofLineStatus::MissingProof))
            three_ply_cache_.emplace(key, line);
        return line;
    }

    ProofLine mate_in_three_uncached(Position& pos, int ply, const std::vector<Move>& checks) {
        bool insufficient_depth = false;
        for (Move check : checks)
        {
            const auto status = take_short_node();
            if (status != ProofLineStatus::Complete)
                return {status, {}};
            pos.do_move(check);
            if (config_.strict_twofold && is_ancestor_position(pos)) {
                pos.undo_move(check);
                continue;
            }
            const auto escapes = MoveList<LEGAL_ALL>(pos);
            if (escapes.size() == 0)
            {
                pos.undo_move(check);
                return {ProofLineStatus::Complete, {check}};
            }
            if (max_plies_ - ply < 3)
            {
                insufficient_depth = true;
                pos.undo_move(check);
                continue;
            }
#if defined(YANEURAOU_MATE_ENGINE)
            if (pos.remaining_state_capacity() < 2)
            {
                insufficient_depth = true;
                pos.undo_move(check);
                continue;
            }
#endif // defined(YANEURAOU_MATE_ENGINE)
            bool all_mated = true;
            Move selected_escape = Move::none(), selected_reply = Move::none();
            for (Move escape : escapes)
            {
                const auto next_status = take_short_node();
                if (next_status != ProofLineStatus::Complete)
                {
                    pos.undo_move(check);
                    return {next_status, {}};
                }
                pos.do_move(escape);
                if (config_.strict_twofold && is_ancestor_position(pos)) {
                    pos.undo_move(escape);
                    all_mated = false;
                    break;
                }
                const auto [reply_status, reply] = mate_in_one(pos);
                pos.undo_move(escape);
                if (reply_status != ProofLineStatus::Complete)
                {
                    pos.undo_move(check);
                    return {reply_status, {}};
                }
                if (!reply.is_ok())
                {
                    all_mated = false;
                    break;
                }
                if (!selected_escape.is_ok())
                {
                    selected_escape = escape;
                    selected_reply = reply;
                }
            }
            pos.undo_move(check);
            if (all_mated)
                return {ProofLineStatus::Complete, {check, selected_escape, selected_reply}};
        }
        return {insufficient_depth ? ProofLineStatus::PlyLimit : ProofLineStatus::MissingProof, {}};
    }

    std::pair<ProofLineStatus, Move> mate_in_one(Position& pos, std::vector<Move>* checks_out = nullptr) {
        const auto initial_status = take_short_node();
        if (initial_status != ProofLineStatus::Complete)
            return {initial_status, Move::none()};
        // 王手一覧が必要な場合も詰みの有無を再利用し、必要な一覧だけ生成する。
        // 途中停止・上限の結果は保存しない。
        const bool use_cache = config_.cache_short_mate;
        const auto key = pos.key();
        if (use_cache)
        {
            const auto it = short_mate_cache_.find(key);
            if (it != short_mate_cache_.end())
            {
                ++short_mate_cache_hits_;
                if (checks_out && !it->second.is_ok())
                {
                    *checks_out = generate_check_moves(pos).moves;
                    if (stop_ && stop_->load(std::memory_order_relaxed))
                        return {ProofLineStatus::Stopped, Move::none()};
                }
                return {ProofLineStatus::Complete, it->second};
            }
        }
        const auto remember = [&](Move move) {
            constexpr std::size_t MaxCachedPositions = 4096;
            if (use_cache && short_mate_cache_.size() < MaxCachedPositions)
                short_mate_cache_.emplace(key, move);
        };
        const Move quick = proof_line_mate_in_one(pos);
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, Move::none()};
        if (quick.is_ok())
        {
            remember(quick);
            return {ProofLineStatus::Complete, quick};
        }
        auto checks = generate_check_moves(pos).moves;
        for (Move check : checks)
        {
            const auto status = take_short_node();
            if (status != ProofLineStatus::Complete)
                return {status, Move::none()};
            pos.do_move(check);
            const bool mate = pos.checkers() && MoveList<LEGAL_ALL>(pos).size() == 0;
            pos.undo_move(check);
            if (stop_ && stop_->load(std::memory_order_relaxed))
                return {ProofLineStatus::Stopped, Move::none()};
            if (mate)
            {
                remember(check);
                return {ProofLineStatus::Complete, check};
            }
        }
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return {ProofLineStatus::Stopped, Move::none()};
        if (checks_out)
            *checks_out = std::move(checks);
        remember(Move::none());
        return {ProofLineStatus::Complete, Move::none()};
    }

    ProofLineStatus take_short_node() {
        if (stop_ && stop_->load(std::memory_order_relaxed))
            return ProofLineStatus::Stopped;
        if (nodes_ >= limit_)
            return ProofLineStatus::NodeLimit;
        ++nodes_;
        if constexpr (PublishProgress) progress_.publish(nodes_);
        return ProofLineStatus::Complete;
    }

    void order_descendant_proof(const Position& pos, std::vector<Move>& checks) {
        // 証明手は順序の参考にするだけ。王手候補に含まれるときのみ先頭へ移す。
        if (!config_.prefer_proof_move_order || checks.size() < 2
            || !records_->contains(pos.board_key(), pos.hand_of(BLACK))) return;
        const Record record = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
        if (!record.proof_disproof.is_checkmate_success()) return;
        const auto it = std::find(checks.begin(), checks.end(), record.best_move);
        if (it != checks.end() && it != checks.begin())
        {
            std::rotate(checks.begin(), it, it + 1);
            ++descendant_proof_orders_;
        }
    }

    ProofLine defense_line(Position& pos, int ply, const MoveList<LEGAL_ALL>& escapes) {
        ProofLine longest{ProofLineStatus::Complete, {}};
        for (Move move : escapes)
        {
            pos.do_move(move);
            const Record child = records_->probe(pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE));
            auto line = walk(pos, child, ply + 1, move);
            pos.undo_move(move);
            if (line.status != ProofLineStatus::Complete)
                return line;
            // 最長手順に採用しない枝では、先頭への挿入と配列拡張は不要。
            if (line.moves.size() + 1 > longest.moves.size())
            {
                line.moves.insert(line.moves.begin(), move);
                longest = std::move(line);
            }
        }
        return longest;
    }

    const Records* records_ = nullptr;
    ProofTreeConfig config_;
    bool recovering_check_ = false;
    const std::atomic<bool>* stop_ = nullptr;
    NodeProgress progress_;
    Color attack_ = BLACK;
    int max_plies_ = 0;
    std::uint64_t limit_ = 0, nodes_ = 0;
    std::vector<Visit> visited_;
    std::unordered_map<HASH_KEY, Move> short_mate_cache_;
    std::unordered_map<HASH_KEY, ProofLine> three_ply_cache_;
    std::uint64_t three_ply_cache_hits_ = 0;
    std::uint64_t descendant_proof_orders_ = 0;
    std::uint64_t short_mate_cache_hits_ = 0;
    std::uint64_t oracle_attempts_ = 0, oracle_moves_ = 0;
};

using ProofTreeTraversal = BasicProofTreeTraversal<RecordTable>;

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PROOF_TREE_H_INCLUDED
