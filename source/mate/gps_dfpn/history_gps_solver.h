// Experimental common-interface adapter for history-scoped GPS search.
#ifndef GPS_DFPN_HISTORY_GPS_SOLVER_H_INCLUDED
#define GPS_DFPN_HISTORY_GPS_SOLVER_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../mate.h"
#include "history_gps_search.h"
#include "history_proof.h"
#include "pv_progress.h"

#if defined(USE_MATE_DFPN)
namespace YaneuraOu::Search { class YaneuraOuMateEngine; }
namespace YaneuraOu::Mate::GpsDfpn {

// 試験的な公開ソルバー。指定手数以内の不詰を無制限の不詰に変換しない。
// 表の領域だけをバイト数で制限する。履歴・局面・手順・再帰の一時領域は上限外。
// 設定と完了後のPV・理由の参照は、探索していない間に限る。
class HistoryGpsSolver : public Dfpn::MateDfpnSolverInterface {
   public:
    // 探索とPositionの固定領域が許す最大深さ。根の履歴分は探索開始時に差し引く。
    static constexpr int MaxPlies = MAX_PLY - 1;
    using Dfpn::MateDfpnSolverInterface::mate_dfpn;

    // 他の探索器との共有は呼び出し元が管理し、探索中には変更・破棄しない。
    bool set_shared_mate_table(SharedMateTable* hints) override { shared_hints_ = hints; return true; }

    bool supports_goal(Dfpn::MateGoal goal) const override { return goal == Dfpn::MateGoal::AnyMate; }
    bool supports_history_policy(Dfpn::MateHistoryPolicy policy) const override {
        return policy == Dfpn::MateHistoryPolicy::Legacy || policy == Dfpn::MateHistoryPolicy::FromRoot
            || policy == Dfpn::MateHistoryPolicy::IncludePrior;
    }
    bool supports_repetition_policy(Dfpn::MateRepetitionPolicy policy) const override {
        return policy == Dfpn::MateRepetitionPolicy::SolverDefault || policy == Dfpn::MateRepetitionPolicy::Twofold
            || policy == Dfpn::MateRepetitionPolicy::Fourfold;
    }
    bool supports_position_history() const override { return true; }
    // 探索停止中に設定する。executorは全ワーカーが終了するまで戻らない。
    using ParallelTask = std::function<void(std::size_t)>;
    using ParallelExecutor = std::function<void(std::size_t, const ParallelTask&)>;
    void set_parallel_executor(std::size_t count, ParallelExecutor executor) {
        parallel_workers_ = count;
        parallel_positions_.resize(count);
        parallel_executor_ = std::move(executor);
    }
    void set_history(bool origin, std::string sfen, std::vector<Move> moves, bool assume_sfen_root = false) {
        origin_ = origin;
        sfen_ = std::move(sfen);
        moves_ = std::move(moves);
        assume_sfen_root_ = assume_sfen_root;
        validated_sfen_root_.reset();
    }
   private:
    friend class YaneuraOu::Search::YaneuraOuMateEngine;
#if !STOCKFISH
    friend void YaneuraOu::Position::UnitTest(Test::UnitTester&, IEngine&);
#endif
    // Engine::set_position()がSFENを設定できた、手順なしの局面に限る。
    // 探索時にもスナップショットと根局面を照合し、異なれば通常の再生に戻す。
    void set_validated_sfen_root(const Position& root) {
        validated_sfen_root_.reset();
        if (!origin_ && assume_sfen_root_ && moves_.empty() && root.rep_window() == 0) {
            validated_sfen_root_.emplace(root);
            validated_sfen_ply_ = root.game_ply();
        }
    }
   public:
    void alloc(std::size_t size_mb) override {
        constexpr std::size_t MiB = 1024 * 1024;
        arena_.reset();
        allocation_failed_ = false;
        table_bytes_ = size_mb > std::numeric_limits<std::size_t>::max() / MiB
                     ? std::numeric_limits<std::size_t>::max() : size_mb * MiB;
        if (!table_bytes_) return;
        arena_.reset(new (std::nothrow) BoundedArena(table_bytes_, &record_used_, &record_peak_));
        if (!arena_ || !arena_->capacity()) {
            arena_.reset();
            allocation_failed_ = true;
        }
    }
    void release() { arena_.reset(); table_bytes_ = 0; allocation_failed_ = false; }
    // 設定・探索を停止した状態で参照する。
    std::size_t record_table_capacity() const { return arena_ ? arena_->capacity() : 0; }
    // 既存の表があればそのバイト上限を維持する。表がなければ、
    // 目安として1記録あたり1 KiBを確保する（最低1 MiB）。
    void alloc_by_nodes_limit(std::size_t limit) override {
        record_limit_ = limit;
        if (!arena_ && limit) alloc(1 + (limit - 1) / 1024);
    }
    void set_hash_table(MateHashTable*) override {}
    void set_max_game_ply(int ply) override { max_game_ply_ = ply; }

    Move mate_dfpn(const Position& root, u64 nodes_limit) override {
        progress_.store(0, std::memory_order_relaxed);
        out_of_memory_.store(false, std::memory_order_relaxed);
        pv_.clear();
        pv_progress_.clear();
        reason_ = nullptr;
        if (stop.load(std::memory_order_relaxed)) return Move::none();
        if (config_set_ && (!supports_goal(config_.goal) || !supports_history_policy(config_.history)
            || !supports_repetition_policy(config_.repetition)
            || config_.position_history_plies < -1
            || (config_.position_history_plies >= 0 && config_.history != Dfpn::MateHistoryPolicy::IncludePrior))) {
            reason_ = "history GPS configuration not supported";
            return Move::none();
        }
        const bool fromRoot = config_set_ && config_.history == Dfpn::MateHistoryPolicy::FromRoot;
        // 詰将棋用Positionは履歴を固定長で保持する。1手分は終端判定の補助着手に残す。
        const int rootHistory = fromRoot ? 0 : root.rep_window();
        if (rootHistory < 0 || std::size_t(rootHistory) + 2 >= Position::MAX_HIST) {
            reason_ = "history GPS has no room for search";
            return Move::none();
        }
        const int capacityDepth = static_cast<int>(Position::MAX_HIST - 2 - std::size_t(rootHistory));
        int depth = std::min(MaxPlies, capacityDepth);
        if (max_game_ply_ > 0) {
            const auto remaining = std::int64_t(max_game_ply_) - root.game_ply() + 1;
            if (remaining <= 0) { reason_ = "history GPS depth limit reached"; return Move::none(); }
            depth = static_cast<int>(std::min<std::int64_t>(remaining, depth));
        }
        if (allocation_failed_) {
            out_of_memory_.store(true, std::memory_order_relaxed);
            return Move::none();
        }
        if (!arena_ || !record_limit_) {
            reason_ = "history GPS record limit reached";
            return Move::none();
        }
        // Positionは履歴用の大きな領域を持つ。探索中は一つの呼び出しだけが使うため、
        // 終了後も確保した領域を再利用し、各探索では必要な履歴だけをコピーする。
        // 使用前に必ず必要な状態をコピーするので、履歴全体のゼロ埋めは不要。
        if (!working_position_) working_position_.reset(new (std::nothrow) Position);
        if (!working_position_) { out_of_memory_.store(true, std::memory_order_relaxed); return Move::none(); }
        auto* copy = working_position_.get();
        std::vector<ExactHistoryPosition> trace;
        ReplayHistoryStatus history;
        const bool fromPosition = config_set_ && config_.history == Dfpn::MateHistoryPolicy::IncludePrior
            && config_.position_history_plies >= 0;
        const bool useValidatedRoot = !fromRoot && !fromPosition && validated_sfen_root_ && root.rep_window() == 0
            && root.game_ply() == validated_sfen_ply_
            && *validated_sfen_root_ == ExactHistoryPosition(root)
            && validated_sfen_root_->checked == bool(root.checkers());
        if (fromRoot) {
            if (stop.load(std::memory_order_relaxed))
                history = ReplayHistoryStatus::Stopped;
            else if (!copy->copy_mate_root_from(root, static_cast<std::size_t>(depth)))
                history = ReplayHistoryStatus::CopyFailure;
            else {
                trace.emplace_back(*copy);
                history = stop.load(std::memory_order_relaxed) ? ReplayHistoryStatus::Stopped
                                                               : ReplayHistoryStatus::Complete;
            }
        } else if (fromPosition) {
            if (stop.load(std::memory_order_relaxed))
                history = ReplayHistoryStatus::Stopped;
            else if (root.rep_window() != config_.position_history_plies
                     || !copy->copy_mate_history_from(root, ValidatedHistoryLimit, static_cast<std::size_t>(depth)))
                history = ReplayHistoryStatus::CopyFailure;
            else {
                history = ReplayHistoryStatus::Complete;
                trace.reserve(static_cast<std::size_t>(config_.position_history_plies) + 1);
                for (int distance = config_.position_history_plies; distance > 0; --distance) {
                    if (stop.load(std::memory_order_relaxed)) { history = ReplayHistoryStatus::Stopped; break; }
                    HASH_KEY key;
                    bool checked = false;
                    if (!copy->mate_history_key_and_check(distance, key, checked)) {
                        history = ReplayHistoryStatus::Mismatch;
                        break;
                    }
                    trace.emplace_back(key, (distance & 1) ? ~copy->side_to_move() : copy->side_to_move(), checked);
                }
                if (history == ReplayHistoryStatus::Complete) trace.emplace_back(*copy);
            }
        } else if (useValidatedRoot) {
            if (stop.load(std::memory_order_relaxed))
                history = ReplayHistoryStatus::Stopped;
            else if (!copy->copy_mate_history_from(root, ValidatedHistoryLimit, static_cast<std::size_t>(depth)))
                history = ReplayHistoryStatus::CopyFailure;
            else {
                trace.emplace_back(*copy);
                history = stop.load(std::memory_order_relaxed) ? ReplayHistoryStatus::Stopped
                                                               : ReplayHistoryStatus::Complete;
            }
        } else
            history = prepare_history_proof(origin_, sfen_, moves_, root, *copy, ValidatedHistoryLimit,
                                            static_cast<std::size_t>(depth), trace, &stop, assume_sfen_root_);
        if (history != ReplayHistoryStatus::Complete) {
            if (history == ReplayHistoryStatus::AllocationFailure) out_of_memory_.store(true, std::memory_order_relaxed);
            else if (history != ReplayHistoryStatus::Stopped) reason_ = "history GPS could not validate input history";
            return Move::none();
        }
        const auto limit = nodes_limit ? nodes_limit : std::numeric_limits<u64>::max();
        // 共有候補の検証も通常探索と同じノード予算を消費する。
        bool budgetExhausted = false;
        const auto enterVerificationNode = [&]() {
            if (stop.load(std::memory_order_relaxed)) return false;
            const auto count = progress_.load(std::memory_order_relaxed);
            if (count >= limit) { budgetExhausted = true; return false; }
            progress_.store(count + 1, std::memory_order_relaxed);
            return true;
        };
        const auto verificationFailed = [&]() {
            if (budgetExhausted) reason_ = "history GPS node limit reached";
            return budgetExhausted || stop.load(std::memory_order_relaxed);
        };
        const bool twofold = !config_set_ || config_.repetition != Dfpn::MateRepetitionPolicy::Fourfold;
        const bool needPv = !config_set_ || config_.need_pv;
        const bool includePrior = config_set_ && config_.history == Dfpn::MateHistoryPolicy::IncludePrior;
        HistoryDigest historyDigest;
        if (includePrior && shared_hints_) historyDigest = HistorySearchContext::digest_of(trace);
        SharedMateTable::AttackEntry rootHint;
        if ((fromRoot || includePrior) && shared_hints_)
            rootHint = shared_hints_->probe_attack(root.key(), root.side_to_move());
        // 王手が存在しない終端は履歴に依存しない。ただし開始時点ですでに
        // 四回一致している履歴などは、通常探索と同様に受け付けない。
        if ((fromRoot || includePrior) && shared_hints_
            && root.square<KING>(~root.side_to_move()) != SQ_NB
            && rootHint.no_checks >= 0) {
            HistorySearchContext context(0, 0);
            context.set_twofold_search(twofold);
            if (context.start(*copy, trace, root.side_to_move(), ValidatedHistoryLimit, 0) == HistoryStatus::Ready
                && !stop.load(std::memory_order_relaxed))
                return Move::null();
        }
        // 初手だけを求める場合、同じ履歴方針と履歴識別値の根で得た
        // 詰み証明を再利用できる。異なる履歴の途中局面には使わない。
        if ((fromRoot || includePrior) && !needPv && shared_hints_) {
            const auto cached = fromRoot
                ? shared_hints_->probe_root_mate(root.key(), root.side_to_move(), depth, twofold)
                : shared_hints_->probe_history_mate(root.key(), root.side_to_move(), depth,
                                                    historyDigest.first, historyDigest.second, trace.size(), twofold);
            if (!stop.load(std::memory_order_relaxed) && cached.is_ok()
                && root.pseudo_legal(cached, true) && root.legal(cached) && root.gives_check(cached)) {
                pv_ = {cached};
                pv_progress_.publish(pv_);
                return cached;
            }
        }
        if ((fromRoot || includePrior) && shared_hints_
            && shared_hints_->probe_proven_no_mate(root.key(), root.side_to_move(), fromRoot, depth, limit,
                                                   historyDigest.first, historyDigest.second, trace.size(), nullptr, twofold)
            && !stop.load(std::memory_order_relaxed))
            return Move::null();
        bool cachedNoMateWithinDepth = false;
        if ((fromRoot || includePrior) && shared_hints_) {
            cachedNoMateWithinDepth = fromRoot
                ? shared_hints_->probe_root_no_mate(root.key(), root.side_to_move(), depth, twofold)
                : shared_hints_->probe_history_no_mate(root.key(), root.side_to_move(), depth,
                                                       historyDigest.first, historyDigest.second, trace.size(), twofold);
        }
        // 短い詰みは、別履歴でも全応手と千日手を検証できる場合だけ再利用する。
        // 応手数を制限し、共有表の候補が欠ける場合は通常探索に戻る。
        if ((fromRoot || includePrior) && !needPv && shared_hints_ && depth > 0) {
            const auto hint = rootHint.move;
            if (!stop.load(std::memory_order_relaxed) && hint.is_ok()
                && root.pseudo_legal(hint, true) && root.legal(hint) && root.gives_check(hint)) {
                constexpr std::size_t MaxSharedDefenses = 8;
                std::array<std::array<Move, 3>, MaxSharedDefenses> lines{};
                std::size_t lineCount = 0;
                int lineLength = 0;
                if (!enterVerificationNode() || !enterVerificationNode()) {
                    verificationFailed(); return Move::none();
                }
                copy->do_move(hint);
                const bool noEscape = shared_hints_->probe_no_escapes(copy->key(), root.side_to_move());
                if (noEscape && result_after_move(ProofDisproof::no_escape(), hint).is_checkmate_success()) {
                    lines[0][0] = hint;
                    lineCount = 1;
                    lineLength = 1;
                }
                else if (!noEscape && depth >= 3 && !stop.load(std::memory_order_relaxed)) {
                    const auto escapes = generate_escape_moves(*copy);
                    if (escapes.in_check && !escapes.moves.empty() && escapes.moves.size() <= MaxSharedDefenses
                        && limit >= 1 + 2 * escapes.moves.size()) {
                        bool allMated = true;
                        for (const auto escape : escapes.moves) {
                            if (stop.load(std::memory_order_relaxed)) { allMated = false; break; }
                            if (!enterVerificationNode()) { allMated = false; break; }
                            copy->do_move(escape);
                            const auto next = shared_hints_->probe(copy->key(), root.side_to_move());
                            bool mated = false;
                            if (next.is_ok() && copy->pseudo_legal(next, true) && copy->legal(next)
                                && copy->gives_check(next)
                                && result_after_move(ProofDisproof::no_escape(), next).is_checkmate_success()) {
                                if (!enterVerificationNode()) {
                                    allMated = false; copy->undo_move(escape); break;
                                }
                                copy->do_move(next);
                                mated = shared_hints_->probe_no_escapes(copy->key(), root.side_to_move());
                                copy->undo_move(next);
                            }
                            copy->undo_move(escape);
                            if (!mated) { allMated = false; break; }
                            lines[lineCount++] = {hint, escape, next};
                        }
                        if (allMated) lineLength = 3;
                    }
                }
                copy->undo_move(hint);
                if (lineLength) {
                    HistorySearchContext context(0, 0);
                    context.set_twofold_search(twofold);
                    if (context.start(*copy, trace, root.side_to_move(), ValidatedHistoryLimit,
                                      static_cast<std::size_t>(lineLength)) == HistoryStatus::Ready) {
                        const auto verify = [&](auto&& self, const std::array<Move, 3>& line, int index) -> bool {
                            if (stop.load(std::memory_order_relaxed)) return false;
                            if (index == lineLength) return true;
                            if (!enterVerificationNode()) return false;
                            bool valid = false;
                            const auto status = context.visit_child(*copy, line[index], [&](HistoryStatus state) {
                                if (state == HistoryStatus::Ready) valid = self(self, line, index + 1);
                            });
                            return status == HistoryStatus::Ready && valid;
                        };
                        bool allValid = true;
                        for (std::size_t i = 0; i < lineCount && allValid; ++i)
                            allValid = verify(verify, lines[i], 0);
                        if (allValid && !stop.load(std::memory_order_relaxed)) {
                            pv_ = {hint};
                            pv_progress_.publish(pv_);
                            return hint;
                        }
                    }
                }
            }
        }
        if (verificationFailed()) return Move::none();
        // 全王手に対して、合法な応手の後に王手が存在しないことを再検証できれば、
        // 別履歴で得た候補手を使っても現在の履歴における無制限の不詰を証明できる。
        if ((fromRoot || includePrior) && shared_hints_ && depth >= 2
            && root.square<KING>(~root.side_to_move()) != SQ_NB
            && shared_hints_->has_no_mate_hint(root.key(), root.side_to_move())) {
            if (!enterVerificationNode()) { verificationFailed(); return Move::none(); }
            constexpr std::size_t MaxSharedChecks = 8;
            const auto checks = generate_check_moves(*copy);
            if (!checks.moves.empty() && checks.moves.size() <= MaxSharedChecks
                && limit >= 1 + 2 * checks.moves.size()) {
                HistorySearchContext context(0, 0);
                context.set_twofold_search(twofold);
                if (context.start(*copy, trace, root.side_to_move(), ValidatedHistoryLimit,
                                  depth >= 4 ? 4 : 2) == HistoryStatus::Ready) {
                    bool allRefuted = true;
                    u64 proofBudget = 1 + 2 * checks.moves.size();
                    unsigned proofDepth = 2;
                    // 子の別履歴の候補は確定値にせず、現在の経路で全王手と応手を検証する。
                    // 葉が王手なしになる2手の反証だけを扱い、それ以上は通常探索に任せる。
                    const auto verifyChild = [&]() -> bool {
                        if (depth < 4 || stop.load(std::memory_order_relaxed)
                            || !shared_hints_->has_no_mate_hint(copy->key(), root.side_to_move())) return false;
                        const auto childChecks = generate_check_moves(*copy);
                        if (childChecks.moves.empty()) {
                            shared_hints_->store_no_checks(copy->key(), root.side_to_move(), childChecks.has_pawn_checkmate);
                            return true;
                        }
                        if (childChecks.moves.size() > MaxSharedChecks) return false;
                        const u64 extra = 2 * childChecks.moves.size();
                        if (proofBudget > limit || extra > limit - proofBudget) return false;
                        const auto childKey = copy->key();
                        const auto childDigest = context.path_digest();
                        const auto childHistorySize = context.path_size();
                        for (const auto childCheck : childChecks.moves) {
                            if (stop.load(std::memory_order_relaxed)) return false;
                            bool childRefuted = false;
                            if (!enterVerificationNode()) return false;
                            const auto childStatus = context.visit_child(*copy, childCheck, [&](HistoryStatus state) {
                                if (state != HistoryStatus::Ready) return;
                                const auto response = shared_hints_->probe(copy->key(), root.side_to_move());
                                const auto responses = generate_escape_moves(*copy);
                                if (!responses.in_check
                                    || std::find(responses.moves.begin(), responses.moves.end(), response) == responses.moves.end())
                                    return;
                                if (!enterVerificationNode()) return;
                                const auto responseStatus = context.visit_child(*copy, response, [&](HistoryStatus next) {
                                    if (next == HistoryStatus::Ready)
                                        childRefuted = shared_hints_->probe_no_checks(copy->key(), root.side_to_move()) >= 0;
                                });
                                if (responseStatus != HistoryStatus::Ready) childRefuted = false;
                            });
                            if (childStatus != HistoryStatus::Ready || !childRefuted) return false;
                        }
                        if (stop.load(std::memory_order_relaxed)) return false;
                        proofBudget += extra;
                        proofDepth = std::max(proofDepth, 4u);
                        shared_hints_->store_proven_no_mate(childKey, root.side_to_move(), false,
                                                            static_cast<unsigned>(1 + extra), 2,
                                                            childDigest.first, childDigest.second, childHistorySize, twofold);
                        return true;
                    };
                    for (const auto check : checks.moves) {
                        if (stop.load(std::memory_order_relaxed)) { allRefuted = false; break; }
                        bool refuted = false;
                        if (!enterVerificationNode()) { allRefuted = false; break; }
                        const auto checkStatus = context.visit_child(*copy, check, [&](HistoryStatus state) {
                            if (state != HistoryStatus::Ready) return;
                            const auto escape = shared_hints_->probe(copy->key(), root.side_to_move());
                            const auto escapes = generate_escape_moves(*copy);
                            if (!escapes.in_check
                                || std::find(escapes.moves.begin(), escapes.moves.end(), escape) == escapes.moves.end())
                                return;
                            if (!enterVerificationNode()) return;
                            const auto escapeStatus = context.visit_child(*copy, escape, [&](HistoryStatus next) {
                                if (next == HistoryStatus::Ready) {
                                    refuted = shared_hints_->probe_no_checks(copy->key(), root.side_to_move()) >= 0;
                                    if (!refuted && depth >= 4 && proofBudget <= limit) {
                                        const auto digest = context.path_digest();
                                        unsigned childDepth = 0;
                                        const auto childBudget = shared_hints_->probe_proven_no_mate(
                                            copy->key(), root.side_to_move(), false, depth - 2, limit - proofBudget,
                                            digest.first, digest.second, context.path_size(), &childDepth, twofold);
                                        if (childBudget) {
                                            proofBudget += childBudget;
                                            proofDepth = std::max(proofDepth, 2 + childDepth);
                                            refuted = true;
                                        }
                                    }
                                    if (!refuted) refuted = verifyChild();
                                }
                            });
                            if (escapeStatus != HistoryStatus::Ready) refuted = false;
                        });
                        if (checkStatus != HistoryStatus::Ready || !refuted) { allRefuted = false; break; }
                    }
                    if (allRefuted && !stop.load(std::memory_order_relaxed)) {
                        if (proofBudget <= std::numeric_limits<unsigned>::max())
                            shared_hints_->store_proven_no_mate(root.key(), root.side_to_move(), fromRoot,
                                                                static_cast<unsigned>(proofBudget), proofDepth, historyDigest.first,
                                                                historyDigest.second, trace.size(), twofold);
                        return Move::null();
                    }
                }
            }
        }
        if (verificationFailed()) return Move::none();
        if (cachedNoMateWithinDepth && !stop.load(std::memory_order_relaxed)) {
            reason_ = "history GPS not resolved within depth limit";
            return Move::none();
        }
        HistoryGpsResult result;
        // 共有候補の再検証は、部分応手による候補の変更にまだ対応していない。
        // 履歴方針を明示した組み込み呼び出しと共有候補を使う呼び出しでは、
        // 既存の探索を維持する。詰将棋エンジンのLegacy方針では試験済みの
        // 部分応手と短手数探索を使う。
        const bool useOslSearch = !shared_hints_ && (!config_set_ || config_.history == Dfpn::MateHistoryPolicy::Legacy);
        // 早い切り替えは短手数の一部で探索量を増やしたため、長い探索に限る。
        constexpr u64 OslActivationNodes = 262144;
        if (parallel_workers_ > 1 && parallel_executor_) {
            // 短い探索では補助ワーカーを起こさない。並列開始後も同じ表を使う。
            record_peak_.store(0, std::memory_order_relaxed);
            ConcurrentHistoryRecordTable records(*arena_, record_limit_, ValidatedHistoryLimit + std::size_t(depth) + 1,
                                                 std::min<std::size_t>(record_limit_, 4096), false);
            constexpr u64 SerialPilotNodes = 512;
            const auto alreadyVisited = progress_.load(std::memory_order_relaxed);
            const auto pilotLimit = alreadyVisited + std::min(limit - alreadyVisited, SerialPilotNodes);
            // 詰探索では同一局面の2回目を反復として扱う。
            HistoryGpsSearch pilot;
            pilot.set_twofold_search(twofold);
            pilot.set_osl_partial_study(useOslSearch);
            pilot.set_d2_study(useOslSearch);
            pilot.set_osl_activation_nodes(OslActivationNodes);
            result = pilot.run(*copy, trace, depth, pilotLimit, record_limit_, ValidatedHistoryLimit, &stop,
                               0, 4096, false, true, &progress_, nullptr, nullptr, shared_hints_, &records,
                               nullptr, nullptr, 0, alreadyVisited);
            const bool pilotProvedMate = result.outcome() == HistoryGpsOutcome::MateWithinDepth;
            if (pilotProvedMate && needPv)
                pilot.restore_shared_line(*copy, trace, depth, limit, record_limit_, ValidatedHistoryLimit,
                                          &stop, records, progress_, result);
            if (!pilotProvedMate && result.status() == HistoryGpsStatus::NodeLimit && pilotLimit < limit
                && !stop.load(std::memory_order_relaxed)) {
                // 短い探索では通知領域も不要。ワーカーを起こす直前に確保する。
                if (!records.configure_workers(parallel_workers_) || !records.activate_parallel()) {
                    out_of_memory_.store(true, std::memory_order_relaxed);
                    return Move::none();
                }
                const auto runStage = [&](std::size_t workers, u64 stageLimit) {
                    for (std::size_t i = 0; i < workers; ++i) {
                        if (!parallel_positions_[i])
                            parallel_positions_[i].reset(new (std::nothrow) Position);
                        if (!parallel_positions_[i]) { out_of_memory_.store(true, std::memory_order_relaxed); return; }
                        if (!parallel_positions_[i]->copy_mate_history_from(*copy, ValidatedHistoryLimit, static_cast<std::size_t>(depth))) {
                            reason_ = "history GPS could not copy parallel root";
                            return;
                        }
                    }
                    std::atomic<bool> finished{false};
                    std::vector<HistoryGpsResult> results(workers);
                    parallel_executor_(workers, [&](std::size_t i) {
                        HistoryGpsSearch search;
                        search.set_twofold_search(twofold);
                        search.set_osl_partial_study(useOslSearch);
                        search.set_d2_study(useOslSearch);
                        search.set_osl_activation_nodes(OslActivationNodes);
                        results[i] = search.run(*parallel_positions_[i], trace, depth, stageLimit, record_limit_, ValidatedHistoryLimit, &stop,
                                                0, 4096, false, true, nullptr, nullptr, nullptr, shared_hints_, &records,
                                                &progress_, &finished, static_cast<unsigned>(i));
                        if (results[i].outcome() != HistoryGpsOutcome::Unresolved)
                            finished.store(true, std::memory_order_relaxed);
                    });
                    result = HistoryGpsResult();
                    for (const auto& candidate : results)
                        if (candidate.outcome() != HistoryGpsOutcome::Unresolved) { result = candidate; break; }
                    if (result.status() == HistoryGpsStatus::Unknown)
                        for (const auto& candidate : results)
                            if (candidate.status() != HistoryGpsStatus::Stopped) { result = candidate; break; }
                    if (needPv && result.outcome() == HistoryGpsOutcome::MateWithinDepth) {
                        HistoryGpsSearch restorer;
                        restorer.set_twofold_search(twofold);
                        restorer.restore_shared_line(*copy, trace, depth, limit, record_limit_, ValidatedHistoryLimit,
                                                     &stop, records, progress_, result);
                    }
                };
                // まず少数のワーカーで分担し、長引く場合にだけ残りを参加させる。
                const auto firstWorkers = std::min<std::size_t>(parallel_workers_, 4);
                const auto firstLimit = firstWorkers < parallel_workers_ ? std::min<u64>(limit, 65536) : limit;
                runStage(firstWorkers, firstLimit);
                if (result.outcome() == HistoryGpsOutcome::Unresolved && firstWorkers < parallel_workers_
                    && !out_of_memory_.load(std::memory_order_relaxed) && !stop.load(std::memory_order_relaxed)
                    && progress_.load(std::memory_order_relaxed) < limit)
                    runStage(parallel_workers_, limit);
            }
        } else {
            HistoryGpsSearch search;
            search.set_twofold_search(twofold);
            search.set_osl_partial_study(useOslSearch);
            search.set_d2_study(useOslSearch);
            search.set_osl_activation_nodes(OslActivationNodes);
            result = search.run(*copy, trace, depth, limit, record_limit_, ValidatedHistoryLimit, &stop,
                                0, 4096, needPv, true, &progress_, arena_.get(), &record_peak_, shared_hints_,
                                nullptr, nullptr, nullptr, 0, progress_.load(std::memory_order_relaxed));
        }
        // 王手候補が全くない終端は手数上限や探索開始前の履歴に依存しない。
        // それ以外の指定手数以内の不詰は無制限の不詰に変換しない。
        if (result.outcome() == HistoryGpsOutcome::NoMateWithinDepth && shared_hints_
            && shared_hints_->probe_no_checks(root.key(), root.side_to_move()) >= 0)
            return Move::null();
        if (result.outcome() == HistoryGpsOutcome::NoMateWithinDepth && shared_hints_
            && !stop.load(std::memory_order_relaxed)) {
            if (fromRoot)
                shared_hints_->store_root_no_mate(root.key(), root.side_to_move(), depth, twofold);
            else if (includePrior)
                shared_hints_->store_history_no_mate(root.key(), root.side_to_move(), depth,
                                                     historyDigest.first, historyDigest.second, trace.size(), twofold);
        }
        if (result.outcome() != HistoryGpsOutcome::MateWithinDepth || !result.mate_move().is_ok()
            || (needPv && result.mate_line().empty())) {
            if (result.status() == HistoryGpsStatus::NodeLimit) reason_ = "history GPS node limit reached";
            else if (result.status() == HistoryGpsStatus::TableLimit) reason_ = "history GPS record limit reached";
            else if (result.status() == HistoryGpsStatus::AllocationFailure)
                out_of_memory_.store(true, std::memory_order_relaxed);
            else if (result.status() != HistoryGpsStatus::Stopped) reason_ = "history GPS not resolved within depth limit";
            return Move::none();
        }
        if (needPv) pv_ = result.mate_line();
        else pv_ = {result.mate_move()};
        if (fromRoot && shared_hints_ && !stop.load(std::memory_order_relaxed))
            shared_hints_->store_root_mate(root.key(), root.side_to_move(), depth, result.mate_move(), twofold);
        else if (includePrior && shared_hints_ && !stop.load(std::memory_order_relaxed))
            shared_hints_->store_history_mate(root.key(), root.side_to_move(), depth,
                                              historyDigest.first, historyDigest.second, trace.size(), result.mate_move(), twofold);
        pv_progress_.publish(pv_);
        return pv_.front();
    }
    std::vector<Move> get_pv() const override { return pv_; }
    std::vector<Move> get_current_pv() const override { return pv_progress_.snapshot(); }
    u64 get_nodes_searched() const override { return progress_.load(std::memory_order_relaxed); }
    // 現状は返した一手順の長さであり、玉方が最長に逃げた場合の保証手数ではない。
    // need_pv=false では初手しか保存しないため、この値を詰み手数として使用しない。
    int get_mate_ply() const override { return static_cast<int>(pv_.size()); }
    bool is_out_of_memory() const override { return out_of_memory_.load(std::memory_order_relaxed); }
    const char* incomplete_reason() const override { return reason_; }
    int hashfull() const override {
        if (!table_bytes_) return 0;
        // 読み出しは探索中も可能。値は局面表arenaの現在使用量の千分率。
        const auto used = record_used_.load(std::memory_order_relaxed);
        return static_cast<int>(std::min<long double>(1000, static_cast<long double>(used) * 1000 / table_bytes_));
    }

   private:
    std::atomic<std::uint64_t> progress_{0};
    std::atomic<bool> out_of_memory_{false};
    std::atomic<std::size_t> record_used_{0};
    std::atomic<std::size_t> record_peak_{0};
    std::unique_ptr<BoundedArena> arena_;
    std::unique_ptr<Position> working_position_;
    std::size_t parallel_workers_ = 0;
    std::vector<std::unique_ptr<Position>> parallel_positions_;
    ParallelExecutor parallel_executor_;
    SharedMateTable* shared_hints_ = nullptr;
    PvProgress pv_progress_;
    bool origin_ = false, assume_sfen_root_ = false;
    std::string sfen_;
    std::vector<Move> moves_, pv_;
    std::optional<ExactHistoryPosition> validated_sfen_root_;
    int validated_sfen_ply_ = 0;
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
