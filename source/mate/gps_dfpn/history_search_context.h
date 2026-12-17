// Experimental connection between the exact path and the history-scoped record table.
#ifndef GPS_DFPN_HISTORY_SEARCH_CONTEXT_H_INCLUDED
#define GPS_DFPN_HISTORY_SEARCH_CONTEXT_H_INCLUDED

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>

#include "bounded_history_record_table.h"
#include "concurrent_history_record_table.h"
#include "history_record_table.h"
#include "predecessor.h"

namespace YaneuraOu::Mate::GpsDfpn {

// replay_exact_history等で検証済みの履歴を使い、同一探索中だけ記録を保持する。
// enter()がReadyのときだけleave()する。いずれも対応するdo_move()/undo_move()の間に呼ぶ。
// 現局面の照合だけでは同一局面に至る別経路を区別できないため、経路との同期は呼び出し側が保証する。
// use_digest指定時、表の経路照合は局面hashから計算した128-bit識別値を使い、衝突の可能性がある。
// GPSの履歴付き探索で使う。探索設定や残り手数等の意味は呼び出し側が固定する。
class HistorySearchContext {
   public:
    // arena指定時、記録の所有領域はその上限内。arenaはcontextより長く生存させる。
    HistorySearchContext(std::size_t max_records, std::size_t max_context, BoundedArena* arena = nullptr,
                         std::size_t index_slots = 0, bool use_digest = false, bool enable_gc = false,
                         ConcurrentHistoryRecordTable* shared_records = nullptr, unsigned worker_id = 0)
        : records_(max_records, max_context), shared_records_(shared_records),
          use_digest_(use_digest), enable_gc_(enable_gc), worker_id_(worker_id) {
        if (arena && !shared_records_) bounded_records_.emplace(*arena, max_records, max_context, index_slots);
    }
    void set_twofold_search(bool enabled) { path_.set_twofold_search(enabled); }
    // 履歴の完全照合を維持したまま、研究用識別値を差分更新する。start前に設定する。
    void set_digest_tracking(bool enabled) { assert(!active_); track_digest_ = enabled; }
    HistorySearchContext(const HistorySearchContext&) = delete;
    HistorySearchContext& operator=(const HistorySearchContext&) = delete;
    HistorySearchContext(HistorySearchContext&&) = delete;
    HistorySearchContext& operator=(HistorySearchContext&&) = delete;

    HistoryStatus start(const Position& root, const std::vector<ExactHistoryPosition>& replayed,
                        Color attacker, std::size_t history_limit, std::size_t path_limit) {
        records_.clear();
        if (bounded_records_) bounded_records_->clear();
        active_ = false;
        path_tokens_.clear();
        digests_.clear();
        last_fourfold_ = FourfoldCheck::None;
        if (attacker != BLACK && attacker != WHITE) return HistoryStatus::InvalidHistory;
        path_.set_hash_only(use_digest_);
        const auto status = path_.start(root, replayed, history_limit, path_limit);
        if (status == HistoryStatus::Fourfold) last_fourfold_ = path_.last_fourfold_check();
        if (status == HistoryStatus::Ready)
        {
            if (next_token_ == std::numeric_limits<std::uint64_t>::max()) return HistoryStatus::InvalidHistory;
            attacker_ = attacker;
            root_ply_ = root.game_ply();
            root_size_ = path_.size();
            if (use_digest_ || track_digest_) {
                HistoryDigest digest;
                for (const auto& state : path_.positions()) digest = extend_digest(digest, state);
                digests_.push_back(digest);
            }
            path_tokens_.push_back(++next_token_);
            active_ = true;
        }
        return status;
    }

    HistoryStatus enter(const Position& pos) {
        last_fourfold_ = FourfoldCheck::None;
        if (!active_ || std::int64_t(pos.game_ply()) != std::int64_t(root_ply_)
                                                          + std::int64_t(path_.size() - root_size_) + 1)
            return HistoryStatus::InvalidHistory;
        if (next_token_ == std::numeric_limits<std::uint64_t>::max()) return HistoryStatus::InvalidHistory;
        const auto status = path_.enter(pos);
        if (status == HistoryStatus::Ready) {
            path_tokens_.push_back(++next_token_);
            if (use_digest_ || track_digest_) digests_.push_back(extend_digest(digests_.back(), path_.positions().back()));
        }
        if (status == HistoryStatus::Fourfold) last_fourfold_ = path_.last_fourfold_check();
        return status;
    }
    bool leave(const Position& pos) {
        if (!current(pos) || path_tokens_.size() <= 1 || !path_.leave()) return false;
        path_tokens_.pop_back();
        if (use_digest_ || track_digest_) digests_.pop_back();
        last_fourfold_ = FourfoldCheck::None;
        return true;
    }
    // 合法な着手を一時的に進める。callbackはReadyまたはFourfoldの子で呼び、
    // 局面と履歴を変更前に戻してから状態を返す。着手の合法性と局面の空きは呼び出し側が保証する。
    // callbackは再帰後に子の局面と履歴を復元する。Fourfoldでは子を履歴に追加せず、
    // callback内でlast_fourfold_check()を参照できる。
    // KnownCheck=trueは王手生成器など、着手が必ず王手となる呼び出し元だけが指定する。
    template<bool KnownCheck = false, typename Callback>
    HistoryStatus visit_child(Position& pos, Move move, Callback&& callback) {
        if (!current(pos) || !move.is_ok()) return HistoryStatus::InvalidHistory;
        if constexpr (KnownCheck) {
            ASSERT_LV5(pos.gives_check(move));
            pos.do_move(move, true);
        } else
            pos.do_move(move);
        auto status = enter(pos);
        if (status == HistoryStatus::Ready || status == HistoryStatus::Fourfold)
            callback(status);
        if (status == HistoryStatus::Ready && !leave(pos)) status = HistoryStatus::InvalidHistory;
        pos.undo_move(move);
        return status;
    }
    struct ChildRecord {
        HistoryStatus status = HistoryStatus::InvalidHistory;
        FourfoldCheck fourfold = FourfoldCheck::None;
        bool found = false;
        unsigned working = 0;
        Record record;
    };
    // GPSの子の下見用。記録がなくても子の持駒を持つ初期記録を返す。
    // 千日手の子には記録を使わず、履歴上限などの失敗も確定値に変換しない。
    template<bool KnownCheck = false>
    ChildRecord probe_child(Position& pos, Move move, int remaining, Piece captured) {
        if (remaining < 0) return {};
#if defined(GPS_LAZY_PROBE_STUDY)
        if (auto fast = probe_without_move<KnownCheck>(pos, move, remaining, captured)) return std::move(*fast);
#endif
        return probe_child_with_move<KnownCheck>(pos, move, remaining, captured);
    }
    // 実着手を使う経路。完全履歴用のフォールバックと両方式の照合に使う。
    template<bool KnownCheck = false>
    ChildRecord probe_child_with_move(Position& pos, Move move, int remaining, Piece captured) {
        ChildRecord child;
        if (remaining < 0) return child;
#if defined(GPS_LAZY_PROBE_STUDY)
        // This visit only inspects history, the table and move legality; it
        // always undoes the child before returning. No child effect state is
        // retained or used for a recursive search.
        const bool suspended = pos.gps_begin_probe();
#endif
        child.status = visit_child<KnownCheck>(pos, move, [&](HistoryStatus status) {
            if (status == HistoryStatus::Fourfold)
                child.fourfold = last_fourfold_check();
            else
            {
                child.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
                // 子の局面と表をすでに参照しているので、担当数も同じ区画ロックで取得する。
                child.found = probe(pos, remaining, move, captured, child.record,
                                    has_shared_records() ? &child.working : nullptr);
            }
        });
#if defined(GPS_LAZY_PROBE_STUDY)
        if (suspended) pos.gps_end_probe();
#endif
        if (child.status != HistoryStatus::Ready) child.found = false;
        return child;
    }
    FourfoldCheck last_fourfold_check() const { return last_fourfold_; }
    bool matches_position(const Position& pos) const { return current(pos); }
    // 同じ経路にいる間は不変。子を探索して戻れば親の値に戻る。
    // 異なる経路やstart()の再実行で同じ局面に戻っても以前の値を再利用しない。
    std::uint64_t path_token() const { return active_ && !path_tokens_.empty() ? path_tokens_.back() : 0; }
    std::size_t path_size() const { return active_ ? path_.size() : 0; }
    bool has_shared_records() const { return shared_records_ && shared_records_->parallel_active(); }
    std::uint64_t scheduling_key() const {
        const auto digest = path_digest();
        return ConcurrentHistoryRecordTable::scheduling_key(digest, path_.size());
    }
    ConcurrentHistoryRecordTable::WorkGuard mark_working() {
        auto* active = has_shared_records() ? shared_records_ : nullptr;
        return ConcurrentHistoryRecordTable::WorkGuard(active, active ? scheduling_key() : 0, worker_id_);
    }
    bool restart_pending(std::uint64_t& key) const { return has_shared_records() && shared_records_->restart_pending(worker_id_, key); }
    void clear_restart(std::uint64_t key) { if (has_shared_records()) shared_records_->clear_restart(worker_id_, key); }
    bool below_root() const { return active_ && path_.size() > root_size_; }
    HistoryDigest path_digest() const {
        return (use_digest_ || track_digest_) && !digests_.empty() ? digests_.back() : digest_of(path_.positions());
    }
    std::size_t record_count() const { return shared_records_ ? shared_records_->size()
        : bounded_records_ ? bounded_records_->size() : records_.size(); }
    // 根の履歴と探索内の履歴記録で同一の識別規則を使う。局面hash由来の衝突はあり得る。
    static HistoryDigest digest_of(const std::vector<ExactHistoryPosition>& history) {
        HistoryDigest digest;
        for (const auto& state : history) digest = extend_digest(digest, state);
        return digest;
    }
    // 借用時は別の履歴vectorを取り違えない。
    bool owns_history(const std::vector<ExactHistoryPosition>& history) const {
        return active_ && &history == &path_.positions();
    }
    // 同一の探索経路を一時的な証明検証に使えるか確認する。
    bool can_verify_certificate(const Position& pos, std::size_t plies) const {
        return current(pos) && pos.side_to_move() == attacker_ && plies <= path_.remaining_path_capacity();
    }
#if defined(GPS_LAZY_PROBE_STUDY)
    bool uses_hash_history() const { return use_digest_; }
    // 非詰みが確定した王手についても、実着手なしで履歴の進入・退出を行う。
    // 合成不能なら呼び出し側が通常の visit_child を実行する。
    std::optional<HistoryStatus> skip_nonmate_check(Position& pos, Move move) {
        const auto entered = enter_without_move<true>(pos, move);
        if (!entered) return std::nullopt;
        if (entered->status == HistoryStatus::Ready && !leave_without_move()) return HistoryStatus::InvalidHistory;
        return entered->status;
    }
#endif
    template<typename Callback>
    auto with_fourfold_checkpoint(Callback&& callback) {
        const auto saved = last_fourfold_;
        const auto saved_path = path_.last_fourfold_check();
        auto result = callback();
        last_fourfold_ = saved;
        path_.restore_last_fourfold_check(saved_path);
        return result;
    }
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
    // 調査用。着手・巻き戻しを挟んで参照を保持しない。
    const std::vector<ExactHistoryPosition>& study_history() const { return path_.positions(); }
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)

    bool store(const Position& pos, int remaining, Move incoming, Piece captured, const Record& record) {
        if (!current(pos)) return false;
        const HistoryRecordTable::Context context{path_.positions(), attacker_, remaining, pos.game_ply(), incoming, captured};
        if ((bounded_records_ || shared_records_) && use_digest_) {
            auto hashed = context;
            hashed.digest = &digests_.back();
            return shared_records_ ? shared_records_->store(hashed, record, worker_id_) : store_bounded(hashed, record);
        }
        if (shared_records_) return shared_records_->store(context, record, worker_id_);
        return bounded_records_ ? store_bounded(context, record) : records_.store(context, record);
    }
    bool probe(const Position& pos, int remaining, Move incoming, Piece captured, Record& record,
               unsigned* working = nullptr) const {
        if (working) *working = 0;
        if (!current(pos)) return false;
        const HistoryRecordTable::Context context{path_.positions(), attacker_, remaining, pos.game_ply(), incoming, captured};
        Record found;
        bool hit;
        if ((bounded_records_ || shared_records_) && use_digest_) {
            auto hashed = context;
            hashed.digest = &digests_.back();
            hit = shared_records_ ? shared_records_->probe(hashed, found, working) : bounded_records_->probe(hashed, found);
        } else if (shared_records_)
            hit = shared_records_->probe(context, found, working);
        else
            hit = bounded_records_ ? bounded_records_->probe(context, found) : records_.probe(context, found);
        // hash衝突では別局面の手が混ざる。生成された手の手番は表の照合で保証し、
        // 局面に対する擬似合法性・自殺手・攻方の王手をここで確認する。
        if (!hit || (found.best_move != Move::none()
            && (!found.best_move.is_ok() || !pos.pseudo_legal(found.best_move, true) || !pos.legal(found.best_move)
                || (pos.side_to_move() == attacker_ && !pos.gives_check(found.best_move))))) return false;
        record = std::move(found);
        return true;
    }

   private:
#if defined(GPS_LAZY_PROBE_STUDY)
    struct SyntheticEntry { HistoryStatus status; bool gives_check; };
    template<bool KnownCheck>
    std::optional<SyntheticEntry> enter_without_move(Position& pos, Move move) {
        if (!use_digest_ || !current(pos) || !move.is_ok()
            || next_token_ == std::numeric_limits<std::uint64_t>::max()
            || pos.game_ply() == std::numeric_limits<int>::max()) return std::nullopt;
        const auto successor = successor_position_key(pos, move);
        if (!successor) return std::nullopt;
        if constexpr (KnownCheck) { ASSERT_LV5(pos.gives_check(move)); }
        const bool gives_check = KnownCheck || pos.gives_check(move);
        ExactHistoryPosition next(successor->key, successor->position.turn, gives_check);
        next.black = successor->position.stands[BLACK];
        next.white = successor->position.stands[WHITE];
        last_fourfold_ = FourfoldCheck::None;
        const auto status = path_.enter_key(next);
        if (status == HistoryStatus::Fourfold) {
            last_fourfold_ = path_.last_fourfold_check();
            return SyntheticEntry{status, gives_check};
        }
        if (status != HistoryStatus::Ready) return SyntheticEntry{status, gives_check};
        path_tokens_.push_back(++next_token_);
        digests_.push_back(extend_digest(digests_.back(), path_.positions().back()));
        return SyntheticEntry{status, gives_check};
    }
    bool leave_without_move() {
        if (!path_.leave()) return false;
        path_tokens_.pop_back();
        digests_.pop_back();
        last_fourfold_ = FourfoldCheck::None;
        return true;
    }
    // hashのみで履歴を照合する下見。保存手の検証時だけ実着手する。
    // 合成できない場合は従来の着手・取り消し経路へ戻す。
    template<bool KnownCheck>
    std::optional<ChildRecord> probe_without_move(Position& pos, Move move, int remaining, Piece captured) {
        const auto entered = enter_without_move<KnownCheck>(pos, move);
        if (!entered) return std::nullopt;
        ChildRecord child;
        child.status = entered->status;
        if (child.status == HistoryStatus::Fourfold) { child.fourfold = last_fourfold_; return child; }
        if (child.status != HistoryStatus::Ready) return child;
        const auto& next = path_.positions().back();
        child.record = Record(next.black, next.white);
        HistoryRecordTable::Context context{path_.positions(), attacker_, remaining, pos.game_ply() + 1, move, captured};
        Record found;
        if (bounded_records_ || shared_records_) {
            context.digest = &digests_.back();
            child.found = shared_records_ ? shared_records_->probe(context, found,
                                      has_shared_records() ? &child.working : nullptr)
                                        : bounded_records_->probe(context, found);
        } else
            child.found = records_.probe(context, found);
        if (child.found && found.best_move != Move::none() && !found.best_move.is_ok())
            child.found = false;
        if (child.found && found.best_move.is_ok()) {
            const bool suspended = pos.gps_begin_probe();
            pos.do_move(move, entered->gives_check);
            const Move best = found.best_move;
            child.found = pos.pseudo_legal(best, true) && pos.legal(best)
                       && (pos.side_to_move() != attacker_ || pos.gives_check(best));
            pos.undo_move(move);
            if (suspended) pos.gps_end_probe();
        }
        if (child.found) child.record = std::move(found);
        if (!leave_without_move()) child.status = HistoryStatus::InvalidHistory;
        if (child.status != HistoryStatus::Ready) child.found = false;
        return child;
    }
#endif
    bool store_bounded(const HistoryRecordTable::Context& context, const Record& record) {
        if (!bounded_records_->can_store(context, record)) return false;
        while (!bounded_records_->store(context, record)) {
            if (!enable_gc_) return false;
            auto removed = bounded_records_->collect_small_trees(gc_threshold_);
            if (!removed) {
                const auto minimum = bounded_records_->minimum_unresolved_nodes();
                if (minimum == std::numeric_limits<std::uint64_t>::max()) return false;
                gc_threshold_ = minimum + 1;
                removed = bounded_records_->collect_small_trees(gc_threshold_);
            }
            if (!removed) return false;
            if (gc_threshold_ <= std::numeric_limits<std::uint64_t>::max() - 15) gc_threshold_ += 15;
        }
        return true;
    }
    unsigned worker_id_ = 0;
    bool enable_gc_ = false;
    std::uint64_t gc_threshold_ = 10;
    static u64 mix_digest(u64 value) {
        value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL;
        value ^= value >> 27; value *= 0x94d049bb133111ebULL;
        return value ^ (value >> 31);
    }
    static HistoryDigest extend_digest(HistoryDigest digest, const ExactHistoryPosition& state) {
        const u64 low = static_cast<u64>(state.key);
        u64 high = 0;
#if HASH_KEY_BITS > 64
        high ^= state.key.template extract64<1>();
#endif
#if HASH_KEY_BITS > 128
        high ^= mix_digest(state.key.template extract64<2>()) ^ mix_digest(state.key.template extract64<3>());
#endif
        digest.first = mix_digest(digest.first ^ low ^ (state.checked ? 0x9e3779b97f4a7c15ULL : 0));
        digest.second = mix_digest(digest.second ^ high ^ mix_digest(low + 0x517cc1b727220a95ULL)
                                   ^ (state.checked ? 0x94d049bb133111ebULL : 0));
        return digest;
    }
    bool current(const Position& pos) const {
        if (!active_ || path_.positions().empty()) return false;
        const auto& last = path_.positions().back();
        return std::int64_t(pos.game_ply()) == std::int64_t(root_ply_)
                                                   + std::int64_t(path_.size() - root_size_)
            && last.matches_position(pos, use_digest_);
    }

    ExactRepetitionHistory path_;
    HistoryRecordTable records_;
    std::optional<BoundedHistoryRecordTable> bounded_records_;
    ConcurrentHistoryRecordTable* shared_records_ = nullptr;
    Color attacker_ = BLACK;
    int root_ply_ = 0;
    std::size_t root_size_ = 0;
    std::uint64_t next_token_ = 0;
    std::vector<std::uint64_t> path_tokens_;
    std::vector<HistoryDigest> digests_;
    bool use_digest_ = false;
    bool track_digest_ = false;
    FourfoldCheck last_fourfold_ = FourfoldCheck::None;
    bool active_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_HISTORY_SEARCH_CONTEXT_H_INCLUDED
