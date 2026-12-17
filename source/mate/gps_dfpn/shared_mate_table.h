// Shared move-ordering hints and history-independent terminal positions.
#ifndef GPS_DFPN_SHARED_MATE_TABLE_H_INCLUDED
#define GPS_DFPN_SHARED_MATE_TABLE_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "../../position.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 共有手は現在の合法手集合と探索対象の両方に含まれる場合だけ優先する。
inline bool prioritize_shared_hint(const std::vector<Move>& legal, std::vector<Move>& ordered, Move hint) {
    if (!hint.is_ok() || std::find(legal.begin(), legal.end(), hint) == legal.end()) return false;
    const auto it = std::find(ordered.begin(), ordered.end(), hint);
    if (it == ordered.end()) return false;
    std::rotate(ordered.begin(), it, it + 1);
    return true;
}

// 同一バケットの参照・更新は同じmutexで保護する。探索の停止中のみ破棄する。
// 通常の指し手ヒントは経路・手数に依存し得るため、証明としては使用しない。
// 履歴非依存の終端と、履歴方針・探索深さを限定した根の確定結果は別に記録する。
class SharedMateTable {
    struct Entry {
        HASH_KEY position_key{};
        Move move = Move::none();
        Color attacker = BLACK;
        bool valid = false;
        bool no_checks = false;
        bool pawn_foul = false;
        bool no_escapes = false;
        bool no_mate_candidate = false;
        // 探索方針が違う確定結果を混同しない。着手ヒントと終端情報は共通。
        bool proofs_twofold = false;
        Move root_mate = Move::none();
        int root_mate_depth = 0;
        int root_no_mate_depth = -1;
        // 並列GPS固有の循環方針で、履歴なしの根から確定した不詰。
        int gps_root_no_mate_depth = -1;
        unsigned root_proven_no_mate_nodes = 0;
        unsigned root_proven_no_mate_depth = 0;
        Move history_mate = Move::none();
        int history_mate_depth = 0;
        int history_no_mate_depth = -1;
        unsigned history_proven_no_mate_nodes = 0;
        unsigned history_proven_no_mate_depth = 0;
        u64 history_digest_first = 0, history_digest_second = 0;
        std::size_t history_size = 0;
    };

   public:
    struct AttackEntry {
        Move move = Move::none();
        // -1は未登録。0/1は王手候補がない局面での打歩詰め候補の有無。
        int no_checks = -1;
    };
    struct DefenseEntry {
        Move move = Move::none();
        bool no_escapes = false;
    };
    explicit SharedMateTable(std::size_t count, std::size_t mutex_count = 8192) {
        if (!count || !mutex_count || count > std::numeric_limits<std::size_t>::max() / sizeof(Entry)) return;
        entries_.reset(new (std::nothrow) Entry[count]);
        if (!entries_) return;
        mutex_count = std::min(count, mutex_count);
        if (mutex_count > std::numeric_limits<std::size_t>::max() / sizeof(std::mutex)) { entries_.reset(); return; }
        mutexes_.reset(new (std::nothrow) std::mutex[mutex_count]);
        if (!mutexes_) { entries_.reset(); return; }
        count_ = count;
        mutex_count_ = mutex_count;
    }

    bool available() const { return bool(entries_); }
    std::size_t capacity() const { return count_; }

    AttackEntry probe_attack(const HASH_KEY& key, Color attacker) const {
        if (!available() || (attacker != BLACK && attacker != WHITE)) return {};
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) return {};
        return {entry.move, entry.no_checks ? int(entry.pawn_foul) : -1};
    }

    Move probe(const HASH_KEY& key, Color attacker) const {
        return probe_attack(key, attacker).move;
    }

    void store(const HASH_KEY& key, Color attacker, Move move) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || !move.is_ok()) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) {
            entry = Entry{};
        }
        entry.position_key = key;
        entry.attacker = attacker;
        entry.move = move;
        entry.valid = true;
    }

    // childの直前手を受方の候補として保存する。候補は利用先で合法性を検証する。
    // 呼び出し元はchildがその着手後の局面であることを保証する。
    bool store_predecessor_hint(const Position& child, Move previous_move) {
        HASH_KEY previous_key;
        if (!available() || !previous_move.is_ok() || !child.mate_history_key(1, previous_key)) return false;
        HASH_KEY ancestor_key;
        if (child.mate_history_key(2, ancestor_key)) mark_no_mate_candidate(ancestor_key, child.side_to_move());
        store(previous_key, child.side_to_move(), previous_move);
        return true;
    }

    // 不詰を確定する値ではない。全王手を再検証する候補としてだけ扱う。
    void mark_no_mate_candidate(const HASH_KEY& key, Color attacker) {
        if (!available() || (attacker != BLACK && attacker != WHITE)) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        entry.position_key = key;
        entry.attacker = attacker;
        entry.no_mate_candidate = true;
        entry.valid = true;
    }

    // -1は未登録。0/1は王手候補がない局面での打歩詰め候補の有無。
    int probe_no_checks(const HASH_KEY& key, Color attacker) const {
        return probe_attack(key, attacker).no_checks;
    }

    // 対象局面の玉の存在と合法な王手候補が空であることを検証した呼び出し元だけが使用する。
    void store_no_checks(const HASH_KEY& key, Color attacker, bool pawn_foul) {
        if (!available() || (attacker != BLACK && attacker != WHITE)) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) {
            entry = Entry{};
        }
        entry.position_key = key;
        entry.attacker = attacker;
        entry.no_checks = true;
        entry.pawn_foul = pawn_foul;
        entry.valid = true;
    }

    // 王手中で合法応手がないことだけを共有する。呼び出し元は先に経路の千日手を検査する。
    DefenseEntry probe_defense(const HASH_KEY& key, Color attacker) const {
        if (!available() || (attacker != BLACK && attacker != WHITE)) return {};
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) return {};
        return {entry.move, entry.no_escapes};
    }

    bool probe_no_escapes(const HASH_KEY& key, Color attacker) const {
        return probe_defense(key, attacker).no_escapes;
    }

    void store_no_escapes(const HASH_KEY& key, Color attacker) {
        if (!available() || (attacker != BLACK && attacker != WHITE)) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) {
            entry = Entry{};
        }
        entry.position_key = key;
        entry.attacker = attacker;
        entry.no_escapes = true;
        entry.valid = true;
    }

    // 開始前の履歴を無視した根からの詰み証明だけを保存する。
    // 保存した探索上限以上で、同じ履歴方針の根に限り使える。
    Move probe_root_mate(const HASH_KEY& key, Color attacker, int depth, bool twofold = false) const {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0) return Move::none();
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        return entry.valid && entry.attacker == attacker && entry.position_key == key && entry.proofs_twofold == twofold
                && entry.root_mate.is_ok() && depth >= entry.root_mate_depth ? entry.root_mate : Move::none();
    }

    void store_root_mate(const HASH_KEY& key, Color attacker, int depth, Move move, bool twofold = false) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0 || !move.is_ok()) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        prepare_proof_policy(entry, twofold);
        if (!entry.root_mate.is_ok() || depth < entry.root_mate_depth) {
            entry.root_mate = move;
            entry.root_mate_depth = depth;
        }
        entry.position_key = key;
        entry.attacker = attacker;
        entry.valid = true;
    }

    // 指定手数以内の不詰であり、無制限の不詰ではない。
    bool probe_root_no_mate(const HASH_KEY& key, Color attacker, int depth, bool twofold = false) const {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0) return false;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        return entry.valid && entry.attacker == attacker && entry.position_key == key && entry.proofs_twofold == twofold
            && entry.root_no_mate_depth >= depth;
    }

    // 別履歴の記録も候補の有無を示すだけ。確定値としては使わない。
    bool has_no_mate_hint(const HASH_KEY& key, Color attacker) const {
        if (!available() || (attacker != BLACK && attacker != WHITE)) return false;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        return entry.valid && entry.attacker == attacker && entry.position_key == key
            && (entry.no_mate_candidate || entry.root_no_mate_depth >= 0 || entry.history_no_mate_depth >= 0
                || entry.root_proven_no_mate_nodes || entry.history_proven_no_mate_nodes);
    }

    void store_root_no_mate(const HASH_KEY& key, Color attacker, int depth, bool twofold = false) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        prepare_proof_policy(entry, twofold);
        entry.root_no_mate_depth = std::max(entry.root_no_mate_depth, depth);
        entry.position_key = key;
        entry.attacker = attacker;
        entry.valid = true;
    }

    // 他のソルバーの履歴・循環方針とは混ぜない。同じ根と探索深さでのみ使う。
    bool probe_gps_root_no_mate(const HASH_KEY& key, Color attacker, int depth) const {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0) return false;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        return entry.valid && entry.attacker == attacker && entry.position_key == key
            && entry.gps_root_no_mate_depth == depth;
    }

    void store_gps_root_no_mate(const HASH_KEY& key, Color attacker, int depth) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        entry.position_key = key;
        entry.attacker = attacker;
        entry.gps_root_no_mate_depth = depth;
        entry.valid = true;
    }

    // 履歴付き根の結果は同一の履歴識別値と履歴長の場合だけ使う。
    Move probe_history_mate(const HASH_KEY& key, Color attacker, int depth, u64 first, u64 second,
                            std::size_t history_size, bool twofold = false) const {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0 || !history_size)
            return Move::none();
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        return entry.valid && entry.attacker == attacker && entry.position_key == key && entry.proofs_twofold == twofold
                && entry.history_mate.is_ok() && depth >= entry.history_mate_depth
                && entry.history_size == history_size && entry.history_digest_first == first
                && entry.history_digest_second == second ? entry.history_mate : Move::none();
    }

    void store_history_mate(const HASH_KEY& key, Color attacker, int depth, u64 first, u64 second,
                            std::size_t history_size, Move move, bool twofold = false) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0 || !history_size || !move.is_ok())
            return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        prepare_proof_policy(entry, twofold);
        if (entry.history_size != history_size || entry.history_digest_first != first
            || entry.history_digest_second != second) {
            entry.history_mate = Move::none();
            entry.history_no_mate_depth = -1;
            entry.history_proven_no_mate_nodes = 0;
        }
        if (!entry.history_mate.is_ok() || entry.history_size != history_size
            || entry.history_digest_first != first || entry.history_digest_second != second
            || depth < entry.history_mate_depth) {
            entry.history_mate = move;
            entry.history_mate_depth = depth;
            entry.history_digest_first = first;
            entry.history_digest_second = second;
            entry.history_size = history_size;
        }
        entry.position_key = key;
        entry.attacker = attacker;
        entry.valid = true;
    }

    bool probe_history_no_mate(const HASH_KEY& key, Color attacker, int depth, u64 first, u64 second,
                               std::size_t history_size, bool twofold = false) const {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0 || !history_size) return false;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        return entry.valid && entry.attacker == attacker && entry.position_key == key && entry.proofs_twofold == twofold
            && entry.history_size == history_size && entry.history_digest_first == first
            && entry.history_digest_second == second && entry.history_no_mate_depth >= depth;
    }

    void store_history_no_mate(const HASH_KEY& key, Color attacker, int depth, u64 first, u64 second,
                               std::size_t history_size, bool twofold = false) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 0 || !history_size) return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        prepare_proof_policy(entry, twofold);
        if (entry.history_size != history_size || entry.history_digest_first != first
            || entry.history_digest_second != second) {
            entry.history_mate = Move::none();
            entry.history_no_mate_depth = -1;
            entry.history_proven_no_mate_nodes = 0;
        }
        entry.history_no_mate_depth = std::max(entry.history_no_mate_depth, depth);
        entry.history_digest_first = first;
        entry.history_digest_second = second;
        entry.history_size = history_size;
        entry.position_key = key;
        entry.attacker = attacker;
        entry.valid = true;
    }

    // 現在の履歴で全王手を検証した無制限不詰。履歴方針と手数・資源条件を照合する。
    unsigned probe_proven_no_mate(const HASH_KEY& key, Color attacker, bool from_root, int depth, u64 nodes,
                                  u64 first, u64 second, std::size_t history_size, unsigned* required_depth = nullptr, bool twofold = false) const {
        if (!available() || (attacker != BLACK && attacker != WHITE) || depth < 2
            || (!from_root && !history_size)) return 0;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        const auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) return 0;
        if (entry.proofs_twofold != twofold) return 0;
        if (!from_root && (entry.history_size != history_size || entry.history_digest_first != first
                           || entry.history_digest_second != second)) return 0;
        const auto saved = from_root ? entry.root_proven_no_mate_nodes : entry.history_proven_no_mate_nodes;
        const auto savedDepth = from_root ? entry.root_proven_no_mate_depth : entry.history_proven_no_mate_depth;
        if (!saved || nodes < saved || static_cast<unsigned>(depth) < savedDepth) return 0;
        if (required_depth) *required_depth = savedDepth;
        return saved;
    }

    void store_proven_no_mate(const HASH_KEY& key, Color attacker, bool from_root, unsigned nodes, unsigned depth,
                              u64 first, u64 second, std::size_t history_size, bool twofold = false) {
        if (!available() || (attacker != BLACK && attacker != WHITE) || !nodes || depth < 2
            || (!from_root && !history_size))
            return;
        const auto index = bucket(key, attacker);
        std::lock_guard<std::mutex> guard(mutexes_[index % mutex_count_]);
        auto& entry = entries_[index];
        if (!entry.valid || entry.attacker != attacker || entry.position_key != key) entry = Entry{};
        prepare_proof_policy(entry, twofold);
        if (!from_root && (entry.history_size != history_size || entry.history_digest_first != first
                           || entry.history_digest_second != second)) {
            entry.history_mate = Move::none();
            entry.history_no_mate_depth = -1;
            entry.history_proven_no_mate_nodes = 0;
            entry.history_digest_first = first;
            entry.history_digest_second = second;
            entry.history_size = history_size;
        }
        auto& saved = from_root ? entry.root_proven_no_mate_nodes : entry.history_proven_no_mate_nodes;
        auto& savedDepth = from_root ? entry.root_proven_no_mate_depth : entry.history_proven_no_mate_depth;
        if (!saved || depth < savedDepth || (depth == savedDepth && nodes < saved)) {
            saved = nodes;
            savedDepth = depth;
        }
        entry.position_key = key;
        entry.attacker = attacker;
        entry.valid = true;
    }

   private:
    static void prepare_proof_policy(Entry& entry, bool twofold) {
        if (entry.proofs_twofold == twofold) return;
        entry.proofs_twofold = twofold;
        entry.root_mate = Move::none();
        entry.root_mate_depth = 0;
        entry.root_no_mate_depth = -1;
        entry.root_proven_no_mate_nodes = entry.root_proven_no_mate_depth = 0;
        entry.history_mate = Move::none();
        entry.history_mate_depth = 0;
        entry.history_no_mate_depth = -1;
        entry.history_proven_no_mate_nodes = entry.history_proven_no_mate_depth = 0;
        entry.history_digest_first = entry.history_digest_second = 0;
        entry.history_size = 0;
    }
    std::size_t bucket(const HASH_KEY& key, Color attacker) const {
        // 手番と攻め方は別情報。攻め方もバケットの計算と照合に含める。
        u64 value = static_cast<u64>(key) ^ (attacker == BLACK ? 0x243f6a8885a308d3ULL : 0x13198a2e03707344ULL);
        value ^= value >> 30; value *= 0xbf58476d1ce4e5b9ULL;
        value ^= value >> 27; value *= 0x94d049bb133111ebULL;
        value ^= value >> 31;
        return std::size_t(value % count_);
    }
    std::unique_ptr<Entry[]> entries_;
    mutable std::unique_ptr<std::mutex[]> mutexes_;
    std::size_t count_ = 0, mutex_count_ = 0;
};
} // namespace YaneuraOu::Mate::GpsDfpn
#endif
