// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnTable::List.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_RECORD_LIST_H_INCLUDED
#define GPS_DFPN_RECORD_LIST_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <forward_list>
#include <iterator>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "bounded_arena.h"
#include "osl_list_allocator.h"
#include "proof_pieces.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 本家DfpnTable::Listと同様、同一盤面の持駒別記録を前方リストに格納する。
// 攻方と駒の総数は表の生存中に固定し、並列時の同期は所有者が行う。
class RecordList {
    // 本家と同じく通常64手分の印を固定長で保持する。
    struct StoredRecord {
        StoredRecord() noexcept {}
        ProofDisproof proof_disproof;
        std::uint64_t solved = 0, dag_moves = 0;
        Move best_move = Move::none();
        Hand pieces = HAND_ZERO;
        mutable std::uint32_t node_count = 0;
        std::uint32_t tried_oracle = 0;
        Move last_move = Move::none();
        Hand pieces_candidate = HAND_ZERO;
        std::uint32_t min_pdp = ProofDisproof::PROOF_MAX;
        std::uint32_t working_threads = 0;
        Square last_to = SQ_NB;
        RecordBase::PiecesType pieces_type = RecordBase::PiecesType::Unset;
        std::uint8_t need_full_width = 0;
        bool false_branch = false, dag_terminal = false;
        Piece last_captured = PIECE_NB;
        bool extended = false; // 保存領域の種別。assign()では変更しない。
        std::array<Hand, COLOR_NB> stands{HAND_ZERO, HAND_ZERO};

        void assign(const Record& value) {
            proof_disproof = value.proof_disproof;
            solved = value.solved.low_bits();
            dag_moves = value.dag_moves.low_bits();
            best_move = value.best_move;
            pieces = value.pieces;
            node_count = value.node_count;
            tried_oracle = value.tried_oracle;
            last_move = value.last_move;
            pieces_candidate = value.pieces_candidate;
            min_pdp = value.min_pdp;
            working_threads = value.working_threads;
            last_to = value.last_to;
            pieces_type = value.pieces_type;
            need_full_width = value.need_full_width;
            false_branch = value.false_branch;
            dag_terminal = value.dag_terminal;
            last_captured = value.last_captured;
            stands = value.stands;
        }
        Hand proof_pieces() const { assert(pieces_type == RecordBase::PiecesType::Proof); return pieces; }
        Hand disproof_pieces() const { assert(pieces_type == RecordBase::PiecesType::Disproof); return pieces; }
        void set_last_move(Move move, Piece captured) {
            last_move = move;
            last_captured = move.is_ok() ? captured : PIECE_NB;
        }
    };
    struct ExtraMasks {
        ChildMask::Extra solved{};
        ChildMask::Extra dag{};
        bool has_solved = false;
        bool has_dag = false;
    };
    struct ExtraEntry {
        const StoredRecord* owner = nullptr;
        ExtraMasks masks;
    };
    using Records = std::forward_list<StoredRecord, detail::ListAllocator<StoredRecord>>;
    using Extras = std::forward_list<ExtraEntry, detail::ListAllocator<ExtraEntry>>;

    // 最初の持駒記録は盤面索引と同じ領域に置く。後から追加した記録を
    // 従来どおり新しい順に調べ、最後に最初の記録を照合する。
    template<bool Const>
    struct Cursor {
        using Iterator = std::conditional_t<Const, Records::const_iterator, Records::iterator>;
        using Entry = std::conditional_t<Const, const StoredRecord, StoredRecord>;
        Iterator current, finish;
        Entry* last;
        Entry& operator*() const { return current == finish ? *last : *current; }
        Cursor& operator++() {
            if (current == finish) last = nullptr;
            else ++current;
            return *this;
        }
        bool operator!=(std::nullptr_t) const { return last || current != finish; }
    };
    Cursor<true> begin() const { return {records_.begin(), records_.end(), first_ ? &*first_ : nullptr}; }
    Cursor<false> begin() { return {records_.begin(), records_.end(), first_ ? &*first_ : nullptr}; }
    std::nullptr_t end() const { return nullptr; }

    const ExtraMasks* extra_for(const StoredRecord& record) const {
        if (!record.extended) return nullptr;
        for (const auto& entry : extras_) if (entry.owner == &record) return &entry.masks;
        assert(false && "missing extended child masks");
        return nullptr;
    }
    void erase_extra(const StoredRecord& record) {
        auto previous = extras_.before_begin();
        for (auto it = extras_.begin(); it != extras_.end(); ++it) {
            if (it->owner == &record) { extras_.erase_after(previous); return; }
            previous = it;
        }
        assert(false && "missing extended child masks");
    }
    FORCE_INLINE void materialize_into(const StoredRecord& source, Record& result) const {
        result.stands = source.stands;
        result.copy_without_masks(source);
        result.solved = source.solved;
        result.dag_moves = source.dag_moves;
        // 通常の64手以内の照会から拡張領域の復元を分離する。
        if (source.extended) restore_extra(source, result);
    }
    void restore_extra(const StoredRecord& source, Record& result) const {
        if (const auto* masks = extra_for(source)) {
            if (masks->has_solved) result.solved.set_extended_words(masks->solved);
            if (masks->has_dag) result.dag_moves.set_extended_words(masks->dag);
        }
    }
    // 同じ先手持駒がないことを呼び出し側で確認済み。
    bool insert_new(const Record& value, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch = nullptr);
    bool assign(StoredRecord& target, const Record& value, BoundedArena* arena);

   public:
    RecordList() = default;
    ~RecordList() = default;
    RecordList(const RecordList&) = delete;
    RecordList& operator=(const RecordList&) = delete;
    RecordList(RecordList&& other) noexcept :
        first_(other.first_), records_(std::move(other.records_)), extras_(std::move(other.extras_)) {
        if (first_ && first_->extended)
            for (auto& entry : extras_)
                if (entry.owner == &*other.first_) entry.owner = &*first_;
        other.first_.reset();
    }
    RecordList& operator=(RecordList&&) = delete;

    bool store(const Record& value, BoundedArena* arena = nullptr, bool* inserted = nullptr);
    bool store_merged(const Record& value, bool parallel, std::uint32_t leaving,
                      Record* stored, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch = nullptr);
    bool set_working(Hand black, Hand white, std::uint32_t bit, bool working,
                     const Record* initial, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch = nullptr);

    bool has_working() const {
        for (const auto& record : *this) if (record.working_threads) return true;
        return false;
    }
    // 持駒記録が1件だけなら、完全一致時に優越判定は不要。
    // 共有表でも呼び出し側が区画をロックしている間に照合とコピーを終える。
    Record probe(Color attack, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        assert(attack == BLACK || attack == WHITE);
        if (!records_.empty() || !first_ || first_->stands[BLACK] != black)
            return attack == BLACK ? probe_for<BLACK>(black, white, dominance_hit)
                                   : probe_for<WHITE>(black, white, dominance_hit);
        return probe_inline_record(black, white, dominance_hit);
    }
   private:
    // 戻り値の構築先を一本化し、拡張マスクを含む一時 Record の移動を避ける。
    Record probe_inline_record(Hand black, Hand white, bool* dominance_hit) const {
        if (dominance_hit) *dominance_hit = false;
        Record result(black, white);
        if (first_->stands[WHITE] != white) return result;
        materialize_into(*first_, result);
        // probe_forと同じく、未展開の記録では返す側の値だけを進める。
        if (result.proof_disproof == ProofDisproof::unknown()
            && result.node_count < std::numeric_limits<std::uint32_t>::max())
            ++result.node_count;
        return result;
    }
   public:
    template<Color Attack>
    Record probe_for(Hand black, Hand white, bool* dominance_hit) const {
        static_assert(Attack == BLACK || Attack == WHITE);
        if (dominance_hit) *dominance_hit = false;
        Record result(black, white);
        if (empty()) return result;
        const Hand attack_stand = Attack == BLACK ? black : white;
        const Hand defense_stand = Attack == BLACK ? white : black;
        std::uint32_t proof_hint = 1, disproof_hint = 1;
        for (const auto& record : *this) {
            if (record.stands[BLACK] == black) {
                // 同じ先手持駒の記録は１件だけ。優越による確定時は直ちに
                // 走査を終えるため、ここでは result はまだ初期値のまま。
                // 不一致時も同じ変数を返し、戻り値への直接構築を可能にする。
                if (record.stands[WHITE] != white) return result;
                materialize_into(record, result);
                if (result.proof_disproof.is_final()) break;
                continue;
            }
            if (record.proof_disproof.is_checkmate_success()) {
                if (hand_is_equal_or_superior(attack_stand, record.proof_pieces())) {
                    result.set_from(record);
                    if (dominance_hit) *dominance_hit = true;
                    break;
                }
            } else if (record.proof_disproof.is_checkmate_fail()) {
                if (hand_is_equal_or_superior(defense_stand, record.disproof_pieces())) {
                    result.set_from(record);
                    if (dominance_hit) *dominance_hit = true;
                    break;
                }
            } else if (hand_is_equal_or_superior(record.stands[Attack], attack_stand))
                proof_hint = std::max(proof_hint, record.proof_disproof.proof());
            else if (hand_is_equal_or_superior(attack_stand, record.stands[Attack]))
                disproof_hint = std::max(disproof_hint, record.proof_disproof.disproof());
        }
        if (result.proof_disproof == ProofDisproof::unknown()) {
            result.proof_disproof = ProofDisproof(std::min(proof_hint, 35u), std::min(disproof_hint, 110u));
            if (result.node_count < std::numeric_limits<std::uint32_t>::max()) ++result.node_count;
        }
        return result;
    }
    bool probe_exact(Hand black, Hand white, Record& result) const {
        for (const auto& record : *this)
            if (record.stands[BLACK] == black && record.stands[WHITE] == white) {
                materialize_into(record, result);
                return true;
            }
        return false;
    }
    Record find_proof_oracle(Color attack, Hand black, Hand white, Move last_move,
                             Piece last_captured = PIECE_NB) const {
        assert(attack == BLACK || attack == WHITE);
        Record result(black, white);
        const Hand attack_stand = attack == BLACK ? black : white;
        for (const auto& record : *this) {
            if (!record.proof_disproof.is_checkmate_success()
                || record.pieces_type != RecordBase::PiecesType::Proof
                || !hand_is_equal_or_superior(attack_stand, record.proof_pieces())) continue;
            result.set_from(record);
            if (record.node_count < std::numeric_limits<std::uint32_t>::max()) ++record.node_count;
            if (record.last_move == last_move
                && (last_captured == PIECE_NB || record.last_captured == last_captured)) break;
        }
        return result;
    }
    bool empty() const { return !first_ && records_.empty(); }
    std::size_t size() const { return first_.has_value() + static_cast<std::size_t>(std::distance(records_.begin(), records_.end())); }
    bool contains(Hand black) const {
        for (const auto& record : *this) if (record.stands[BLACK] == black) return true;
        return false;
    }
    bool update_predecessor(Hand black, Move move, Piece captured, bool dag_terminal) {
        for (auto& record : *this)
            if (record.stands[BLACK] == black) {
                if (record.proof_disproof.is_final()) return false;
                record.set_last_move(move, captured);
                record.dag_terminal |= dag_terminal;
                return true;
            }
        return false;
    }
    std::size_t estimate_node_count(Hand black, bool dominance_max) const {
        std::size_t exact = 0, maximum = 0;
        for (const auto& record : *this) {
            maximum = std::max(maximum, std::size_t(record.node_count));
            if (record.stands[BLACK] == black) exact = record.node_count;
        }
        return dominance_max ? maximum : exact;
    }
    std::size_t collect(std::size_t threshold) {
        std::size_t removed = 0;
        const auto removable = [threshold](const StoredRecord& record) {
            return !record.proof_disproof.is_final() && record.working_threads == 0
                && record.node_count < threshold;
        };
        // 走査時に末尾の直前を覚え、固定表の空き枠を再利用するときの再走査を省く。
        auto prev = records_.before_begin();
        auto last = prev;
        for (auto it = records_.begin(); it != records_.end();) {
            if (removable(*it)) {
                if (it->extended) erase_extra(*it);
                it = records_.erase_after(last);
                ++removed;
            } else {
                prev = last;
                last = it++;
            }
        }
        if (first_ && removable(*first_)) {
            if (first_->extended) erase_extra(*first_);
            if (records_.empty())
                first_.reset();
            else {
                // 固定表の空き枠に最古の生存記録を移す。新しい順の照会を
                // 保つため、先頭ではなく末尾を取り出す。論理件数は変わらない。
                *first_ = *last;
                if (first_->extended)
                    for (auto& entry : extras_)
                        if (entry.owner == &*last) entry.owner = &*first_;
                records_.erase_after(prev);
            }
            ++removed;
        }
        return removed;
    }

   private:
    std::optional<StoredRecord> first_;
    Records records_;
    // 65手目以降の印がある記録だけを保持する。通常の記録には拡張ポインターを置かない。
    Extras extras_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_RECORD_LIST_H_INCLUDED
