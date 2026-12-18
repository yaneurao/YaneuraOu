// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnTable::List.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_RECORD_LIST_H_INCLUDED
#define GPS_DFPN_RECORD_LIST_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <utility>
#include <limits>

#include "bounded_arena.h"
#include "proof_pieces.h"
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 一つの盤面・手番・攻方について、異なる手駒構成の記録を保持する。
// 元実装と同様に、記録は駒の総数が同じ探索の間だけ共有する。
// 異なる初期局面で駒の総数が変わるときは、所有者が表をクリアする。
// 並列利用時の同期は所有者が行う。
class RecordList {
    // 本家の記録と同様、通常の64手分はポインターを持たない固定長の値で保存する。
    // 探索で使うRecordは64手を超える印も扱うため、表への出し入れ時に変換する。
    struct StoredRecord {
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
        void materialize_into(Record& result) const {
            result.stands = stands;
            result.proof_disproof = proof_disproof;
            result.solved = solved;
            result.dag_moves = dag_moves;
            result.best_move = best_move;
            result.pieces = pieces;
            result.node_count = node_count;
            result.tried_oracle = tried_oracle;
            result.last_move = last_move;
            result.pieces_candidate = pieces_candidate;
            result.min_pdp = min_pdp;
            result.working_threads = working_threads;
            result.last_to = last_to;
            result.pieces_type = pieces_type;
            result.need_full_width = need_full_width;
            result.false_branch = false_branch;
            result.dag_terminal = dag_terminal;
            result.last_captured = last_captured;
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
    struct Node {
        explicit Node(Node* following) : next(following) {}
        StoredRecord record;
        Node* next;
    };
    // 64手を超える印が必要な場合だけ、記録と拡張領域を一緒に確保する。
    struct ExtendedNode : Node {
        explicit ExtendedNode(Node* following) : Node(following) { record.extended = true; }
        ExtraMasks masks;
    };

    static bool needs_extension(const Record& value) {
        return value.solved.extended_words() || value.dag_moves.extended_words();
    }
    static void assign(Node& node, const Record& value) {
        const auto* solved = value.solved.extended_words();
        const auto* dag = value.dag_moves.extended_words();
        assert(node.record.extended || (!solved && !dag));
        node.record.assign(value);
        if (node.record.extended)
        {
            auto& masks = static_cast<ExtendedNode&>(node).masks;
            masks.has_solved = bool(solved);
            masks.has_dag = bool(dag);
            if (solved) masks.solved = *solved;
            if (dag) masks.dag = *dag;
        }
    }
    static void materialize_into(const Node& node, Record& result) {
        node.record.materialize_into(result);
        if (node.record.extended)
        {
            const auto& masks = static_cast<const ExtendedNode&>(node).masks;
            if (masks.has_solved) result.solved.set_extended_words(masks.solved);
            if (masks.has_dag) result.dag_moves.set_extended_words(masks.dag);
        }
    }
    static Node* make_node(const Record& value, Node* following, BoundedArena* arena) {
        const bool extended = needs_extension(value);
        const auto bytes = extended ? sizeof(ExtendedNode) : sizeof(Node);
        void* memory = arena ? arena->allocate(bytes) : std::malloc(bytes);
        if (!memory) return nullptr;
        Node* node = extended ? static_cast<Node*>(::new (memory) ExtendedNode(following))
                              : ::new (memory) Node(following);
        assign(*node, value);
        return node;
    }
   public:
    RecordList() = default;
    bool has_working() const {
        for (const Node* node = records_; node; node = node->next)
            if (node->record.working_threads) return true;
        return false;
    }
    ~RecordList() { clear(); }
    RecordList(const RecordList&) = delete;
    RecordList& operator=(const RecordList&) = delete;
    RecordList(RecordList&& other) noexcept : records_(std::exchange(other.records_, nullptr)), arena_(other.arena_) {}
    RecordList& operator=(RecordList&&) = delete;

    // 循環は手順依存なので保存しない。64手超への拡張時は確保に失敗しても元の記録を残す。
    bool store(const Record& value, BoundedArena* arena = nullptr, bool* inserted = nullptr) {
        if (inserted) *inserted = false;
        if (value.proof_disproof.is_loop_detection())
            return false;
        assert(!records_ || arena_ == arena);
        for (Node** link = &records_; *link; link = &(*link)->next)
        {
            Node* entry = *link;
            if (entry->record.stands[BLACK] == value.stands[BLACK])
            {
                // A board-key collision or a table used with a different total
                // material count can leave the other hand inconsistent.
                if (entry->record.stands[WHITE] != value.stands[WHITE]) return false;
                if (!entry->record.extended && needs_extension(value))
                {
                    Node* replacement = make_node(value, entry->next, arena);
                    if (!replacement) return false;
                    *link = replacement;
                    destroy(entry);
                }
                else if (entry->record.extended && !needs_extension(value))
                {
                    // 空きがあれば通常形式に戻す。確保できなくても更新は可能。
                    Node* replacement = make_node(value, entry->next, arena);
                    if (replacement) {
                        *link = replacement;
                        destroy(entry);
                    } else
                        assign(*entry, value);
                }
                else
                    assign(*entry, value);
                return true;
            }
        }
        Node* node = make_node(value, records_, arena);
        if (!node) return false;
        arena_ = arena;
        records_ = node;
        if (inserted) *inserted = true;
        return true;
    }

    // Called with the owning shard locked. Merge and store in one list traversal.
    bool store_merged(const Record& value, bool parallel, std::uint32_t leaving,
                      Record* stored, BoundedArena* arena, bool* inserted) {
        if (inserted) *inserted = false;
        if (value.proof_disproof.is_loop_detection()) return false;
        assert(!records_ || arena_ == arena);
        for (Node** link = &records_; *link; link = &(*link)->next) {
            Node* entry = *link;
            if (entry->record.stands[BLACK] != value.stands[BLACK]) continue;
            if (entry->record.stands[WHITE] != value.stands[WHITE]) return false;
            const auto& previous = entry->record;
            if (previous.proof_disproof.is_final()) {
                if (leaving) entry->record.working_threads &= ~leaving;
                if (stored) materialize_into(*entry, *stored);
                return true;
            }
            Record merged = value;
            merged.working_threads = previous.working_threads & ~leaving;
            if (parallel && !value.proof_disproof.is_final()) {
                merged.min_pdp = std::min(merged.min_pdp, previous.min_pdp);
                merged.pieces_candidate = max_pieces(merged.pieces_candidate, previous.pieces_candidate);
                const auto* extra = previous.extended ? &static_cast<const ExtendedNode&>(*entry).masks : nullptr;
                merged.solved.merge_bits(previous.solved, extra && extra->has_solved ? &extra->solved : nullptr);
                merged.dag_moves.merge_bits(previous.dag_moves, extra && extra->has_dag ? &extra->dag : nullptr);
                merged.false_branch |= previous.false_branch;
                merged.need_full_width = std::max(merged.need_full_width, previous.need_full_width);
            }
            if (!entry->record.extended && needs_extension(merged)) {
                Node* replacement = make_node(merged, entry->next, arena);
                if (!replacement) return false;
                *link = replacement;
                destroy(entry);
            } else if (entry->record.extended && !needs_extension(merged)) {
                Node* replacement = make_node(merged, entry->next, arena);
                if (replacement) {
                    *link = replacement;
                    destroy(entry);
                } else assign(*entry, merged);
            } else assign(*entry, merged);
            if (stored) *stored = std::move(merged);
            return true;
        }
        Record merged = value;
        merged.working_threads &= ~leaving;
        Node* node = make_node(merged, records_, arena);
        if (!node) return false;
        arena_ = arena;
        records_ = node;
        if (inserted) *inserted = true;
        if (stored) *stored = std::move(merged);
        return true;
    }

    // The caller holds the shard lock. Existing records need no allocation.
    bool set_working(Hand black, Hand white, std::uint32_t bit, bool working,
                     const Record* initial, BoundedArena* arena, bool* inserted) {
        if (inserted) *inserted = false;
        assert(!records_ || arena_ == arena);
        for (Node* node = records_; node; node = node->next) {
            auto& record = node->record;
            if (record.stands[BLACK] != black) continue;
            if (record.stands[WHITE] != white || bool(record.working_threads & bit) == working) return false;
            if (working) record.working_threads |= bit;
            else record.working_threads &= ~bit;
            return true;
        }
        if (!working) return false;
        Record record = initial ? *initial : Record(black, white);
        if (record.working_threads & bit) return false;
        record.working_threads |= bit;
        Node* node = make_node(record, records_, arena);
        if (!node) return false;
        arena_ = arena;
        records_ = node;
        if (inserted) *inserted = true;
        return true;
    }

    Record probe(Color attack, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        assert(attack == BLACK || attack == WHITE);
        return attack == BLACK ? probe_for<BLACK>(black, white, dominance_hit)
                               : probe_for<WHITE>(black, white, dominance_hit);
    }

    // 本家の List::probe<A> と同じく、走査中の攻方を固定する。
    template<Color Attack>
    Record probe_for(Hand black, Hand white, bool* dominance_hit) const {
        static_assert(Attack == BLACK || Attack == WHITE);
        if (dominance_hit) *dominance_hit = false;
        Record result(black, white);
        if (!records_)
            return result;
        const Hand attack_stand = Attack == BLACK ? black : white;
        const Hand defense_stand = Attack == BLACK ? white : black;
        std::uint32_t proof_hint = 1, disproof_hint = 1;

        for (const Node* entry = records_; entry; entry = entry->next)
        {
            const auto& record = entry->record;
            if (record.stands[BLACK] == black)
            {
                // Do not treat a detectably different hand as an exact hit.
                if (record.stands[WHITE] != white) return Record(black, white);
                materialize_into(*entry, result);
                if (result.proof_disproof.is_final())
                    break;
                continue;
            }
            if (record.proof_disproof.is_checkmate_success())
            {
                if (hand_is_equal_or_superior(attack_stand, record.proof_pieces()))
                {
                    result.set_from(record);
                    if (dominance_hit) *dominance_hit = true;
                    break;
                }
            }
            else if (record.proof_disproof.is_checkmate_fail())
            {
                if (hand_is_equal_or_superior(defense_stand, record.disproof_pieces()))
                {
                    result.set_from(record);
                    if (dominance_hit) *dominance_hit = true;
                    break;
                }
            }
            else if (hand_is_equal_or_superior(record.stands[Attack], attack_stand))
                proof_hint = std::max(proof_hint, record.proof_disproof.proof());
            else if (hand_is_equal_or_superior(attack_stand, record.stands[Attack]))
                disproof_hint = std::max(disproof_hint, record.proof_disproof.disproof());
        }

        if (result.proof_disproof == ProofDisproof::unknown())
        {
            // OSLのINITIAL_DOMINANCEと同じ上限。
            result.proof_disproof = ProofDisproof(std::min(proof_hint, 35u),
                                                  std::min(disproof_hint, 110u));
            if (result.node_count < std::numeric_limits<std::uint32_t>::max())
                ++result.node_count;
        }
        return result;
    }

    // 持駒優越を適用せず、その手駒構成の記録だけを取得する。
    bool probe_exact(Hand black, Hand white, Record& result) const {
        for (const Node* entry = records_; entry; entry = entry->next)
            if (entry->record.stands[BLACK] == black && entry->record.stands[WHITE] == white) {
                materialize_into(*entry, result);
                return true;
            }
        return false;
    }

    // 同じ盤面の詰み証明から、必要な攻方の手駒を満たす候補を探す。
    // 元実装と同じく直前手が一致する候補を優先し、無ければ最後の候補を使う。
    // 返した候補を異なる局面で使うには、別途手順の検証が必要。
    Record find_proof_oracle(Color attack, Hand black, Hand white, Move last_move,
                             Piece last_captured = PIECE_NB) const {
        assert(attack == BLACK || attack == WHITE);
        Record result(black, white);
        const Hand attack_stand = attack == BLACK ? black : white;
        for (const Node* entry = records_; entry; entry = entry->next)
        {
            const auto& record = entry->record;
            if (!record.proof_disproof.is_checkmate_success()
                || record.pieces_type != RecordBase::PiecesType::Proof
                || !hand_is_equal_or_superior(attack_stand, record.proof_pieces()))
                continue;
            result.set_from(record);
            if (record.node_count < std::numeric_limits<std::uint32_t>::max())
                ++record.node_count;
            // OSLのMoveには捕獲駒も含まれる。やねうら王では別途比較する。
            if (record.last_move == last_move
                && (last_captured == PIECE_NB || record.last_captured == last_captured))
                break;
        }
        return result;
    }

    bool empty() const { return records_ == nullptr; }
    std::size_t size() const {
        std::size_t count = 0;
        for (const Node* entry = records_; entry; entry = entry->next)
            ++count;
        return count;
    }

    // 優越関係の判定を含めず、同じ先手の手駒の記録があるか確認する。
    bool contains(Hand black) const {
        for (const Node* entry = records_; entry; entry = entry->next)
            if (entry->record.stands[BLACK] == black)
                return true;
        return false;
    }

    // すでに存在する未確定記録だけを更新する。別経路で進んだ探索結果は上書きしない。
    bool update_predecessor(Hand black, Move move, Piece captured, bool dag_terminal) {
        for (Node* entry = records_; entry; entry = entry->next)
            if (entry->record.stands[BLACK] == black)
            {
                if (entry->record.proof_disproof.is_final())
                    return false;
                entry->record.set_last_move(move, captured);
                entry->record.dag_terminal |= dag_terminal;
                return true;
            }
        return false;
    }

    // OSLのestimateNodeCount: 指定手駒の件数、または同一盤面内の最大値。
    std::size_t estimate_node_count(Hand black, bool dominance_max) const {
        std::size_t exact = 0, maximum = 0;
        for (const Node* entry = records_; entry; entry = entry->next)
        {
            const auto& record = entry->record;
            maximum = std::max(maximum, std::size_t(record.node_count));
            if (record.stands[BLACK] == black)
                exact = record.node_count;
        }
        return dominance_max ? maximum : exact;
    }

    // 確定済み、または他スレッドが探索中の記録は残す。
    std::size_t collect(std::size_t threshold) {
        std::size_t removed = 0;
        Node** link = &records_;
        while (*link)
        {
            Node* node = *link;
            const auto& record = node->record;
            if (!record.proof_disproof.is_final() && record.working_threads == 0
                && record.node_count < threshold)
            {
                *link = node->next;
                destroy(node);
                ++removed;
            }
            else
                link = &node->next;
        }
        return removed;
    }

   private:
    void destroy(Node* node) {
        void* memory;
        if (node->record.extended) {
            auto* extended = static_cast<ExtendedNode*>(node);
            memory = extended;
            extended->~ExtendedNode();
        } else {
            memory = node;
            node->~Node();
        }
        if (arena_) arena_->release(memory); else std::free(memory);
    }
    void clear() {
        while (records_)
        {
            Node* node = records_;
            records_ = node->next;
            destroy(node);
        }
    }
    Node* records_ = nullptr;
    BoundedArena* arena_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_LIST_H_INCLUDED
