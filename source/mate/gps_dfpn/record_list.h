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
#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 一つの盤面・手番・攻方について、異なる手駒構成の記録を保持する。
// 元実装と同様に、記録は駒の総数が同じ探索の間だけ共有する。
// 異なる初期局面で駒の総数が変わるときは、所有者が表をクリアする。
// 並列利用時の同期は所有者が行う。
class RecordList {
    struct ExtraMasks {
        ChildMask::Extra solved{};
        ChildMask::Extra dag{};
        bool has_solved = false;
        bool has_dag = false;
    };
    struct Node {
        explicit Node(Node* following) : next(following) {}
        Record record;
        Node* next;
        ExtraMasks* masks = nullptr;

        bool assign(const Record& value, BoundedArena* arena) {
            if (!arena)
            {
                record = value;
                return true;
            }
            const auto* solved = value.solved.extended_words();
            const auto* dag = value.dag_moves.extended_words();
            if ((solved || dag) && !masks)
            {
                void* memory = arena->allocate(sizeof(ExtraMasks));
                if (!memory)
                    return false;
                masks = ::new (memory) ExtraMasks{};
            }
            // 記録内の可変長部分は固定領域に置き、record自体には最初の64手だけ残す。
            record.set_without_extended_masks(value);
            if (solved || dag)
            {
                masks->has_solved = bool(solved);
                masks->has_dag = bool(dag);
                if (solved) masks->solved = *solved;
                if (dag) masks->dag = *dag;
            }
            else if (masks)
            {
                masks->~ExtraMasks();
                arena->release(masks);
                masks = nullptr;
            }
            return true;
        }
        Record materialize() const {
            Record result = record;
            if (masks && masks->has_solved) result.solved.set_extended_words(masks->solved);
            if (masks && masks->has_dag) result.dag_moves.set_extended_words(masks->dag);
            return result;
        }
    };
   public:
    RecordList() = default;
    ~RecordList() { clear(); }
    RecordList(const RecordList&) = delete;
    RecordList& operator=(const RecordList&) = delete;
    RecordList(RecordList&& other) noexcept : records_(std::exchange(other.records_, nullptr)),
                                               size_(std::exchange(other.size_, 0)), arena_(other.arena_) {}
    RecordList& operator=(RecordList&&) = delete;

    // 循環は手順依存なので保存しない。同じ手駒の記録は追加領域なしで更新する。
    bool store(const Record& value, BoundedArena* arena = nullptr) {
        if (value.proof_disproof.is_loop_detection())
            return false;
        assert(!records_ || arena_ == arena);
        for (Node* entry = records_; entry; entry = entry->next)
            if (entry->record.stands[BLACK] == value.stands[BLACK])
            {
                assert(entry->record.stands[WHITE] == value.stands[WHITE]);
                return entry->assign(value, arena);
            }
        void* memory = arena ? arena->allocate(sizeof(Node)) : std::malloc(sizeof(Node));
        if (!memory)
            return false;
        Node* node = ::new (memory) Node(records_);
        if (!node->assign(value, arena))
        {
            node->~Node();
            if (arena) arena->release(node); else std::free(node);
            return false;
        }
        arena_ = arena;
        records_ = node;
        ++size_;
        return true;
    }

    Record probe(Color attack, Hand black, Hand white, bool* dominance_hit = nullptr) const {
        assert(attack == BLACK || attack == WHITE);
        if (dominance_hit) *dominance_hit = false;
        Record result(black, white);
        if (!records_)
            return result;
        const Hand attack_stand = attack == BLACK ? black : white;
        const Hand defense_stand = attack == BLACK ? white : black;
        std::uint32_t proof_hint = 1, disproof_hint = 1;

        for (const Node* entry = records_; entry; entry = entry->next)
        {
            const Record& record = entry->record;
            if (record.stands[BLACK] == black)
            {
                assert(record.stands[WHITE] == white);
                result = entry->materialize();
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
            else if (hand_is_equal_or_superior(record.stands[attack], attack_stand))
                proof_hint = std::max(proof_hint, record.proof_disproof.proof());
            else if (hand_is_equal_or_superior(attack_stand, record.stands[attack]))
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
                result = entry->materialize();
                return true;
            }
        return false;
    }

    // 同じ盤面の詰み証明から、必要な攻方の手駒を満たす候補を探す。
    // 元実装と同じく直前手が一致する候補を優先し、無ければ最後の候補を使う。
    // 返した候補を異なる局面で使うには、別途手順の検証が必要。
    Record find_proof_oracle(Color attack, Hand black, Hand white, Move last_move) const {
        assert(attack == BLACK || attack == WHITE);
        Record result(black, white);
        const Hand attack_stand = attack == BLACK ? black : white;
        for (const Node* entry = records_; entry; entry = entry->next)
        {
            const Record& record = entry->record;
            if (!record.proof_disproof.is_checkmate_success()
                || record.pieces_type != RecordBase::PiecesType::Proof
                || !hand_is_equal_or_superior(attack_stand, record.proof_pieces()))
                continue;
            result.set_from(record);
            if (record.node_count < std::numeric_limits<std::uint32_t>::max())
                ++record.node_count;
            if (record.last_move == last_move)
                break;
        }
        return result;
    }

    std::size_t size() const { return size_; }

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
            const Record& record = entry->record;
            maximum = std::max(maximum, std::size_t(record.node_count));
            if (record.stands[BLACK] == black)
                exact = record.node_count;
        }
        return dominance_max ? maximum : exact;
    }

    // 確定済み、または他スレッドが探索中の記録は残す。
    std::size_t collect(std::size_t threshold) {
        const auto before = size_;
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
                --size_;
            }
            else
                link = &node->next;
        }
        return before - size_;
    }

   private:
    void destroy(Node* node) {
        if (node->masks)
        {
            assert(arena_);
            node->masks->~ExtraMasks();
            arena_->release(node->masks);
        }
        node->~Node();
        if (arena_)
            arena_->release(node);
        else
            std::free(node);
    }
    void clear() {
        while (records_)
        {
            Node* node = records_;
            records_ = node->next;
            destroy(node);
        }
        size_ = 0;
    }
    Node* records_ = nullptr;
    std::size_t size_ = 0;
    BoundedArena* arena_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_LIST_H_INCLUDED
