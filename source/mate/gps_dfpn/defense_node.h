// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::defense.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_DEFENSE_NODE_H_INCLUDED
#define GPS_DFPN_DEFENSE_NODE_H_INCLUDED

#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "defense_child.h"
#include "history_defense_child.h"
#include "history_node_stamp.h"
#include "history_bounded_proof.h"
#include "escape_moves.h"
#include "node_result.h"
#include "record_move_order.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class DefenseNodeStatus { Ready, Final, Loop, NotInCheck, NeedsFullWidth, Unsupported };

class DefenseChildren {
   public:
    struct Child {
        Move move;
        DefenseChild state;
        bool skipped = false;
        bool history_blocked = false;
    };
   private:
    struct Payload {
        unsigned working = 0;
        bool skipped = false;
        bool history_blocked = false;
    };
    // 本家と同じ150手分の固定配列。超過した場合だけ別領域を使う。
    static constexpr std::size_t FixedCapacity = 150;
    struct Storage {
        // Unused trivial slots are initialized when the child is appended.
        std::array<Move, FixedCapacity> moves;
        // OSL constructs only the live records in its fixed-capacity vector.
        std::array<std::aligned_storage_t<sizeof(Record), alignof(Record)>, FixedCapacity> records;
        std::size_t live_records = 0;
        Record& record(std::size_t i) { return *std::launder(reinterpret_cast<Record*>(&records[i])); }
        const Record& record(std::size_t i) const { return *std::launder(reinterpret_cast<const Record*>(&records[i])); }
        ~Storage() { while (live_records) record(--live_records).~Record(); }
        std::array<const PathRecord*, FixedCapacity> paths;
        std::array<std::optional<ChildPositionKey>, FixedCapacity> keys{};
        std::array<Payload, FixedCapacity> payloads{};
    };
    std::unique_ptr<Storage> fixed_;
    std::vector<Child> overflow_;
    std::size_t size_ = 0;
   public:
    template<bool Const> struct StateReference {
        template<typename T> using Ref = std::conditional_t<Const, const T&, T&>;
        using Path = const PathRecord*;
        Ref<Record> record;
        Ref<Path> path;
        Ref<unsigned> working;
        Ref<std::optional<ChildPositionKey>> child_key;
        operator DefenseChild() const { return {record, path, working, child_key}; }
    };
    template<bool Const> struct Reference {
        using MoveRef = std::conditional_t<Const, const Move&, Move&>;
        using BoolRef = std::conditional_t<Const, const bool&, bool&>;
        MoveRef move;
        StateReference<Const> state;
        BoolRef skipped, history_blocked;
        operator Child() const { return {move, static_cast<DefenseChild>(state), skipped, history_blocked}; }
    };
    template<bool Const> class Iterator {
        using Owner = std::conditional_t<Const, const DefenseChildren, DefenseChildren>;
        Owner* owner_;
        std::size_t index_;
       public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = Child;
        using difference_type = std::ptrdiff_t;
        using reference = Reference<Const>;
        struct Arrow { reference ref; const reference* operator->() const { return &ref; } };
        using pointer = Arrow;
        Iterator(Owner* owner, std::size_t index) : owner_(owner), index_(index) {}
        reference operator*() const { return (*owner_)[index_]; }
        Arrow operator->() const { return {**this}; }
        Iterator& operator++() { ++index_; return *this; }
        Iterator operator++(int) { auto old = *this; ++*this; return old; }
        bool operator==(const Iterator& other) const { return owner_ == other.owner_ && index_ == other.index_; }
        bool operator!=(const Iterator& other) const { return !(*this == other); }
        difference_type operator-(const Iterator& other) const {
            assert(owner_ == other.owner_);
            return difference_type(index_) - difference_type(other.index_);
        }
    };
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;
    DefenseChildren() = default;
    ~DefenseChildren() { clear(); }
    DefenseChildren(const DefenseChildren& other) {
        reserve(other.size());
        for (std::size_t i = 0; i < other.size(); ++i) push_back(static_cast<Child>(other[i]));
    }
    DefenseChildren& operator=(const DefenseChildren& other) {
        if (this != &other) { DefenseChildren copy(other); swap(copy); }
        return *this;
    }
    DefenseChildren(DefenseChildren&& other) noexcept : fixed_(std::move(other.fixed_)),
        overflow_(std::move(other.overflow_)), size_(std::exchange(other.size_, 0)) { other.overflow_.clear(); }
    DefenseChildren& operator=(DefenseChildren&& other) noexcept {
        if (this != &other) { DefenseChildren moved(std::move(other)); swap(moved); }
        return *this;
    }
    DefenseChildren& operator=(std::initializer_list<Child> children) {
        clear(); reserve(children.size());
        for (const auto& child : children) push_back(child);
        return *this;
    }
    std::size_t size() const { return size_; }
    bool empty() const { return size() == 0; }
    void reserve(std::size_t n) {
        if (n && !fixed_) fixed_.reset(new Storage);
        if (n > FixedCapacity) overflow_.reserve(n - FixedCapacity);
    }
    void resize(std::size_t n) {
        reserve(n);
        while (size_ > n) {
            --size_;
            if (size_ >= FixedCapacity) overflow_.pop_back();
            else {
                // As in OSL, release active records without overwriting unused
                // slots. push_back() initializes each slot before reuse.
                assert(fixed_->live_records == size_ + 1);
                fixed_->record(--fixed_->live_records).~Record();
            }
        }
        while (size_ < n) push_back({Move::none(), DefenseChild{}, false, false});
    }
    void clear() { resize(0); }
    void swap(DefenseChildren& other) {
        fixed_.swap(other.fixed_); overflow_.swap(other.overflow_); std::swap(size_, other.size_);
    }
    void push_back(Child child) {
        if (!fixed_) fixed_.reset(new Storage);
        if (size_ < FixedCapacity) {
            fixed_->moves[size_] = child.move;
            assert(fixed_->live_records == size_);
            ::new (static_cast<void*>(&fixed_->records[size_])) Record(std::move(child.state.record));
            ++fixed_->live_records;
            fixed_->paths[size_] = child.state.path;
            fixed_->keys[size_] = child.state.child_key;
            fixed_->payloads[size_] = {child.state.working, child.skipped, child.history_blocked};
        } else
            overflow_.push_back(std::move(child));
        ++size_;
    }
    void set(std::size_t i, Child child) {
        assert(i < size_);
        if (i >= FixedCapacity) { overflow_[i - FixedCapacity] = std::move(child); return; }
        fixed_->moves[i] = child.move;
        fixed_->record(i) = std::move(child.state.record);
        fixed_->paths[i] = child.state.path;
        fixed_->keys[i] = child.state.child_key;
        fixed_->payloads[i] = {child.state.working, child.skipped, child.history_blocked};
    }
    Reference<false> operator[](std::size_t i) {
        assert(i < size_);
        if (i >= FixedCapacity) {
            auto& c = overflow_[i - FixedCapacity];
            return {c.move, {c.state.record, c.state.path, c.state.working, c.state.child_key}, c.skipped, c.history_blocked};
        }
        auto& p = fixed_->payloads[i];
        return {fixed_->moves[i], {fixed_->record(i), fixed_->paths[i], p.working, fixed_->keys[i]}, p.skipped, p.history_blocked};
    }
    Reference<true> operator[](std::size_t i) const {
        assert(i < size_);
        if (i >= FixedCapacity) {
            const auto& c = overflow_[i - FixedCapacity];
            return {c.move, {c.state.record, c.state.path, c.state.working, c.state.child_key}, c.skipped, c.history_blocked};
        }
        const auto& p = fixed_->payloads[i];
        return {fixed_->moves[i], {fixed_->record(i), fixed_->paths[i], p.working, fixed_->keys[i]}, p.skipped, p.history_blocked};
    }
    Reference<false> front() { return (*this)[0]; }
    Reference<true> front() const { return (*this)[0]; }
    iterator begin() { return {this, 0}; }
    iterator end() { return {this, size()}; }
    const_iterator begin() const { return {this, 0}; }
    const_iterator end() const { return {this, size()}; }
};

struct DefenseNode {
    using Child = DefenseChildren::Child;
    Record record;
    DefenseChildren children;
    std::optional<RecordMoveOrder> move_order;
    std::optional<RecordMoveSubset> move_subset;
    std::optional<Record> canonical_record;
    DefenseNodeStatus status = DefenseNodeStatus::Ready;
    bool no_escapes = false; // 局面表からの確定結果ではなく、応手なしで確定した末端。
    bool final_from_table = false; // 局面表の確定値を取得した。
    HistoryNodeStamp history;
#if defined(GPS_DFPN_TRACE_COMPARE)
    // 比較時に先行する応手の検査を終えてから、不詰または循環を確定する。
    // 循環より後の応手はまだ照会しておらず、本家の全ケースの順序再現ではない。
    std::optional<std::size_t> deferred_refutation;
    std::optional<std::size_t> deferred_loop;
#endif

    std::optional<Record> record_for_table() const {
        if (move_subset)
            return canonical_record ? move_subset->merge(*canonical_record, record) : std::nullopt;
        Record result = record;
        if (move_order && !move_order->to_canonical(result))
            return std::nullopt;
        return result;
    }
};

// 指定した１手の記録を照会し、受方ノードへ追加する。
// falseは確定・循環・エラーなどで後続の子を準備しないことを示す。
// postpone_loopは単独表の順次処理で、短手数探索後まで循環判定を遅らせる。
template<typename Records>
inline bool append_defense_child(Position& pos, const Records& records, const PathTable& paths,
                                 const PathEncoding& path, DefenseNode& node, Move move, std::size_t i,
                                 HistorySearchContext* history, int remaining, bool adjudicate_fourfold,
                                 bool defer_terminal, bool postpone_loop = false) {
#if !defined(GPS_DFPN_TRACE_COMPARE)
    (void) defer_terminal;
#endif
    assert(!postpone_loop || !history);
    assert(i <= node.children.size());
    assert(i == node.children.size() || node.children[i].move == move);
    const auto add_child = [&](DefenseNode::Child child) {
        if (i < node.children.size())
            node.children.set(i, std::move(child));
        else
            node.children.push_back(std::move(child));
    };
    if (node.record.solved.test(i))
    {
        add_child({move, {}, true});
        return true;
    }
    DefenseChild child;
    if (history)
    {
        auto probed = probe_history_defense_child(pos, move, remaining - 1, *history);
        if (probed.status == HistoryStatus::Fourfold)
        {
            if (adjudicate_fourfold && fourfold_definitely_not_mate(probed.fourfold, ~pos.side_to_move()))
            {
                // 仮の反証駒は完全な履歴で照合する表の外に流用しない。
                Record refutation;
                if (!set_history_refutation(refutation))
                    node.status = DefenseNodeStatus::Unsupported;
                else
                {
                    set_no_checkmate_defense(node.record, ~pos.side_to_move(), refutation, move,
                                             pos.piece_on(move.to_sq()));
                    node.status = DefenseNodeStatus::Final;
                }
                add_child({move, DefenseChild{refutation, nullptr}});
                return false;
            }
            add_child({move, DefenseChild{}, false, true});
            return true;
        }
        if (probed.status != HistoryStatus::Ready || !probed.child)
        {
            node.status = DefenseNodeStatus::Unsupported;
            return false;
        }
        child = std::move(*probed.child);
    }
    else
        child = probe_defense_child(pos, move, records, paths);
    if (child.record.proof_disproof.is_checkmate_fail())
    {
        if (child.record.proof_disproof.is_loop_detection()
            || child.record.pieces_type != RecordBase::PiecesType::Disproof)
            node.status = DefenseNodeStatus::Unsupported;
#if defined(GPS_DFPN_TRACE_COMPARE)
        else if (defer_terminal && !history)
        {
            add_child({move, std::move(child), false});
            node.deferred_refutation = i;
            return false;
        }
#endif
        else
        {
            set_no_checkmate_defense(node.record, ~pos.side_to_move(), child.record, move,
                                     pos.piece_on(move.to_sq()));
            node.status = DefenseNodeStatus::Final;
        }
    }
    else if (child.record.proof_disproof.is_checkmate_success())
    {
        if (!add_checkmate_child_in_defense(node.record, child.record, i))
            node.status = DefenseNodeStatus::Unsupported;
    }
    else if (child.path && !postpone_loop)
    {
        if (child.path->is_loop_after_move(path, move))
        {
#if defined(GPS_DFPN_TRACE_COMPARE)
            if (defer_terminal && !history)
            {
                add_child({move, std::move(child), false});
                node.deferred_loop = i;
                return false;
            }
#endif
            node.record.proof_disproof = ProofDisproof::unknown();
            node.status = DefenseNodeStatus::Loop;
        }
    }
    // 子の記録は以後、候補配列が所有する。
    add_child({move, std::move(child), false});
    if (node.status != DefenseNodeStatus::Ready)
        return false;
    return true;
}

// 受方の合法応手を展開する。partial時はordered_movesを全応手の部分集合とし、
// 空または既に全幅移行済みならNeedsFullWidthを返す。表の保存と全幅への移行は呼び出し側が担う。
// generated_escapesを指定する場合は同じ局面の未ソートの生成結果を渡す。
// reusable_escapesはローカル生成時だけ借り、生成後の全returnで空にして返す。
// 生成前に確定値で返る場合は触れない。ordered_movesやgenerated_escapesと同じ配列は渡さない。
// 固定深さ探索等はまだ未接続。生成手がMAX_MOVESを超える場合はUnsupportedを返す。
// history指定時は履歴付き表だけを使い、循環は設定に従って扱う。容量不足はUnsupported。
// 残り0手で逃げがある場合は、指定手数以内の不詰とする。
// remainingは親局面の残り手数、incoming/capturedは親に至る直前の着手と捕獲駒。
// defer_childrenは単独表向けで、着手だけ準備し、各子の照会は呼び出し元が順に行う。
// preprobed_recordは照会後に表が変わらない単独使用時に限り、同じ局面の照会結果を渡す。
template<typename Records>
inline DefenseNode prepare_defense_node(Position& pos, const Records& records,
                                        const PathTable& paths, const PathEncoding& path, bool osl_order = false,
                                        const std::vector<Move>* ordered_moves = nullptr, bool partial = false,
                                        const EscapeMoves* generated_escapes = nullptr,
                                        HistorySearchContext* history = nullptr, int remaining = 0,
                                        Move incoming = Move::none(), Piece captured = PIECE_NB,
                                        bool adjudicate_fourfold = false, bool defer_terminal = false,
                                        DefenseChildren* reusable_children = nullptr,
                                        bool defer_children = false,
                                        Record* preprobed_record = nullptr,
                                        std::vector<Move>* reusable_escapes = nullptr) {
    assert(path.turn() == pos.side_to_move());
    DefenseNode node;
    if (reusable_children)
    {
        node.children = std::move(*reusable_children);
        node.children.clear();
    }
    if (history)
    {
        assert(!preprobed_record);
        if (remaining < 0 || !history->matches_position(pos))
        {
            node.status = DefenseNodeStatus::Unsupported;
            return node;
        }
        node.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
        node.history = {history, history->path_token(), remaining, incoming, captured};
        history->probe(pos, remaining, incoming, captured, node.record);
        if (node.record.dag_moves.count() || node.record.false_branch)
        {
            node.status = DefenseNodeStatus::Unsupported;
            return node;
        }
    }
    else if (preprobed_record)
    {
        if constexpr (std::is_same_v<Records, RecordTable>)
            node.record = std::move(*preprobed_record);
        else if constexpr (std::is_same_v<Records, SharedPositionRecordView>)
        {
            if (records.parallel_enabled()) {
                node.status = DefenseNodeStatus::Unsupported;
                return node;
            }
            node.record = std::move(*preprobed_record);
        }
        else
        {
            node.status = DefenseNodeStatus::Unsupported;
            return node;
        }
    }
    else
        node.record = records.probe(pos);
    if (node.record.proof_disproof.is_final())
    {
        node.final_from_table = !history;
        node.status = DefenseNodeStatus::Final;
        return node;
    }
    std::optional<EscapeMoves> local_escapes;
    struct RecycleEscapes {
        std::optional<EscapeMoves>& escapes;
        std::vector<Move>* buffer;
        bool borrowed = false;
        ~RecycleEscapes() {
            if (borrowed) {
                escapes->moves.clear();
                buffer->swap(escapes->moves);
            }
        }
    } recycle{local_escapes, reusable_escapes};
    const EscapeMoves* escapes = generated_escapes;
    if (!escapes)
    {
        local_escapes = generate_escape_moves(pos, osl_order, reusable_escapes);
        recycle.borrowed = reusable_escapes != nullptr;
        escapes = &*local_escapes;
    }
    else if (osl_order)
    {
        local_escapes = *escapes;
        order_osl_segments(pos, local_escapes->moves);
        escapes = &*local_escapes;
    }
    if (!escapes->in_check)
    {
        node.status = DefenseNodeStatus::NotInCheck;
        return node;
    }
    if (partial)
    {
        if (!ordered_moves)
        {
            node.status = DefenseNodeStatus::Unsupported;
            return node;
        }
        // 別ワーカーが既に全幅へ移行した場合も、呼び出し元は全応手で再準備する。
        if (node.record.need_full_width != 0)
        {
            node.status = DefenseNodeStatus::NeedsFullWidth;
            return node;
        }
        node.move_subset = RecordMoveSubset::make(escapes->moves, *ordered_moves);
        node.canonical_record = node.record;
        const auto selected = node.move_subset ? node.move_subset->select(node.record) : std::nullopt;
        if (!selected)
        {
            node.status = DefenseNodeStatus::Unsupported;
            return node;
        }
        node.record = *selected;
    }
    else if (ordered_moves)
    {
        node.move_order = RecordMoveOrder::make(escapes->moves, *ordered_moves);
        if (!node.move_order || !node.move_order->to_ordered(node.record))
        {
            node.status = DefenseNodeStatus::Unsupported;
            return node;
        }
    }
    const auto& moves = ordered_moves ? *ordered_moves : escapes->moves;
    if (!partial && node.record.need_full_width == 0)
        node.record.need_full_width = 1;
    if (moves.empty())
    {
        if (partial)
        {
            node.status = DefenseNodeStatus::NeedsFullWidth;
            return node;
        }
        node.no_escapes = true;
        node.status = set_defense_leaf(pos, *escapes, node.record) ? DefenseNodeStatus::Final
                                                                  : DefenseNodeStatus::Unsupported;
        return node;
    }
    if (history && remaining == 0)
    {
        node.status = set_history_refutation(node.record) ? DefenseNodeStatus::Final : DefenseNodeStatus::Unsupported;
        return node;
    }
    if (moves.size() > MAX_MOVES)
    {
        node.status = DefenseNodeStatus::Unsupported;
        return node;
    }
    node.children.reserve(moves.size());
    if (defer_children)
    {
        assert(!history);
        for (std::size_t i = 0; i < moves.size(); ++i)
            node.children.push_back({moves[i], {}, node.record.solved.test(i)});
        return node;
    }
    for (std::size_t i = 0; i < moves.size(); ++i)
        if (!append_defense_child(pos, records, paths, path, node, moves[i], i, history, remaining,
                                  adjudicate_fourfold, defer_terminal))
            return node;
    return node;
}

#if defined(GPS_DFPN_TRACE_COMPARE)
// 先行する応手の検査が終わった後、表で見つけた不詰を親に反映する。
inline bool finalize_deferred_defense(Position& pos, DefenseNode& node) {
    if (!node.deferred_refutation || *node.deferred_refutation >= node.children.size()) return false;
    const auto& child = node.children[*node.deferred_refutation];
    if (!child.state.record.proof_disproof.is_checkmate_fail()
        || child.state.record.proof_disproof.is_loop_detection()
        || child.state.record.pieces_type != RecordBase::PiecesType::Disproof)
        return false;
    set_no_checkmate_defense(node.record, ~pos.side_to_move(), child.state.record, child.move,
                             pos.piece_on(child.move.to_sq()));
    node.status = DefenseNodeStatus::Final;
    node.deferred_refutation.reset();
    return true;
}
#endif

inline bool save_history_defense_node(const Position& pos, HistorySearchContext& history, const DefenseNode& node) {
    if ((node.status != DefenseNodeStatus::Ready && node.status != DefenseNodeStatus::Final)
        || !node.history.matches(pos, history) || node.record.dag_moves.count() || node.record.false_branch
        // 省略した応手を調べる前に詰みを確定してはならない。
        || (node.move_subset && node.record.proof_disproof.is_checkmate_success())) return false;
    // 固定順に戻す必要がなければ、一時的な完全記録を作らずに保存する。
    if (!node.move_order && !node.move_subset)
        return history.store(pos, node.history.remaining, node.history.incoming, node.history.captured, node.record);
    const auto record = node.record_for_table();
    return record && history.store(pos, node.history.remaining, node.history.incoming, node.history.captured, *record);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_DEFENSE_NODE_H_INCLUDED
