// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ATTACK_NODE_H_INCLUDED
#define GPS_DFPN_ATTACK_NODE_H_INCLUDED

#include <array>
#include <cassert>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "attack_child.h"
#include "child_storage.h"
#include "history_attack_child.h"
#include "history_node_stamp.h"
#include "history_bounded_proof.h"
#include "check_moves.h"
#include "record_move_order.h"
#include "terminal.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class AttackNodeStatus { Ready, Final, Unsupported };

// 指し手・子記録・経路参照・証明コスト・その他の状態を別々に保持する。各配列の添字は常に一致する。
// 参照は各配列の要素を指すため、追加・容量変更後は取り直す。
class AttackChildren {
    friend class ChildBuffers;
   public:
    struct Child {
        Move move;
        AttackChild state;
        bool skipped = false;
        bool history_blocked = false;
    };
   private:
    // 本家のDfpnMaxUniqMovesと同じ150手分の固定配列。
    // それを超える局面だけ、別領域に残りの子を保持する。
    static constexpr std::size_t FixedCapacity = ChildFixedCapacity;
    using Storage = ChildStorage;
    std::unique_ptr<Storage> fixed_;
    std::vector<Child> overflow_;
    std::size_t size_ = 0;
   public:
    template<bool Const> struct StateReference {
        template<typename T> using Ref = std::conditional_t<Const, const T&, T&>;
        using Path = const PathRecord*;
        Ref<Record> record;
        Ref<Path> path;
        Ref<std::uint8_t> proof_cost;
        Ref<bool> pawn_foul;
        Ref<unsigned> working;
        Ref<std::optional<ProofDisproof>> before_loop;
        Ref<std::optional<ChildPositionKey>> child_key;
        operator AttackChild() const { return {record, path, proof_cost, pawn_foul, working, before_loop, child_key}; }
    };
    template<bool Const> struct Reference {
        using MoveRef = std::conditional_t<Const, const Move&, Move&>;
        using BoolRef = std::conditional_t<Const, const bool&, bool&>;
        MoveRef move;
        StateReference<Const> state;
        BoolRef skipped, history_blocked;
        operator Child() const { return {move, static_cast<AttackChild>(state), skipped, history_blocked}; }
    };
    template<bool Const> class Iterator {
        using Owner = std::conditional_t<Const, const AttackChildren, AttackChildren>;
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
    AttackChildren() = default;
    AttackChildren(const AttackChildren& other) {
        reserve(other.size());
        for (std::size_t i = 0; i < other.size(); ++i) push_back(static_cast<Child>(other[i]));
    }
    AttackChildren& operator=(const AttackChildren& other) {
        if (this != &other) { AttackChildren copy(other); swap(copy); }
        return *this;
    }
    AttackChildren(AttackChildren&& other) noexcept : fixed_(std::move(other.fixed_)),
        overflow_(std::move(other.overflow_)), size_(std::exchange(other.size_, 0)) { other.overflow_.clear(); }
    AttackChildren& operator=(AttackChildren&& other) noexcept {
        if (this != &other) { AttackChildren moved(std::move(other)); swap(moved); }
        return *this;
    }
    AttackChildren& operator=(std::initializer_list<Child> children) {
        clear(); reserve(children.size());
        for (const auto& child : children) push_back(child);
        return *this;
    }
    std::size_t size() const { return size_; }
    bool empty() const { return size() == 0; }
    Move move_at(std::size_t i) const {
        assert(i < size_);
        return i < FixedCapacity ? fixed_->moves[i] : overflow_[i - FixedCapacity].move;
    }
    void clear_paths() {
        if (fixed_) fixed_->clear_paths();
        for (auto& child : overflow_) child.state.path = nullptr;
    }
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
                // OSL FixedCapacityVector::clear() destroys active records but
                // does not overwrite the unused move, path, key or cost slots.
                // push_back() assigns every slot before it becomes visible.
                assert(fixed_->live_records == size_ + 1);
                fixed_->record(--fixed_->live_records).~Record();
            }
        }
        while (size_ < n) push_back(Move::none(), AttackChild{});
    }
    void clear() {
        if (!size_) return;
        overflow_.clear();
        fixed_->clear_records();
        size_ = 0;
    }
    void swap(AttackChildren& other) {
        fixed_.swap(other.fixed_); overflow_.swap(other.overflow_); std::swap(size_, other.size_);
    }
    void push_back(Child child) {
        push_back(child.move, std::move(child.state), child.skipped, child.history_blocked);
    }
    // 子の各配列へ直接移し、中間のChildによるRecordのmoveを避ける。
    // 通常の展開は reserve 済み。初回確保と151手目以降の処理だけを分離する。
    FORCE_INLINE void push_back(Move move, AttackChild&& state, bool skipped = false, bool history_blocked = false) {
        if (!fixed_) reserve(1);
        const auto i = size_;
        if (i >= FixedCapacity) {
            append_overflow(move, std::move(state), skipped, history_blocked);
            return;
        }
        auto& storage = *fixed_;
        storage.moves[i] = move;
        assert(storage.live_records == i);
        ::new (static_cast<void*>(&storage.records[i])) Record(std::move(state.record));
        ++storage.live_records;
        storage.paths[i] = state.path;
        storage.keys[i] = state.child_key;
        storage.proof_costs[i] = state.proof_cost;
        storage.payloads[i] = {state.pawn_foul, skipped, history_blocked, state.working};
        storage.before_loop[i] = state.before_loop;
        ++size_;
    }
   private:
    void append_overflow(Move move, AttackChild&& state, bool skipped, bool history_blocked) {
        overflow_.push_back({move, std::move(state), skipped, history_blocked});
        ++size_;
    }
   public:
    Reference<false> operator[](std::size_t i) {
        assert(i < size_);
        if (i >= FixedCapacity) {
            auto& c = overflow_[i - FixedCapacity];
            return {c.move, {c.state.record, c.state.path, c.state.proof_cost, c.state.pawn_foul,
                             c.state.working, c.state.before_loop, c.state.child_key}, c.skipped, c.history_blocked};
        }
        auto& p = fixed_->payloads[i];
        return {fixed_->moves[i], {fixed_->record(i), fixed_->paths[i], fixed_->proof_costs[i], p.pawn_foul, p.working, fixed_->before_loop[i], fixed_->keys[i]}, p.skipped, p.history_blocked};
    }
    // 攻方の子選択では、OSL のように必要な配列だけを読む。
    // 別関数のままだと毎回、未使用の子キー等を含む全参照が実体化する。
    FORCE_INLINE Reference<true> fixed_child(std::size_t i) const {
        assert(i < size_ && i < FixedCapacity);
        const auto& p = fixed_->payloads[i];
        return {fixed_->moves[i], {fixed_->record(i), fixed_->paths[i], fixed_->proof_costs[i], p.pawn_foul, p.working, fixed_->before_loop[i], fixed_->keys[i]}, p.skipped, p.history_blocked};
    }
    FORCE_INLINE Reference<true> operator[](std::size_t i) const {
        assert(i < size_);
        if (i >= FixedCapacity) {
            const auto& c = overflow_[i - FixedCapacity];
            return {c.move, {c.state.record, c.state.path, c.state.proof_cost, c.state.pawn_foul,
                             c.state.working, c.state.before_loop, c.state.child_key}, c.skipped, c.history_blocked};
        }
        return fixed_child(i);
    }
    iterator begin() { return {this, 0}; }
    iterator end() { return {this, size()}; }
    const_iterator begin() const { return {this, 0}; }
    const_iterator end() const { return {this, size()}; }
};

struct AttackNode {
    using Child = AttackChildren::Child;
    Record record;
    AttackChildren children;
    std::optional<RecordMoveOrder> move_order;
    // OSLは局面表の値で平均を作った後に経路上の循環を扱う。
    std::optional<std::uint32_t> initial_frontier_average;
    AttackNodeStatus status = AttackNodeStatus::Ready;
    bool no_checks = false; // この呼び出しで王手なしの末端と判定した。
    bool final_from_table = false; // 局面表の確定値を取得した。
    bool allow_duplicate_moves = false; // 本家の重複生成を比較する場合のみ。
    HistoryNodeStamp history;

    // 局面表に保存する記録は固定順に戻す。探索中の記録は変更しない。
    std::optional<Record> record_for_table() const {
        Record result = record;
        if (move_order && !move_order->to_canonical(result))
            return std::nullopt;
        return result;
    }
};

// 攻方の局面を展開する。探索ループ、記録の保存、訪問ロックは呼び出し側が担う。
// 局面表と手順表は攻方・駒総数を固定すること。ordered_movesを指定した場合は
// 固定順で保存された子の印を探索順に変換する。保存時はrecord_for_tableを使う。
// generated_checksを指定する場合は同じ局面の未ソートの生成結果を渡す。
// 生成手がMAX_MOVESを超える場合は探索せずUnsupportedを返す。
// historyを指定する研究経路では局面・子を履歴付き表だけで照合し、既存の経路表を使わない。
// reusable_checksはローカル生成時だけ借り、生成後の全てのreturnで空にして返す。
// 生成前に確定値で返る場合は触れない。
// preprobed_recordは照会後に表が変わらない単独使用時に限り、同じ局面の照会結果を渡す。
// ordered_movesやgenerated_checksが参照する配列と同じものは渡さない。
// remainingは親局面の残り手数、incoming/capturedは親に至る直前の着手と捕獲駒。
// 四回目の一致は通常未確定。adjudicate_fourfold指定時のみ確実な不詰を反証する。
// 残り0手は指定手数以内の不詰とする。
template<typename Records>
inline AttackNode prepare_attack_node(Position& pos, const Records& records,
                                      const PathTable& paths, const PathEncoding& path, bool osl_order = false,
                                      const std::vector<Move>* ordered_moves = nullptr,
                                      const CheckMoves* generated_checks = nullptr,
                                      HistorySearchContext* history = nullptr, int remaining = 0,
                                      Move incoming = Move::none(), Piece captured = PIECE_NB,
                                      bool adjudicate_fourfold = false,
                                      AttackChildren* reusable_children = nullptr,
                                      bool allow_duplicate_moves = false,
                                      bool osl_raw_record_order = false,
                                      std::vector<Move>* reusable_checks = nullptr,
                                      Record* preprobed_record = nullptr, bool native_order = false) {
    assert(path.turn() == pos.side_to_move());
    AttackNode node;
    node.allow_duplicate_moves = allow_duplicate_moves;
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
            node.status = AttackNodeStatus::Unsupported;
            return node;
        }
        node.record = Record(pos.hand_of(BLACK), pos.hand_of(WHITE));
        node.history = {history, history->path_token(), remaining, incoming, captured};
        history->probe(pos, remaining, incoming, captured, node.record);
        if (node.record.dag_moves.count() || node.record.false_branch)
        {
            node.status = AttackNodeStatus::Unsupported;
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
                node.status = AttackNodeStatus::Unsupported;
                return node;
            }
            node.record = std::move(*preprobed_record);
        }
        else
        {
            node.status = AttackNodeStatus::Unsupported;
            return node;
        }
    }
    else
        node.record = records.probe(pos);
    if (node.record.proof_disproof.is_final())
    {
        node.final_from_table = !history;
        node.status = AttackNodeStatus::Final;
        return node;
    }
    if (pos.square<KING>(~pos.side_to_move()) == SQ_NB)
    {
        node.status = AttackNodeStatus::Unsupported;
        return node;
    }
    std::optional<CheckMoves> local_checks;
    struct RecycleChecks {
        std::optional<CheckMoves>& checks;
        std::vector<Move>* buffer;
        bool borrowed = false;
        ~RecycleChecks() {
            if (borrowed) {
                checks->moves.clear();
                buffer->swap(checks->moves);
            }
        }
    } recycle{local_checks, reusable_checks};
    const CheckMoves* checks = generated_checks;
    if (!checks)
    {
        local_checks = generate_check_moves<PawnMateCheck::LeafOnly>(pos, osl_order, reusable_checks);
        recycle.borrowed = reusable_checks != nullptr;
        checks = &*local_checks;
    }
    else if (osl_order)
    {
        local_checks = *checks;
        order_osl_segments(pos, local_checks->moves);
        checks = &*local_checks;
    }
    if (ordered_moves && !osl_raw_record_order)
    {
        node.move_order = RecordMoveOrder::make(checks->moves, *ordered_moves, allow_duplicate_moves);
        if (!node.move_order || !node.move_order->to_ordered(node.record))
        {
            node.status = AttackNodeStatus::Unsupported;
            return node;
        }
    }
    const auto& moves = ordered_moves ? *ordered_moves : checks->moves;
    if (moves.empty())
    {
        node.no_checks = true;
        if (!set_attack_leaf(pos, *checks, node.record))
            node.status = AttackNodeStatus::Unsupported;
        else
            node.status = AttackNodeStatus::Final;
        return node;
    }
    if (history && remaining == 0)
    {
        node.status = set_history_refutation(node.record) ? AttackNodeStatus::Final : AttackNodeStatus::Unsupported;
        return node;
    }
    if (moves.size() > MAX_MOVES)
    {
        node.status = AttackNodeStatus::Unsupported;
        return node;
    }
    node.children.reserve(moves.size());
    std::optional<std::uint8_t> liberty_mask;
    EffectCountCache effect_cache;
    std::uint64_t frontier_sum = 0, frontier_count = 0;
    for (std::size_t i = 0; i < moves.size(); ++i)
    {
        const Move move = moves[i];
        if (node.record.solved.test(i))
        {
            node.children.push_back({move, {}, true});
            continue;
        }
        // 局面表の照会結果で直接初期化する。空の optional への代入では
        // 子ごとに記録・経路・キーの移し替えと一時オブジェクトの破棄が残る。
        auto child = history ? std::optional<AttackChild>{}
                             : probe_attack_child(pos, move, records, paths, &liberty_mask, true, &effect_cache, native_order);
        if (history)
        {
            auto probed = probe_history_attack_child(pos, move, remaining - 1, *history, &liberty_mask);
            if (probed.status == HistoryStatus::Fourfold)
            {
                if (adjudicate_fourfold && fourfold_definitely_not_mate(probed.fourfold, pos.side_to_move()))
                {
                    // 仮の反証駒は完全な履歴で照合する表の外に流用しない。
                    Record refutation;
                    if (!set_history_refutation(refutation)
                        || !add_no_checkmate_child_in_attack(node.record, refutation, i))
                        node.status = AttackNodeStatus::Unsupported;
                    node.children.push_back({move, AttackChild{refutation, nullptr, attack_proof_cost(pos, move), false}});
                    if (node.status != AttackNodeStatus::Ready) return node;
                    continue;
                }
                node.children.push_back({move, AttackChild{Record{}, nullptr, attack_proof_cost(pos, move), false},
                                         false, true});
                continue;
            }
            // 容量不足は、この暫定経路では確定値にせず探索側へ返す。
            if (probed.status != HistoryStatus::Ready)
            {
                node.status = AttackNodeStatus::Unsupported;
                return node;
            }
            child = std::move(probed.child);
        }
        if (!child)
        {
            node.status = AttackNodeStatus::Unsupported;
            return node;
        }
        // 通常探索は次点に比例して閾値を広げるので、未探索の子の平均は不要。
        if (!native_order && !history && !child->record.proof_disproof.is_final() && child->record.node_count == 0)
        {
            frontier_sum += child->record.proof_disproof.proof();
            ++frontier_count;
        }
        if (child->pawn_foul)
        {
            if (!add_pawn_foul_child_in_attack(node.record, ProofDisproof::no_escape(), move, i))
                node.status = AttackNodeStatus::Unsupported;
        }
        else if (child->record.proof_disproof.is_checkmate_fail())
        {
            if (!add_no_checkmate_child_in_attack(node.record, child->record, i))
                node.status = AttackNodeStatus::Unsupported;
        }
        else if (child->record.proof_disproof.is_checkmate_success())
        {
            if (child->record.pieces_type != RecordBase::PiecesType::Proof)
                node.status = AttackNodeStatus::Unsupported;
            else
            {
                set_checkmate_attack(node.record, pos.side_to_move(), child->record, move,
                                     pos.piece_on(move.to_sq()));
                node.status = AttackNodeStatus::Final;
            }
        }
        else if (child->path)
        {
            if (child->path->is_loop_after_move(path, move))
            {
                child->before_loop = child->record.proof_disproof;
                child->record.proof_disproof = ProofDisproof::loop_detection();
            }
        }
        // 子の記録は以後、候補配列が所有する。
        node.children.push_back(move, std::move(*child));
        if (node.status != AttackNodeStatus::Ready)
            return node;
    }
    if (!native_order && !history)
        node.initial_frontier_average = static_cast<std::uint32_t>(frontier_count ? frontier_sum / frontier_count : 1);
    return node;
}

// 準備時と同じ履歴・探索経路でのみ固定順の記録を保存する。
inline bool save_history_attack_node(const Position& pos, HistorySearchContext& history, const AttackNode& node) {
    if ((node.status != AttackNodeStatus::Ready && node.status != AttackNodeStatus::Final)
        || !node.history.matches(pos, history) || node.record.dag_moves.count() || node.record.false_branch) return false;
    // 変換が不要なら探索中の記録を直接保存する。
    if (!node.move_order)
        return history.store(pos, node.history.remaining, node.history.incoming, node.history.captured, node.record);
    const auto record = node.record_for_table();
    return record && history.store(pos, node.history.remaining, node.history.incoming, node.history.captured, *record);
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ATTACK_NODE_H_INCLUDED
