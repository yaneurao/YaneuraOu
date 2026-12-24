// Forward lists for GPS df-pn records.
#ifndef GPS_DFPN_OSL_FORWARD_LIST_H_INCLUDED
#define GPS_DFPN_OSL_FORWARD_LIST_H_INCLUDED

#include <cstddef>
#include <new>
#include <memory>
#include <utility>

#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn::detail {

// 同じ局面表の区画内で持駒リストの未構築ノードを共有する。
// 各ノードの所有者はarenaのまま。区画ロックの外では操作しない。
class RecordBatch {
    BoundedArena* arena_;
    void* slots_[BoundedArena::PositionBatchSize];
    std::size_t count_ = 0;
    std::size_t bytes_ = 0;
   public:
    explicit RecordBatch(BoundedArena* arena) : arena_(arena) {}
    RecordBatch(const RecordBatch&) = delete;
    RecordBatch& operator=(const RecordBatch&) = delete;
    ~RecordBatch() { clear(); }
    RecordBatch* enabled() { return arena_ ? this : nullptr; }
    void clear() {
        if (!count_) return;
        arena_->release_batch(slots_, count_);
        count_ = 0;
    }
    void* take(BoundedArena* arena, std::size_t bytes) {
        if (arena != arena_ || (count_ && bytes_ != bytes)) return nullptr;
        if (!count_) {
            bytes_ = bytes;
            count_ = arena_->allocate_batch(slots_, bytes);
        }
        return count_ ? slots_[--count_] : nullptr;
    }
};

// 標準コンテナの allocator::allocate は失敗時に nullptr を返せない。
// Hash の上限は通常の終了条件なので、確保できたノードだけを連結する。
template<typename T>
class OslForwardList {
    struct Node {
        Node* next;
        T value;
        template<typename... Args>
        Node(Node* following, Args&&... args) : next(following), value(std::forward<Args>(args)...) {}
    };
    template<typename N>
    struct Iterator {
        N* node;
        auto& operator*() const { return node->value; }
        auto* operator->() const { return &node->value; }
        bool operator==(Iterator other) const { return node == other.node; }
        Iterator& operator++() { node = node->next; return *this; }
        bool operator!=(Iterator other) const { return node != other.node; }
    };

   public:
    using iterator = Iterator<Node>;
    using const_iterator = Iterator<const Node>;
    OslForwardList() = default;
    OslForwardList(OslForwardList&& other) noexcept :
        head_(std::exchange(other.head_, nullptr)), arena_(other.arena_) {}
    ~OslForwardList() { clear(); }

    auto begin() { return Iterator<Node>{head_}; }
    auto end() { return Iterator<Node>{nullptr}; }
    auto begin() const { return Iterator<const Node>{head_}; }
    auto end() const { return Iterator<const Node>{nullptr}; }
    bool empty() const { return !head_; }
    T& front() { return head_->value; }
    std::size_t size() const {
        std::size_t n = 0;
        for (auto* p = head_; p; p = p->next) ++n;
        return n;
    }
    bool accepts(BoundedArena* arena) const { return !head_ || arena_ == arena; }
    BoundedArena* arena() const { return arena_; }
    void bind_empty(BoundedArena* arena) { assert(empty()); arena_ = arena; }
    template<typename... Args>
    bool emplace_front(BoundedArena* arena, Args&&... args) {
        return emplace_batch(arena, nullptr, std::forward<Args>(args)...);
    }
    template<typename... Args>
    bool emplace_batch(BoundedArena* arena, RecordBatch* batch, Args&&... args) {
        static_assert(alignof(Node) <= BoundedArena::allocation_alignment());
        if (!accepts(arena)) return false;
        void* storage = batch ? batch->take(arena, sizeof(Node)) : nullptr;
        if (!storage) storage = arena ? arena->allocate(sizeof(Node)) : ::operator new(sizeof(Node), std::nothrow);
        if (!storage) return false;
        head_ = ::new (storage) Node(head_, std::forward<Args>(args)...);
        arena_ = arena;
        return true;
    }
    void pop_front() { erase(head_); }
    void clear() { while (head_) pop_front(); }
    template<typename F>
    bool erase_first(F match) {
        for (auto** p = &head_; *p; p = &(*p)->next)
            if (match((*p)->value)) { erase(*p); return true; }
        return false;
    }
    // GCで残った最古の要素は、参照されていなければ盤面索引内の空き枠へ移す。
    template<typename F, typename MoveLast>
    std::size_t collect(F removable, MoveLast move_last) {
        std::size_t count = 0;
        Node** last = nullptr;
        for (auto** link = &head_; *link;) {
            if (removable((*link)->value)) { erase(*link); ++count; }
            else {
                last = link;
                link = &(*link)->next;
            }
        }
        if (last && move_last((*last)->value, count)) erase(*last);
        return count;
    }
   private:
    void erase(Node*& link) {
        Node* old = link;
        link = old->next;
        old->~Node();
        if (arena_) arena_->release(old);
        else ::operator delete(old);
    }
    Node* head_ = nullptr;
    BoundedArena* arena_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn::detail
#endif
