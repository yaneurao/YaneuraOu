// Forward lists for GPS df-pn records.
#ifndef GPS_DFPN_OSL_FORWARD_LIST_H_INCLUDED
#define GPS_DFPN_OSL_FORWARD_LIST_H_INCLUDED

#include <cstddef>
#include <new>
#include <utility>

#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn::detail {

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
        Iterator& operator++() { node = node->next; return *this; }
        bool operator!=(Iterator other) const { return node != other.node; }
    };

   public:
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
    template<typename... Args>
    bool emplace_front(BoundedArena* arena, Args&&... args) {
        if (!accepts(arena) || (arena && !arena->reserve_external(sizeof(Node)))) return false;
        auto* node = new (std::nothrow) Node(head_, std::forward<Args>(args)...);
        if (!node) {
            if (arena) arena->release_external(sizeof(Node));
            return false;
        }
        arena_ = arena;
        head_ = node;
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
    // 本家のGCと同じく先頭以外を走査してから先頭を判定する。
    template<typename F>
    std::size_t collect(F removable) {
        if (!head_) return 0;
        std::size_t count = 0;
        for (auto** p = &head_->next; *p; ) {
            if (removable((*p)->value)) { erase(*p); ++count; }
            else p = &(*p)->next;
        }
        if (removable(head_->value)) { pop_front(); ++count; }
        return count;
    }
   private:
    void erase(Node*& link) {
        Node* old = link;
        link = old->next;
        delete old;
        if (arena_) arena_->release_external(sizeof(Node));
    }
    Node* head_ = nullptr;
    BoundedArena* arena_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn::detail
#endif
