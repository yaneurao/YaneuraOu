// Experimental bounded node and edge storage for GPS cycle graphs.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_CYCLE_GRAPH_H_INCLUDED
#define GPS_DFPN_BOUNDED_CYCLE_GRAPH_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>

#include "bounded_arena.h"
#include "cycle_graph_types.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class BoundedGraphStatus { Added, Limit, Invalid };

// 局面と遷移だけをarenaに保存する。局面文字列は別途管理する。
// 一つの局面の遷移を追加し終えるまで、その局面は未展開として扱う。
class BoundedCycleGraph {
    static constexpr std::size_t EdgesPerBlock = 16;
    struct EdgeBlock { std::size_t values[EdgesPerBlock]; std::size_t size; EdgeBlock* next; };
  public:
    struct Children {
        struct Iterator {
            const EdgeBlock* block;
            std::size_t offset;
            bool unknown;
            std::size_t operator*() const { return block ? block->values[offset] : UnknownGraphEdge; }
            Iterator& operator++() {
                if (!block) { unknown = false; return *this; }
                if (++offset == block->size) { block = block->next; offset = 0; }
                return *this;
            }
            bool operator!=(const Iterator& other) const {
                return block != other.block || offset != other.offset || unknown != other.unknown;
            }
        };
        Iterator begin() const { return {head, 0, frontier}; }
        Iterator end() const { return {nullptr, 0, false}; }
        std::size_t size() const { return count + frontier; }
      private:
        friend class BoundedCycleGraph;
        EdgeBlock* head = nullptr;
        EdgeBlock* tail = nullptr;
        std::size_t count = 0;
        bool frontier = false;
    };
    struct Node {
        bool attacking, expanded;
        Children children;
    };

    explicit BoundedCycleGraph(BoundedArena& arena, std::size_t max_states) : arena_(arena), max_states_(max_states) {}
    ~BoundedCycleGraph() {
        for (std::size_t i = 0; i < size_; ++i)
        {
            auto* block = nodes_[i]->children.head;
            while (block) { auto* next = block->next; block->~EdgeBlock(); arena_.release(block); block = next; }
            nodes_[i]->~Node();
            arena_.release(nodes_[i]);
        }
        arena_.release(nodes_);
    }
    BoundedCycleGraph(const BoundedCycleGraph&) = delete;
    BoundedCycleGraph& operator=(const BoundedCycleGraph&) = delete;

    BoundedGraphStatus add_node(bool attacking) {
        if (size_ >= max_states_) return BoundedGraphStatus::Limit;
        if (size_ == capacity_ && !grow()) return BoundedGraphStatus::Limit;
        void* memory = arena_.allocate(sizeof(Node));
        if (!memory) return BoundedGraphStatus::Limit;
        nodes_[size_++] = ::new (memory) Node{attacking, false, {}};
        return BoundedGraphStatus::Added;
    }
    BoundedGraphStatus add_edge(std::size_t node, std::size_t child) {
        if (node >= size_ || nodes_[node]->expanded || nodes_[node]->children.frontier
            || (child != UnknownGraphEdge && (child >= size_ || nodes_[child]->attacking == nodes_[node]->attacking)))
            return BoundedGraphStatus::Invalid;
        auto& children = nodes_[node]->children;
        if (children.count == std::numeric_limits<std::size_t>::max() - 1)
        {
            children.frontier = true;
            return BoundedGraphStatus::Limit;
        }
        if (!children.tail || children.tail->size == EdgesPerBlock)
        {
            void* memory = arena_.allocate(sizeof(EdgeBlock));
            if (!memory) { children.frontier = true; return BoundedGraphStatus::Limit; }
            auto* block = ::new (memory) EdgeBlock{{}, 0, nullptr};
            if (children.tail) children.tail->next = block; else children.head = block;
            children.tail = block;
        }
        children.tail->values[children.tail->size++] = child;
        ++children.count;
        return BoundedGraphStatus::Added;
    }
    bool mark_frontier(std::size_t node) {
        if (node >= size_ || nodes_[node]->expanded) return false;
        nodes_[node]->children.frontier = true;
        return true;
    }
    bool finish(std::size_t node) {
        if (node >= size_ || nodes_[node]->expanded) return false;
        nodes_[node]->expanded = true;
        return true;
    }
    std::size_t size() const { return size_; }
    const Node& operator[](std::size_t i) const { return *nodes_[i]; }

  private:
    bool grow() {
        const auto next = capacity_ == 0 ? std::min<std::size_t>(8, max_states_)
            : capacity_ > max_states_ / 2 ? max_states_ : capacity_ * 2;
        if (next <= capacity_ || next > std::numeric_limits<std::size_t>::max() / sizeof(Node*)) return false;
        auto** replacement = static_cast<Node**>(arena_.allocate(next * sizeof(Node*)));
        if (!replacement) return false;
        for (std::size_t i = 0; i < next; ++i) ::new (&replacement[i]) Node*(i < size_ ? nodes_[i] : nullptr);
        arena_.release(nodes_);
        nodes_ = replacement;
        capacity_ = next;
        return true;
    }
    BoundedArena& arena_;
    std::size_t max_states_, size_ = 0, capacity_ = 0;
    Node** nodes_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_CYCLE_GRAPH_H_INCLUDED
