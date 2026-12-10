// Temporary flat certificate storage inside a caller-owned bounded arena.
#ifndef GPS_DFPN_BOUNDED_CERTIFICATE_SCRATCH_H_INCLUDED
#define GPS_DFPN_BOUNDED_CERTIFICATE_SCRATCH_H_INCLUDED

#include <cstddef>
#include <limits>
#include <new>
#include <type_traits>

#include "bounded_arena.h"
#include "history_mate_certificate.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 保存用の一時木。arenaはこのオブジェクトより長く生存する。
// 容量は構築時に固定し、破棄時にノード・辺を返却する。単一スレッド用。
class BoundedCertificateScratch {
    friend class BoundedHistoryCertificateTable;
    struct Node { Move move; std::size_t first, count; };
    static constexpr std::size_t Missing = std::numeric_limits<std::size_t>::max();
    static_assert(alignof(Node) <= BoundedArena::allocation_alignment());
    static_assert(std::is_trivially_destructible_v<Node>);

   public:
    // 2つの証明木と、候補深さまたは反証検証のvisited領域を同時に保持する上限。
    // 個別の証明木がそれぞれnodes節以下である場合に使う。
    static constexpr std::size_t paired_arena_bytes(std::size_t nodes) {
        constexpr auto perNode = 2 * (sizeof(Node) + sizeof(std::size_t)) + 1;
        constexpr auto overhead = 8 * BoundedArena::max_allocation_overhead();
        constexpr auto largest = std::numeric_limits<std::size_t>::max();
        return nodes > (largest - overhead) / perNode ? largest : nodes * perNode + overhead;
    }
    BoundedCertificateScratch(BoundedArena& arena, std::size_t nodes, std::size_t edges) : arena_(arena) {
        if (!nodes || nodes > Missing / sizeof(Node) || edges > Missing / sizeof(std::size_t)) return;
        nodes_ = static_cast<Node*>(arena_.allocate(nodes * sizeof(Node)));
        if (!nodes_) return;
        if (edges) {
            edges_ = static_cast<std::size_t*>(arena_.allocate(edges * sizeof(std::size_t)));
            if (!edges_) {
                arena_.release(nodes_);
                nodes_ = nullptr;
                return;
            }
        }
        node_capacity_ = nodes;
        edge_capacity_ = edges;
    }
    ~BoundedCertificateScratch() { arena_.release(edges_); arena_.release(nodes_); }
    BoundedCertificateScratch(const BoundedCertificateScratch&) = delete;
    BoundedCertificateScratch& operator=(const BoundedCertificateScratch&) = delete;

    bool available() const { return nodes_ != nullptr; }
    bool append(Move move, std::size_t children, std::size_t& index) {
        if (!available() || size_ >= node_capacity_ || children > edge_capacity_ - edge_size_) return false;
        index = size_++;
        ::new (&nodes_[index]) Node{move, edge_size_, children};
        for (std::size_t i = 0; i < children; ++i) ::new (&edges_[edge_size_++]) std::size_t(Missing);
        return true;
    }
    bool set_child(std::size_t parent, std::size_t ordinal, std::size_t child) {
        if (parent >= size_ || ordinal >= nodes_[parent].count || child >= size_) return false;
        auto& slot = edges_[nodes_[parent].first + ordinal];
        if (slot != Missing) return false;
        slot = child;
        return true;
    }
    bool complete() const {
        if (!available() || size_ != node_capacity_ || edge_size_ != edge_capacity_) return false;
        for (std::size_t i = 0; i < edge_size_; ++i)
            if (edges_[i] == Missing) return false;
        return true;
    }
    // 読み出しビューはcomplete()後に使う。
    std::size_t size() const { return size_; }
    Move move(std::size_t index) const { return nodes_[index].move; }
    std::size_t child_count(std::size_t index) const { return nodes_[index].count; }
    std::size_t child(std::size_t index, std::size_t ordinal) const { return edges_[nodes_[index].first + ordinal]; }

   private:
    BoundedArena& arena_;
    Node* nodes_ = nullptr;
    std::size_t* edges_ = nullptr;
    std::size_t node_capacity_ = 0, edge_capacity_ = 0, size_ = 0, edge_size_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_CERTIFICATE_SCRATCH_H_INCLUDED
