// Experimental certificate storage inside a caller-owned bounded arena.
#ifndef GPS_DFPN_BOUNDED_HISTORY_CERTIFICATE_TABLE_H_INCLUDED
#define GPS_DFPN_BOUNDED_HISTORY_CERTIFICATE_TABLE_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "bounded_arena.h"
#include "history_certificate_table.h"
#include "bounded_certificate_scratch.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 保存データとその管理領域はarena内。検証・展開の一時領域は含まれない。
// arenaは表より長く生存すること。単一スレッドで、取得時は現在の履歴を必ず再検証する。
class BoundedHistoryCertificateTable {
    using PackedNode = BoundedCertificateScratch::Node;
    struct Entry {
        ExactHistoryPosition position;
        Entry* next;
        Entry* bucket_next;
        PackedNode* nodes;
        std::size_t* edges;
        std::size_t node_count, edge_count;
    };
    struct Bucket { Entry* head; Entry* tail; };
    struct PackedView {
        const Entry& entry;
        std::size_t size() const { return entry.node_count; }
        Move move(std::size_t index) const { return entry.nodes[index].move; }
        std::size_t child_count(std::size_t index) const { return entry.nodes[index].count; }
        std::size_t child(std::size_t index, std::size_t ordinal) const {
            return entry.edges[entry.nodes[index].first + ordinal];
        }
    };
    static_assert(alignof(Bucket) <= BoundedArena::allocation_alignment());
    static_assert(alignof(Entry) <= BoundedArena::allocation_alignment());
    static_assert(alignof(PackedNode) <= BoundedArena::allocation_alignment());
    static_assert(std::is_trivially_destructible_v<PackedNode>);

   public:
    // index_slots=0は線形走査。索引は保存領域の残りに収まる場合だけ作る。
    explicit BoundedHistoryCertificateTable(BoundedArena& arena, std::size_t index_slots = 0)
        : arena_(arena), index_slots_(index_slots) {}
    ~BoundedHistoryCertificateTable() { clear(); }
    BoundedHistoryCertificateTable(const BoundedHistoryCertificateTable&) = delete;
    BoundedHistoryCertificateTable& operator=(const BoundedHistoryCertificateTable&) = delete;

    HistoryCertificateTableResult store(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                        const std::vector<HistoryMateCertificateNode>& certificate,
                                        int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                        const std::atomic<bool>* stop = nullptr,
                                        HistorySearchContext* borrowed_context = nullptr) {
        return store_view(root, trace, HistoryMateCertificateVectorView{certificate}, max_plies, node_limit,
                          history_limit, stop, borrowed_context);
    }
    // ビューは検証と保存の間、不変でなければならない。
    template<typename View>
    HistoryCertificateTableResult store_view(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                             const View& certificate, int max_plies, std::uint64_t node_limit,
                                             std::size_t history_limit, const std::atomic<bool>* stop = nullptr,
                                             HistorySearchContext* borrowed_context = nullptr) {
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped};
        if (!arena_.capacity()) return {HistoryCertificateTableStatus::Capacity};
        if (borrowed_context && (!borrowed_context->owns_history(trace) || root.rep_window() < 0
                                 || static_cast<std::size_t>(root.rep_window()) > history_limit))
            return {HistoryCertificateTableStatus::Rejected};
        HistoryMateCertificateVerifier verifier;
        const auto status = convert(borrowed_context
            ? verifier.run_view_in_context(root, *borrowed_context, certificate, max_plies, node_limit, stop)
            : verifier.run_view(root, trace, certificate, max_plies, node_limit, history_limit, stop));
        if (status != HistoryCertificateTableStatus::Hit) return {status, verifier.nodes_searched()};
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped, verifier.nodes_searched()};
        std::size_t edges = 0;
        for (std::size_t i = 0; i < certificate.size(); ++i) {
            const auto count = certificate.child_count(i);
            if (count > std::numeric_limits<std::size_t>::max() - edges)
                return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
            edges += count;
        }
        if (certificate.size() > std::numeric_limits<std::size_t>::max() / sizeof(PackedNode)
            || edges > std::numeric_limits<std::size_t>::max() / sizeof(std::size_t))
            return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
        void* entry_memory = arena_.allocate(sizeof(Entry));
        if (!entry_memory) return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
        auto* nodes = static_cast<PackedNode*>(arena_.allocate(certificate.size() * sizeof(PackedNode)));
        if (!nodes) {
            arena_.release(entry_memory);
            return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
        }
        auto* children = edges ? static_cast<std::size_t*>(arena_.allocate(edges * sizeof(std::size_t))) : nullptr;
        if (edges && !children) {
            arena_.release(nodes);
            arena_.release(entry_memory);
            return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
        }
        std::size_t offset = 0;
        for (std::size_t i = 0; i < certificate.size(); ++i) {
            const auto count = certificate.child_count(i);
            ::new (&nodes[i]) PackedNode{certificate.move(i), offset, count};
            for (std::size_t j = 0; j < count; ++j) ::new (&children[offset++]) std::size_t(certificate.child(i, j));
        }
        auto* entry = ::new (entry_memory) Entry{ExactHistoryPosition(root), nullptr, nullptr, nodes, children, certificate.size(), edges};
        link_entry(entry);
        const auto child = certificate.child(0, 0);
        return {HistoryCertificateTableStatus::Stored, verifier.nodes_searched(), certificate.move(child),
                !certificate.child_count(child), verifier.mate_bound()};
    }

    // 同じarenaで作成した完全な一時木を検証し、成功したときだけ領域の所有権を移す。
    HistoryCertificateTableResult adopt_scratch(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                                BoundedCertificateScratch& scratch, int max_plies,
                                                std::uint64_t node_limit, std::size_t history_limit,
                                                const std::atomic<bool>* stop = nullptr,
                                                HistorySearchContext* borrowed_context = nullptr) {
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped};
        if (&scratch.arena_ != &arena_ || !scratch.complete()) return {HistoryCertificateTableStatus::Rejected};
        if (borrowed_context && (!borrowed_context->owns_history(trace) || root.rep_window() < 0
                                 || static_cast<std::size_t>(root.rep_window()) > history_limit))
            return {HistoryCertificateTableStatus::Rejected};
        HistoryMateCertificateVerifier verifier;
        const auto status = convert(borrowed_context
            ? verifier.run_view_in_context(root, *borrowed_context, scratch, max_plies, node_limit, stop)
            : verifier.run_view(root, trace, scratch, max_plies, node_limit, history_limit, stop));
        if (status != HistoryCertificateTableStatus::Hit) return {status, verifier.nodes_searched()};
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped, verifier.nodes_searched()};
        void* entry_memory = arena_.allocate(sizeof(Entry));
        if (!entry_memory) return {HistoryCertificateTableStatus::Capacity, verifier.nodes_searched()};
        const auto child = scratch.child(0, 0);
        const auto move = scratch.move(child);
        const bool mate_in_one = !scratch.child_count(child);
        auto* entry = ::new (entry_memory) Entry{ExactHistoryPosition(root), nullptr, nullptr, scratch.nodes_, scratch.edges_,
                                                scratch.size_, scratch.edge_size_};
        scratch.nodes_ = nullptr;
        scratch.edges_ = nullptr;
        scratch.node_capacity_ = scratch.edge_capacity_ = scratch.size_ = scratch.edge_size_ = 0;
        link_entry(entry);
        return {HistoryCertificateTableStatus::Stored, verifier.nodes_searched(), move, mate_in_one, verifier.mate_bound()};
    }

    HistoryCertificateTableResult probe(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                        int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                        const std::atomic<bool>* stop = nullptr,
                                        std::vector<HistoryMateCertificateNode>* verified = nullptr,
                                        HistoryCertificateCopyPolicy copy_policy = HistoryCertificateCopyPolicy::All) const {
        if (verified) verified->clear();
        return probe_verified(root, trace, max_plies, node_limit, history_limit, stop,
            [&](const auto& view, int) {
                const auto child = view.child(0, 0);
                const bool mate_in_one = !view.child_count(child);
                if (verified && (copy_policy == HistoryCertificateCopyPolicy::All || !mate_in_one)) {
                    verified->resize(view.size());
                    for (std::size_t i = 0; i < view.size(); ++i) {
                        (*verified)[i].move = view.move(i);
                        auto& children = (*verified)[i].children;
                        children.reserve(view.child_count(i));
                        for (std::size_t j = 0; j < view.child_count(i); ++j) children.push_back(view.child(i, j));
                    }
                }
            });
    }

    // コールバックは再検証に成功した場合だけ呼ぶ。ビューは呼出中だけ有効で、表を変更してはならない。
    template<typename OnHit>
    HistoryCertificateTableResult probe_verified(Position& root, const std::vector<ExactHistoryPosition>& trace,
                                                 int max_plies, std::uint64_t node_limit, std::size_t history_limit,
                                                 const std::atomic<bool>* stop, OnHit&& on_hit,
                                                 HistorySearchContext* borrowed_context = nullptr) const {
        if (stop && stop->load(std::memory_order_relaxed)) return {HistoryCertificateTableStatus::Stopped};
        if (borrowed_context && (!borrowed_context->owns_history(trace) || root.rep_window() < 0
                                 || static_cast<std::size_t>(root.rep_window()) > history_limit))
            return {HistoryCertificateTableStatus::Rejected};
        const ExactHistoryPosition position(root);
        bool rejected = false;
        std::uint64_t used = 0;
        const auto key = static_cast<u64>(position.key);
        for (const Entry* entry = first(key); entry; entry = next(entry)) {
            if (!(entry->position == position) || entry->position.checked != position.checked) continue;
            // 保存形式のまま再検証する。証明木のコピーは呼出側が要求した成功時だけ。
            const PackedView view{*entry};
            HistoryMateCertificateVerifier verifier;
            const auto status = convert(borrowed_context
                ? verifier.run_view_in_context(root, *borrowed_context, view, max_plies, node_limit - used, stop)
                : verifier.run_view(root, trace, view, max_plies, node_limit - used, history_limit, stop));
            used += verifier.nodes_searched();
            if (status == HistoryCertificateTableStatus::Hit) {
                const auto child = view.child(0, 0);
                const auto move = view.move(child);
                const bool mate_in_one = !view.child_count(child);
                on_hit(view, verifier.mate_bound());
                return {status, used, move, mate_in_one, verifier.mate_bound()};
            }
            if (status == HistoryCertificateTableStatus::Stopped || status == HistoryCertificateTableStatus::NodeLimit)
                return {status, used};
            rejected = true;
        }
        return {rejected ? HistoryCertificateTableStatus::Rejected : HistoryCertificateTableStatus::Miss, used};
    }
    void clear() {
        while (head_) {
            Entry* entry = head_;
            head_ = entry->next;
            arena_.release(entry->edges);
            arena_.release(entry->nodes);
            entry->~Entry();
            arena_.release(entry);
        }
        tail_ = nullptr;
        size_ = 0;
        arena_.release(buckets_);
        buckets_ = nullptr;
        index_attempted_ = false;
    }
    std::size_t size() const { return size_; }
    // 一時証明も同じ上限に含めるため、表の存在中だけ使用できる。
    BoundedArena& scratch_arena() { return arena_; }
    // キーの一致は重複保存の抑止だけに使う。証明の取得は盤面と履歴を再検証する。
    bool contains_key(u64 key) const {
        for (const Entry* entry = first(key); entry; entry = next(entry))
            if (static_cast<u64>(entry->position.key) == key) return true;
        return false;
    }

    bool indexed() const { return buckets_ != nullptr; }

   private:
    void link_entry(Entry* entry) {
        if (tail_) tail_->next = entry;
        else head_ = entry;
        tail_ = entry;
        ++size_;
        if (buckets_) index_entry(entry);
        else if (!index_attempted_) initialize_index();
    }
    const Entry* first(u64 key) const { return buckets_ ? buckets_[key % index_slots_].head : head_; }
    const Entry* next(const Entry* entry) const { return buckets_ ? entry->bucket_next : entry->next; }
    void index_entry(Entry* entry) {
        auto& bucket = buckets_[static_cast<u64>(entry->position.key) % index_slots_];
        if (bucket.tail) bucket.tail->bucket_next = entry;
        else bucket.head = entry;
        bucket.tail = entry;
    }
    void initialize_index() {
        index_attempted_ = true;
        if (!index_slots_ || index_slots_ > std::numeric_limits<std::size_t>::max() / sizeof(Bucket)) return;
        buckets_ = static_cast<Bucket*>(arena_.allocate(index_slots_ * sizeof(Bucket)));
        if (!buckets_) return;
        for (std::size_t i = 0; i < index_slots_; ++i) ::new (&buckets_[i]) Bucket{nullptr, nullptr};
        for (Entry* entry = head_; entry; entry = entry->next) index_entry(entry);
    }
    static HistoryCertificateTableStatus convert(HistoryMateCertificateStatus status) {
        if (status == HistoryMateCertificateStatus::Verified) return HistoryCertificateTableStatus::Hit;
        if (status == HistoryMateCertificateStatus::Stopped) return HistoryCertificateTableStatus::Stopped;
        if (status == HistoryMateCertificateStatus::NodeLimit) return HistoryCertificateTableStatus::NodeLimit;
        return HistoryCertificateTableStatus::Rejected;
    }
    BoundedArena& arena_;
    Entry* head_ = nullptr;
    Entry* tail_ = nullptr;
    std::size_t size_ = 0;
    std::size_t index_slots_;
    Bucket* buckets_ = nullptr;
    bool index_attempted_ = false;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_HISTORY_CERTIFICATE_TABLE_H_INCLUDED
