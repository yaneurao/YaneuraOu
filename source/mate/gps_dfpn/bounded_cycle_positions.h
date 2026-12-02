// Experimental bounded SFEN index for GPS cycle graph construction.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_CYCLE_POSITIONS_H_INCLUDED
#define GPS_DFPN_BOUNDED_CYCLE_POSITIONS_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>

#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class CyclePositionStatus { Existing, Inserted, Limit, Invalid };
struct CyclePositionResult {
    CyclePositionStatus status = CyclePositionStatus::Invalid;
    std::size_t index = 0;
};

// 同一性は盤面・手番・手駒で判定し、末尾の手数は区別しない。
// 保存文字列、索引、バケットはarena内。局面の合法性は呼び出し側が保証する。
class BoundedCyclePositions {
    struct Entry {
        std::uint64_t hash;
        std::size_t key_length, length, index;
        Entry* next;
        // SFENと終端のゼロがこの直後に続く。
        const char* text() const { return reinterpret_cast<const char*>(this + 1); }
    };
  public:
    explicit BoundedCyclePositions(BoundedArena& arena, std::size_t max_states) : arena_(arena), max_states_(max_states) {
        if (!max_states_) return;
        bucket_count_ = std::max<std::size_t>(1, std::min<std::size_t>(4096, arena.capacity() / 512));
        buckets_ = static_cast<Entry**>(arena_.allocate(bucket_count_ * sizeof(Entry*)));
        if (!buckets_) { bucket_count_ = 0; return; }
        for (std::size_t i = 0; i < bucket_count_; ++i) ::new (&buckets_[i]) Entry*(nullptr);
    }
    ~BoundedCyclePositions() {
        for (std::size_t i = 0; i < size_; ++i) { indices_[i]->~Entry(); arena_.release(indices_[i]); }
        arena_.release(indices_);
        arena_.release(buckets_);
    }
    BoundedCyclePositions(const BoundedCyclePositions&) = delete;
    BoundedCyclePositions& operator=(const BoundedCyclePositions&) = delete;

    CyclePositionResult get_or_insert(std::string_view sfen) {
        const auto end = sfen.rfind(' ');
        if (end == std::string_view::npos || end == 0 || end + 1 == sfen.size()
            || sfen.find('\0') != std::string_view::npos)
            return {CyclePositionStatus::Invalid};
        if (!buckets_) return {CyclePositionStatus::Limit};
        std::uint64_t hash = 14695981039346656037ULL;
        for (std::size_t i = 0; i < end; ++i) {
            hash ^= static_cast<unsigned char>(sfen[i]);
            hash *= 1099511628211ULL;
        }
        const auto bucket = hash % bucket_count_;
        for (Entry* e = buckets_[bucket]; e; e = e->next)
            if (e->hash == hash && e->key_length == end && std::memcmp(e->text(), sfen.data(), end) == 0)
                return {CyclePositionStatus::Existing, e->index};
        if (size_ >= max_states_) return {CyclePositionStatus::Limit};
        if (size_ == capacity_ && !grow()) return {CyclePositionStatus::Limit};
        if (sfen.size() > std::numeric_limits<std::size_t>::max() - sizeof(Entry) - 1)
            return {CyclePositionStatus::Limit};
        void* memory = arena_.allocate(sizeof(Entry) + sfen.size() + 1);
        if (!memory) return {CyclePositionStatus::Limit};
        auto* entry = ::new (memory) Entry{hash, end, sfen.size(), size_, buckets_[bucket]};
        char* text = reinterpret_cast<char*>(entry + 1);
        std::memcpy(text, sfen.data(), sfen.size());
        text[sfen.size()] = '\0';
        indices_[size_] = entry;
        buckets_[bucket] = entry;
        return {CyclePositionStatus::Inserted, size_++};
    }

    std::size_t size() const { return size_; }
    std::string_view position(std::size_t index) const {
        if (index >= size_) return {};
        const auto* entry = indices_[index];
        return {entry->text(), entry->length};
    }

  private:
    bool grow() {
        const auto next = capacity_ == 0 ? std::min<std::size_t>(8, max_states_)
            : capacity_ > max_states_ / 2 ? max_states_ : capacity_ * 2;
        if (next <= capacity_ || next > std::numeric_limits<std::size_t>::max() / sizeof(Entry*)) return false;
        auto** replacement = static_cast<Entry**>(arena_.allocate(next * sizeof(Entry*)));
        if (!replacement) return false;
        for (std::size_t i = 0; i < next; ++i) ::new (&replacement[i]) Entry*(i < size_ ? indices_[i] : nullptr);
        arena_.release(indices_);
        indices_ = replacement;
        capacity_ = next;
        return true;
    }
    BoundedArena& arena_;
    std::size_t max_states_, size_ = 0, capacity_ = 0, bucket_count_ = 0;
    Entry** buckets_ = nullptr;
    Entry** indices_ = nullptr;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_BOUNDED_CYCLE_POSITIONS_H_INCLUDED
