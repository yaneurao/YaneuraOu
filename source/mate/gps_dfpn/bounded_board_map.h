// Bounded board-key index for GPS df-pn tables.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
#define GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#include "../../extra/bitop.h"
#include "../../extra/key128.h"
#include "../../misc.h"
#include "board_signature_hash.h"
#include "bounded_arena.h"

namespace YaneuraOu::Mate::GpsDfpn {

class RecordList;

// 通常は指定領域内に置く。上限なしの互換表と補助表はヒープを使い、負荷率を8分率で指定する。
// 値が確保する追加領域は値自身が管理する。領域はこの表より長く生存すること。
template<typename Value, typename Key = HASH_KEY, typename Hash = std::hash<Key>,
         unsigned ExternalLoadEighths = 0>
class BoundedBoardMap {
    using Bits = std::atomic<u64>;
    // 盤面表では索引に使わないキーのbit 32～33で使用ビットを4組に分ける。
    // 他の盤面が同じバケットにあっても、該当する組が空ならロックを省ける。
    // 同じ組の衝突は従来どおりロック内でキー全体を照合する。
    static constexpr unsigned planes =
      std::is_same_v<Value, RecordList> && std::is_same_v<Key, HASH_KEY> ? 4 : 1;
    static unsigned plane(const Key& key) {
        if constexpr (planes > 1)
            return (static_cast<u64>(key) >> 32) & (planes - 1);
        return 0;
    }
    // 盤面表は16バケット×4組を1語に収める。先頭ポインタの初期化判定も
    // 1回の読み込みで済み、GCでは各組を重ねて16バケットを順に走査できる。
    static constexpr unsigned width = 64 / planes;
    static constexpr unsigned words_per_group = 4096 / width;
    static u64 tag(std::size_t i, const Key& key) {
        return u64(1) << (i % width + plane(key) * width);
    }
    static u64 all_tags(std::size_t i) {
        constexpr u64 mask = planes == 4 ? 0x0001000100010001ULL : 1;
        return mask << (i % width);
    }
    u64 used(std::size_t word) const {
        auto bits = occupied_[word].load(std::memory_order_relaxed);
        if constexpr (planes == 4) {
            bits |= bits >> 32;
            bits |= bits >> 16;
            bits &= 0xffff;
        }
        return bits;
    }
    // 同じ組に別の盤面が残る場合があるため、バケットが空になったときだけ消す。
    void reset_bits(std::size_t index) {
        mark(occupied_[index / width], all_tags(index), false);
    }
    static_assert(sizeof(Bits) == sizeof(u64) && alignof(Bits) <= BoundedArena::allocation_alignment());
    // 書き手は区画ロックで直列化されているため、atomicな読み書きだけでよい。
    static void mark(Bits& word, u64 mask, bool set) {
        const auto old = word.load(std::memory_order_relaxed);
        word.store(set ? old | mask : old & ~mask, std::memory_order_release);
    }
    struct Node {
        template<typename... Args>
        Node(const Key& board, Node* following, Args&&... args)
            : key(board), value(std::forward<Args>(args)...), next(following) {}
        Key key;
        Value value;
        Node* next;
    };
    static_assert(ExternalLoadEighths <= 8);
    static_assert(alignof(Node) <= BoundedArena::allocation_alignment());
   public:
    BoundedBoardMap() : BoundedBoardMap(nullptr) { static_assert(ExternalLoadEighths > 0); }
    explicit BoundedBoardMap(BoundedArena* arena, std::size_t initial_bucket_limit = 4096, bool fixed = false) :
        arena_(arena), fixed_(fixed) {
        if constexpr (ExternalLoadEighths) {
            assert(!arena && !fixed);
            return;
        }
        if (!arena_) return;
        const auto limit = fixed ? (arena_->capacity() / 128) | 1 : arena_->capacity() / 512;
        bucket_count_ = std::max<std::size_t>(1, std::min(initial_bucket_limit, limit));
        // 32bit署名の固定表では、除数 d の逆数 ceil(2^64 / d) を一度だけ求める。
        if constexpr (std::is_same_v<Hash, BoardSignatureHash> && sizeof(std::size_t) == 8)
            if (fixed && bucket_count_ > 1 && bucket_count_ <= UINT32_MAX)
                reciprocal_ = UINT64_MAX / bucket_count_ + 1;
        // 大きな固定表は使用中のバケットだけを初期化・走査する。空きバケットの
        // ポインタは未初期化なので、必ずビットを確認してから参照する。
        // ビット列も同じarenaから確保し、128バイトに1バケットなら1組あたり予算の約1/1024。
        const auto words = fixed && bucket_count_ >= 4096 ? (bucket_count_ + 63) / 64 : 0;
        // 使用ビット列自体も4096バケット単位で初回書き込み時に初期化する。
        // 末尾も1区画分確保し、未使用の末尾ビットは常に0に保つ。
        const auto groups = (words + 63) / 64;
        const auto flags = (groups + 63) / 64;
        const auto bytes = (flags + groups * words_per_group) * sizeof(u64);
        auto* storage = static_cast<unsigned char*>(arena_->allocate(bytes + bucket_count_ * sizeof(Node*)));
        if (!storage) {
            bucket_count_ = 0;
            return;
        }
        buckets_ = reinterpret_cast<Node**>(storage + bytes);
        if (words) {
            initialized_ = reinterpret_cast<Bits*>(storage);
            occupied_ = initialized_ + flags;
            for (std::size_t i = 0; i < flags; ++i)
                ::new (static_cast<void*>(&initialized_[i])) Bits(0);
            return;
        }
        for (std::size_t i = 0; i < bucket_count_; ++i)
            ::new (static_cast<void*>(&buckets_[i])) Node*(nullptr);
    }
    ~BoundedBoardMap() {
        // 固定局面表の持駒リストと拡張マスクも専用領域内にあり、一括破棄できる。
        if constexpr (std::is_same_v<Value, RecordList>)
            if (fixed_ && arena_ && arena_->retiring_positions()) return;
        clear();
        if (buckets_)
            release(initialized_ ? static_cast<void*>(initialized_) : static_cast<void*>(buckets_));
    }
    BoundedBoardMap(const BoundedBoardMap&) = delete;
    BoundedBoardMap& operator=(const BoundedBoardMap&) = delete;

    bool has_index() const { return buckets_ != nullptr; }

    // 経路表の空バケットでは先頭ポインタを使わないので、使用ビットだけ先読みする。
    void prefetch_occupancy(const Key& key) const {
        if (occupied_) prefetch(&occupied_[bucket(key) / width]);
    }

    // 固定配列のアドレスだけを使う。ロック外では先頭ポインタを読まない。
    void prefetch_slot(const Key& key) const {
        if (!fixed_ || !occupied_) return;
        const auto i = bucket(key);
        prefetch(&occupied_[i / width]);
        prefetch(&buckets_[i]);
    }

    // 固定表はGC中もバケット数とビット列のアドレスが不変。
    // ロック外では空判定だけを行い、ノードの参照はロック取得後にやり直す。
    bool definitely_empty(const Key& key) const {
        if (!fixed_ || !occupied_) return false;
        const auto i = bucket(key);
        if (!initialized(i / 4096)
            || !(occupied_[i / width].load(std::memory_order_acquire) & tag(i, key)))
            return true;
        // 区画ロックを取る間に固定配列の該当スロットを先読みする。
        // GCで先頭ノードは変わり得るため、ここではポインタ値を読み出さない。
        prefetch(&buckets_[i]);
        return false;
    }

    Value* find(const Key& key) {
        if (!buckets_)
            return nullptr;
        for (Node* node = head(bucket(key)); node; node = node->next)
            if (node->key == key)
                return &node->value;
        return nullptr;
    }
    const Value* find(const Key& key) const {
        return const_cast<BoundedBoardMap*>(this)->find(key);
    }

    // 表の更新を挟まない照会専用。空のバケットも再照会しない。
    using BucketHead = const Node*;
    BucketHead prefetch_bucket_head(const Key& key) const {
        const auto* node = buckets_ ? head(bucket(key)) : nullptr;
#if !defined(NO_PREFETCH)
        if (node) prefetch(node);
#endif
        return node;
    }
    static const Value* find_from(BucketHead node, const Key& key) {
        for (; node; node = node->next)
            if (node->key == key)
                return &node->value;
        return nullptr;
    }

    std::size_t size() const { return size_; }
    template<typename... Args>
    Value* get_or_create(const Key& key, Args&&... args) {
        if (!buckets_) {
            if constexpr (!ExternalLoadEighths) return nullptr;
            else if (!reserve(1)) return nullptr;
        }
        const auto index = bucket(key);
        auto* first = head(index);
        for (Node* node = first; node; node = node->next)
            if (node->key == key)
                return &node->value;
        void* memory = nullptr;
        if constexpr (!ExternalLoadEighths && std::is_same_v<Value, RecordList>) {
            // 大きな固定表のみ。区画ごとに少数の未構築ノードを保持し、
            // 共有arenaのmutexを盤面追加のたびに取るのを避ける。
            if (occupied_) {
                if (!reserved_count_)
                    reserved_count_ = arena_->allocate_batch<sizeof(Node)>(reserved_);
                if (reserved_count_) memory = reserved_[--reserved_count_];
            } else
                memory = allocate(sizeof(Node));
        } else
            memory = allocate(sizeof(Node));
        if (!memory)
            return nullptr;
        Node* node = ::new (memory) Node(key, first, std::forward<Args>(args)...);
        ::new (static_cast<void*>(&buckets_[index])) Node*(node);
        if (occupied_ && (planes > 1 || !first)) {
            const auto group = index / 4096;
            if (!initialized(group)) {
                for (std::size_t j = 0; j < words_per_group; ++j)
                    ::new (static_cast<void*>(&occupied_[group * words_per_group + j])) Bits(0);
                mark(initialized_[group / 64], u64(1) << (group % 64), true);
            }
            mark(occupied_[index / width], tag(index, key), true);
        }
        ++size_;
        if (!fixed_) maybe_expand();
        return &node->value;
    }

    bool erase(const Key& key) {
        if (!buckets_)
            return false;
        const auto index = bucket(key);
        if (!head(index)) return false;
        Node** link = &buckets_[index];
        while (*link)
        {
            Node* node = *link;
            if (node->key == key)
            {
                *link = node->next;
                destroy(node);
                if (occupied_ && !buckets_[index]) reset_bits(index);
                return true;
            }
            link = &node->next;
        }
        return false;
    }

    template<typename Predicate>
    void erase_if(Predicate predicate) {
        // GCとclearでは未使用の先取り分も他の区画へ返す。
        if constexpr (std::is_same_v<Value, RecordList>)
            flush_reserved();
        for_each_bucket<std::is_same_v<Value, RecordList>>([&](std::size_t i) {
            Node** link = &buckets_[i];
            while (*link)
            {
                Node* node = *link;
                if (predicate(node->value))
                {
                    *link = node->next;
                    if constexpr (!ExternalLoadEighths && std::is_same_v<Value, RecordList>) {
                        // 値の破棄はarenaのロック外で行う。空いた先取り配列を
                        // 区画ロック中だけ返却待ちブロックの保管に使う。
                        node->~Node();
                        --size_;
                        reserved_[reserved_count_++] = node;
                        if (reserved_count_ == BoundedArena::PositionBatchSize) flush_reserved();
                    } else
                        destroy(node);
                }
                else
                    link = &node->next;
            }
            if (occupied_ && !buckets_[i]) reset_bits(i);
            return false;
        });
        if constexpr (std::is_same_v<Value, RecordList>)
            flush_reserved();
    }
    template<typename Predicate>
    bool any_of(Predicate predicate) const {
        return for_each_bucket([&](std::size_t i) {
            for (const Node* node = buckets_[i]; node; node = node->next)
                if (predicate(node->value)) return true;
            return false;
        });
    }
#if defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)
   private:
    friend class PathTable;
    template<typename, bool> friend class FixedProofDagStudy;
    // 専用領域の一括破棄直前のみ使用。値のデストラクタは呼ばない。
    void abandon_for_arena_discard() {
        buckets_ = nullptr;
        initialized_ = nullptr;
        occupied_ = nullptr;
        bucket_count_ = 0;
        size_ = 0;
        index_exhausted_ = false;
    }
   public:
#endif
    bool reserve(std::size_t count) {
        static_assert(ExternalLoadEighths > 0);
        if (count > std::numeric_limits<std::size_t>::max() / 8) return false;
        if (count <= threshold()) return true;
        // 奇数にして、手番で最下位ビットが固定されたキーも分散させる。
        const auto needed = (count * 8 + ExternalLoadEighths - 1) / ExternalLoadEighths;
        return rehash(std::max<std::size_t>(17, needed | 1));
    }
    void clear() {
        erase_if([](Value&) { return true; });
        // 一時的な容量不足で拡張できなかった場合も、表の再利用時には再試行する。
        index_exhausted_ = false;
    }

   private:
    void* allocate(std::size_t bytes) {
        if constexpr (!ExternalLoadEighths) return arena_->allocate(bytes);
        return ::operator new(bytes, std::align_val_t(alignof(Node)), std::nothrow);
    }
    void release(void* ptr) {
        if constexpr (ExternalLoadEighths) ::operator delete(ptr, std::align_val_t(alignof(Node)));
        else arena_->release(ptr);
    }
    std::size_t threshold() const {
        return bucket_count_ / 8 * ExternalLoadEighths + bucket_count_ % 8 * ExternalLoadEighths / 8;
    }
    bool initialized(std::size_t group) const {
        return initialized_[group / 64].load(std::memory_order_acquire) & (u64(1) << (group % 64));
    }
    Node* head(std::size_t i) const {
        if (occupied_ && (!initialized(i / 4096)
                          || !(occupied_[i / width].load(std::memory_order_relaxed) & all_tags(i))))
            return nullptr;
        return buckets_[i];
    }
    template<bool PrefetchHeads = false, typename F>
    bool for_each_bucket(F visit) const {
        if (!size_) return false;
        if (occupied_) {
            for (std::size_t base = 0; base < bucket_count_; base += 4096) {
                if (!initialized(base / 4096)) continue;
                for (std::size_t j = 0; j < words_per_group; ++j) {
                    auto bits = used(base / width + j);
                    // 局面表のGCでは区画ロック中に使用中の全バケットを走査する。
                    // 1語分の使用ビットを使い、各先頭ノードの記録と末尾のnextを
                    // 先読みする。未使用のスロットは未初期化なので参照しない。
                    if constexpr (PrefetchHeads) {
                        auto ahead = bits;
                        while (ahead) {
                            const auto* node = buckets_[base + j * width + pop_lsb(ahead)];
                            prefetch(node);
                            prefetch(&node->next);
                        }
                    }
                    while (bits)
                        if (visit(base + j * width + pop_lsb(bits))) return true;
                }
            }
        } else {
            for (std::size_t i = 0; i < bucket_count_; ++i)
                if (visit(i)) return true;
        }
        return false;
    }
    std::size_t bucket(const Key& key) const {
        const auto hash = Hash{}(key);
        // hash と d がともに32bitなら、逆数との積の下位64bitに d を掛けた
        // 上位64bitは hash % d に一致する。可変長の表は従来の除算を使う。
        if constexpr (std::is_same_v<Hash, BoardSignatureHash> && sizeof(std::size_t) == 8)
            if (reciprocal_) return mul_hi64(hash * reciprocal_, bucket_count_);
        return hash % bucket_count_;
    }
    // Node自体は移動せず、探索中に保持しているValueへのポインターを維持する。
    void maybe_expand() {
        if constexpr (ExternalLoadEighths) {
            if (size_ > threshold() && !index_exhausted_)
                index_exhausted_ = !rehash(bucket_count_ * 2 + 1);
            return;
        }
        // 小さい領域では索引の追加確保が記録やGCに使う容量を圧迫する。
        if (arena_->capacity() < 1024 * 1024 || index_exhausted_ || size_ < bucket_count_) return;
        if (bucket_count_ > std::numeric_limits<std::size_t>::max() / 4) { index_exhausted_ = true; return; }
        const std::size_t count = bucket_count_ * 4;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Node*)
            || count * sizeof(Node*) > arena_->capacity() / 8) { index_exhausted_ = true; return; }
        index_exhausted_ = !rehash(count);
    }
    bool rehash(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(Node*)) return false;
        auto** next = static_cast<Node**>(allocate(count * sizeof(Node*)));
        if (!next) return false;
        std::fill_n(next, count, nullptr);
        for (std::size_t i = 0; i < bucket_count_; ++i) {
            Node* node = buckets_[i];
            while (node) {
                Node* following = node->next;
                const auto index = Hash{}(node->key) % count;
                node->next = next[index];
                next[index] = node;
                node = following;
            }
        }
        if (buckets_) release(buckets_);
        buckets_ = next;
        bucket_count_ = count;
        return true;
    }
    void flush_reserved() {
        if (!reserved_count_) return;
        arena_->release_batch(reserved_, reserved_count_);
        reserved_count_ = 0;
    }
    void destroy(Node* node) {
        node->~Node();
        release(node);
        --size_;
    }
    void* reserved_[std::is_same_v<Value, RecordList> ? BoundedArena::PositionBatchSize : 8];
    std::size_t reserved_count_ = 0;
    BoundedArena* arena_ = nullptr;
    Node** buckets_ = nullptr;
    Bits* initialized_ = nullptr;
    Bits* occupied_ = nullptr;
    std::size_t bucket_count_ = 0;
    u64 reciprocal_ = 0;
    std::size_t size_ = 0;
    const bool fixed_;
    bool index_exhausted_ = false;
};

// 補助表は必要になったときだけバケットを確保し、キー全体を照合する。
template<typename Key, typename Value>
using AuxiliaryMap = BoundedBoardMap<Value, Key, std::hash<Key>, 8>;

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_BOUNDED_BOARD_MAP_H_INCLUDED
