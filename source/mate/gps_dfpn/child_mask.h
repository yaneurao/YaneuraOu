// Child-move flags for the GPS df-pn port. Based on OpenShogiLib dfpnRecord.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_MASK_H_INCLUDED
#define GPS_DFPN_CHILD_MASK_H_INCLUDED

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 通常の63手は１ワードに格納する。64手目以降が必要な場合は拡張領域を使う。
// 最下位bitは領域へのポインターの識別に用いる。実際のポインターは十分に整列される。
// コピーは拡張領域も複製し、局面間で印を共有しない。
class ChildMask {
   public:
    static constexpr std::size_t ExtraWords = (MAX_MOVES + 63) / 64 - 1;
    using Extra = std::array<std::uint64_t, ExtraWords>;

    ChildMask() = default;
    ~ChildMask() { reset(); }
    ChildMask(const ChildMask& other) {
        if (other.is_extended())
            set_pointer(new Extended(*other.pointer()));
        else
            data_ = other.data_;
    }
    ChildMask& operator=(const ChildMask& other) {
        // 子の再探索で両方が拡張済みなら、既存領域を上書きして再確保を避ける。
        // 片方だけが拡張済みの場合も所有権は共有しない。
        if (other.is_extended()) {
            if (is_extended())
                *pointer() = *other.pointer();
            else
                set_pointer(new Extended(*other.pointer()));
        } else {
            if (is_extended()) delete pointer();
            data_ = other.data_;
        }
        return *this;
    }
    ChildMask(ChildMask&& other) noexcept : data_(std::exchange(other.data_, 0)) {}
    ChildMask& operator=(ChildMask&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::exchange(other.data_, 0);
        }
        return *this;
    }
    ChildMask& operator=(std::uint64_t bits) {
        ChildMask value;
        if (bits >> 63)
            value.ensure_extended().low = bits;
        else
            value.data_ = bits << 1;
        std::swap(data_, value.data_);
        return *this;
    }

    void set(std::size_t index) {
        assert(index < MAX_MOVES);
        if (index >= MAX_MOVES) return;
        if (!is_extended() && index < 63)
            data_ |= std::uint64_t(1) << (index + 1);
        else {
            auto& value = ensure_extended();
            if (index < 64)
                value.low |= std::uint64_t(1) << index;
            else {
                value.has_extra = true;
                value.extra[index / 64 - 1] |= std::uint64_t(1) << (index % 64);
            }
        }
    }
    bool test(std::size_t index) const {
        assert(index < MAX_MOVES);
        if (index >= MAX_MOVES) return false;
        if (!is_extended())
            return index < 63 && (data_ & (std::uint64_t(1) << (index + 1)));
        const auto& value = *pointer();
        return index < 64 ? bool(value.low & (std::uint64_t(1) << index))
                          : value.has_extra && bool(value.extra[index / 64 - 1] & (std::uint64_t(1) << (index % 64)));
    }
    void merge_from(const ChildMask& other) {
        merge_bits(other.low_bits(), other.extended_words());
    }
    void merge_bits(std::uint64_t bits, const Extra* words) {
        if (!is_extended() && !(bits >> 63))
            data_ |= bits << 1;
        else
            ensure_extended().low |= bits;
        if (words) {
            auto& value = ensure_extended();
            value.has_extra = true;
            for (std::size_t i = 0; i < ExtraWords; ++i) value.extra[i] |= (*words)[i];
        }
    }
    void reset() {
        if (is_extended()) delete pointer();
        data_ = 0;
    }
    bool has_extended_words() const { return extended_words() != nullptr; }
    std::uint64_t low_bits() const { return is_extended() ? pointer()->low : data_ >> 1; }
    const Extra* extended_words() const {
        return is_extended() && pointer()->has_extra ? &pointer()->extra : nullptr;
    }
    void set_extended_words(const Extra& words) {
        auto& value = ensure_extended();
        value.extra = words;
        value.has_extra = true;
    }
    // 未使用の手番号に印があるか。MAX_MOVES以降の末尾ビットも検査する。
    bool has_bits_at_or_above(std::size_t index) const {
        if (index < 64 && (low_bits() >> index))
            return true;
        const Extra* words = extended_words();
        if (!words) return false;
        const std::size_t first = index < 64 ? 0 : index / 64 - 1;
        if (first >= ExtraWords) return false;
        const unsigned shift = index < 64 ? 0 : unsigned(index % 64);
        if ((*words)[first] >> shift) return true;
        for (std::size_t i = first + 1; i < ExtraWords; ++i)
            if ((*words)[i]) return true;
        return false;
    }
    std::size_t count() const {
        const auto popcount = [](std::uint64_t word) {
            std::size_t count = 0;
            while (word) { word &= word - 1; ++count; }
            return count;
        };
        std::size_t result = popcount(low_bits());
        if (const Extra* words = extended_words())
            for (auto word : *words) result += popcount(word);
        return result;
    }
    bool operator==(std::uint64_t bits) const {
        if (low_bits() != bits) return false;
        if (const Extra* words = extended_words())
            for (auto word : *words) if (word) return false;
        return true;
    }
    bool operator!=(std::uint64_t bits) const { return !(*this == bits); }

   private:
    struct Extended {
        std::uint64_t low;
        Extra extra{};
        bool has_extra = false;
    };
    static_assert(alignof(Extended) >= 2);
    static_assert(sizeof(std::uintptr_t) <= sizeof(std::uint64_t));
    bool is_extended() const { return data_ & 1; }
    Extended* pointer() const { return reinterpret_cast<Extended*>(static_cast<std::uintptr_t>(data_ & ~std::uint64_t(1))); }
    void set_pointer(Extended* value) {
        const auto bits = reinterpret_cast<std::uintptr_t>(value);
        assert((bits & 1) == 0);
        data_ = static_cast<std::uint64_t>(bits) | 1;
    }
    Extended& ensure_extended() {
        if (!is_extended()) {
            auto* value = new Extended{data_ >> 1};
            set_pointer(value);
        }
        return *pointer();
    }
    std::uint64_t data_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_CHILD_MASK_H_INCLUDED
