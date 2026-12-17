// Child-move flags for the GPS df-pn port. Based on OpenShogiLib dfpnRecord.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_CHILD_MASK_H_INCLUDED
#define GPS_DFPN_CHILD_MASK_H_INCLUDED

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 最初の64手は値として保持し、それ以降に印を付けるときだけ追加領域を確保する。
// コピーは追加領域も複製するため、異なる局面の記録が互いに影響しない。
class ChildMask {
   public:
    static constexpr std::size_t ExtraWords = (MAX_MOVES + 63) / 64 - 1;
    using Extra = std::array<std::uint64_t, ExtraWords>;

    ChildMask() = default;
    ChildMask(const ChildMask& other) : low_(other.low_) {
        if (other.extra_)
            extra_ = std::make_unique<Extra>(*other.extra_);
    }
    ChildMask& operator=(const ChildMask& other) {
        if (this != &other)
        {
            low_ = other.low_;
            extra_ = other.extra_ ? std::make_unique<Extra>(*other.extra_) : nullptr;
        }
        return *this;
    }
    ChildMask(ChildMask&&) noexcept = default;
    ChildMask& operator=(ChildMask&&) noexcept = default;
    ChildMask& operator=(std::uint64_t bits) {
        low_ = bits;
        extra_.reset();
        return *this;
    }

    void set(std::size_t index) {
        assert(index < MAX_MOVES);
        if (index >= MAX_MOVES)
            return;
        if (index < 64)
            low_ |= std::uint64_t(1) << index;
        else
        {
            if (!extra_)
                extra_ = std::make_unique<Extra>();
            (*extra_)[index / 64 - 1] |= std::uint64_t(1) << (index % 64);
        }
    }

    bool test(std::size_t index) const {
        assert(index < MAX_MOVES);
        if (index >= MAX_MOVES)
            return false;
        if (index < 64)
            return (low_ & (std::uint64_t(1) << index)) != 0;
        return extra_ && ((*extra_)[index / 64 - 1] & (std::uint64_t(1) << (index % 64)));
    }

    void merge_from(const ChildMask& other) {
        merge_bits(other.low_, other.extra_.get());
    }
    // Merge an inline mask and optional extended words without materializing
    // a temporary ChildMask from a table record.
    void merge_bits(std::uint64_t low, const Extra* extra) {
        low_ |= low;
        if (extra) {
            if (!extra_) extra_ = std::make_unique<Extra>();
            for (std::size_t i = 0; i < ExtraWords; ++i) (*extra_)[i] |= (*extra)[i];
        }
    }
    void reset() { low_ = 0; extra_.reset(); }
    bool has_extended_words() const { return bool(extra_); }
    std::uint64_t low_bits() const { return low_; }
    const Extra* extended_words() const { return extra_.get(); }
    void set_extended_words(const Extra& words) { extra_ = std::make_unique<Extra>(words); }
    // 未使用の手番号に印があるか。拡張領域の末尾にあるMAX_MOVES以降も検査する。
    bool has_bits_at_or_above(std::size_t index) const {
        if (index < 64 && (low_ >> index))
            return true;
        if (!extra_)
            return false;
        const std::size_t first = index < 64 ? 0 : index / 64 - 1;
        if (first >= ExtraWords)
            return false;
        const unsigned shift = index < 64 ? 0 : unsigned(index % 64);
        if ((*extra_)[first] >> shift)
            return true;
        for (std::size_t i = first + 1; i < ExtraWords; ++i)
            if ((*extra_)[i])
                return true;
        return false;
    }
    std::size_t count() const {
        const auto popcount = [](std::uint64_t word) {
            std::size_t count = 0;
            while (word) { word &= word - 1; ++count; }
            return count;
        };
        std::size_t result = popcount(low_);
        if (extra_)
            for (auto word : *extra_)
                result += popcount(word);
        return result;
    }
    bool operator==(std::uint64_t bits) const {
        if (low_ != bits)
            return false;
        if (extra_)
            for (auto word : *extra_)
                if (word)
                    return false;
        return true;
    }
    bool operator!=(std::uint64_t bits) const { return !(*this == bits); }

   private:
    std::uint64_t low_ = 0;
    std::unique_ptr<Extra> extra_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_CHILD_MASK_H_INCLUDED
