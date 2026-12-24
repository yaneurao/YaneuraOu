// Conversions for position records whose child flags use a fixed move order.
#ifndef GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

namespace detail {
// 呼び出し側で selected.size() <= canonical.size() <= MAX_MOVES を確認する。
template<typename Append>
bool map_unique_moves(const std::vector<Move>& canonical, const std::vector<Move>& selected, Append append) {
    // 合法応手を固定順の添字に対応させる。手の32bit全体で比較し、
    // 衝突は線形探索する。サイズを十分に取り、重複も従来どおり拒否する。
    constexpr std::size_t max_table_size = 2048;
    constexpr std::uint16_t empty = 0xffff;
    static_assert(MAX_MOVES < max_table_size / 2 && MAX_MOVES < empty);
    std::array<std::uint16_t, max_table_size> slots;
    std::size_t table_size = 2;
    while (table_size < canonical.size() * 2) table_size *= 2;
    std::fill_n(slots.begin(), table_size, empty);
    const auto slot_for = [&](Move move) {
        std::size_t slot = (std::uint32_t(move.to_u32() * 2654435761u) >> 16) & (table_size - 1);
        while (slots[slot] != empty && canonical[slots[slot]] != move)
            slot = (slot + 1) & (table_size - 1);
        return slot;
    };
    for (std::size_t i = 0; i < canonical.size(); ++i) {
        const auto slot = slot_for(canonical[i]);
        if (slots[slot] != empty) return false;
        slots[slot] = std::uint16_t(i);
    }
    std::bitset<MAX_MOVES> used;
    for (Move move : selected)
    {
        const auto slot = slot_for(move);
        if (slots[slot] == empty) return false;
        const auto index = std::size_t(slots[slot]);
        if (used[index])
            return false;
        used[index] = true;
        append(index);
    }
    return true;
}
} // namespace detail

// canonical は局面だけで定まる順序、ordered は探索時の順序。
// 同一の指し手集合でない場合は変換しない。比較用では同一手の出現を個別に対応づける。
class RecordMoveOrder {
   public:
    static std::optional<RecordMoveOrder> make(const std::vector<Move>& canonical,
                                               const std::vector<Move>& ordered,
                                               bool allow_duplicates = false) {
        if (canonical.size() != ordered.size() || canonical.size() > MAX_MOVES)
            return std::nullopt;
        RecordMoveOrder result;
        result.size_ = ordered.size();
        if (result.size_ > SmallCapacity)
            result.large_indices_.reserve(result.size_);
        std::size_t position = 0;
        const auto append = [&](std::size_t index) {
            if (result.size_ <= SmallCapacity)
                result.small_indices_[position++] = std::uint16_t(index);
            else
                result.large_indices_.push_back(std::uint16_t(index));
        };
        // 少数手は直接比較。多数手は部分幅と同じ索引で先頭からの再走査を避ける。
        // 同一手を複数含む照合用の列だけは従来どおり出現順を区別する。
        if (!allow_duplicates && result.size_ > SmallCapacity) {
            if (!detail::map_unique_moves(canonical, ordered, append)) return std::nullopt;
            return result;
        }
        std::bitset<MAX_MOVES> used;
        for (Move move : ordered)
        {
            const auto it = std::find(canonical.begin(), canonical.end(), move);
            if (it == canonical.end())
                return std::nullopt;
            auto index = std::size_t(it - canonical.begin());
            if (allow_duplicates)
                while (index < canonical.size() && (used[index] || canonical[index] != move))
                    ++index;
            if (index == canonical.size() || used[index])
                return std::nullopt;
            used[index] = true;
            append(index);
        }
        return result;
    }

    // 未使用の番号に印がある場合は失敗し、入力レコードを変更しない。
    bool to_ordered(Record& record) const { return convert(record, true); }
    bool to_canonical(Record& record) const { return convert(record, false); }

   private:
    bool convert(Record& record, bool to_ordered) const {
        if (record.solved.has_bits_at_or_above(size_)
            || record.dag_moves.has_bits_at_or_above(size_))
            return false;
        if (record.solved == 0 && record.dag_moves == 0)
        {
            // 全bitが0の拡張領域も、通常の変換と同様に解放する。
            record.solved.reset();
            record.dag_moves.reset();
            return true;
        }
        ChildMask solved, dag;
        for (std::size_t i = 0; i < size_; ++i)
        {
            const auto index = size_ <= SmallCapacity ? small_indices_[i] : large_indices_[i];
            const auto from = to_ordered ? index : i;
            const auto to = to_ordered ? i : index;
            if (record.solved.test(from)) solved.set(to);
            if (record.dag_moves.test(from)) dag.set(to);
        }
        record.solved = std::move(solved);
        record.dag_moves = std::move(dag);
        return true;
    }
    static constexpr std::size_t SmallCapacity = 8;
    std::size_t size_ = 0;
    std::array<std::uint16_t, SmallCapacity> small_indices_{};
    std::vector<std::uint16_t> large_indices_;
};

// 全幅の固定順と、その一部である探索順の対応。
// 省略された手の印は固定順の記録から引き継ぎ、探索対象だけを更新する。
class RecordMoveSubset {
   public:
    static std::optional<RecordMoveSubset> make(const std::vector<Move>& canonical,
                                                const std::vector<Move>& selected) {
        if (canonical.size() > MAX_MOVES || selected.size() > canonical.size())
            return std::nullopt;
        RecordMoveSubset result;
        result.total_ = canonical.size();
        result.size_ = selected.size();
        if (result.size_ > SmallCapacity)
            result.large_indices_.reserve(result.size_);
        std::size_t position = 0;
        if (!detail::map_unique_moves(canonical, selected, [&](std::size_t index) {
            if (result.size_ <= SmallCapacity)
                result.small_indices_[position++] = std::uint16_t(index);
            else
                result.large_indices_.push_back(index);
        })) return std::nullopt;
        return result;
    }

    // 返すレコードの印だけを探索対象の順に変える。
    std::optional<Record> select(const Record& canonical) const {
        if (!valid_masks(canonical, total_))
            return std::nullopt;
        // 初回の展開では移し替える印がない。全て0の拡張領域も引き継がない。
        if (canonical.solved == 0 && canonical.dag_moves == 0)
            return canonical.copy_without_child_masks();
        Record result = canonical.copy_without_child_masks();
        for (std::size_t i = 0; i < size_; ++i)
        {
            if (canonical.solved.test(index(i))) result.solved.set(i);
            if (canonical.dag_moves.test(index(i))) result.dag_moves.set(i);
        }
        return result;
    }

    // 部分探索の印を固定順に戻し、対象外の印は保存前の固定順から復元する。
    std::optional<Record> merge(const Record& canonical, const Record& selected) const {
        // 対象外の印がない場合は、対象手の変換だけで復元できる。
        // 両マスクが空なら範囲外の印もないので、固定順の検査と全手走査を省く。
        const bool empty = canonical.solved == 0 && canonical.dag_moves == 0;
        if ((!empty && !valid_masks(canonical, total_)) || !valid_masks(selected, size_))
            return std::nullopt;
        // 部分応手が全手を含めば引き継ぐ印はない。順序が異なる場合も
        // 選択側に印がなければ、固定順への変換を省ける。
        const bool preserve = !empty && size_ != total_;
        if (!preserve && selected.solved == 0 && selected.dag_moves == 0)
            return selected.copy_without_child_masks();
        Record result = selected.copy_without_child_masks();
        std::bitset<MAX_MOVES> included;
        for (std::size_t i = 0; i < size_; ++i)
        {
            const auto canonical_index = index(i);
            if (preserve) included[canonical_index] = true;
            if (selected.solved.test(i)) result.solved.set(canonical_index);
            if (selected.dag_moves.test(i)) result.dag_moves.set(canonical_index);
        }
        if (!preserve) return result;
        for (std::size_t i = 0; i < total_; ++i)
            if (!included[i])
            {
                if (canonical.solved.test(i)) result.solved.set(i);
                if (canonical.dag_moves.test(i)) result.dag_moves.set(i);
            }
        return result;
    }

   private:
    static bool valid_masks(const Record& record, std::size_t size) {
        return !record.solved.has_bits_at_or_above(size) && !record.dag_moves.has_bits_at_or_above(size);
    }
    static constexpr std::size_t SmallCapacity = 64;
    std::size_t index(std::size_t i) const {
        return size_ <= SmallCapacity ? small_indices_[i] : large_indices_[i];
    }
    std::size_t total_ = 0, size_ = 0;
    std::array<std::uint16_t, SmallCapacity> small_indices_{};
    std::vector<std::size_t> large_indices_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED
