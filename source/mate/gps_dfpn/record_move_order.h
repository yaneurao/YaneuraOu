// Conversions for position records whose child flags use a fixed move order.
#ifndef GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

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
        result.canonical_indices_.reserve(ordered.size());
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
            result.canonical_indices_.push_back(index);
        }
        return result;
    }

    // 未使用の番号に印がある場合は失敗し、入力レコードを変更しない。
    bool to_ordered(Record& record) const { return convert(record, true); }
    bool to_canonical(Record& record) const { return convert(record, false); }

   private:
    bool convert(Record& record, bool to_ordered) const {
        if (record.solved == 0 && record.dag_moves == 0)
        {
            // 全bitが0の拡張領域も、通常の変換と同様に解放する。
            record.solved.reset();
            record.dag_moves.reset();
            return true;
        }
        ChildMask solved, dag;
        for (std::size_t i = 0; i < canonical_indices_.size(); ++i)
        {
            const auto from = to_ordered ? canonical_indices_[i] : i;
            const auto to = to_ordered ? i : canonical_indices_[i];
            if (record.solved.test(from)) solved.set(to);
            if (record.dag_moves.test(from)) dag.set(to);
        }
        if (solved.count() != record.solved.count() || dag.count() != record.dag_moves.count())
            return false;
        record.solved = std::move(solved);
        record.dag_moves = std::move(dag);
        return true;
    }
    std::vector<std::size_t> canonical_indices_;
};

// 全幅の固定順と、その一部である探索順の対応。
// 省略された手の印は固定順の記録から引き継ぎ、探索対象だけを更新する。
class RecordMoveSubset {
   public:
    static std::optional<RecordMoveSubset> make(const std::vector<Move>& canonical,
                                                const std::vector<Move>& selected) {
        if (canonical.size() > MAX_MOVES || selected.size() > canonical.size())
            return std::nullopt;
        for (std::size_t i = 0; i < canonical.size(); ++i)
            if (std::find(canonical.begin(), canonical.begin() + i, canonical[i]) != canonical.begin() + i)
                return std::nullopt;
        RecordMoveSubset result;
        result.total_ = canonical.size();
        result.indices_.reserve(selected.size());
        std::bitset<MAX_MOVES> used;
        for (Move move : selected)
        {
            const auto it = std::find(canonical.begin(), canonical.end(), move);
            if (it == canonical.end())
                return std::nullopt;
            const auto index = std::size_t(it - canonical.begin());
            if (used[index])
                return std::nullopt;
            used[index] = true;
            result.indices_.push_back(index);
        }
        return result;
    }

    // 返すレコードの印だけを探索対象の順に変える。
    std::optional<Record> select(const Record& canonical) const {
        if (!valid_masks(canonical, total_))
            return std::nullopt;
        Record result = canonical;
        result.solved.reset();
        result.dag_moves.reset();
        for (std::size_t i = 0; i < indices_.size(); ++i)
        {
            if (canonical.solved.test(indices_[i])) result.solved.set(i);
            if (canonical.dag_moves.test(indices_[i])) result.dag_moves.set(i);
        }
        return result;
    }

    // 部分探索の印を固定順に戻し、対象外の印は保存前の固定順から復元する。
    std::optional<Record> merge(const Record& canonical, const Record& selected) const {
        if (!valid_masks(canonical, total_) || !valid_masks(selected, indices_.size()))
            return std::nullopt;
        Record result = selected;
        result.solved.reset();
        result.dag_moves.reset();
        std::bitset<MAX_MOVES> included;
        for (std::size_t i = 0; i < indices_.size(); ++i)
        {
            included[indices_[i]] = true;
            if (selected.solved.test(i)) result.solved.set(indices_[i]);
            if (selected.dag_moves.test(i)) result.dag_moves.set(indices_[i]);
        }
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
        if (record.solved == 0 && record.dag_moves == 0)
            return true;
        std::size_t solved = 0, dag = 0;
        for (std::size_t i = 0; i < size; ++i)
        {
            solved += record.solved.test(i);
            dag += record.dag_moves.test(i);
        }
        return solved == record.solved.count() && dag == record.dag_moves.count();
    }
    std::size_t total_ = 0;
    std::vector<std::size_t> indices_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED
