// Conversions for position records whose child flags use a fixed move order.
#ifndef GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED
#define GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// canonical は局面だけで定まる順序、ordered は探索時の順序。
// 同一の指し手集合でない場合や重複がある場合は変換しない。
class RecordMoveOrder {
   public:
    static std::optional<RecordMoveOrder> make(const std::vector<Move>& canonical,
                                               const std::vector<Move>& ordered) {
        if (canonical.size() != ordered.size() || canonical.size() > MAX_MOVES)
            return std::nullopt;
        RecordMoveOrder result;
        std::vector<bool> used(canonical.size(), false);
        for (Move move : ordered)
        {
            const auto it = std::find(canonical.begin(), canonical.end(), move);
            if (it == canonical.end())
                return std::nullopt;
            const auto index = std::size_t(it - canonical.begin());
            if (used[index])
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

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_MOVE_ORDER_H_INCLUDED
