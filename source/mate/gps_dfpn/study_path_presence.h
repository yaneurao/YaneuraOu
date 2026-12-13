// Bounded, search-local path-presence information for GPS experiments.
#ifndef GPS_DFPN_STUDY_PATH_PRESENCE_H_INCLUDED
#define GPS_DFPN_STUDY_PATH_PRESENCE_H_INCLUDED

#include "path_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 訪問記録の有無だけを保存する研究用の表。循環判定や詰み・不詰の記録ではない。
// 盤面キーには手番を含め、攻方と駒の総数は表の寿命中一定とする。
// 登録に失敗しても既存の記録は保持する。未登録は未訪問の証明ではない。
// 単一スレッド所有。表とarenaを含むオブジェクト自体のサイズは指定容量の外。
class StudyPathPresence {
   public:
    explicit StudyPathPresence(Color attacker, std::size_t bytes) : arena_(bytes), paths_(attacker, nullptr, &arena_) {}

    bool observe(const HASH_KEY& board, Hand black) {
        LoopToDominance ignored;
        return paths_.try_allocate(board, black, 0, ignored) != nullptr;
    }
    bool contains(const HASH_KEY& board, Hand black) const { return paths_.probe(board, black) != nullptr; }
    void clear() { paths_.clear(); }
    std::size_t size() const { return paths_.size(); }
    std::size_t capacity_bytes() const { return arena_.capacity(); }
    std::size_t used_bytes() const { return arena_.used(); }

   private:
    BoundedArena arena_;
    PathTable paths_;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_STUDY_PATH_PRESENCE_H_INCLUDED
