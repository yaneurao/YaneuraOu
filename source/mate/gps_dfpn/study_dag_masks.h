// Bounded, history-scoped DAG flags for experimental GPS ordering.
#ifndef GPS_DFPN_STUDY_DAG_MASKS_H_INCLUDED
#define GPS_DFPN_STUDY_DAG_MASKS_H_INCLUDED

#include <cstdint>

#include "bounded_board_map.h"
#include "history_record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct StudyDagContext {
    HistoryDigest digest;
    std::size_t path_size = 0;
    int remaining = 0, game_ply = 0;
    Move incoming = Move::none();
    Piece captured = PIECE_NB;
    Color attacker = BLACK;
    bool operator==(const StudyDagContext& other) const {
        return digest == other.digest && path_size == other.path_size && remaining == other.remaining
            && game_ply == other.game_ply && incoming == other.incoming && captured == other.captured
            && attacker == other.attacker;
    }
};

// 値は固定順の先頭64手だけ。64手を超える印は保存せず、古い同一キーも消す。
// 不一致・領域不足はキャッシュミスであり、詰みや不詰の根拠には使わない。
class StudyDagMasks {
    struct Slot { StudyDagContext context; std::uint64_t bits = 0; bool valid = false; };
   public:
    explicit StudyDagMasks(BoundedArena& arena) : slots_(&arena) {}
    bool store(const StudyDagContext& context, const ChildMask& mask) {
        const auto key = index(context);
        if (mask.has_extended_words()) {
            // 同じ索引の別の履歴は消さない。
            auto* old = slots_.find(key);
            if (old && old->valid && old->context == context) slots_.erase(key);
            return false;
        }
        auto* slot = slots_.get_or_create(key);
        if (!slot) return false;
        slot->context = context;
        slot->bits = mask.low_bits();
        slot->valid = true;
        return true;
    }
    bool probe(const StudyDagContext& context, ChildMask& mask) const {
        const auto* slot = slots_.find(index(context));
        if (!slot || !slot->valid || !(slot->context == context)) return false;
        mask = slot->bits;
        return true;
    }
    void clear() { slots_.clear(); }

   private:
    static HASH_KEY index(const StudyDagContext& context) {
        const auto second = (context.digest.second << 17) | (context.digest.second >> 47);
        return HASH_KEY(context.digest.first ^ second);
    }
    BoundedBoardMap<Slot> slots_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif // GPS_DFPN_STUDY_DAG_MASKS_H_INCLUDED
