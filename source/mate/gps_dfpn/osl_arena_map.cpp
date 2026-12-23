// GPS df-pn record and path lists.
#include "../../config.h"

#if defined(USE_MATE_DFPN) || defined(YANEURAOU_MATE_ENGINE)

#include "osl_arena_map.h"
#include <tuple>

namespace YaneuraOu::Mate::GpsDfpn {

bool TwinList::push_front(const PathEncoding& path, BoundedArena* arena) {
    return paths_.emplace_front(arena, path);
}

PathRecord* PathList::try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                                   BoundedArena* arena, bool* inserted) {
    assert((attack == BLACK || attack == WHITE) && depth >= 0);
    if (inserted) *inserted = false;
    if (!records_.accepts(arena)) return nullptr;
    Entry* found = attack == BLACK ? find<BLACK>(black, loop) : find<WHITE>(black, loop);
    if (found) {
        found->second.distance = std::min(depth, found->second.distance);
        return &found->second;
    }
    if (!records_.emplace_front(arena, std::piecewise_construct, std::forward_as_tuple(black),
                                std::forward_as_tuple())) return nullptr;
    if (inserted) *inserted = true;
    records_.front().second.distance = depth;
    return &records_.front().second;
}

bool RecordList::assign(StoredRecord& target, const Record& value, BoundedArena* arena) {
    const auto* solved = value.solved.extended_words();
    const auto* dag = value.dag_moves.extended_words();
    if (solved || dag) {
        ExtraMasks* masks = nullptr;
        if (target.extended)
            for (auto& entry : extras_)
                if (entry.owner == &target) { masks = &entry.masks; break; }
        if (!masks && target.extended) { assert(false && "missing extended child masks"); return false; }
        if (!masks) {
            if (!extras_.emplace_front(arena)) return false;
            extras_.front().owner = &target;
            masks = &extras_.front().masks;
        }
        masks->has_solved = bool(solved);
        masks->has_dag = bool(dag);
        if (solved) masks->solved = *solved;
        if (dag) masks->dag = *dag;
        target.assign(value);
        target.extended = true;
    } else {
        if (target.extended) erase_extra(target);
        target.assign(value);
        target.extended = false;
    }
    return true;
}

bool RecordList::store(const Record& value, BoundedArena* arena, bool* inserted) {
    if (inserted) *inserted = false;
    if (value.proof_disproof.is_loop_detection()) return false;
    if (!records_.accepts(arena)) return false;
    for (auto& record : records_) {
        if (record.stands[BLACK] != value.stands[BLACK]) continue;
        if (record.stands[WHITE] != value.stands[WHITE]) return false;
        return assign(record, value, arena);
    }
    return insert_new(value, arena, inserted);
}

// 本家 List::store / setWorking と同じく、未登録なら再走査せず先頭に追加する。
bool RecordList::insert_new(const Record& value, BoundedArena* arena, bool* inserted) {
    if (!records_.emplace_front(arena)) return false;
    if (!assign(records_.front(), value, arena)) { records_.pop_front(); return false; }
    if (inserted) *inserted = true;
    return true;
}

bool RecordList::store_merged(const Record& value, bool parallel, std::uint32_t leaving,
                              Record* stored, BoundedArena* arena, bool* inserted) {
    if (inserted) *inserted = false;
    if (value.proof_disproof.is_loop_detection()) return false;
    if (!records_.accepts(arena)) return false;
    for (auto& previous : records_) {
        if (previous.stands[BLACK] != value.stands[BLACK]) continue;
        if (previous.stands[WHITE] != value.stands[WHITE]) return false;
        if (previous.proof_disproof.is_final()) {
            if (leaving) previous.working_threads &= ~leaving;
            if (stored) materialize_into(previous, *stored);
            return true;
        }
        // 単独使用で担当ビット・戻り値が不要なら、拡張マスクごとの一時コピーも不要。
        if (!parallel && !stored && !previous.working_threads && !value.working_threads)
            return assign(previous, value, arena);
        Record merged(value);
        merged.working_threads = previous.working_threads & ~leaving;
        if (parallel && !value.proof_disproof.is_final()) {
            merged.min_pdp = std::min(merged.min_pdp, previous.min_pdp);
            merged.pieces_candidate = max_pieces(merged.pieces_candidate, previous.pieces_candidate);
            const auto* extra = extra_for(previous);
            merged.solved.merge_bits(previous.solved, extra && extra->has_solved ? &extra->solved : nullptr);
            merged.dag_moves.merge_bits(previous.dag_moves, extra && extra->has_dag ? &extra->dag : nullptr);
            merged.false_branch |= previous.false_branch;
            merged.need_full_width = std::max(merged.need_full_width, previous.need_full_width);
        }
        if (!assign(previous, merged, arena)) return false;
        if (stored) *stored = std::move(merged);
        return true;
    }
    if (!stored && !leaving) return insert_new(value, arena, inserted);
    Record merged(value);
    merged.working_threads &= ~leaving;
    if (!insert_new(merged, arena, inserted)) return false;
    if (stored) *stored = std::move(merged);
    return true;
}

bool RecordList::set_working(Hand black, Hand white, std::uint32_t bit, bool working,
                             const Record* initial, BoundedArena* arena, bool* inserted) {
    if (inserted) *inserted = false;
    if (!records_.accepts(arena)) return false;
    for (auto& record : records_) {
        if (record.stands[BLACK] != black) continue;
        if (record.stands[WHITE] != white || bool(record.working_threads & bit) == working) return false;
        if (working) record.working_threads |= bit;
        else record.working_threads &= ~bit;
        return true;
    }
    if (!working || (initial && (initial->stands[BLACK] != black || initial->stands[WHITE] != white)))
        return false;
    Record record = initial ? *initial : Record(black, white);
    if (record.proof_disproof.is_loop_detection() || (record.working_threads & bit)) return false;
    record.working_threads |= bit;
    return insert_new(record, arena, inserted);
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
