// GPS df-pn record and path lists.
#include "../../config.h"

#if defined(USE_MATE_DFPN) || defined(YANEURAOU_MATE_ENGINE)

#include "osl_arena_map.h"
#include <tuple>

namespace YaneuraOu::Mate::GpsDfpn {

bool TwinList::push_front(const PathEncoding& path, BoundedArena* arena) {
    if (!paths_.accepts(arena)) return false;
    if ((paths_.empty() || paths_.front().count == paths_.front().values.size())
        && !paths_.emplace_front(arena)) return false;
    auto& chunk = paths_.front();
    chunk.values[chunk.count++] = path.value();
    return true;
}

PathRecord* PathList::try_allocate(Color attack, Hand black, int depth, LoopToDominance& loop,
                                   BoundedArena* arena, bool* inserted) {
    assert((attack == BLACK || attack == WHITE) && depth >= 0);
    if (inserted) *inserted = false;
    if (empty()) records_.bind_empty(arena);
    else if (records_.arena() != arena) return nullptr;
    if (arena && empty()) {
        loop = LoopToDominance::None;
        auto& entry = first_.emplace();
        entry.first = black;
        entry.second.distance = depth;
        if (inserted) *inserted = true;
        return &entry.second;
    }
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
    if (!empty() && records_.arena() != arena) return false;
    for (auto& record : *this) {
        if (record.stands[BLACK] != value.stands[BLACK]) continue;
        if (record.stands[WHITE] != value.stands[WHITE]) return false;
        return assign(record, value, arena);
    }
    return insert_new(value, arena, inserted);
}

// 本家 List::store / setWorking と同じく、未登録なら再走査せず先頭に追加する。
bool RecordList::insert_new(const Record& value, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch) {
    if (empty()) records_.bind_empty(arena);
    // 固定表では最古の記録を盤面索引に置き、追加記録は先頭に挿入する。
    if (arena && empty()) {
        if (!assign(first_.emplace(), value, arena)) { first_.reset(); return false; }
        if (inserted) *inserted = true;
        return true;
    }
    if (!records_.emplace_batch(arena, batch)) return false;
    if (!assign(records_.front(), value, arena)) { records_.pop_front(); return false; }
    if (inserted) *inserted = true;
    return true;
}

bool RecordList::store_merged(const Record& value, bool parallel, std::uint32_t leaving,
                              Record* stored, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch) {
    if (inserted) *inserted = false;
    if (value.proof_disproof.is_loop_detection()) return false;
    if (!empty() && records_.arena() != arena) return false;
    for (auto& previous : *this) {
        if (previous.stands[BLACK] != value.stands[BLACK]) continue;
        if (previous.stands[WHITE] != value.stands[WHITE]) return false;
        if (previous.proof_disproof.is_final()) {
            if (leaving) previous.working_threads &= ~leaving;
            if (stored) materialize_into(previous, *stored);
            return true;
        }
        // 子の情報を統合しない場合、WorkingGuardの入出力は担当ビットだけ
        // 変わる。拡張マスクの複製を避け、保存成功後にだけ担当を解除する。
        const bool combine = parallel && !value.proof_disproof.is_final();
        if (!combine && (!stored || stored == &value)) {
            const auto workers = previous.working_threads & ~leaving;
            if (!assign(previous, value, arena)) return false;
            previous.working_threads = workers;
            if (stored) stored->working_threads = workers;
            return true;
        }
        auto merge = [&](Record& merged) {
            merged.working_threads = previous.working_threads & ~leaving;
            if (combine) {
                merged.min_pdp = std::min(merged.min_pdp, previous.min_pdp);
                merged.pieces_candidate = max_pieces(merged.pieces_candidate, previous.pieces_candidate);
                const auto* extra = extra_for(previous);
                merged.solved.merge_bits(previous.solved, extra && extra->has_solved ? &extra->solved : nullptr);
                merged.dag_moves.merge_bits(previous.dag_moves, extra && extra->has_dag ? &extra->dag : nullptr);
                merged.false_branch |= previous.false_branch;
                merged.need_full_width = std::max(merged.need_full_width, previous.need_full_width);
            }
        };
        // WorkingGuardは入力と戻り先に同じ記録を渡す。追加確保がない場合は
        // 直接統合できる。第64子以降は確保失敗時の再試行に元の値を残す。
        if (stored == &value && !previous.extended && !((previous.solved | previous.dag_moves) >> 63)
            && !value.solved.has_extended_words() && !value.dag_moves.has_extended_words()) {
            merge(*stored);
            previous.assign(*stored);
            return true;
        }
        Record merged(value);
        merge(merged);
        if (!assign(previous, merged, arena)) return false;
        if (stored) *stored = std::move(merged);
        return true;
    }
    // 担当はロック中の表だけが管理する。新規挿入では照会時の担当を
    // 引き継がない。保存先が入力と同じ場合も、挿入成功後にだけ更新する。
    if (!insert_new(value, arena, inserted, batch)) return false;
    (*begin()).working_threads = 0;
    if (stored) {
        if (stored != &value) *stored = value;
        stored->working_threads = 0;
    }
    return true;
}

bool RecordList::set_working(Hand black, Hand white, std::uint32_t bit, bool working,
                             const Record* initial, BoundedArena* arena, bool* inserted, detail::RecordBatch* batch) {
    if (inserted) *inserted = false;
    if (!empty() && records_.arena() != arena) return false;
    for (auto& record : *this) {
        if (record.stands[BLACK] != black) continue;
        if (record.stands[WHITE] != white || bool(record.working_threads & bit) == working) return false;
        if (working) record.working_threads |= bit;
        else record.working_threads &= ~bit;
        return true;
    }
    if (!working) return false;
    if (!initial) {
        Record record(black, white);
        record.working_threads = bit;
        return insert_new(record, arena, inserted, batch);
    }
    if (initial->stands[BLACK] != black || initial->stands[WHITE] != white
        || initial->proof_disproof.is_loop_detection() || (initial->working_threads & bit))
        return false;
    // 拡張マスクを一時 Record に複製せず、表に直接格納してから担当ビットを立てる。
    if (!insert_new(*initial, arena, inserted, batch)) return false;
    // GCで照会時の記録が消えた場合、initialの担当はすでに離れている。
    // 新規記録に古い担当を復活させると以後GCが回収できない。
    (*begin()).working_threads = bit;
    return true;
}

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
