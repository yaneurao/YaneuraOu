// Experimental fixed-witness proof graph verifier; opt-in research solver only.
#ifndef GPS_DFPN_FIXED_PROOF_DAG_STUDY_H_INCLUDED
#define GPS_DFPN_FIXED_PROOF_DAG_STUDY_H_INCLUDED

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "bounded_board_map.h"
#include "check_moves.h"
#include "proof_line.h"

namespace YaneuraOu::Mate::GpsDfpn {

enum class FixedDagStatus { Complete, MissingProof, Cycle, PlyLimit, NodeLimit, TableLimit, Stopped, InvalidMove, HistoryUnsupported };
struct FixedDagResult {
    FixedDagStatus status = FixedDagStatus::MissingProof;
    std::vector<Move> moves;
    std::uint64_t nodes = 0;
    std::uint64_t reused = 0;
};

struct FixedDagKey {
    HASH_KEY board;
    Hand black, white;
    bool operator==(const FixedDagKey& b) const { return board == b.board && black == b.black && white == b.white; }
};
struct FixedDagHash {
    std::size_t operator()(const FixedDagKey& k) const {
        std::size_t h = std::hash<HASH_KEY>{}(k.board);
        h ^= std::size_t(k.black) * std::size_t(0x9e3779b1U);
        h ^= std::size_t(k.white) * std::size_t(0x85ebca77U);
        return h;
    }
};
struct FixedDagEntry {
    enum class State : std::uint8_t { New, Active, Done } state = State::New;
    Move move = Move::none();
    int depth = 0;
};

// 研究用: 表の王手を局面ごとに固定し、受方の全合法応手を検証する。
// 全応手が詰むことを局面表の値から推定しない。途中で失敗すれば未完成。
// オラクルや短手数の代替探索は行わない。メモリは呼び出し元のarenaから確保。
// 同一インスタンスの同時呼び出しには対応しない。
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
// 診断用。途中の出力は部分証明であり、Completeの場合だけ証明として扱う。
struct FixedDagSink {
    void (*visit)(void*, const Position&, const FixedDagEntry&) = nullptr;
    void* context = nullptr;
};
#endif

// TryAlternatesは研究用。既定では記録手だけを検証する。
template<typename Records, bool TryAlternates = false>
class FixedProofDagStudy {
    using Map = BoundedBoardMap<FixedDagEntry, FixedDagKey, FixedDagHash>;
  public:
    // ExclusiveArena は検証中に他用途の確保がない専用領域でのみ指定する。
    template<bool ExclusiveArena = false>
    FixedDagResult run(Position& pos, const Records& records, const Record& root, int max_plies,
                       std::uint64_t node_limit, BoundedArena& arena, const std::atomic<bool>* stop = nullptr,
                       NodeProgress progress = {}
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
                       , FixedDagSink sink = {}
#endif
                       ) {
        FixedDagResult result;
        if (!root.proof_disproof.is_checkmate_success()) return result;
        if (pos.rep_window() != 0) { result.status = FixedDagStatus::HistoryUnsupported; return result; }
        if (max_plies < 0) { result.status = FixedDagStatus::PlyLimit; return result; }
#if defined(GPS_LAZY_PROBE_STUDY)
        // グラフ検証と手順再生は通常の盤面を使う。全着手を戻してから
        // 利き表を再開し、呼び出し元がすでに保留中ならその状態を維持する。
        struct SuspendEffect {
            Position& pos;
            bool suspended;
            explicit SuspendEffect(Position& p) : pos(p), suspended(p.gps_begin_probe()) {}
            ~SuspendEffect() { if (suspended) pos.gps_end_probe(); }
        } suspend_effect(pos);
#endif
        const bool discard = ExclusiveArena && arena.used() == 0 && arena.can_discard_all();
        Map map(&arena);
        map_ = &map; records_ = &records; stop_ = stop; progress_ = progress; attack_ = pos.side_to_move();
        max_plies_ = max_plies; limit_ = node_limit ? node_limit : std::numeric_limits<std::uint64_t>::max();
        nodes_ = reused_ = 0;
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
        sink_ = sink;
#endif
        int root_depth;
        result.status = walk(pos, root.best_move, 0, root_depth);
        if (result.status == FixedDagStatus::Complete) {
            // 再生時も停止を受け、着手済みの手は必ず元に戻す。
            while (true) {
                if (stop_ && stop_->load(std::memory_order_relaxed)) {
                    result.status = FixedDagStatus::Stopped;
                    break;
                }
                const auto* entry = map_->find(key(pos));
                if (!entry || entry->state != FixedDagEntry::State::Done) {
                    result.status = FixedDagStatus::MissingProof;
                    break;
                }
                if (!entry->depth) break;
                const Move move = entry->move;
                if (!move.is_ok() || !pos.pseudo_legal(move, true) || !pos.legal(move)) {
                    result.status = FixedDagStatus::InvalidMove;
                    break;
                }
                pos.do_move(move);
                result.moves.push_back(move);
            }
            for (auto i = result.moves.rbegin(); i != result.moves.rend(); ++i) pos.undo_move(*i);
            if (result.status != FixedDagStatus::Complete) result.moves.clear();
        }
        result.nodes = nodes_; result.reused = reused_;
        map_ = nullptr;
        if (discard) {
            // 手順は result にコピー済み。成功時も中断時も個々の局面をたどらず返却する。
            static_assert(std::is_trivially_destructible_v<typename Map::Node>);
            map.abandon_for_arena_discard();
            arena.discard_all();
        }
        return result;
    }
  private:
    static FixedDagKey key(const Position& pos) { return {pos.board_key(), pos.hand_of(BLACK), pos.hand_of(WHITE)}; }
    // Complete の場合だけ検証済みの深さを返し、親で子局面を再照会しない。
    FixedDagStatus walk(Position& pos, Move move, int ply, int& verified_depth) {
        if (stop_ && stop_->load(std::memory_order_relaxed)) return FixedDagStatus::Stopped;
        if (nodes_ >= limit_) return FixedDagStatus::NodeLimit;
        ++nodes_;
        progress_.publish(nodes_);
        if (pos.square<KING>(~attack_) == SQ_NB) return FixedDagStatus::InvalidMove;
        const bool attacking = pos.side_to_move() == attack_;
        if (!attacking && !pos.checkers()) return FixedDagStatus::InvalidMove;
        const auto k = key(pos);
        auto* entry = map_->get_or_create(k);
        if (!entry) return FixedDagStatus::TableLimit;
        if (entry->state == FixedDagEntry::State::Active) return FixedDagStatus::Cycle;
        if (entry->state == FixedDagEntry::State::Done) {
            // 攻方の手を局面ごとに固定し、全応手の完了後にのみDoneとする。
            // 表は途中で追い出さないので、Doneの子孫が現在のActive祖先なら、
            // その祖先は先にDoneになっており、現在Activeにはなり得ない。
            if (entry->depth > max_plies_ - ply || std::size_t(entry->depth) > pos.remaining_state_capacity())
                return FixedDagStatus::PlyLimit;
            ++reused_;
            verified_depth = entry->depth;
            return FixedDagStatus::Complete;
        }
        entry->state = FixedDagEntry::State::Active;
        // 別手を試す場合、失敗した枝の探索中ノードだけを戻す。
        // 完成済みノードとその選択手は変更・追い出ししない。
        struct ActiveGuard {
            Map* map;
            FixedDagKey key;
            FixedDagEntry* entry;
            ~ActiveGuard() {
                if constexpr (TryAlternates)
                    if (entry->state != FixedDagEntry::State::Done) map->erase(key);
            }
        } guard{map_, k, entry};
        if (!attacking) {
            const MoveList<LEGAL_ALL> escapes(pos);
            if (escapes.size() == 0) {
                verified_depth = entry->depth = 0; entry->state = FixedDagEntry::State::Done;
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
                if (sink_.visit) sink_.visit(sink_.context, pos, *entry);
#endif
                return FixedDagStatus::Complete;
            }
            if (ply >= max_plies_ || !pos.remaining_state_capacity()) return FixedDagStatus::PlyLimit;
            int longest = -1;
            Move best = Move::none();
            for (Move move : escapes) {
                pos.do_move(move);
                int depth;
                const auto status = walk(pos, Move::none(), ply + 1, depth);
                pos.undo_move(move);
                if (status != FixedDagStatus::Complete) return status;
                if (depth > longest) { longest = depth; best = move; }
            }
            verified_depth = entry->depth = longest + 1; entry->move = best; entry->state = FixedDagEntry::State::Done;
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
            if (sink_.visit) sink_.visit(sink_.context, pos, *entry);
#endif
            return FixedDagStatus::Complete;
        }
        if (ply >= max_plies_ || !pos.remaining_state_capacity()) return FixedDagStatus::PlyLimit;
        // 根の証明手は呼び出し元から受け取る。合流・循環・上限を判定した後に
        // 初めて展開する攻方局面だけで共有表を引く。受方には記録手が不要。
        if (ply != 0) {
            const auto record = records_->probe(k.board, k.black, k.white);
            if (stop_ && stop_->load(std::memory_order_relaxed)) return FixedDagStatus::Stopped;
            if (record.proof_disproof.is_checkmate_success()) move = record.best_move;
        }
        if (!well_formed_oracle_move(move)
            || type_of(pos.piece_on(move.to_sq())) == KING || !pos.pseudo_legal(move, true)
            || !pos.legal(move) || !pos.gives_check(move)) {
#if (defined(YANEURAOU_MATE_ENGINE) || defined(GPS_DFPN_RESEARCH_OPTIONS)) && defined(USE_MATE_1PLY) && !defined(LONG_EFFECT_LIBRARY)
            // 固定深さ探索では、応手後の１手詰めが表に残らないことがある。
            // 片玉なら候補を取り直し、記録手と同じく下の attempt で全応手を検証する。
            if constexpr (TryAlternates) {
                move = single_king_quick_candidate(pos);
                if (!move.is_ok() || !pos.legal(move)) return FixedDagStatus::MissingProof;
            } else
#endif
                return FixedDagStatus::MissingProof;
        }
        const auto attempt = [&](Move candidate, int& depth) {
            pos.do_move(candidate);
            const auto status = walk(pos, Move::none(), ply + 1, depth);
            pos.undo_move(candidate);
            return status;
        };
        int depth = -1;
        auto status = attempt(move, depth);
        if constexpr (TryAlternates) {
            if (status == FixedDagStatus::Cycle || status == FixedDagStatus::MissingProof
                || status == FixedDagStatus::PlyLimit || status == FixedDagStatus::InvalidMove) {
                const auto first_status = status;
                const Move first = move;
                for (Move candidate : generate_check_moves(pos).moves) {
                    if (candidate == first) continue;
                    status = attempt(candidate, depth);
                    if (status == FixedDagStatus::Complete) {
                        move = candidate;
                        break;
                    }
                    if (status == FixedDagStatus::Stopped || status == FixedDagStatus::NodeLimit
                        || status == FixedDagStatus::TableLimit) return status;
                }
                if (status != FixedDagStatus::Complete) return first_status;
            }
        }
        if (status != FixedDagStatus::Complete) return status;
        verified_depth = entry->depth = depth + 1; entry->move = move; entry->state = FixedDagEntry::State::Done;
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
        if (sink_.visit) sink_.visit(sink_.context, pos, *entry);
#endif
        return FixedDagStatus::Complete;
    }
#if defined(GPS_DFPN_GRAPH_EXPORT_STUDY)
    FixedDagSink sink_{};
#endif
    const Records* records_ = nullptr;
    Map* map_ = nullptr;
    const std::atomic<bool>* stop_ = nullptr;
    NodeProgress progress_;
    Color attack_ = BLACK;
    int max_plies_ = 0;
    std::uint64_t limit_ = 0, nodes_ = 0, reused_ = 0;
};
}
#endif
