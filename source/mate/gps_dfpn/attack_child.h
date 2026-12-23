// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, Dfpn::attack child probing.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_ATTACK_CHILD_H_INCLUDED
#define GPS_DFPN_ATTACK_CHILD_H_INCLUDED

#include <cassert>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "child_key_probe.h"
#include "frontier_estimate.h"
#include "king_liberty.h"
#include "liberty_estimate.h"
#include "node_result.h"
#include "path_table.h"
#include "proof_cost.h"
#include "record_table.h"

namespace YaneuraOu::Mate::GpsDfpn {

struct AttackChild {
    AttackChild() = default;
    AttackChild(Record r, const PathRecord* p, std::uint8_t cost, bool foul, unsigned workers = 0,
                std::optional<ProofDisproof> prior = std::nullopt,
                std::optional<ChildPositionKey> key = std::nullopt) :
        record(std::move(r)), path(p), proof_cost(cost), pawn_foul(foul), working(workers),
        before_loop(prior), child_key(key) {}

    // optional の格納先で局面表を照会し、戻り値で record を直接初期化する。
    template<typename Records>
    AttackChild(const Position& pos, const PredecessorKey& key, const Records& records, bool& dominance_hit) :
        record(probe_child_record(pos, key, records, dominance_hit)) {}

    template<typename Records>
    AttackChild(const Position& pos, const Records& records) : record(records.probe(pos)) {}

    Record record;
    // PathTableの回収・クリアにより参照は無効になり得る。
    const PathRecord* path = nullptr;
    // 本家のproof_costは1バイト。現在の駒コストは0〜4。
    std::uint8_t proof_cost = 0;
    bool pawn_foul = false;
    unsigned working = 0;
    // 展開時に循環値へ置換する前の値。合流元の追跡は本家と同じくこちらで判定する。
    std::optional<ProofDisproof> before_loop = std::nullopt;
    std::optional<ChildPositionKey> child_key = std::nullopt;
};

// 親局面に戻ってから、GPSの子の初期値と打歩詰め変換を適用する。
FORCE_INLINE bool initialize_attack_child(Position& pos, Move move, AttackChild& child,
                                    std::optional<std::uint8_t>* liberty_mask_cache = nullptr,
                                    EffectCountCache* effect_cache = nullptr,
                                    bool skip_resolved_path = false, bool native_order = false) {
    if (child.record.proof_disproof == ProofDisproof::unknown())
    {
        if (liberty_mask_cache && !*liberty_mask_cache)
            *liberty_mask_cache = king_liberty_mask(pos, pos.side_to_move(), true, effect_cache);
        const auto mask = liberty_mask_cache ? **liberty_mask_cache : king_liberty_mask(pos, pos.side_to_move(), true, effect_cache);
        // 合法な移動王手で、着手先に攻方の利きが１枚しかないときだけ
        // 呼ばれる。その１枚は必ず移動元なので、直接利く駒の再取得は不要。
        // 初期値補正には必ず両側の利きが必要なので、自由度の推定にも渡す。
        const auto support = check_support(pos, move, effect_cache);
        const auto liberty = liberty_proof_estimate_impl(pos, move, mask, [&] {
            const Color attack = pos.side_to_move();
#if defined(GPS_PACKED_EFFECT_STUDY) && !defined(GPS_PACKED_EFFECT_VERIFY)
            if (pos.gps_effect_valid()) return pos.gps_additional_attack(move.to_sq(), attack);
#endif
            ASSERT_LV5(pos.attackers_to(attack, move.to_sq()) == square_bb(move.from_sq()));
#if defined(GPS_PACKED_EFFECT_VERIFY)
            return has_additional_attack_from(pos, move.to_sq(), attack, square_bb(move.from_sq()));
#else
            return has_slider_behind(pos, move.to_sq(), attack, move.from_sq());
#endif
        }, [&](Color side) { return side == pos.side_to_move() ? support.attack : support.defense; });
        if (!liberty) return false;
        child.record.proof_disproof = attack_frontier_estimate(pos, move, *liberty, support, &child.proof_cost, native_order);
        // 初期値は証明数・反証数ともに正なので、NoEscape にはならない。
        child.pawn_foul = false;
        return true;
    }
    if (!skip_resolved_path || !child.record.proof_disproof.is_final())
        child.proof_cost = attack_proof_cost(pos, move, effect_cache);
    child.pawn_foul = child.record.proof_disproof.is_pawn_drop_foul(move);
    if (child.pawn_foul)
        child.record.proof_disproof = ProofDisproof::pawn_checkmate();
    return true;
}

// 合法な王手を一時的に進め、子の局面・手順表を参照して元に戻す。
// 両表の攻方は現在の手番に一致し、駒の総数は同じ探索であること。
// 未探索の値(1,1)だけ自由度から初期化する。打歩詰めの変換は子の
// ローカルな結果に適用し、局面表に保存されたNoEscapeを変更しない。
// liberty_mask_cacheは同じ親局面の子に限って共有できる。
// skip_resolved_pathは確定した子を直ちに処理する呼び出し元だけが指定する。
// その場合、確定した子の未使用のpathとproof_costはそれぞれnullptrと0にする。
template<typename Records>
inline std::optional<AttackChild> probe_attack_child(Position& pos, Move move,
                                                      const Records& records,
                                                      const PathTable& paths,
                                                      std::optional<std::uint8_t>* liberty_mask_cache = nullptr,
                                                      bool skip_resolved_path = false,
                                                      EffectCountCache* effect_cache = nullptr,
                                                      bool native_order = false) {
    assert(move.is_ok() && move.moved_after_piece() != NO_PIECE);
    assert(pos.legal(move) && pos.gives_check(move));
    const Color attack = pos.side_to_move();
    // 戻り値の領域に子を作り、初期値の計算後に記録全体を移し直さない。
    std::optional<AttackChild> result;
    PathTable::BucketHead first = nullptr;
    if (pos.square<KING>(~attack) == SQ_NB)
        return result;

    if constexpr (supports_child_key_probe<Records>)
        if (auto key = child_key_without_move(pos, move))
        {
            // 局面表の照会中に経路表のバケット先頭を先読みする。
            first = paths.prefetch_bucket_head(key->board);
            bool dominance_hit;
            auto& child = result.emplace(pos, *key, records, dominance_hit);
            if (child.record.best_move != Move::none())
            {
                ASSERT_LV5(pos.gives_check(move));
#if defined(GPS_LAZY_PROBE_STUDY)
                // 保存手の合法性検証は通常の盤面情報で行う。検証後は親へ戻るため、
                // この一時着手中のGPS利き表の更新は不要。
                const bool suspended = pos.gps_begin_probe();
#endif
                pos.do_move(move, true);
                records.validate_probe(pos, child.record, dominance_hit);
                pos.undo_move(move);
#if defined(GPS_LAZY_PROBE_STUDY)
                if (suspended) pos.gps_end_probe();
#endif
            }
            child.child_key.emplace(move, *key);
        }

    if (!result)
    {
        ASSERT_LV5(pos.gives_check(move));
        pos.do_move(move, true);
        first = paths.prefetch_bucket_head(pos.board_key());
        auto& child = result.emplace(pos, records);
        child.child_key.emplace(move, PredecessorKey{pos.board_key(),
          {pos.hand_of(BLACK), pos.hand_of(WHITE)}, pos.side_to_move()});
        pos.undo_move(move);
    }

    auto& child = *result;
    if constexpr (!std::is_same_v<Records, RecordTable>)
        child.working = child.record.working_thread_count();
    if (!initialize_attack_child(pos, move, child, liberty_mask_cache, effect_cache, skip_resolved_path, native_order))
        result.reset();
    else if (!skip_resolved_path || !child.record.proof_disproof.is_final()) {
        child.path = paths.probe_from(first, child.child_key->board, child.child_key->stands[BLACK]);
    }
    return result;
}

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_ATTACK_CHILD_H_INCLUDED
