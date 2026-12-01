// Based on OpenShogiLib std/osl/checkmate/dfpn.cc, DfpnTable::List.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_RECORD_LIST_H_INCLUDED
#define GPS_DFPN_RECORD_LIST_H_INCLUDED

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <forward_list>
#include <limits>

#include "record.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 一つの盤面・手番・攻方について、異なる手駒構成の記録を保持する。
// 元実装と同様に、記録は駒の総数が同じ探索の間だけ共有する。
// 異なる初期局面で駒の総数が変わるときは、所有者が表をクリアする。
// 並列利用時の同期は所有者が行う。
class RecordList {
   public:
    // 同じ盤面と駒総数なら、先手の手駒が一致すると後手の手駒も一致する。
    // 循環は手順依存なので、この局面表には保存しない。
    bool store(const Record& value) {
        if (value.proof_disproof.is_loop_detection())
            return false;
        for (auto& record : records)
            if (record.stands[BLACK] == value.stands[BLACK])
            {
                assert(record.stands[WHITE] == value.stands[WHITE]);
                record = value;
                return true;
            }
        records.push_front(value);
        ++size_;
        return true;
    }

    Record probe(Color attack, Hand black, Hand white) const {
        assert(attack == BLACK || attack == WHITE);
        Record result(black, white);
        if (records.empty())
            return result;
        const Hand attack_stand = attack == BLACK ? black : white;
        const Hand defense_stand = attack == BLACK ? white : black;
        std::uint32_t proof_hint = 1, disproof_hint = 1;

        for (const auto& record : records)
        {
            if (record.stands[BLACK] == black)
            {
                assert(record.stands[WHITE] == white);
                result = record;
                if (result.proof_disproof.is_final())
                    break;
                continue;
            }
            if (record.proof_disproof.is_checkmate_success())
            {
                if (hand_is_equal_or_superior(attack_stand, record.proof_pieces()))
                {
                    result.set_from(record);
                    break;
                }
            }
            else if (record.proof_disproof.is_checkmate_fail())
            {
                if (hand_is_equal_or_superior(defense_stand, record.disproof_pieces()))
                {
                    result.set_from(record);
                    break;
                }
            }
            else if (hand_is_equal_or_superior(record.stands[attack], attack_stand))
                proof_hint = std::max(proof_hint, record.proof_disproof.proof());
            else if (hand_is_equal_or_superior(attack_stand, record.stands[attack]))
                disproof_hint = std::max(disproof_hint, record.proof_disproof.disproof());
        }

        if (result.proof_disproof == ProofDisproof::unknown())
        {
            // OSLのINITIAL_DOMINANCEと同じ上限。
            result.proof_disproof = ProofDisproof(std::min(proof_hint, 35u),
                                                  std::min(disproof_hint, 110u));
            ++result.node_count;
        }
        return result;
    }

    // 同じ盤面の詰み証明から、必要な攻方の手駒を満たす候補を探す。
    // 元実装と同じく直前手が一致する候補を優先し、無ければ最後の候補を使う。
    // 返した候補を異なる局面で使うには、別途手順の検証が必要。
    Record find_proof_oracle(Color attack, Hand black, Hand white, Move last_move) const {
        assert(attack == BLACK || attack == WHITE);
        Record result(black, white);
        const Hand attack_stand = attack == BLACK ? black : white;
        for (const auto& record : records)
        {
            if (!record.proof_disproof.is_checkmate_success()
                || record.pieces_type != RecordBase::PiecesType::Proof
                || !hand_is_equal_or_superior(attack_stand, record.proof_pieces()))
                continue;
            result.set_from(record);
            if (record.node_count < std::numeric_limits<std::uint32_t>::max())
                ++record.node_count;
            if (record.last_move == last_move)
                break;
        }
        return result;
    }

    std::size_t size() const { return size_; }

    // 優越関係の判定を含めず、同じ先手の手駒の記録があるか確認する。
    bool contains(Hand black) const {
        return std::any_of(records.begin(), records.end(),
                           [black](const Record& record) { return record.stands[BLACK] == black; });
    }

    // OSLのestimateNodeCount: 指定手駒の件数、または同一盤面内の最大値。
    std::size_t estimate_node_count(Hand black, bool dominance_max) const {
        std::size_t exact = 0, maximum = 0;
        for (const auto& record : records)
        {
            maximum = std::max(maximum, std::size_t(record.node_count));
            if (record.stands[BLACK] == black)
                exact = record.node_count;
        }
        return dominance_max ? maximum : exact;
    }

    // 確定済み、または他スレッドが探索中の記録は残す。
    std::size_t collect(std::size_t threshold) {
        const auto before = size_;
        auto prev = records.before_begin();
        for (auto it = records.begin(); it != records.end();)
            if (!it->proof_disproof.is_final() && it->working_threads == 0
                && it->node_count < threshold)
            {
                it = records.erase_after(prev);
                --size_;
            }
            else
            {
                prev = it;
                ++it;
            }
        return before - size_;
    }

   private:
    std::forward_list<Record> records;
    std::size_t size_ = 0;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_LIST_H_INCLUDED
