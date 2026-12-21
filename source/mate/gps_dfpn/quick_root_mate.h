// Short mate probe for the GPS position solver.
#ifndef GPS_DFPN_QUICK_ROOT_MATE_H_INCLUDED
#define GPS_DFPN_QUICK_ROOT_MATE_H_INCLUDED

#include <algorithm>
#include <array>
#include <vector>
#include "short_mate.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 双玉の根で表を作る前に1・3・5手を試す。末端の一部は近接王手だけを試すため、
// 失敗は不詰を意味しない。受方は全合法応手を調べ、最長の応手をPVに残す。
class QuickRootMate {
   public:
    explicit QuickRootMate(const std::atomic<bool>& stop) : stop_(&stop) {}

    std::vector<Move> probe(Position& pos, int depth) {
        for (int limit = 1; limit <= 5 && limit <= depth && !stop_.requested(); limit += 2)
            if (search(pos, 0, limit))
                return {lines_[0].begin(), lines_[0].begin() + lengths_[0]};
        return {};
    }

   private:
    // 5手探索の4手目。王手駒を玉で取る手を優先し、なければ他の玉移動を1手試す。
    // 盤上の隣接升・自駒の有無はここで確認し、玉をどけた後の利きはlegal()で調べる。
    static Move first_king_reply(const Position& pos, Square to) {
        const Color us = pos.side_to_move();
        const Square king = pos.square<KING>(us);
        auto targets = Attacks::kingEffect(king) & ~pos.pieces(us);
        if (targets.test(to)) {
            const Move capture = make_move(king, to, us, KING);
            if (pos.legal(capture)) return capture;
            targets ^= square_bb(to);
        }
        while (targets) {
            const Move reply = make_move(king, targets.pop_lsb(), us, KING);
            if (pos.legal(reply)) return reply;
        }
        return Move::none();
    }

    bool search(Position& pos, int ply, int limit) {
        if (stop_.requested()) return false;
        if (ply + 1 == limit) {
            // 遠方王手に合駒を打ちにくい場合と、開き王手・両王手の候補が
            // ある場合は近接版の見逃しを網羅版で補う。根の1手詰めは常に網羅する。
            // 持駒や遮蔽駒は探索量を抑える目安であり、不詰の判定には使わない。
            const Color defense = ~pos.side_to_move();
            if (ply == 0 || !hand_except_pawn_exists(pos.hand_of(defense))
                || (pos.blockers_for_king(defense) & pos.pieces(~defense))) {
                const Move mate = Mate::mate_1ply_complete(pos);
                if (!mate.is_ok()) return false;
                lines_[ply][0] = mate;
            } else {
                const auto leaf = find_one_ply_mate_quick(pos, 1, stop_);
                if (leaf.status != ShortMateStatus::Found) return false;
                lines_[ply][0] = leaf.record.best_move;
            }
            lengths_[ply] = 1;
            return true;
        }
        // パスは最長5手。同じ手番に戻る最短の循環は4手。
        // 最終手は全応手なしを確認するため、既に応手のあった局面には戻れない。
        if (ply == 0) root_ = pos.key();
        const auto checks = generate_fixed_check_moves(pos);
        if (checks.overflow) return false;
        for (Move check : checks) {
            if (stop_.requested()) return false;
            pos.do_move(check, true);
            bool proven = true;
            int length = 1;
            const auto try_reply = [&](Move reply) {
                pos.do_move(reply);
                const bool ok = (ply != 2 || pos.key() != root_) && search(pos, ply + 2, limit);
                pos.undo_move(reply);
                if (ok && 2 + lengths_[ply + 2] > length) {
                    length = 2 + lengths_[ply + 2];
                    lines_[ply][1] = reply;
                    std::copy_n(lines_[ply + 2].begin(), length - 2, lines_[ply].begin() + 2);
                }
                return ok;
            };
            // この1手で逃れれば合駒などの生成も不要。詰んだ場合は残りの全応手を確認する。
            const Move first = ply == 2 ? first_king_reply(pos, check.to_sq()) : Move::none();
            if (first.is_ok()) proven = try_reply(first);
            if (proven) {
                for (Move reply : MoveList<LEGAL_ALL>(pos)) {
                    if (reply != first && !try_reply(reply)) {
                        proven = false;
                        break;
                    }
                }
            }
            pos.undo_move(check);
            if (proven && !(length == 1 && check.is_drop() && check.move_dropped_piece() == PAWN)) {
                lines_[ply][0] = check;
                lengths_[ply] = length;
                return true;
            }
        }
        return false;
    }

    StopToken stop_;
    HASH_KEY root_;
    std::array<std::array<Move, 5>, 5> lines_;
    std::array<int, 5> lengths_;
};

} // namespace YaneuraOu::Mate::GpsDfpn
#endif
