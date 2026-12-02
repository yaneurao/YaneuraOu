// Based on OpenShogiLib std/osl/checkmate/dfpnRecord.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_RECORD_H_INCLUDED
#define GPS_DFPN_RECORD_H_INCLUDED

#include <array>
#include <cassert>
#include <cstdint>

#include "proof_disproof.h"
#include "child_mask.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 手駒の優越関係で結果を再利用するため、証明・反証に必要な駒を区別する。
struct RecordBase {
    enum class PiecesType : std::uint8_t { Unset, Proof, Disproof };

    ProofDisproof proof_disproof;
    // 全生成手を区別する。元実装の64bit記録では64手を超える子を独立して記録できない。
    ChildMask solved;
    ChildMask dag_moves;
    Move best_move = Move::none();
    Hand pieces = HAND_ZERO;
    mutable std::uint32_t node_count = 0;
    std::uint32_t tried_oracle = 0;
    Move last_move = Move::none();
    Hand pieces_candidate = HAND_ZERO;
    std::uint32_t min_pdp = ProofDisproof::PROOF_MAX;
    std::uint32_t working_threads = 0;
    Square last_to = SQ_NB;
    PiecesType pieces_type = PiecesType::Unset;
    // 0: 一部の応手、1: 全応手へ展開、2: 合駒の検証済み。
    std::uint8_t need_full_width = 0;
    bool false_branch = false;
    bool dag_terminal = false;
    Piece last_captured = PIECE_NB; // 直前手で取った駒。PIECE_NBは不明、NO_PIECEは非捕獲。
};

struct Record : RecordBase {
    std::array<Hand, COLOR_NB> stands{HAND_ZERO, HAND_ZERO};

    Record() = default;
    Record(Hand black, Hand white) : stands{black, white} {}

    // 別の手駒構成から結果を引き継ぐ際、局面固有の子・直前手情報は消す。
    void set_from(const RecordBase& source) {
        static_cast<RecordBase&>(*this) = source;
        node_count = 1;
        solved.reset();
        dag_moves.reset();
        last_to = SQ_NB;
        last_move = Move::none();
        last_captured = PIECE_NB;
        need_full_width = 0;
        false_branch = dag_terminal = false;
    }

    // 子の可変長の印を別領域に保存する際、その他の情報だけをコピーする。
    void set_without_extended_masks(const Record& source) {
        proof_disproof = source.proof_disproof;
        solved = source.solved.low_bits();
        dag_moves = source.dag_moves.low_bits();
        best_move = source.best_move;
        pieces = source.pieces;
        node_count = source.node_count;
        tried_oracle = source.tried_oracle;
        last_move = source.last_move;
        pieces_candidate = source.pieces_candidate;
        min_pdp = source.min_pdp;
        working_threads = source.working_threads;
        last_to = source.last_to;
        pieces_type = source.pieces_type;
        need_full_width = source.need_full_width;
        false_branch = source.false_branch;
        dag_terminal = source.dag_terminal;
        last_captured = source.last_captured;
        stands = source.stands;
    }

    void set_last_move(Move move, Piece captured) {
        last_move = move;
        last_captured = move.is_ok() ? captured : PIECE_NB;
    }

    void set_proof_pieces(Hand hand) { set_pieces(hand, PiecesType::Proof); }
    void set_disproof_pieces(Hand hand) { set_pieces(hand, PiecesType::Disproof); }
    Hand proof_pieces() const {
        assert(pieces_type == PiecesType::Proof);
        return pieces;
    }
    Hand disproof_pieces() const {
        assert(pieces_type == PiecesType::Disproof);
        return pieces;
    }

   private:
    void set_pieces(Hand hand, PiecesType type) {
        assert(pieces_type == PiecesType::Unset);
        assert((stands[BLACK] == HAND_ZERO && stands[WHITE] == HAND_ZERO)
               || hand_is_equal_or_superior(stands[BLACK], hand)
               || hand_is_equal_or_superior(stands[WHITE], hand));
        pieces = hand;
        pieces_type = type;
    }
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_RECORD_H_INCLUDED
