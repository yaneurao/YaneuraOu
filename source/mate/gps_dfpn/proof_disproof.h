// Based on OpenShogiLib core/osl/checkmate/proofDisproof.h.
// Copyright (C) 2003-2014 Team GPS. See OSL-LICENSE.txt in this directory.
#ifndef GPS_DFPN_PROOF_DISPROOF_H_INCLUDED
#define GPS_DFPN_PROOF_DISPROOF_H_INCLUDED

#include <cassert>
#include <cstdint>

#include "../../types.h"

namespace YaneuraOu::Mate::GpsDfpn {

// 証明数と反証数。0の側が確定結果を表し、もう一方に結果の種類を保存する。
class ProofDisproof {
   public:
    static constexpr std::uint32_t PROOF_MAX = 0xffffffffu / 16;
    static constexpr std::uint32_t DISPROOF_MAX = 0xffffffffu / 16;
    static constexpr std::uint32_t NO_ESCAPE_DISPROOF = DISPROOF_MAX - 1;
    static constexpr std::uint32_t CHECK_MATE_DISPROOF = DISPROOF_MAX - 2;
    static constexpr std::uint32_t NO_CHECK_MATE_PROOF = PROOF_MAX - 1;
    static constexpr std::uint32_t PAWN_CHECK_MATE_PROOF = PROOF_MAX - 2;
    static constexpr std::uint32_t LOOP_DETECTION_PROOF = PROOF_MAX - 3;
    static constexpr std::uint32_t ATTACK_BACK_PROOF = PROOF_MAX - 4;
    static constexpr std::uint32_t DISPROOF_LIMIT = DISPROOF_MAX - 3;
    static constexpr std::uint32_t PROOF_LIMIT = PROOF_MAX - 5;

    ProofDisproof() : packed(compose(1, 1)) {}
    ProofDisproof(std::uint32_t proof, std::uint32_t disproof) :
        packed(compose(proof, disproof)) {
        assert(proof < PROOF_MAX && disproof < DISPROOF_MAX);
        assert(proof || disproof);
        assert((proof == 0) != (disproof < DISPROOF_LIMIT));
        assert((disproof == 0) != (proof < PROOF_LIMIT));
    }

    static ProofDisproof no_escape() { return {0, NO_ESCAPE_DISPROOF}; }
    static ProofDisproof checkmate() { return {0, CHECK_MATE_DISPROOF}; }
    static ProofDisproof no_checkmate() { return {NO_CHECK_MATE_PROOF, 0}; }
    static ProofDisproof pawn_checkmate() { return {PAWN_CHECK_MATE_PROOF, 0}; }
    static ProofDisproof loop_detection() { return {LOOP_DETECTION_PROOF, 0}; }
    static ProofDisproof attack_back() { return {ATTACK_BACK_PROOF, 0}; }
    static ProofDisproof unknown() { return {1, 1}; }
    // 攻方・受方の双方に不都合な仮想値。通常の範囲検査は行わない。
    static ProofDisproof bottom() { return from_raw(compose(PROOF_MAX, DISPROOF_MAX)); }
    static ProofDisproof from_raw(std::uint64_t value) { return ProofDisproof(value); }

    std::uint32_t proof() const { return static_cast<std::uint32_t>(packed >> 32); }
    std::uint32_t disproof() const { return static_cast<std::uint32_t>(packed); }
    std::uint64_t raw() const { return packed; }
    bool is_checkmate_success() const { return proof() == 0; }
    bool is_checkmate_fail() const { return disproof() == 0; }
    bool is_final() const { return is_checkmate_success() || is_checkmate_fail(); }
    bool is_unknown() const { return !is_final(); }
    bool is_loop_detection() const { return *this == loop_detection(); }

    // 直前の指し手が歩打ちで逃げ手がなければ、打歩詰めとして扱う。
    bool is_pawn_drop_foul(Move move) const {
        return *this == no_escape() && move.is_ok() && move.is_drop()
            && move.move_dropped_piece() == PAWN;
    }

    bool better_for_attack(const ProofDisproof& other) const {
        return proof() != other.proof() ? proof() < other.proof() : disproof() > other.disproof();
    }
    bool better_for_defense(const ProofDisproof& other) const {
        return disproof() != other.disproof() ? disproof() < other.disproof() : proof() > other.proof();
    }
    friend bool operator==(ProofDisproof lhs, ProofDisproof rhs) { return lhs.packed == rhs.packed; }
    friend bool operator!=(ProofDisproof lhs, ProofDisproof rhs) { return !(lhs == rhs); }
    friend bool operator<(ProofDisproof lhs, ProofDisproof rhs) { return lhs.packed < rhs.packed; }

   private:
    explicit ProofDisproof(std::uint64_t value) : packed(value) {}
    static constexpr std::uint64_t compose(std::uint32_t proof, std::uint32_t disproof) {
        return (std::uint64_t(proof) << 32) | disproof;
    }
    std::uint64_t packed;
};

} // namespace YaneuraOu::Mate::GpsDfpn

#endif // GPS_DFPN_PROOF_DISPROOF_H_INCLUDED
