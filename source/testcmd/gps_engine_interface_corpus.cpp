// Direct GPS solver reference for the USI corpus comparison tool.
#include "../attacks.h"
#include "../bitboard.h"
#include "../mate/gps_dfpn/engine_solver.h"
#include "../mate/gps_dfpn/history_bounded_proof.h"
#include "../mate/gps_dfpn/history_guided_proof.h"
#include "../mate/gps_dfpn/history_solver.h"
#include "../mate/gps_dfpn/history_dfpn_prototype.h"
#include "../mate/gps_dfpn/history_gps_search.h"
#include "../mate/gps_dfpn/history_dfpn_iterative.h"
#include "../mate/gps_dfpn/history_dfpn_paired.h"
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
#include "../mate/gps_dfpn/history_dfpn_paired_flat.h"
#endif
#include "../mate/gps_dfpn/bounded_certificate_scratch.h"
#include "../mate/gps_dfpn/history_paired_certificate_line.h"
#include "../mate/gps_dfpn/history_paired_certificate_verifier.h"
#include "../mate/gps_dfpn/history_refutation_certificate.h"
#include "../mate/gps_dfpn/history_dfpn_solver.h"
#include "../mate/gps_dfpn/replay_history.h"
#include "../mate/gps_dfpn/cycle_graph.h"
#include "../mate/gps_dfpn/bounded_cycle_analysis.h"
#include "../mate/gps_dfpn/osl_move_order.h"
#include "../mate/gps_dfpn/osl_piece_numbers.h"
#include "../mate/gps_dfpn/osl_check_phase.h"
#include "../mate/gps_dfpn/osl_check_raw_order.h"
#include "../mate/gps_dfpn/osl_check_drops_study.h"
#include "../mate/gps_dfpn/osl_front_checks_study.h"
#include "../mate/gps_dfpn/osl_complete_checks_study.h"
#include "../mate/gps_dfpn/osl_escape_phase.h"
#include "../mate/gps_dfpn/osl_delay_history.h"
#include "../mate/gps_dfpn/king_liberty.h"
#include "../mate/gps_dfpn/liberty_estimate.h"
#include "../mate/gps_dfpn/frontier_estimate.h"
#include "../mate/gps_dfpn/proof_cost.h"
#include "../position.h"
#include "../usi.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

using namespace YaneuraOu;
using namespace YaneuraOu::Mate::GpsDfpn;

void print_piece_numbers(const OslPieceNumbers& numbers) {
    constexpr int types[] = {0, 10, 11, 12, 13, 14, 15, 9, 8, 2, 3, 4, 5, 6, 7, 0};
    for (int n = 0; n < 40; ++n)
        if (const auto* piece = numbers.piece(n))
        {
            const bool on_board = piece->square >= SQ_ZERO && piece->square < SQ_NB;
            std::cout << n << ':' << int(color_of(piece->piece)) << ':' << types[type_of(piece->piece)]
                      << ':' << (on_board ? int(file_of(piece->square)) + 1 : 0)
                      << ':' << (on_board ? int(rank_of(piece->square)) + 1 : 0) << ' ';
        }
}

const char* status_name(ExperimentalStatus status) {
    switch (status)
    {
    case ExperimentalStatus::Complete: return "complete";
    case ExperimentalStatus::Threshold: return "threshold";
    case ExperimentalStatus::NodeLimit: return "node-limit";
    case ExperimentalStatus::DepthLimit: return "depth-limit";
    case ExperimentalStatus::Unsupported: return "unsupported";
    case ExperimentalStatus::Stopped: return "stopped";
    case ExperimentalStatus::TableLimit: return "table-limit";
    }
    return "unknown";
}

const char* proof_line_status_name(ProofLineStatus status) {
    switch (status)
    {
    case ProofLineStatus::NotMate: return "not-mate";
    case ProofLineStatus::Complete: return "complete";
    case ProofLineStatus::MissingProof: return "missing-proof";
    case ProofLineStatus::InvalidMove: return "invalid-move";
    case ProofLineStatus::PlyLimit: return "ply-limit";
    case ProofLineStatus::NodeLimit: return "node-limit";
    case ProofLineStatus::Cycle: return "cycle";
    case ProofLineStatus::Stopped: return "stopped";
    case ProofLineStatus::HistoryUnsupported: return "history-unsupported";
    }
    return "unknown";
}

const char* history_dfpn_status_name(HistoryDfpnStatus status) {
    switch (status)
    {
    case HistoryDfpnStatus::Mate: return "mate";
    case HistoryDfpnStatus::RefutedWithinDepth: return "refuted-within-depth";
    case HistoryDfpnStatus::Unknown: return "unknown";
    case HistoryDfpnStatus::NodeLimit: return "node-limit";
    case HistoryDfpnStatus::TreeLimit: return "tree-limit";
    case HistoryDfpnStatus::MemoryLimit: return "memory-limit";
    case HistoryDfpnStatus::AllocationFailure: return "allocation-failure";
    case HistoryDfpnStatus::Stopped: return "stopped";
    case HistoryDfpnStatus::Unsupported: return "unsupported";
    }
    return "unsupported";
}

const char* certificate_export_name(HistoryMateCertificateExportStatus status) {
    switch (status)
    {
    case HistoryMateCertificateExportStatus::NotAvailable: return "unavailable";
    case HistoryMateCertificateExportStatus::Complete: return "complete";
    case HistoryMateCertificateExportStatus::NodeLimit: return "node-limit";
    case HistoryMateCertificateExportStatus::Stopped: return "stopped";
    case HistoryMateCertificateExportStatus::Invalid: return "invalid";
    }
    return "invalid";
}

const char* certificate_validation_name(HistoryMateCertificateStatus status) {
    switch (status)
    {
    case HistoryMateCertificateStatus::Verified: return "verified";
    case HistoryMateCertificateStatus::Invalid: return "invalid";
    case HistoryMateCertificateStatus::Cycle: return "cycle";
    case HistoryMateCertificateStatus::HistoryUnsupported: return "history-unsupported";
    case HistoryMateCertificateStatus::PlyLimit: return "ply-limit";
    case HistoryMateCertificateStatus::NodeLimit: return "node-limit";
    case HistoryMateCertificateStatus::Stopped: return "stopped";
    case HistoryMateCertificateStatus::MemoryLimit: return "memory-limit";
    }
    return "invalid";
}

const char* fourfold_check_name(FourfoldCheck check) {
    switch (check)
    {
    case FourfoldCheck::None: return "none";
    case FourfoldCheck::Neither: return "neither";
    case FourfoldCheck::BlackOnly: return "black-only";
    case FourfoldCheck::WhiteOnly: return "white-only";
    case FourfoldCheck::Both: return "both";
    case FourfoldCheck::InvalidTrace: return "invalid";
    }
    return "invalid";
}

const char* history_status_name(HistoryStatus status) {
    switch (status)
    {
    case HistoryStatus::Ready: return "ready";
    case HistoryStatus::Fourfold: return "fourfold";
    case HistoryStatus::HistoryLimit: return "history-limit";
    case HistoryStatus::PathLimit: return "path-limit";
    case HistoryStatus::InvalidHistory: return "invalid";
    }
    return "invalid";
}

const char* repetition_status_name(RepetitionState state) {
    switch (state)
    {
    case REPETITION_NONE: return "none";
    case REPETITION_WIN: return "win";
    case REPETITION_LOSE: return "lose";
    case REPETITION_DRAW: return "draw";
    case REPETITION_SUPERIOR: return "superior";
    case REPETITION_INFERIOR: return "inferior";
    case REPETITION_NB: break;
    }
    return "unknown";
}

const char* cycle_root_status_name(CycleRootStatus status) {
    switch (status)
    {
    case CycleRootStatus::Unchecked: return "unchecked";
    case CycleRootStatus::Plausible: return "plausible";
    case CycleRootStatus::MissingKing: return "missing-king";
    case CycleRootStatus::ExtraKing: return "extra-king";
    case CycleRootStatus::UnsupportedPiece: return "unsupported-piece";
    case CycleRootStatus::TooManyPieces: return "too-many-pieces";
    case CycleRootStatus::DoublePawn: return "double-pawn";
    case CycleRootStatus::DeadPiece: return "dead-piece";
    case CycleRootStatus::OpponentInCheck: return "opponent-in-check";
    }
    return "unknown";
}

int main(int argc, char* argv[]) {
    const std::string requestedMode = argc >= 2 ? argv[1] : "default";
    const bool classifyHistoryMode = requestedMode == "historyclassify";
    const bool rootHintMode = requestedMode == "historybounded13hint";
    const bool goalAny = requestedMode == "historyproof15any" || requestedMode == "historyproof17any"
                      || requestedMode == "historyguided15any" || requestedMode == "historyguided17any"
                      || requestedMode == "historydfpn15any" || requestedMode == "historydfpn17any" || requestedMode == "historydfpn19any";
    const bool goalShort = requestedMode == "historyproof15short" || requestedMode == "historyproof17short"
                        || requestedMode == "historyguided15short" || requestedMode == "historyguided17short"
                        || requestedMode == "historydfpn15short" || requestedMode == "historydfpn17short" || requestedMode == "historydfpn19short";
    const bool goalOptimal = requestedMode == "historyproof15optimal" || requestedMode == "historyproof17optimal"
                          || requestedMode == "historyguided15optimal" || requestedMode == "historyguided17optimal"
                          || requestedMode == "historydfpn15optimal" || requestedMode == "historydfpn17optimal" || requestedMode == "historydfpn19optimal";
    const bool goalMode = goalAny || goalShort || goalOptimal;
    const bool goalGuided = requestedMode == "historyguided15any" || requestedMode == "historyguided17any"
                         || requestedMode == "historyguided15short" || requestedMode == "historyguided17short"
                         || requestedMode == "historyguided15optimal" || requestedMode == "historyguided17optimal";
    const bool goalDfpn = requestedMode == "historydfpn19any" || requestedMode == "historydfpn19short"
                       || requestedMode == "historydfpn19optimal"
                       || requestedMode == "historydfpn15any" || requestedMode == "historydfpn17any"
                       || requestedMode == "historydfpn15short" || requestedMode == "historydfpn17short"
                       || requestedMode == "historydfpn15optimal" || requestedMode == "historydfpn17optimal";
    const bool guidedMode = requestedMode == "historyguided7" || requestedMode == "historyguided9"
                         || requestedMode == "historyguided11" || requestedMode == "historyguided13"
                         || requestedMode == "historyguided15" || requestedMode == "historyguided17";
    const bool timedIterativeSolver = requestedMode == "historydfpn21iterativetime";
    const bool solverHistoryDfpn = timedIterativeSolver || requestedMode == "historydfpn7solver" || requestedMode == "historydfpn9solver"
                                || requestedMode == "historydfpn11solver" || requestedMode == "historydfpn13solver";
    const bool certificateHistoryDfpn = requestedMode == "historydfpn23certificate" || requestedMode == "historydfpn19certificateexport" || requestedMode == "historydfpn21certificate" || requestedMode == "historydfpn17certificate"
                                     || requestedMode == "historydfpn19certificate";
    const bool iterativeStopHistoryDfpn = requestedMode == "historydfpn21iterativestop";
    const bool iterativeProgressHistoryDfpn = requestedMode == "historydfpn21iterativeprogress";
    const bool iterativeLateHistoryDfpn = requestedMode == "historydfpn21iterativelate";
    const bool iterativeMidHistoryDfpn = requestedMode == "historydfpn21iterativemid";
    const bool pairedVerifyHistoryDfpn = requestedMode == "historydfpn23pairedverify";
    const bool autoPairStopHistoryDfpn = requestedMode == "historydfpnpairedautostop";
    const bool autoPairProgressHistoryDfpn = requestedMode == "historydfpnpairedautoprogress";
    const bool autoPairHistoryDfpn = autoPairProgressHistoryDfpn || autoPairStopHistoryDfpn || requestedMode == "historydfpnpairedauto";
    const bool genericPairBudgetHistoryDfpn = autoPairHistoryDfpn || requestedMode == "historydfpnpairedbudget";
    const bool pairedBudgetHistoryDfpn = genericPairBudgetHistoryDfpn || requestedMode == "historydfpn23pairedbudget";
    const bool pairedHistoryDfpn = pairedBudgetHistoryDfpn || pairedVerifyHistoryDfpn || requestedMode == "historydfpn23paired";
    int pairedDepth = 23;
    if (genericPairBudgetHistoryDfpn) {
        const char* value = std::getenv("GPS_CORPUS_PAIR_DEPTH");
        if (!value) { std::cerr << "GPS_CORPUS_PAIR_DEPTH is required\n"; return 1; }
        const std::string input(value);
        const auto parsed = std::from_chars(input.data(), input.data() + input.size(), pairedDepth);
        if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()
            || pairedDepth < (autoPairHistoryDfpn ? 1 : 3) || !(pairedDepth & 1)
            || pairedDepth > HistoryDfpnPrototype::FrontierTestMaxPlies) {
            std::cerr << "GPS_CORPUS_PAIR_DEPTH must be odd and within the supported range\n";
            return 1;
        }
    }
    const bool iterativeHistoryDfpn = iterativeStopHistoryDfpn || iterativeProgressHistoryDfpn || iterativeLateHistoryDfpn || iterativeMidHistoryDfpn
                                   || requestedMode == "historydfpn21iterative";
    const bool shortRefutationHistoryDfpn = requestedMode == "historydfpn7refutationverify";
    const bool verifyRefutationHistoryDfpn = shortRefutationHistoryDfpn || requestedMode == "historydfpn21refutationverify";
    const bool refutationHistoryDfpn = verifyRefutationHistoryDfpn || requestedMode == "historydfpn21refutation";
    const bool frontierHistoryDfpn = pairedHistoryDfpn || refutationHistoryDfpn || iterativeHistoryDfpn || requestedMode == "historydfpn23frontier" || requestedMode == "historydfpn21frontier" || requestedMode == "historydfpn19frontier" || requestedMode == "historydfpn15frontier" || requestedMode == "historydfpn17frontier"
                                  || certificateHistoryDfpn;
    const bool refineHistoryDfpn = requestedMode == "historydfpn5refine" || requestedMode == "historydfpn7refine"
                                 || requestedMode == "historydfpn9refine" || requestedMode == "historydfpn11refine"
                                 || requestedMode == "historydfpn13refine" || frontierHistoryDfpn;
    const bool historyDfpnMode = requestedMode == "historydfpn1" || requestedMode == "historydfpn3"
                              || requestedMode == "historydfpn5" || requestedMode == "historydfpn7" || requestedMode == "historydfpn9" || requestedMode == "historydfpn11" || requestedMode == "historydfpn13"
                              || refineHistoryDfpn || solverHistoryDfpn;
    const bool sharedBudgetMode = requestedMode == "historybounded3gpsbudget" || requestedMode == "historybounded5gpsbudget"
                               || requestedMode == "historybounded7gpsbudget" || requestedMode == "historybounded9gpsbudget"
                               || requestedMode == "historybounded11gpsbudget" || requestedMode == "historybounded13gpsbudget";
    const bool gpsHintMode = sharedBudgetMode || requestedMode == "historybounded3gpshint" || requestedMode == "historybounded5gpshint"
                          || requestedMode == "historybounded7gpshint" || requestedMode == "historybounded9gpshint"
                          || requestedMode == "historybounded11gpshint" || requestedMode == "historybounded13gpshint";
    const int boundedPlies = shortRefutationHistoryDfpn ? 7
                           : pairedHistoryDfpn ? pairedDepth
                           : requestedMode == "historydfpn23frontier" || requestedMode == "historydfpn23certificate" ? 23
                           : timedIterativeSolver || iterativeHistoryDfpn || refutationHistoryDfpn || requestedMode == "historydfpn21frontier" || requestedMode == "historydfpn21certificate" ? 21
                           : requestedMode == "historydfpn19certificateexport" || requestedMode == "historydfpn19frontier" || requestedMode == "historydfpn19certificate"
                           || requestedMode == "historybounded19full" || (goalDfpn && requestedMode.find("19") != std::string::npos) ? 19
                           : requestedMode == "historybounded17full" || requestedMode == "historyguided17"
                           || requestedMode == "historydfpn17frontier" || certificateHistoryDfpn
                           || (goalMode && requestedMode.find("17") != std::string::npos) ? 17
                           : requestedMode == "historybounded15full" || requestedMode == "historyguided15" || frontierHistoryDfpn || goalMode ? 15
                           : requestedMode == "historydfpn1" ? 1
                           : requestedMode == "historybounded3full" || requestedMode == "historybounded3gpshint" || requestedMode == "historybounded3gpsbudget" || requestedMode == "historydfpn3" ? 3
                           : requestedMode == "historybounded7full" || requestedMode == "historybounded7gpshint" || requestedMode == "historybounded7gpsbudget" || requestedMode == "historydfpn7" || requestedMode == "historydfpn7refine" || requestedMode == "historydfpn7solver" || requestedMode == "historyguided7" ? 7
                           : requestedMode == "historybounded9full" || requestedMode == "historybounded9gpshint" || requestedMode == "historybounded9gpsbudget" || requestedMode == "historydfpn9" || requestedMode == "historydfpn9refine" || requestedMode == "historydfpn9solver" || requestedMode == "historyguided9" ? 9
                           : requestedMode == "historybounded11full" || requestedMode == "historybounded11gpshint" || requestedMode == "historybounded11gpsbudget" || requestedMode == "historydfpn11" || requestedMode == "historydfpn11refine" || requestedMode == "historydfpn11solver" || requestedMode == "historyguided11" ? 11
                           : requestedMode == "historybounded13full" || rootHintMode || requestedMode == "historyguided13" || requestedMode == "historybounded13gpshint" || requestedMode == "historybounded13gpsbudget" || requestedMode == "historydfpn13" || requestedMode == "historydfpn13refine" || requestedMode == "historydfpn13solver" ? 13 : 5;
    const bool fullHistoryMode = requestedMode == "historybounded19full" || requestedMode == "historybounded5full" || requestedMode == "historybounded3full"
                              || requestedMode == "historybounded7full" || requestedMode == "historybounded9full"
                              || requestedMode == "historybounded11full" || requestedMode == "historybounded13full" || requestedMode == "historybounded15full" || requestedMode == "historybounded17full"
                              || rootHintMode || gpsHintMode || guidedMode || historyDfpnMode || goalMode;
    const std::size_t fullHistoryLimit = ValidatedHistoryLimit;
    const bool adjudicateHistoryMode = requestedMode == "historybounded5adjudicate" || fullHistoryMode;
    const bool exactHistoryMode = requestedMode == "historybounded5exact" || classifyHistoryMode || adjudicateHistoryMode;
    const bool proofTreeOracleMode = requestedMode == "partialdagoracletreeprooforacle";
    const bool proofTreeElevenOrderMode = requestedMode == "partialdagoracletreeelevenorder";
    const bool proofTreeElevenStrictMode = requestedMode == "partialdagoracletreeelevenstrict" || proofTreeElevenOrderMode;
    const bool proofTreeElevenMode = requestedMode == "partialdagoracletreeelevencache" || proofTreeElevenStrictMode;
    const bool proofTreeNineMode = requestedMode == "partialdagoracletreeninecache" || proofTreeElevenMode;
    const bool proofTreeSevenCacheMode = requestedMode == "partialdagoracletreesevencache" || proofTreeNineMode;
    const bool proofTreeSevenMode = requestedMode == "partialdagoracletreeseven" || proofTreeSevenCacheMode;
    const bool proofTreeFiveMode = requestedMode == "partialdagoracletreefive" || proofTreeSevenMode;
    const bool dagOracleThreeMode = requestedMode == "partialdagoracle3";
    const bool countGraphNodes = requestedMode == "partialdagoraclecheckednodes"
                              || requestedMode == "partialdagoraclecheckednodeswitness";
    const bool checkedFallback = requestedMode == "partialdagoraclechecked"
                              || requestedMode == "partialdagoraclecheckedwitness" || countGraphNodes;
    const bool sharedFallbackWitness = requestedMode == "partialdagoraclesharedwitness"
                                    || requestedMode == "partialdagoraclecheckedwitness"
                                    || requestedMode == "partialdagoraclecheckednodeswitness";
    const bool sharedFallbackProfile = requestedMode == "partialdagoracleprofile";
    const bool sharedFallback = requestedMode == "partialdagoracleshared" || sharedFallbackWitness || sharedFallbackProfile || checkedFallback;
    const bool sharedWitness = requestedMode == "cyclegraphsharedwitness";
    const std::string mode = exactHistoryMode ? "historybounded5" : sharedFallback ? "partialdagoraclecycle" : sharedWitness ? "cyclegraphshared"
                           : proofTreeOracleMode ? "partialdagoracletree"
                           : proofTreeFiveMode ? "partialdagoracletreeshort"
                           : dagOracleThreeMode ? "partialdagoracle" : requestedMode;
    const bool cycleGraphMode = mode == "cyclegraph" || mode == "cyclegraphwitness" || mode == "cyclegraphbounded" || mode == "cyclegraphshared";
    if ((dagOracleThreeMode && argc >= 4 && argc != 5)
        || (sharedFallback && argc != 6 && argc != 7) || (mode == "cyclegraphshared" && argc != 5 && argc != 6) || (mode == "cyclegraphbounded" && argc < 5) || argc > 7 || (argc == 7 && !sharedFallback) || (argc == 6 && mode != "partialdagoraclecycle" && mode != "cyclegraphbounded" && mode != "cyclegraphshared")
        || (argc == 5 && !dagOracleThreeMode && !cycleGraphMode && mode != "partialdagoraclecycle")
        || (argc == 4 && !cycleGraphMode && mode != "partialdagoraclecycle" && !proofTreeSevenMode)
        || (mode != "default" && mode != "quick" && mode != "blocking" && mode != "historybounded5" && mode != "historygpsstudy"
                     && mode != "grandparent" && mode != "both" && mode != "iterate" && mode != "tree"
                     && mode != "diagnostic" && !cycleGraphMode && mode != "estimate" && mode != "cyclerootcheck" && mode != "graphmoves" && mode != "checks" && mode != "escapes" && mode != "tiny"
                     && mode != "small" && mode != "root3" && mode != "root3tree" && mode != "defense3"
                     && mode != "defense3cap" && mode != "defense3captree" && mode != "defense3budget"
                     && mode != "defense3small" && mode != "oslsort" && mode != "oslescapes"
                     && mode != "oslsearch" && mode != "historysearch" && mode != "historyiterate" && mode != "partialsearch" && mode != "partialdag" && mode != "partialdagoracle" && mode != "partialdagoraclecycle" && mode != "partialdagoracletree" && mode != "partialdagoracletreeshort" && mode != "partialdagoracletreecache" && mode != "partialdagoraclesmall" && mode != "partialdagtree" && mode != "partialdagsmall" && mode != "partialiterate" && mode != "partialsmall" && mode != "partialboth" && mode != "partialtree" && mode != "partial3" && mode != "partial3tree" && mode != "numbers" && mode != "numbertrace" && mode != "drop-phases"
                     && mode != "board-phases" && mode != "subphases" && mode != "generators" && mode != "raw-keys" && mode != "direct-check-drops" && mode != "direct-front-checks" && mode != "direct-adjacent-checks" && mode != "direct-knight-checks" && mode != "direct-complete-checks" && mode != "direct-canonical-checks"
                     && mode != "raw-sort" && mode != "raw-segment" && mode != "generated-segment" && mode != "checktrace" && mode != "suittrace" && mode != "escapetrace" && mode != "escapetrace-delay" && mode != "escapetrace-cheap"
                     && mode != "escape-phases" && mode != "escape-generated" && mode != "escape-cheap" && mode != "escape-dfpn"))
    {
        std::cerr << "history full proof modes: historybounded3full, historybounded5full, historybounded7full, "
                     "historybounded9full, historybounded11full, historybounded13full, historybounded15full, historybounded17full, historybounded13hint, "
                     "historybounded{3,5,7,9,11,13}gpshint, historybounded{3,5,7,9,11,13}gpsbudget, historyguided{7,9,11,13,15,17}, history{proof,guided,dfpn}15{any,short,optimal}, history{proof,guided,dfpn}17{any,short,optimal}, historydfpn{1,3,5,7,9,11,13}, historydfpn{5,7,9,11,13}refine, historydfpn{7,9,11,13}solver, historydfpn{15,17,19,21}frontier, historydfpn{17,19,21}certificate\n";
        std::cerr << "usage: gps-corpus-reference [default|estimate|quick|blocking|grandparent|both|iterate|tree|historybounded5|historybounded5exact|historybounded5adjudicate|historybounded5full|historyclassify|diagnostic|cyclegraph|cyclegraphwitness|cyclegraphbounded|cyclegraphshared|cyclegraphsharedwitness|cyclerootcheck|graphmoves|checks|escapes|tiny|small|root3|root3tree|defense3|defense3cap|defense3captree|defense3budget|defense3small|oslsort|oslescapes|oslsearch|historysearch|historyiterate|partialsearch|partialdag|partialdagoracle|partialdagoracle3|partialdagoraclecycle|partialdagoracleshared|partialdagoraclesharedwitness|partialdagoracleprofile|partialdagoraclechecked|partialdagoraclecheckedwitness|partialdagoraclecheckednodes|partialdagoraclecheckednodeswitness|partialdagoracletree|partialdagoracletreeprooforacle|partialdagoracletreeshort|partialdagoracletreefive|partialdagoracletreeseven|partialdagoracletreesevencache|partialdagoracletreeninecache|partialdagoracletreeelevencache|partialdagoracletreeelevenstrict|partialdagoracletreeelevenorder|partialdagoracletreecache|partialdagoraclesmall|partialdagtree|partialdagsmall|partialiterate|partialsmall|partialboth|partialtree|partial3|partial3tree|numbers|numbertrace|checktrace|suittrace|escapetrace|escapetrace-delay|escapetrace-cheap|drop-phases|board-phases|subphases|generators|raw-keys|raw-sort|raw-segment|generated-segment|escape-phases|escape-generated|escape-cheap|escape-dfpn] [nodes] [cyclegraph-edge-limit [early-check] | cycle-states [cycle-edges [early-check]]]; cyclegraphbounded: states edges work-bytes [early-check]; cyclegraphshared: states edges arena-bytes [early-check]; partialdagoracle3: nodes [per-move per-node]; seven/nine/eleven proof-tree modes: nodes [proof-tree-nodes]\n";
        std::cerr << "direct-check-drops: OSL-order check drops and pawn-drop mate flag; unsupported in check\n";
        std::cerr << "direct-front-checks: experimental board checks to the square in front of the king\n";
        std::cerr << "direct-adjacent-checks: experimental board checks to all eight adjacent squares\n";
        std::cerr << "direct-knight-checks: experimental board-knight checks in both directions\n";
        std::cerr << "direct-complete-checks: experimental complete check generation on restricted positions\n";
        std::cerr << "direct-canonical-checks: experimental reconstruction of ordinary check generation order\n";
        return 1;
    }
    std::uint64_t nodeLimit = 5000;
    if (argc >= 3)
    {
        const std::string input = argv[2];
        const auto parsed = std::from_chars(input.data(), input.data() + input.size(), nodeLimit);
        if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !nodeLimit)
        {
            std::cerr << "nodes must be a positive integer\n";
            return 1;
        }
    }
    std::uint64_t proofTreeLimit = 100000;
    if (proofTreeSevenMode && argc == 4)
    {
        const std::string input = argv[3];
        const auto parsed = std::from_chars(input.data(), input.data() + input.size(), proofTreeLimit);
        if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !proofTreeLimit)
        {
            std::cerr << "proof tree limit must be a positive integer\n";
            return 1;
        }
    }
    std::uint64_t edgeLimit = 0, graphEarlyCheck = 0, graphWorkBytes = 0;
    if (argc >= 4 && cycleGraphMode)
    {
        const std::string input = argv[3];
        const auto parsed = std::from_chars(input.data(), input.data() + input.size(), edgeLimit);
        if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !edgeLimit)
        {
            std::cerr << "edge limit must be a positive integer\n";
            return 1;
        }
        if (mode == "cyclegraphbounded" || mode == "cyclegraphshared")
        {
            const std::string budget = argv[4];
            const auto value = std::from_chars(budget.data(), budget.data() + budget.size(), graphWorkBytes);
            if (value.ec != std::errc{} || value.ptr != budget.data() + budget.size() || !graphWorkBytes
                || graphWorkBytes > std::numeric_limits<std::size_t>::max())
            {
                std::cerr << "work byte limit must be a positive size_t\n";
                return 1;
            }
        }
        if ((mode != "cyclegraphbounded" && mode != "cyclegraphshared" && argc == 5) || ((mode == "cyclegraphbounded" || mode == "cyclegraphshared") && argc == 6))
        {
            const std::string interval = argv[(mode == "cyclegraphbounded" || mode == "cyclegraphshared") ? 5 : 4];
            const auto value = std::from_chars(interval.data(), interval.data() + interval.size(), graphEarlyCheck);
            if (value.ec != std::errc{} || value.ptr != interval.data() + interval.size() || !graphEarlyCheck)
            {
                std::cerr << "early-check interval must be a positive integer\n";
                return 1;
            }
        }
    }
    std::uint64_t cycleStateLimit = 20000, cycleEdgeLimit = 20000, cycleEarlyCheck = 0, cycleSharedBytes = 0;
    std::uint64_t threePerMove = 64, threePerNode = 256;
    if (dagOracleThreeMode && argc == 5)
    {
        const auto parse_positive = [](const char* text, std::uint64_t& value) {
            const std::string input(text);
            const auto parsed = std::from_chars(input.data(), input.data() + input.size(), value);
            return parsed.ec == std::errc{} && parsed.ptr == input.data() + input.size() && value != 0;
        };
        if (!parse_positive(argv[3], threePerMove) || !parse_positive(argv[4], threePerNode))
        {
            std::cerr << "three-ply limits must be positive integers\n";
            return 1;
        }
    }
    if (mode == "partialdagoraclecycle" && argc >= 4)
    {
        const auto parse_positive = [](const char* text, std::uint64_t& value) {
            const std::string input(text);
            const auto parsed = std::from_chars(input.data(), input.data() + input.size(), value);
            return parsed.ec == std::errc{} && parsed.ptr == input.data() + input.size() && value != 0;
        };
        if (!parse_positive(argv[3], cycleStateLimit) || (argc >= 5 && !parse_positive(argv[4], cycleEdgeLimit))
            || (argc >= 6 && !parse_positive(argv[5], sharedFallback ? cycleSharedBytes : cycleEarlyCheck))
            || (sharedFallback && argc == 7 && !parse_positive(argv[6], cycleEarlyCheck))
            || cycleSharedBytes > std::numeric_limits<std::size_t>::max())
        {
            std::cerr << "cycle limits and early-check interval must be positive integers\n";
            return 1;
        }
    }
    // 比較用。USIと同じ表容量を指定する。未指定時は従来の8 MiB。
    std::size_t hashMiB = 8;
    if (const char* value = std::getenv("GPS_CORPUS_HASH_MB"))
    {
        const std::string input(value);
        const auto parsed = std::from_chars(input.data(), input.data() + input.size(), hashMiB);
        if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()
            || hashMiB == 0 || hashMiB > 1024)
        {
            std::cerr << "GPS_CORPUS_HASH_MB must be between 1 and 1024\n";
            return 1;
        }
    }
    // 履歴付き試験探索の木の境界を再現するための比較用設定。
    std::size_t historyTreeNodes = 2000000;
    std::size_t historyTreeBytes = std::numeric_limits<std::size_t>::max();
    std::size_t historyMateCertificateNodes = 100000;
    std::size_t historyRefutationCertificateNodes = 5000000;
    std::size_t historyCandidateBytes = std::numeric_limits<std::size_t>::max();
    const auto parseHistoryLimit = [](const char* name, std::size_t& result) {
        const char* value = std::getenv(name);
        if (!value) return true;
        const std::string input(value);
        const auto parsed = std::from_chars(input.data(), input.data() + input.size(), result);
        return parsed.ec == std::errc{} && parsed.ptr == input.data() + input.size();
    };
    if (!parseHistoryLimit("GPS_CORPUS_HISTORY_TREE_NODES", historyTreeNodes)
        || !parseHistoryLimit("GPS_CORPUS_HISTORY_TREE_BYTES", historyTreeBytes)
        || !parseHistoryLimit("GPS_CORPUS_MATE_CERTIFICATE_NODES", historyMateCertificateNodes)
        || !parseHistoryLimit("GPS_CORPUS_REFUTATION_CERTIFICATE_NODES", historyRefutationCertificateNodes)
        || !parseHistoryLimit("GPS_CORPUS_CANDIDATE_BYTES", historyCandidateBytes)) {
        std::cerr << "history tree limits must be nonnegative integers\n";
        return 1;
    }
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
    std::size_t historyCertificateBytes = std::numeric_limits<std::size_t>::max();
    if (!parseHistoryLimit("GPS_CORPUS_HISTORY_CERTIFICATE_BYTES", historyCertificateBytes)) {
        std::cerr << "history certificate limit must be a nonnegative integer\n";
        return 1;
    }
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
    Bitboards::init();
    Attacks::init();
    Position::init();
    Mate::init();
    auto pos = std::make_unique<Position>();
    ExperimentalEngineSolver solver;
    solver.alloc(hashMiB);
    ExperimentalSolver experiment;
    EngineSearchConfig config;
    config.nodes_limit = nodeLimit;
    config.depth_limit = 50;
    // ExperimentalEngineSolverと同じ表上限・回収条件。
    const std::size_t bytes = hashMiB * 1024 * 1024;
    const std::size_t unit = bytes / 8;
    config.table_limits.position_record_bytes = unit * 4;
    config.table_limits.path_record_bytes = unit * 3;
    config.table_limits.path_twin_bytes = bytes - unit * 7;
    config.path_collection = {std::max<std::size_t>(1, config.table_limits.path_record_bytes / 512), 64};
    config.record_collection = {std::max<std::size_t>(1, config.table_limits.position_record_bytes / 512), 64, 10};
    if (mode == "iterate")
        config.root_iteration.initial_nodes = 256;
    else if (mode == "tree")
        config.proof_tree_node_limit = 100000;
    else if (mode == "root3")
        config.short_search.three_ply_root = true;
    else if (mode == "oslsearch")
        config.short_search.osl_move_order = true;
    else if (mode == "historysearch")
        config.short_search.osl_history_order = true;
    else if (mode == "historyiterate")
    {
        config.short_search.osl_history_order = true;
        config.root_iteration.initial_nodes = 256;
    }
    else if (mode == "partialsearch" || mode == "partialdag" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall" || mode == "partialdagtree" || mode == "partialdagsmall" || mode == "partialiterate" || mode == "partialsmall" || mode == "partialboth" || mode == "partialtree" || mode == "partial3" || mode == "partial3tree")
    {
        config.short_search.osl_partial_defense = true;
        if (mode == "partialdag" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall" || mode == "partialdagtree" || mode == "partialdagsmall") config.short_search.osl_dag_tracing = true;
        if (mode == "partialtree" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagtree" || mode == "partial3tree") config.proof_tree_node_limit = 100000;
        if (mode == "partial3" || mode == "partial3tree")
            config.short_search = staged_three_ply_config();
        if (mode == "partialboth" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall")
        {
            config.short_search = mode == "partialboth" ? staged_oracle_config() : staged_dag_oracle_config();
            config.short_search.shorten_proof_tree = mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache";
            config.short_search.cache_proof_short_mate = mode == "partialdagoracletreecache" || proofTreeSevenCacheMode;
            config.short_search.proof_tree_oracle_fallback = proofTreeOracleMode;
            config.short_search.proof_tree_five_ply_root = proofTreeFiveMode;
            config.short_search.proof_tree_seven_ply_root = proofTreeSevenMode;
            config.short_search.proof_tree_nine_ply_root = proofTreeNineMode;
            config.short_search.proof_tree_eleven_ply_root = proofTreeElevenMode;
            config.short_search.proof_tree_require_shortest = proofTreeElevenStrictMode;
            config.short_search.proof_tree_prefer_proof_move = proofTreeElevenOrderMode;
            config.short_search.three_ply_root = proofTreeFiveMode;
            if (proofTreeSevenMode) config.proof_tree_node_limit = proofTreeLimit;
            if (dagOracleThreeMode)
            {
                config.short_search = staged_dag_oracle_three_ply_config();
                config.short_search.defense_three_ply_node_limit = threePerMove;
                config.short_search.defense_three_ply_total_limit = threePerNode;
            }
        }
        if (mode == "partialiterate") config.root_iteration.initial_nodes = 256;
        if (mode == "partialsmall" || mode == "partialdagsmall" || mode == "partialdagoraclesmall")
        {
            config.table_limits.position_record_bytes = 65536;
            config.table_limits.path_record_bytes = 65536;
            config.table_limits.path_twin_bytes = 65536;
            config.path_collection = {128, 64};
            config.record_collection = {128, 64, 10};
        }
    }
    else if (mode == "root3tree")
    {
        config.short_search.three_ply_root = true;
        config.proof_tree_node_limit = 100000;
    }
    else if (mode == "defense3" || mode == "defense3cap" || mode == "defense3captree"
             || mode == "defense3budget" || mode == "defense3small")
    {
        config.short_search.defense_children = true;
        config.short_search.cache_defense_children = true;
        config.short_search.defense_three_ply = true;
        if (mode != "defense3")
            config.short_search.defense_three_ply_node_limit = 64;
        if (mode == "defense3captree")
            config.proof_tree_node_limit = 100000;
        if (mode == "defense3budget" || mode == "defense3small")
            config.short_search.defense_three_ply_total_limit = 256;
        if (mode == "defense3small")
        {
            config.table_limits.position_record_bytes = 65536;
            config.table_limits.path_record_bytes = 65536;
            config.table_limits.path_twin_bytes = 65536;
            config.path_collection = {128, 64};
            config.record_collection = {128, 64, 10};
        }
    }
    else if (mode == "tiny" || mode == "small")
    {
        const std::size_t bytes = mode == "tiny" ? 4096 : 65536;
        config.table_limits.position_record_bytes = bytes;
        config.table_limits.path_record_bytes = bytes;
        config.table_limits.path_twin_bytes = bytes;
        config.path_collection = {bytes / 512, 64};
        config.record_collection = {bytes / 512, 64, 10};
    }
    else if (mode != "default" && mode != "estimate" && mode != "diagnostic" && mode != "cyclegraph" && mode != "graphmoves" && mode != "checks" && mode != "escapes"
             && mode != "oslsort" && mode != "oslescapes" && mode != "numbers" && mode != "numbertrace"
             && mode != "drop-phases" && mode != "board-phases" && mode != "subphases" && mode != "generators"
             && mode != "raw-keys" && mode != "direct-check-drops" && mode != "direct-front-checks" && mode != "direct-adjacent-checks" && mode != "direct-knight-checks" && mode != "direct-complete-checks" && mode != "direct-canonical-checks" && mode != "raw-sort" && mode != "raw-segment" && mode != "generated-segment" && mode != "checktrace" && mode != "suittrace" && mode != "escapetrace" && mode != "escapetrace-delay" && mode != "escapetrace-cheap"
             && mode != "escape-phases" && mode != "escape-generated" && mode != "escape-cheap" && mode != "escape-dfpn")
    {
        config.short_search.defense_children = true;
        config.short_search.cache_defense_children = true;
        config.short_search.defense_quick_only = true;
        if (mode == "blocking" || mode == "both")
            config.short_search.blocking_oracle_node_limit = 64;
        if (mode == "grandparent" || mode == "both")
            config.short_search.grandparent_oracle_node_limit = 64;
    }
    if (mode == "partialdagoraclecycle")
        config.cycle_fallback = {
            static_cast<std::size_t>(std::min<std::uint64_t>(cycleStateLimit, std::numeric_limits<std::size_t>::max())),
            static_cast<std::size_t>(std::min<std::uint64_t>(cycleEdgeLimit, std::numeric_limits<std::size_t>::max())),
            true, static_cast<std::size_t>(std::min<std::uint64_t>(cycleEarlyCheck, std::numeric_limits<std::size_t>::max())),
            static_cast<std::size_t>(cycleSharedBytes), checkedFallback, countGraphNodes}; // 比較用入力は合法な初期局面に限る。
    std::unique_ptr<BoundedArena> graphWorkArena;
    if (mode == "cyclegraphbounded" || mode == "cyclegraphshared")
        graphWorkArena = std::make_unique<BoundedArena>(static_cast<std::size_t>(graphWorkBytes));
    std::string sfen;
    std::size_t index = 0, treeMates = 0, treeComplete = 0;
    std::uint64_t treeNodes = 0, maxTreeNodes = 0, treeCacheHits = 0;
    std::size_t treeCachePositions = 0;
    while (std::getline(std::cin, sfen))
    {
        std::string moves_text, hint_text;
        if (mode == "estimate" || mode == "graphmoves" || mode == "numbertrace" || mode == "checktrace" || mode == "suittrace" || mode == "escapetrace" || mode == "escapetrace-delay" || mode == "escapetrace-cheap"
            || ((mode == "historybounded5" || mode == "historygpsstudy") && sfen.find('\t') != std::string::npos))
        {
            const auto tab = sfen.find('\t');
            if (tab == std::string::npos)
                return 1;
            moves_text = sfen.substr(tab + 1);
            sfen.resize(tab);
            if (rootHintMode)
            {
                const auto hintTab = moves_text.find('\t');
                if (hintTab == std::string::npos) return 1;
                hint_text = moves_text.substr(hintTab + 1);
                moves_text.resize(hintTab);
            }
        }
        if (pos->set(sfen).has_value())
        {
            std::cerr << "Invalid SFEN at line " << index + 1 << '\n';
            return 1;
        }
        if (requestedMode == "historygpsstudy")
        {
            int depth = 1;
            if (const char* configured = std::getenv("GPS_HISTORY_GPS_DEPTH"))
            {
                const std::string input(configured);
                const auto parsed = std::from_chars(input.data(), input.data() + input.size(), depth);
                if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()
                    || depth < 1 || depth >= MAX_PLY)
                    return 1;
            }
            std::vector<ExactHistoryPosition> history{ExactHistoryPosition(*pos)};
            std::istringstream historyMoves(moves_text);
            std::string historyMove;
            while (historyMoves >> historyMove)
            {
                if (history.size() > ValidatedHistoryLimit || !pos->remaining_state_capacity()) return 1;
                const Move move = USIEngine::to_move(*pos, historyMove);
                if (!move.is_ok() || !pos->pseudo_legal(move, true) || !pos->legal(move)) return 1;
                pos->do_move(move);
                history.emplace_back(*pos);
            }
            const auto before = pos->sfen();
            std::size_t recordBytes = 0;
            std::size_t recordLimit = 10000;
            std::size_t indexSlots = 4096;
            if (const char* configured = std::getenv("GPS_HISTORY_GPS_RECORD_LIMIT"))
            {
                const std::string input(configured);
                const auto parsed = std::from_chars(input.data(), input.data() + input.size(), recordLimit);
                if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !recordLimit) return 1;
            }
            if (const char* configured = std::getenv("GPS_HISTORY_GPS_RECORD_BYTES"))
            {
                const std::string input(configured);
                const auto parsed = std::from_chars(input.data(), input.data() + input.size(), recordBytes);
                if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !recordBytes) return 1;
            }
            if (const char* configured = std::getenv("GPS_HISTORY_GPS_INDEX_SLOTS"))
            {
                const std::string input(configured);
                const auto parsed = std::from_chars(input.data(), input.data() + input.size(), indexSlots);
                if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()) return 1;
            }
            HistoryGpsSearch search;
            const bool study = std::getenv("GPS_HISTORY_GPS_STUDY") != nullptr
                            || std::getenv("GPS_HISTORY_GPS_DAG_BYTES") != nullptr;
            if (study) {
                search.set_osl_partial_study(true);
                search.set_osl_full_width_return_study(true);
                search.set_d2_study(true);
                search.set_twofold_search(std::getenv("GPS_HISTORY_GPS_TWO_FOLD") != nullptr);
                search.set_d2_defer_no_checks_study(std::getenv("GPS_HISTORY_GPS_DEFER_NO_CHECKS") != nullptr);
                search.set_grandparent_delay_study(std::getenv("GPS_HISTORY_GPS_GRANDPARENT_DELAY") != nullptr);
                search.set_verified_short_mate_study(std::getenv("GPS_HISTORY_GPS_VERIFIED_MATE_HINT") != nullptr);
            }
            if (const char* configured = std::getenv("GPS_HISTORY_GPS_DAG_BYTES"))
            {
                std::size_t bytes = 0;
                const std::string input(configured);
                const auto parsed = std::from_chars(input.data(), input.data() + input.size(), bytes);
                if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !bytes) return 1;
                search.set_dag_presence_study(bytes);
            }
            if (std::getenv("GPS_HISTORY_GPS_CROSS_FRONTIER")) {
                if (!std::getenv("GPS_HISTORY_GPS_DAG_BYTES")) return 1;
                search.set_cross_history_frontier_study(true);
            }
            if (std::getenv("GPS_HISTORY_GPS_DOMINANCE_FRONTIER")) {
                if (!std::getenv("GPS_HISTORY_GPS_CROSS_FRONTIER")) return 1;
                search.set_dominance_frontier_study(true);
            }
            if (std::getenv("GPS_HISTORY_GPS_CROSS_REFRESH")) {
                if (!std::getenv("GPS_HISTORY_GPS_CROSS_FRONTIER")) return 1;
                search.set_cross_history_refresh_study(true);
            }
            if (std::getenv("GPS_HISTORY_GPS_LONG_CHECK")) {
                if (!std::getenv("GPS_HISTORY_GPS_DAG_BYTES")) return 1;
                search.set_long_check_study(true);
            }
            const bool fullLine = std::getenv("GPS_HISTORY_GPS_LINE") != nullptr;
            const bool adjudicate = std::getenv("GPS_HISTORY_GPS_ADJUDICATE") != nullptr;
            const auto result = search.run(*pos, history, depth, nodeLimit, recordLimit, ValidatedHistoryLimit,
                                           nullptr, recordBytes, indexSlots, fullLine, adjudicate);
            if (std::getenv("GPS_HISTORY_GPS_DIAGNOSTIC"))
                std::cerr << "dag-study\t" << index + 1 << "\tgroups\t" << search.dag_presence_groups()
                          << "\tcollections\t" << search.dag_presence_collections()
                          << "\tcollected\t" << search.dag_presence_collected()
                          << "\tfailures\t" << search.dag_presence_failures()
                          << "\tmask-hits\t" << search.dag_mask_hits()
                          << "\tmask-failures\t" << search.dag_mask_store_failures()
                          << "\tcross-frontier-hits\t" << search.cross_history_frontier_hits()
                          << "\tcross-refresh-hits\t" << search.cross_history_refresh_hits()
                          << "\tdominance-frontier-hits\t" << search.dominance_frontier_hits()
                          << "\tlong-check-groups\t" << search.long_check_study_groups()
                          << "\tgrandparent-delay-nodes\t" << search.grandparent_delay_nodes()
                          << "\tverified-mate-attempts\t" << search.verified_short_mate_attempts()
                          << "\tverified-mate-hits\t" << search.verified_short_mate_hits()
                          << "\tbytes\t" << search.dag_presence_used_bytes() << '\n';
            const char* status = result.outcome() == HistoryGpsOutcome::MateWithinDepth ? "mate"
                               : result.outcome() == HistoryGpsOutcome::NoMateWithinDepth ? "no-mate-within-depth" : "unknown";
            const auto move = result.mate_move();
            std::cout << status << '\t' << result.nodes() << '\t';
            if (fullLine && !result.mate_line().empty())
            {
                bool first = true;
                for (Move lineMove : result.mate_line())
                {
                    if (!first) std::cout << ' ';
                    std::cout << USIEngine::move(lineMove);
                    first = false;
                }
            }
            else std::cout << (move.is_ok() ? USIEngine::move(move) : "none");
            std::cout << '\n';
            if (pos->sfen() != before) return 1;
            ++index;
            continue;
        }
        std::vector<ExactHistoryPosition> replayedHistory;
        std::vector<Move> replayedMoves;
        if (mode == "historybounded5" && !moves_text.empty())
        {
            std::istringstream moves(moves_text);
            std::string text;
            std::size_t count = 0;
            while (moves >> text)
            {
                if (++count > (fullHistoryMode ? fullHistoryLimit : 16))
                {
                    std::cerr << "history exceeds limit at line " << index + 1 << '\n';
                    return 1;
                }
                const auto move = USIEngine::to_move(*pos, text);
                if (!move.is_ok() || !pos->pseudo_legal(move, true) || !pos->legal(move))
                {
                    std::cerr << "invalid history move at line " << index + 1 << '\n';
                    return 1;
                }
                pos->do_move(move);
                if (exactHistoryMode) replayedMoves.push_back(move);
            }
        }
        std::unique_ptr<Position> fullHistoryCopy;
        Position* proofPos = pos.get();
        if (fullHistoryMode)
        {
            fullHistoryCopy = std::make_unique<Position>();
            if (!fullHistoryCopy->copy_mate_history_from(*pos, fullHistoryLimit, boundedPlies))
            {
                std::cerr << "full history copy failed at line " << index + 1 << '\n';
                return 1;
            }
            proofPos = fullHistoryCopy.get();
        }
        if (exactHistoryMode
            && replay_exact_history(sfen, replayedMoves, *proofPos, fullHistoryMode ? fullHistoryLimit : 16, replayedHistory,
                                    nullptr, classifyHistoryMode) != ReplayHistoryStatus::Complete)
        {
            std::cerr << "history replay failed at line " << index + 1 << '\n';
            return 1;
        }
        const auto key = pos->key();
        const auto before = pos->sfen();
        if (std::getenv("GPS_CORPUS_COMPARE_FIXED_CHECKS")) {
            const auto fixed = generate_fixed_check_moves(*pos);
            const auto reference = generate_check_moves(*pos);
            if (fixed.overflow || fixed.size() != reference.moves.size()
                || !std::equal(fixed.begin(), fixed.end(), reference.moves.begin())
                || pos->key() != key || pos->sfen() != before) {
                std::cerr << "fixed checking moves differ at line " << index + 1 << '\n';
                return 1;
            }
            std::cerr << "fixed-check-ok\n";
        }
        if (mode == "historybounded5")
        {
            if (goalMode)
            {
                HistoryProofSolver proofAdapter;
                HistoryDfpnSolver dfpnAdapter;
                proofAdapter.set_guided(goalGuided);
                proofAdapter.set_history(sfen == StartSFEN, sfen, replayedMoves, true);
                dfpnAdapter.set_frontier_test(true);
                dfpnAdapter.set_tree_node_limit(2000000);
                dfpnAdapter.set_history(sfen == StartSFEN, sfen, replayedMoves, true);
                Mate::Dfpn::MateDfpnSolverInterface& adapter = goalDfpn
                    ? static_cast<Mate::Dfpn::MateDfpnSolverInterface&>(dfpnAdapter)
                    : static_cast<Mate::Dfpn::MateDfpnSolverInterface&>(proofAdapter);
                adapter.alloc(hashMiB);
                Mate::Dfpn::MateConfig goalConfig;
                goalConfig.max_nodes = nodeLimit;
                goalConfig.max_depth = boundedPlies;
                goalConfig.goal = goalAny ? Mate::Dfpn::MateGoal::AnyMate
                                : goalShort ? Mate::Dfpn::MateGoal::PreferShort : Mate::Dfpn::MateGoal::OptimalLine;
                adapter.set_config(goalConfig);
                const auto move = adapter.mate_dfpn(*proofPos);
                const auto pv = adapter.get_pv();
                std::cerr << "line=" << index + 1 << " status=" << (move.is_ok() ? "mate" : "unknown") << '\n';
                std::cout << index++ << '\t' << adapter.get_nodes_searched() << '\t'
                          << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                              && proofPos->sfen() == before) << '\t'
                          << (move.is_ok() ? USIEngine::move(pv) : "none") << '\n';
                continue;
            }
            if (classifyHistoryMode)
            {
                ExactRepetitionHistory path;
                const auto status = path.start(*pos, replayedHistory, 16, 5);
                std::cout << index++ << '\t' << history_status_name(status) << '\t'
                          << fourfold_check_name(path.last_fourfold_check()) << '\t'
                          << repetition_status_name(pos->is_repetition(0)) << '\t'
                          << (pos->side_to_move() == BLACK ? "black" : "white") << '\n';
                continue;
            }
            if (guidedMode)
            {
                HistoryGuidedProof guided;
                guided.alloc(hashMiB);
                std::atomic<bool> stop{false};
                const auto result = guided.run(sfen == StartSFEN, sfen, replayedMoves, *proofPos, boundedPlies,
                                               nodeLimit, fullHistoryLimit, stop, true);
                const auto& line = result.proof.line;
                std::cerr << "line=" << index + 1 << " status=" << proof_line_status_name(line.status)
                          << " gps-nodes=" << result.gps_nodes << " hint-used=" << result.proof.root_hint_used
                          << " progress=" << guided.nodes_searched() << " line-hints=" << result.line_hint_uses << '\n';
                std::cout << index++ << '\t' << result.proof.nodes << '\t'
                          << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                              && proofPos->sfen() == before) << '\t'
                          << (line.status == ProofLineStatus::Complete ? USIEngine::move(line.moves) : "none") << '\n';
                continue;
            }
            if (historyDfpnMode)
            {
                if (solverHistoryDfpn)
                {
                    HistoryDfpnSolver adapter;
                    adapter.set_history(sfen == StartSFEN, sfen, replayedMoves, true);
                    Mate::Dfpn::MateConfig config;
                    config.max_nodes = nodeLimit;
                    config.max_depth = boundedPlies;
                    config.goal = Mate::Dfpn::MateGoal::OptimalLine;
                    if (timedIterativeSolver) {
                        adapter.set_iterative_test(true);
                        adapter.alloc(hashMiB);
                        adapter.set_tree_node_limit(historyTreeNodes);
                        const char* time = std::getenv("GPS_CORPUS_MATE_TIME_MS");
                        const char* goal = std::getenv("GPS_CORPUS_MATE_GOAL");
                        config.max_time_ms = time ? std::strtoull(time, nullptr, 10) : 0;
                        config.goal = goal && std::string(goal) == "PreferShort"
                                    ? Mate::Dfpn::MateGoal::PreferShort : Mate::Dfpn::MateGoal::OptimalLine;
                    }
                    adapter.set_config(config);
                    const auto move = adapter.mate_dfpn(*proofPos);
                    const auto pv = adapter.get_pv();
                    std::cerr << "line=" << index + 1 << " status=" << (move.is_ok() ? "mate" : "unknown") << '\n';
                    std::cout << index++ << '\t' << adapter.get_nodes_searched() << '\t'
                              << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                                  && proofPos->sfen() == before) << '\t'
                              << (move.is_ok() ? USIEngine::move(pv) : "none") << '\t'
                              << (move.is_ok() ? USIEngine::move(pv) : "none") << '\n';
                    continue;
                }
                HistoryDfpnPrototype prototype;
                if (pairedHistoryDfpn)
                {
#if defined(GPS_DFPN_REFUTATION_STUDY) && defined(GPS_DFPN_LONG_DEPTH_STUDY)
                    if (autoPairHistoryDfpn) {
                        std::atomic<bool> stopped{false};
                        const auto stopAfterWitness = +[](void* context) {
                            static_cast<std::atomic<bool>*>(context)->store(true, std::memory_order_relaxed);
                        };
                        HistoryDfpnPairedSearch pairedSearch;
                        std::atomic<bool> done{false}, ready{false};
                        std::size_t observations = 0;
                        bool progressValid = true;
                        std::thread reader;
                        if (autoPairProgressHistoryDfpn) {
                            reader = std::thread([&] {
                                std::uint64_t previous = 0;
                                ready.store(true, std::memory_order_release);
                                while (!done.load(std::memory_order_acquire)) {
                                    const auto current = pairedSearch.nodes_searched();
                                    if (current < previous || current > nodeLimit) progressValid = false;
                                    previous = current;
                                    ++observations;
                                }
                            });
                            while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
                        }
                        const auto runSearch = [&] {
                            return pairedSearch.run(*proofPos, replayedHistory, pairedDepth,
                                nodeLimit, historyTreeNodes, fullHistoryLimit, historyTreeBytes,
                                historyMateCertificateNodes, historyRefutationCertificateNodes,
                                &stopped, autoPairStopHistoryDfpn ? stopAfterWitness : nullptr, &stopped, historyCandidateBytes
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                , historyCertificateBytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                );
                        };
                        auto result = runSearch();
                        if (autoPairProgressHistoryDfpn) {
                            done.store(true, std::memory_order_release);
                            reader.join();
                            if (!progressValid || !observations || pairedSearch.nodes_searched() != result.nodes) return 1;
                            std::cerr << "progress-observations=" << observations << ' ';
                            pairedSearch.reset_progress();
                            if (pairedSearch.nodes_searched()) return 1;
                            const auto repeated = runSearch();
                            if (repeated.nodes != result.nodes || pairedSearch.nodes_searched() != repeated.nodes
                                || repeated.mate.status != result.mate.status || repeated.mate.witness != result.mate.witness
                                || repeated.verification.line_status != result.verification.line_status
                                || repeated.verification.line != result.verification.line) return 1;
                            pairedSearch.reset_progress();
                            if (pairedSearch.nodes_searched()) return 1;
                        }
                        const auto& checked = result.verification;
                        // 試験用: 制限付き領域のビューとvectorで同じ証明検証・手順を得る。
                        if (std::getenv("GPS_CORPUS_PAIRED_FLAT_VIEW")
                            && checked.line_status == PairedLineStatus::Complete) {
                            const auto& mate = result.mate_certificate.nodes;
                            const auto& ref = result.refutation_certificate.nodes;
                            auto edges = [](const auto& nodes) {
                                std::size_t count = 0;
                                for (const auto& node : nodes) count += node.children.size();
                                return count;
                            };
                            const auto mateEdges = edges(mate), refEdges = edges(ref);
                            // この窓口は自分で生成した制限付き試験データだけを受け取る。
                            if (mate.size() > nodeLimit || ref.size() > nodeLimit
                                || mateEdges > nodeLimit || refEdges > nodeLimit) return 1;
                            const auto bytes = (mate.size() + ref.size()) * sizeof(HistoryMateCertificateNode)
                                             + (mateEdges + refEdges) * sizeof(std::size_t) + 1024;
                            BoundedArena flatArena(bytes);
                            BoundedCertificateScratch flatMate(flatArena, mate.size(), mateEdges);
                            BoundedCertificateScratch flatRef(flatArena, std::max<std::size_t>(1, ref.size()), refEdges);
                            auto copyTree = [](const auto& nodes, auto& flat) {
                                for (std::size_t i = 0; i < nodes.size(); ++i) {
                                    std::size_t index;
                                    if (!flat.append(nodes[i].move, nodes[i].children.size(), index) || index != i) return false;
                                }
                                for (std::size_t i = 0; i < nodes.size(); ++i)
                                    for (std::size_t j = 0; j < nodes[i].children.size(); ++j)
                                        if (!flat.set_child(i, j, nodes[i].children[j])) return false;
                                return flat.complete();
                            };
                            if (!copyTree(mate, flatMate) || (!ref.empty() && !copyTree(ref, flatRef))) return 1;
                            HistoryPairedCertificateVerifier flatVerifier;
                            const auto flat = result.target_depth == 1
                                ? flatVerifier.run_one_ply_view(*proofPos, replayedHistory, flatMate, nodeLimit, fullHistoryLimit)
                                : flatVerifier.run_view(*proofPos, replayedHistory, flatMate, flatRef,
                                                        result.target_depth - 2, nodeLimit, fullHistoryLimit);
                            if (flat.mate_status != checked.mate_status || flat.refutation_status != checked.refutation_status
                                || flat.line_status != checked.line_status || flat.mate_nodes != checked.mate_nodes
                                || flat.refutation_nodes != checked.refutation_nodes || flat.line != checked.line) return 1;
                            // 上限・停止や範囲外の子を持つビューも確定として受け取らない。
                            std::atomic<bool> flatStop{true};
                            const auto stopped = flatVerifier.run_one_ply_view(*proofPos, replayedHistory, flatMate,
                                                                               nodeLimit, fullHistoryLimit, &flatStop);
                            if (stopped.line_status != PairedLineStatus::Stopped || !stopped.line.empty()) return 1;
                            const auto limited = flatVerifier.run_one_ply_view(*proofPos, replayedHistory, flatMate,
                                                                               1, fullHistoryLimit);
                            if (limited.line_status == PairedLineStatus::Complete || !limited.line.empty()) return 1;
                            struct InvalidRootView {
                                const BoundedCertificateScratch& tree;
                                std::size_t size() const { return tree.size(); }
                                Move move(std::size_t i) const { return tree.move(i); }
                                std::size_t child_count(std::size_t i) const { return tree.child_count(i); }
                                std::size_t child(std::size_t i, std::size_t j) const {
                                    return i == 0 && j == 0 ? size() : tree.child(i, j);
                                }
                            };
                            if (result.target_depth > 1) {
                                HistoryRefutationCertificateVerifier invalidVerifier;
                                if (invalidVerifier.run_view(*proofPos, replayedHistory, InvalidRootView{flatRef},
                                                             result.target_depth - 2, nodeLimit, fullHistoryLimit)
                                    != HistoryMateCertificateStatus::Invalid) return 1;
                                // visitedの領域不足、ちょうどの大きさ、異常入力と停止を確認する。
                                std::vector<std::uint8_t> scratch(flatRef.size() + 2, 0xff);
                                auto* scratchData = scratch.data() + 1;
                                const auto scratchSize = flatRef.size();
                                HistoryRefutationCertificateVerifier boundedVerifier;
                                const auto bounded = [&](const auto& view, std::size_t bytes,
                                                         const std::atomic<bool>* stop = nullptr) {
                                    return boundedVerifier.run_view_bounded(*proofPos, replayedHistory, view,
                                        result.target_depth - 2, nodeLimit, fullHistoryLimit,
                                        scratchData, bytes, stop);
                                };
                                if (bounded(flatRef, scratchSize - 1) != HistoryMateCertificateStatus::MemoryLimit
                                    || boundedVerifier.nodes_searched() != 0
                                    || bounded(flatRef, scratchSize) != HistoryMateCertificateStatus::Verified
                                    || boundedVerifier.nodes_searched() != checked.refutation_nodes
                                    || scratch.front() != 0xff || scratch.back() != 0xff
                                    || bounded(InvalidRootView{flatRef}, scratchSize) != HistoryMateCertificateStatus::Invalid
                                    || bounded(flatRef, scratchSize, &flatStop) != HistoryMateCertificateStatus::Stopped
                                    || boundedVerifier.run_view_bounded(*proofPos, replayedHistory, flatRef,
                                        result.target_depth - 2, nodeLimit, fullHistoryLimit, nullptr, scratchSize)
                                        != HistoryMateCertificateStatus::MemoryLimit)
                                    return 1;
                                const RefutationVisitedScratch visited{scratchData, scratchSize};
                                const auto pairedBounded = flatVerifier.run_view(*proofPos, replayedHistory, flatMate, flatRef,
                                    result.target_depth - 2, nodeLimit, fullHistoryLimit, nullptr, &visited);
                                if (pairedBounded.mate_status != flat.mate_status
                                    || pairedBounded.refutation_status != flat.refutation_status
                                    || pairedBounded.line_status != flat.line_status || pairedBounded.line != flat.line
                                    || pairedBounded.mate_nodes != flat.mate_nodes
                                    || pairedBounded.refutation_nodes != flat.refutation_nodes) return 1;
                                const RefutationVisitedScratch shortVisited{scratchData, scratchSize - 1};
                                const auto pairedLimited = flatVerifier.run_view(*proofPos, replayedHistory, flatMate, flatRef,
                                    result.target_depth - 2, nodeLimit, fullHistoryLimit, nullptr, &shortVisited);
                                if (pairedLimited.refutation_status != HistoryMateCertificateStatus::MemoryLimit
                                    || pairedLimited.line_status == PairedLineStatus::Complete || !pairedLimited.line.empty()) return 1;
                                struct StopDuringView {
                                    const BoundedCertificateScratch& tree;
                                    std::atomic<bool>& stop;
                                    std::size_t size() const { return tree.size(); }
                                    Move move(std::size_t i) const {
                                        if (i) stop.store(true, std::memory_order_relaxed);
                                        return tree.move(i);
                                    }
                                    std::size_t child_count(std::size_t i) const { return tree.child_count(i); }
                                    std::size_t child(std::size_t i, std::size_t j) const { return tree.child(i, j); }
                                };
                                std::atomic<bool> duringStop{false};
                                const auto rootBefore = proofPos->sfen();
                                if (bounded(StopDuringView{flatRef, duringStop}, scratchSize, &duringStop)
                                        != HistoryMateCertificateStatus::Stopped
                                    || !duringStop.load(std::memory_order_relaxed) || proofPos->sfen() != rootBefore)
                                    return 1;
                            }
                            std::cerr << "flat-view=verified ";
                        }
#if defined(GPS_DFPN_FLAT_CERTIFICATE_STUDY)
                        if (std::getenv("GPS_CORPUS_PAIRED_DIRECT_FLAT")
                            && checked.line_status == PairedLineStatus::Complete) {
                            const auto same_tree = [](const auto& vector, const auto& flat) {
                                if (vector.size() != flat.size()) return false;
                                for (std::size_t i = 0; i < vector.size(); ++i) {
                                    if (vector[i].move != flat.move(i) || vector[i].children.size() != flat.child_count(i)) return false;
                                    for (std::size_t j = 0; j < vector[i].children.size(); ++j)
                                        if (vector[i].children[j] != flat.child(i, j)) return false;
                                }
                                return true;
                            };
                            std::size_t completeNodes = 0;
                            const auto verify_export = [&](int depth, bool expectMate, std::size_t bytes,
                                                           std::size_t maxNodes, HistoryFlatCertificateStatus expected,
                                                           bool withVector = true) {
                                std::atomic<std::size_t> used{0};
                                BoundedArena exportArena(bytes, &used);
                                HistoryFlatCertificateExport flat{&exportArena, maxNodes};
                                HistoryMateCertificateExport vectorMate, vectorRef;
                                vectorMate.max_nodes = vectorRef.max_nodes = historyTreeNodes;
                                HistoryDfpnPrototype direct;
                                const auto directResult = direct.run(*proofPos, replayedHistory, depth, nodeLimit,
                                    historyTreeNodes, fullHistoryLimit, &stopped, false, true, historyTreeBytes,
                                    nullptr, nullptr, expectMate && withVector ? &vectorMate : nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                    , historyCertificateBytes
#endif
                                    , !expectMate && withVector ? &vectorRef : nullptr,
                                    expectMate ? &flat : nullptr, expectMate ? nullptr : &flat);
                                if (directResult.status != (expectMate ? HistoryDfpnStatus::Mate
                                                                      : HistoryDfpnStatus::RefutedWithinDepth)
                                    || flat.status != expected) return false;
                                if (expected == HistoryFlatCertificateStatus::Complete) {
                                    if (!flat.tree || !flat.tree->complete()
                                        || (withVector && !same_tree(expectMate ? vectorMate.nodes : vectorRef.nodes, *flat.tree))) return false;
                                    completeNodes = flat.tree->size();
                                    if (expectMate) {
                                        HistoryMateCertificateVerifier verifier;
                                        if (verifier.run_view(*proofPos, replayedHistory, *flat.tree, depth,
                                                              nodeLimit, fullHistoryLimit)
                                            != HistoryMateCertificateStatus::Verified) return false;
                                    } else {
                                        std::vector<std::uint8_t> scratch(completeNodes);
                                        HistoryRefutationCertificateVerifier verifier;
                                        if (verifier.run_view_bounded(*proofPos, replayedHistory, *flat.tree, depth,
                                                nodeLimit, fullHistoryLimit, scratch.data(), scratch.size())
                                            != HistoryMateCertificateStatus::Verified) return false;
                                    }
                                    flat.tree.reset();
                                    return used.load(std::memory_order_relaxed) == 0;
                                }
                                return !flat.tree && used.load(std::memory_order_relaxed) == 0;
                            };
                            if (!verify_export(result.target_depth, true, 16777216, historyTreeNodes,
                                               HistoryFlatCertificateStatus::Complete)) return 1;
                            const auto mateNodes = completeNodes;
                            if (mateNodes < 2
                                || !verify_export(result.target_depth, true, 0, historyTreeNodes,
                                                  HistoryFlatCertificateStatus::MemoryLimit)
                                || !verify_export(result.target_depth, true, 128, historyTreeNodes,
                                                  HistoryFlatCertificateStatus::MemoryLimit)
                                || !verify_export(result.target_depth, true, 16777216, mateNodes - 1,
                                                  HistoryFlatCertificateStatus::NodeLimit)
                                || !verify_export(result.target_depth, true, 16777216, mateNodes,
                                                  HistoryFlatCertificateStatus::Complete, false)) return 1;
                            if (result.target_depth > 1) {
                                if (!verify_export(result.target_depth - 2, false, 16777216, historyTreeNodes,
                                                   HistoryFlatCertificateStatus::Complete)) return 1;
                                const auto refNodes = completeNodes;
                                if (refNodes < 2
                                    || !verify_export(result.target_depth - 2, false, 0, historyTreeNodes,
                                                      HistoryFlatCertificateStatus::MemoryLimit)
                                    || !verify_export(result.target_depth - 2, false, 128, historyTreeNodes,
                                                      HistoryFlatCertificateStatus::MemoryLimit)
                                    || !verify_export(result.target_depth - 2, false, 16777216, refNodes - 1,
                                                      HistoryFlatCertificateStatus::NodeLimit)
                                    || !verify_export(result.target_depth - 2, false, 16777216, refNodes,
                                                      HistoryFlatCertificateStatus::Complete, false)) return 1;
                            }
                            {
                                std::atomic<std::size_t> flatUsed{0};
                                BoundedArena arena(16777216, &flatUsed);
                                HistoryDfpnPairedFlatSearch search;
                                {
                                    std::atomic<bool> done{false}, ready{false}, valid{true};
                                    std::thread progress([&] {
                                        std::uint64_t previous = 0;
                                        ready.store(true, std::memory_order_release);
                                        while (!done.load(std::memory_order_acquire)) {
                                            const auto current = search.nodes_searched();
                                            if (current < previous || current > nodeLimit) valid.store(false);
                                            previous = current;
                                        }
                                    });
                                    while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
                                    const auto directPair = search.run(*proofPos, replayedHistory, pairedDepth,
                                        nodeLimit, historyTreeNodes, fullHistoryLimit, historyTreeBytes, arena,
                                        historyMateCertificateNodes, historyRefutationCertificateNodes, &stopped);
                                    done.store(true, std::memory_order_release);
                                    progress.join();
                                    if (directPair.nodes != result.nodes || directPair.initial_depth != result.initial_depth
                                        || directPair.target_depth != result.target_depth
                                        || directPair.verification.mate_status != checked.mate_status
                                        || directPair.verification.refutation_status != checked.refutation_status
                                        || directPair.verification.line_status != checked.line_status
                                        || directPair.verification.line != checked.line || !valid.load()
                                        || search.nodes_searched() != directPair.nodes) {
                                        std::cerr << "direct-pair mismatch: nodes=" << directPair.nodes << '/' << result.nodes
                                            << " depth=" << directPair.initial_depth << ',' << directPair.target_depth
                                            << '/' << result.initial_depth << ',' << result.target_depth
                                            << " exports=" << int(directPair.mate_certificate.status) << ','
                                            << int(directPair.refutation_certificate.status) << " checks="
                                            << int(directPair.verification.mate_status) << ','
                                            << int(directPair.verification.refutation_status) << ','
                                            << int(directPair.verification.line_status) << '\n';
                                        return 1;
                                    }
                                    search.reset_progress();
                                    if (search.nodes_searched() != 0) return 1;
                                }
                                if (flatUsed.load(std::memory_order_relaxed) != 0) return 1;
                                if (result.target_depth == 1) {
                                    BoundedArena noMemory(0);
                                    const auto limited = search.run(*proofPos, replayedHistory, pairedDepth,
                                        nodeLimit, historyTreeNodes, fullHistoryLimit, historyTreeBytes, noMemory,
                                        historyMateCertificateNodes, historyRefutationCertificateNodes, &stopped);
                                    if (limited.mate_certificate.status != HistoryFlatCertificateStatus::MemoryLimit
                                        || limited.verification.line_status == PairedLineStatus::Complete) return 1;
                                    const auto nodeLimited = search.run(*proofPos, replayedHistory, pairedDepth,
                                        1, historyTreeNodes, fullHistoryLimit, historyTreeBytes, arena,
                                        historyMateCertificateNodes, historyRefutationCertificateNodes, &stopped);
                                    if (nodeLimited.nodes > 1 || nodeLimited.verification.line_status == PairedLineStatus::Complete)
                                        return 1;
                                    std::atomic<bool> alreadyStopped{true};
                                    const auto interrupted = search.run(*proofPos, replayedHistory, pairedDepth,
                                        nodeLimit, historyTreeNodes, fullHistoryLimit, historyTreeBytes, arena,
                                        historyMateCertificateNodes, historyRefutationCertificateNodes, &alreadyStopped);
                                    if (interrupted.verification.line_status == PairedLineStatus::Complete) return 1;
                                }
                            }
                            std::cerr << "direct-flat=verified ";
                        }
#endif
                        std::cerr << "candidate-depth=" << result.initial_depth
                                  << " final-candidate-depth=" << result.target_depth
                                  << " shorter-search-nodes=" << result.shorter_nodes
                                  << " candidate-memory-limited=" << (result.candidate_status == CertificateCandidateStatus::MemoryLimit)
                                  << " mate-export=" << certificate_export_name(result.mate_certificate.status)
                                  << " refutation-export=" << certificate_export_name(result.refutation_certificate.status) << ' ';
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
                        const auto& mateStudy = result.mate_study;
                        const auto& refStudy = result.refutation_study;
                        std::cerr << "mate-cert-probes=" << mateStudy.probes << " mate-cert-hits=" << mateStudy.hits
                                  << " mate-cert-applied=" << mateStudy.applied << " mate-cert-probe-nodes=" << mateStudy.probe_nodes
                                  << " mate-cert-store-nodes=" << mateStudy.store_nodes
                                  << " ref-cert-probes=" << refStudy.probes << " ref-cert-hits=" << refStudy.hits
                                  << " ref-cert-applied=" << refStudy.applied << " ref-cert-probe-nodes=" << refStudy.probe_nodes
                                  << " ref-cert-store-nodes=" << refStudy.store_nodes << ' ';
#endif
                        if (result.target_depth == 1
                            || result.refutation.status == HistoryDfpnStatus::RefutedWithinDepth) {
                            std::cerr << "mate-check-nodes=" << checked.mate_nodes
                                      << " refutation-check-nodes=" << checked.refutation_nodes << ' ';
                        }
                        std::cerr << "line=" << index + 1 << " paired="
                                  << (checked.line_status == PairedLineStatus::Complete ? "candidate" : "unresolved")
                                  << " mate-nodes=" << result.mate.nodes << " refutation-nodes="
                                  << (result.refutation.status == HistoryDfpnStatus::Mate ? 0 : result.refutation.nodes) << '\n';
                        std::cout << index++ << '\t' << result.nodes << '\t'
                                  << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                                      && proofPos->sfen() == before) << '\t'
                                  << (result.mate.status == HistoryDfpnStatus::Mate ? USIEngine::move(result.mate.witness) : "none") << '\t'
                                  << (checked.line_status == PairedLineStatus::Complete ? USIEngine::move(checked.line) : "none") << '\n';
                        if (checked.line_status == PairedLineStatus::Complete) {
                            const auto dump = [](const char* label, const auto& nodes) {
                                for (std::size_t i = 0; i < nodes.size(); ++i) {
                                    std::cout << label << '\t' << i << '\t' << (i ? USIEngine::move(nodes[i].move) : "root");
                                    for (const auto child : nodes[i].children) std::cout << '\t' << child;
                                    std::cout << '\n';
                                }
                            };
                            dump("paired-mate", result.mate_certificate.nodes);
                            dump("paired-refutation", result.refutation_certificate.nodes);
                        }
                        continue;
                    }
                    HistoryMateCertificateExport mateCertificate, refutation;
                    mateCertificate.max_nodes = 100000;
                    refutation.max_nodes = 5000000;
                    const auto mateResult = prototype.run(*proofPos, replayedHistory, pairedDepth, nodeLimit,
                        historyTreeNodes, fullHistoryLimit, nullptr, false, true, historyTreeBytes,
                        nullptr, nullptr, &mateCertificate
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                        , historyCertificateBytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                        , nullptr);
                    auto total = mateResult.nodes;
                    HistoryDfpnResult refutationResult;
                    std::vector<Move> line;
                    auto lineStatus = PairedLineStatus::Invalid;
                    const int targetDepth = pairedDepth;
                    if (mateResult.status == HistoryDfpnStatus::Mate
                        && mateCertificate.status == HistoryMateCertificateExportStatus::Complete
                        && targetDepth >= 3 && (targetDepth & 1) && total < nodeLimit) {
                        refutationResult = prototype.run(*proofPos, replayedHistory, targetDepth - 2, nodeLimit - total,
                            historyTreeNodes, fullHistoryLimit, nullptr, false, true, historyTreeBytes,
                            nullptr, nullptr, nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                            , historyCertificateBytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                            , &refutation);
                        total += refutationResult.nodes;
                        if (!pairedBudgetHistoryDfpn && refutationResult.status == HistoryDfpnStatus::RefutedWithinDepth
                            && refutation.status == HistoryMateCertificateExportStatus::Complete)
                            lineStatus = combine_verified_history_certificates(mateCertificate.nodes, refutation.nodes, 21, line);
                    }
                    if (pairedBudgetHistoryDfpn && refutationResult.status == HistoryDfpnStatus::RefutedWithinDepth
                        && refutation.status == HistoryMateCertificateExportStatus::Complete) {
                        // 探索と両方の検証で同じ上限を使う。検証途中は最善手順を返さない。
                        HistoryPairedCertificateVerifier pairVerifier;
                        auto checked = pairVerifier.run(*proofPos, replayedHistory,
                            mateCertificate.nodes, refutation.nodes, targetDepth - 2, nodeLimit - total, fullHistoryLimit);
                        if (pairVerifier.nodes_searched() != checked.mate_nodes + checked.refutation_nodes) return 1;
                        total += checked.mate_nodes + checked.refutation_nodes;
                        lineStatus = checked.line_status;
                        line = std::move(checked.line);
                        std::cerr << "mate-check-nodes=" << checked.mate_nodes
                                  << " refutation-check-nodes=" << checked.refutation_nodes << ' ';
                    }
                    if (pairedVerifyHistoryDfpn && lineStatus == PairedLineStatus::Complete) {
                        // この比較窓口では検証ノードは探索上限とは別に計上する。
                        std::vector<HistoryMateCertificateNode> shape(3);
                        shape[0].children = {1};
                        shape[1].children = {2};
                        std::atomic<bool> shapeStopped{true};
                        if (history_certificate_candidate_bound(shape, 2) != 2
                            || history_certificate_candidate_bound(shape, 1) != -1
                            || history_certificate_candidate_bound(shape, 2, &shapeStopped) != -1) return 1;
                        const auto boundedShape = bounded_certificate_candidate(shape, 2, 4096);
                        if (boundedShape.status != CertificateCandidateStatus::Complete || boundedShape.depth != 2
                            || bounded_certificate_candidate(shape, 2, 0).status != CertificateCandidateStatus::MemoryLimit
                            || bounded_certificate_candidate(shape, 2, 4096, &shapeStopped).status != CertificateCandidateStatus::Stopped)
                            return 1;
                        shape[2].children = {1};
                        if (history_certificate_candidate_bound(shape, 3) != -1
                            || bounded_certificate_candidate(shape, 3, 4096).status != CertificateCandidateStatus::Invalid) return 1;
                        shape[2].children.clear();
                        shape[0].children.push_back(1);
                        if (history_certificate_candidate_bound(shape, 3) != -1
                            || bounded_certificate_candidate(shape, 3, 4096).status != CertificateCandidateStatus::Invalid) return 1;
                        shape[0].children = {3};
                        if (history_certificate_candidate_bound(shape, 3) != -1
                            || bounded_certificate_candidate(shape, 3, 4096).status != CertificateCandidateStatus::Invalid) return 1;
                        shape[0].children.clear();
                        if (history_certificate_candidate_bound(shape, 3) != -1
                            || bounded_certificate_candidate(shape, 3, 4096).status != CertificateCandidateStatus::Invalid) return 1;
                        HistoryMateCertificateVerifier mateVerifier;
                        HistoryRefutationCertificateVerifier refutationVerifier;
                        auto monitored = [](auto& verifier, std::uint64_t limit, auto&& run) {
                            std::atomic<bool> done{false};
                            std::atomic<bool> ready{false};
                            bool valid = true;
                            std::thread reader([&] {
                                std::uint64_t previous = 0;
                                ready.store(true, std::memory_order_release);
                                while (!done.load(std::memory_order_acquire)) {
                                    const auto current = verifier.nodes_searched();
                                    if (current < previous || current > limit) valid = false;
                                    previous = current;
                                }
                            });
                            while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
                            const auto status = run();
                            done.store(true, std::memory_order_release);
                            reader.join();
                            return std::make_pair(status, valid);
                        };
                        const auto mate = monitored(mateVerifier, mateCertificate.nodes.size(), [&] {
                            return mateVerifier.run(*proofPos, replayedHistory, mateCertificate.nodes,
                                23, mateCertificate.nodes.size(), fullHistoryLimit);
                        });
                        const auto ref = monitored(refutationVerifier, refutation.nodes.size(), [&] {
                            return refutationVerifier.run(*proofPos, replayedHistory, refutation.nodes,
                                21, refutation.nodes.size(), fullHistoryLimit);
                        });
                        const auto mateStatus = mate.first;
                        const auto refStatus = ref.first;
                        if (mateStatus != HistoryMateCertificateStatus::Verified || mateVerifier.mate_bound() > 23
                            || refStatus != HistoryMateCertificateStatus::Verified
                            || !mate.second || !ref.second || mateVerifier.nodes_searched() != mateCertificate.nodes.size()
                            || refutationVerifier.nodes_searched() != refutation.nodes.size()
                            || refutation.nodes[0].children.empty()) return 1;
                        HistoryPairedCertificateVerifier pairVerifier;
                        const auto pairLimit = mateCertificate.nodes.size() + refutation.nodes.size();
                        const auto pair = monitored(pairVerifier, pairLimit, [&] {
                            return pairVerifier.run(*proofPos, replayedHistory, mateCertificate.nodes,
                                refutation.nodes, 21, pairLimit, fullHistoryLimit);
                        });
                        if (!pair.second || pair.first.line_status != PairedLineStatus::Complete
                            || pair.first.line != line || pairVerifier.nodes_searched() != pairLimit) return 1;
                        pairVerifier.reset_progress();
                        const auto pairLimited = monitored(pairVerifier, 1, [&] {
                            return pairVerifier.run(*proofPos, replayedHistory, mateCertificate.nodes,
                                refutation.nodes, 21, 1, fullHistoryLimit);
                        });
                        if (!pairLimited.second || pairLimited.first.line_status == PairedLineStatus::Complete
                            || pairVerifier.nodes_searched() != 1) return 1;
                        pairVerifier.reset_progress();
                        if (pairVerifier.nodes_searched()) return 1;
                        const auto removed = refutation.nodes[0].children.back();
                        refutation.nodes[0].children.pop_back();
                        const auto damaged = refutationVerifier.run(*proofPos, replayedHistory, refutation.nodes,
                            21, refutation.nodes.size(), fullHistoryLimit);
                        const auto damagedPair = verify_history_certificate_pair(*proofPos, replayedHistory,
                            mateCertificate.nodes, refutation.nodes, 21,
                            mateCertificate.nodes.size() + refutation.nodes.size(), fullHistoryLimit);
                        refutation.nodes[0].children.push_back(removed);
                        const auto limited = refutationVerifier.run(*proofPos, replayedHistory, refutation.nodes,
                            21, 1, fullHistoryLimit);
                        std::atomic<bool> stopped{true};
                        const auto interrupted = refutationVerifier.run(*proofPos, replayedHistory, refutation.nodes,
                            21, refutation.nodes.size(), fullHistoryLimit, &stopped);
                        const auto interruptedPair = verify_history_certificate_pair(*proofPos, replayedHistory,
                            mateCertificate.nodes, refutation.nodes, 21, 1, fullHistoryLimit, &stopped);
                        const auto emptyPair = verify_history_certificate_pair(*proofPos, replayedHistory,
                            mateCertificate.nodes, refutation.nodes, 21, 0, fullHistoryLimit);
                        if (damaged != HistoryMateCertificateStatus::Invalid
                            || limited != HistoryMateCertificateStatus::NodeLimit
                            || interrupted != HistoryMateCertificateStatus::Stopped
                            || damagedPair.refutation_status != HistoryMateCertificateStatus::Invalid
                            || damagedPair.line_status == PairedLineStatus::Complete || !damagedPair.line.empty()
                            || interruptedPair.line_status != PairedLineStatus::Stopped || !interruptedPair.line.empty()
                            || interruptedPair.mate_nodes || interruptedPair.refutation_nodes
                            || emptyPair.line_status == PairedLineStatus::Complete || !emptyPair.line.empty()
                            || emptyPair.mate_nodes || emptyPair.refutation_nodes) return 1;
                        mateVerifier.reset_progress();
                        refutationVerifier.reset_progress();
                        if (mateVerifier.nodes_searched() || refutationVerifier.nodes_searched()) return 1;
                        std::cerr << "mate-validation=verified refutation-validation=verified ";
                    }
                    // 木の独立検証は呼び出し側で行う。ここでは最善性を主張しない。
                    std::cerr << "line=" << index + 1 << " paired="
                              << (lineStatus == PairedLineStatus::Complete ? "candidate" : "unresolved")
                              << " mate-nodes=" << mateResult.nodes << " refutation-nodes=" << refutationResult.nodes << '\n';
                    std::cout << index++ << '\t' << total << '\t'
                              << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                                  && proofPos->sfen() == before) << '\t'
                              << (mateResult.status == HistoryDfpnStatus::Mate ? USIEngine::move(mateResult.witness) : "none") << '\t'
                              << (lineStatus == PairedLineStatus::Complete ? USIEngine::move(line) : "none") << '\n';
                    const auto dump = [](const char* label, const auto& nodes) {
                        for (std::size_t i = 0; i < nodes.size(); ++i) {
                            std::cout << label << '\t' << i << '\t' << (i ? USIEngine::move(nodes[i].move) : "root");
                            for (const auto child : nodes[i].children) std::cout << '\t' << child;
                            std::cout << '\n';
                        }
                    };
                    if (lineStatus == PairedLineStatus::Complete) {
                        dump("paired-mate", mateCertificate.nodes);
                        dump("paired-refutation", refutation.nodes);
                    }
#else
                    std::cerr << "line=" << index + 1 << " paired=unsupported\n";
                    std::cout << index++ << "\t0\t1\tnone\tnone\n";
#endif // defined(GPS_DFPN_REFUTATION_STUDY) && defined(GPS_DFPN_LONG_DEPTH_STUDY)
                    continue;
                }
                if (iterativeHistoryDfpn)
                {
                    std::atomic<bool> stop{false};
                    auto stop_after_witness = [](void* context) {
                        static_cast<std::atomic<bool>*>(context)->store(true, std::memory_order_relaxed);
                    };
                    HistoryDfpnIterative iterative;
                    std::atomic<bool> done{false};
                    bool validProgress = true;
                    std::uint64_t observations = 0;
                    std::thread monitor;
                    if (iterativeProgressHistoryDfpn)
                        monitor = std::thread([&] {
                            std::uint64_t previous = 0;
                            while (!done.load(std::memory_order_acquire)) {
                                const auto current = iterative.nodes_searched();
                                if (current < previous || current > nodeLimit) validProgress = false;
                                previous = current;
                                ++observations;
                            }
                        });
                    const auto result = iterative.run(*proofPos, replayedHistory,
                        boundedPlies, nodeLimit, historyTreeNodes, fullHistoryLimit, &stop, historyTreeBytes,
                        50000, iterativeStopHistoryDfpn ? +stop_after_witness : nullptr, &stop,
                        iterativeLateHistoryDfpn || iterativeMidHistoryDfpn ? 100000 : 0, 11,
                        iterativeMidHistoryDfpn ? 13 : HistoryDfpnPrototype::FrontierTestMaxPlies);
                    done.store(true, std::memory_order_release);
                    if (monitor.joinable()) monitor.join();
                    if (iterativeProgressHistoryDfpn) {
                        if (!validProgress || iterative.nodes_searched() != result.nodes) return 1;
                        iterative.reset_progress();
                        if (iterative.nodes_searched() != 0) return 1;
                        const auto repeated = iterative.run(*proofPos, replayedHistory, boundedPlies, nodeLimit,
                            historyTreeNodes, fullHistoryLimit, &stop, historyTreeBytes);
                        if (iterative.nodes_searched() != repeated.nodes || repeated.nodes != result.nodes
                            || repeated.status != result.status || repeated.witness != result.witness
                            || repeated.optimal != result.optimal || repeated.optimal_line != result.optimal_line)
                            return 1;
                        std::cerr << "progress-observations=" << observations << ' ';
                    }
                    std::cerr << "line=" << index + 1 << " status=" << history_dfpn_status_name(result.status)
                              << " optimal=" << result.optimal << '\n';
                    std::cout << index++ << '\t' << result.nodes << '\t'
                              << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                                  && proofPos->sfen() == before) << '\t'
                              << (result.status == HistoryDfpnStatus::Mate ? USIEngine::move(result.witness) : "none") << '\t'
                              << (result.optimal ? USIEngine::move(result.optimal_line) : "none") << '\n';
                    continue;
                }
                HistoryMateCertificateExport certificate;
                certificate.max_nodes = 100000;
#if defined(GPS_DFPN_REFUTATION_STUDY)
                HistoryMateCertificateExport refutation;
                const char* refutationLimit = std::getenv("GPS_CORPUS_REFUTATION_NODES");
                refutation.max_nodes = refutationLimit ? std::strtoull(refutationLimit, nullptr, 10) : 5000000;
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
                const auto result = prototype.run(*proofPos, replayedHistory, boundedPlies, nodeLimit,
                                                  frontierHistoryDfpn ? historyTreeNodes : 100000,
                                                  fullHistoryLimit, nullptr, refineHistoryDfpn, frontierHistoryDfpn,
                                                  historyTreeBytes, nullptr, nullptr,
                                                  certificateHistoryDfpn ? &certificate : nullptr
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                                                  , historyCertificateBytes
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#if defined(GPS_DFPN_REFUTATION_STUDY)
                                                  , refutationHistoryDfpn ? &refutation : nullptr
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
                                                  );
                std::cerr << "line=" << index + 1 << " status=" << history_dfpn_status_name(result.status)
                          << " tree=" << result.tree_nodes << " optimal=" << result.optimal
                          << " proven-defenses=" << result.proven_defenses_skipped
                          << " refuted-attacks=" << result.refuted_attacks_skipped;
#if defined(GPS_DFPN_REFUTATION_STUDY)
                if (refutationHistoryDfpn)
                    std::cerr << " refutation-export=" << certificate_export_name(refutation.status)
                              << " refutation-nodes=" << refutation.nodes.size();
                if (verifyRefutationHistoryDfpn && result.status == HistoryDfpnStatus::RefutedWithinDepth) {
                    if (refutation.status != HistoryMateCertificateExportStatus::Complete) return 1;
                    HistoryRefutationCertificateVerifier verifier;
                    const auto status = verifier.run(*proofPos, replayedHistory, refutation.nodes,
                        boundedPlies, refutation.nodes.size(), fullHistoryLimit);
                    if (status != HistoryMateCertificateStatus::Verified
                        || verifier.nodes_searched() != refutation.nodes.size()) return 1;
                    const auto limited = verifier.run(*proofPos, replayedHistory, refutation.nodes,
                        boundedPlies, refutation.nodes.size() - 1, fullHistoryLimit);
                    std::atomic<bool> stopped{true};
                    const auto interrupted = verifier.run(*proofPos, replayedHistory, refutation.nodes,
                        boundedPlies, refutation.nodes.size(), fullHistoryLimit, &stopped);
                    if (limited != HistoryMateCertificateStatus::NodeLimit
                        || interrupted != HistoryMateCertificateStatus::Stopped) return 1;
                    refutation.nodes.push_back({Move::none(), {}});
                    const auto unreachable = verifier.run(*proofPos, replayedHistory, refutation.nodes,
                        boundedPlies, refutation.nodes.size(), fullHistoryLimit);
                    refutation.nodes.pop_back();
                    if (unreachable != HistoryMateCertificateStatus::Invalid) return 1;
                    if (!refutation.nodes[0].children.empty()) {
                        auto& children = refutation.nodes[0].children;
                        const auto child = children[0];
                        children[0] = refutation.nodes.size();
                        const auto invalidIndex = verifier.run(*proofPos, replayedHistory, refutation.nodes,
                            boundedPlies, refutation.nodes.size(), fullHistoryLimit);
                        children[0] = child;
                        if (invalidIndex != HistoryMateCertificateStatus::Invalid) return 1;
                        if (children.size() > 1) {
                            const auto second = children[1];
                            children[1] = child;
                            const auto duplicate = verifier.run(*proofPos, replayedHistory, refutation.nodes,
                                boundedPlies, refutation.nodes.size(), fullHistoryLimit);
                            children[1] = second;
                            if (duplicate != HistoryMateCertificateStatus::Invalid) return 1;
                        }
                    }
                    std::cerr << " refutation-verify=verified";
                }
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
                if (certificateHistoryDfpn)
                {
                    HistoryMateCertificateVerifier verifier;
                    const char* validation = "not-attempted";
                    if (certificate.status == HistoryMateCertificateExportStatus::Complete)
                        validation = certificate_validation_name(verifier.run(
                            *proofPos, replayedHistory, certificate.nodes, boundedPlies, 100000, fullHistoryLimit));
                    std::cerr << " certificate-export=" << certificate_export_name(certificate.status)
                              << " certificate-verify=" << validation
                              << " certificate-nodes=" << verifier.nodes_searched()
                              << " certificate-bound=" << verifier.mate_bound();
                    if (std::getenv("GPS_CORPUS_VERIFY_BORROWED")
                        && certificate.status == HistoryMateCertificateExportStatus::Complete) {
                        HistorySearchContext context(0, 0);
                        if (context.start(*proofPos, replayedHistory, proofPos->side_to_move(), fullHistoryLimit,
                                          static_cast<std::size_t>(boundedPlies)) != HistoryStatus::Ready)
                            return 1;
                        const auto pathSize = context.path_size();
                        const auto beforeFourfold = context.last_fourfold_check();
                        HistoryMateCertificateVerifier borrowed;
                        const auto status = borrowed.run_view_in_context(*proofPos, context,
                            HistoryMateCertificateVectorView{certificate.nodes}, boundedPlies, 100000);
                        if (std::string(validation) != "verified" || status != HistoryMateCertificateStatus::Verified
                            || borrowed.nodes_searched() != verifier.nodes_searched() || borrowed.mate_bound() != verifier.mate_bound()
                            || context.path_size() != pathSize || context.last_fourfold_check() != beforeFourfold
                            || !context.can_verify_certificate(*proofPos, boundedPlies) || proofPos->sfen() != before)
                            return 1;
                        std::cerr << " borrowed-verify=verified";
                    }
                }
#if defined(GPS_DFPN_REUSE_STUDY)
                const auto study = prototype.reuse_study_stats();
                std::cerr << " study-unique=" << study.unique << " study-repeated=" << study.repeated
                          << " study-same-depth=" << study.same_depth << " study-collisions=" << study.collisions
                          << " study-omitted=" << study.omitted;
#endif // defined(GPS_DFPN_REUSE_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_STUDY)
                const auto certStudy = prototype.certificate_study_stats();
                std::cerr << " cert-probes=" << certStudy.probes << " cert-hits=" << certStudy.hits
                          << " cert-different-history=" << certStudy.different_history
                          << " cert-applied=" << certStudy.applied
                          << " cert-applied-three=" << certStudy.applied_three
                          << " cert-applied-five=" << certStudy.applied_five
                          << " cert-confirmed=" << certStudy.confirmed << " cert-contradicted=" << certStudy.contradicted
                          << " cert-rejected=" << certStudy.rejected << " cert-limited=" << certStudy.limited
                          << " cert-stored=" << certStudy.stored << " cert-store-failed=" << certStudy.store_failed
                          << " cert-probe-nodes=" << certStudy.probe_nodes << " cert-store-nodes=" << certStudy.store_nodes
                          << " cert-hit-1=" << certStudy.hit_1 << " cert-hit-3=" << certStudy.hit_3
                          << " cert-hit-5=" << certStudy.hit_5 << " cert-hit-long=" << certStudy.hit_long
                          << " cert-partial-guard=" << certStudy.partial_optimal_rejections
                          << " cert-three-tree-limit=" << certStudy.three_tree_limit
                          << " cert-three-arena-limit=" << certStudy.three_arena_limit
                          << " cert-five-tree-limit=" << certStudy.five_tree_limit
                          << " cert-five-arena-limit=" << certStudy.five_arena_limit
                          << " cert-five-guard=" << certStudy.five_optimal_rejections;
                if (requestedMode == "historydfpn19certificateexport" || requestedMode == "historydfpn21certificate")
                    std::cerr << " cert-copied=" << certStudy.certificates_copied
                              << " cert-history-positions=" << certStudy.stored_history_positions
                              << " cert-history-position-bytes=" << sizeof(ExactHistoryPosition)
#if defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
                              << " cert-history-tracked=0";
#else
                              << " cert-history-tracked=1";
#endif // defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
                else
                    std::cerr << " cert-history-tracked=0";
#endif // defined(GPS_DFPN_CERTIFICATE_COMPACT_STUDY)
                if (std::getenv("GPS_CORPUS_NODE_BYTES")) std::cerr << " cert-node-bytes=" << certStudy.node_bytes;
#if defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
                std::cerr << " cert-node-pending=1";
#endif // defined(GPS_DFPN_CERTIFICATE_NODE_PENDING_STUDY)
#if defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
                std::cerr << " cert-arena-bytes=" << certStudy.certificate_arena_bytes
                          << " tree-arena-bytes=" << certStudy.tree_arena_bytes;
#if defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
                std::cerr << " cert-borrowed-probes=" << certStudy.borrowed_probes;
#if defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY)
                std::cerr << " cert-borrowed-stores=" << certStudy.borrowed_stores;
#if defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
                std::cerr << " cert-scratch-capacity=" << certStudy.scratch_capacity;
#if defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY)
                std::cerr << " cert-scratch-adopted=" << certStudy.scratch_adopted;
#endif // defined(GPS_DFPN_CERTIFICATE_ADOPT_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_SCRATCH_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_STORE_CONTEXT_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_CONTEXT_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_BOUNDED_STUDY)
#endif // defined(GPS_DFPN_CERTIFICATE_STUDY)
                std::cerr << '\n';
                std::cout << index++ << '\t' << result.nodes << '\t'
                          << (pos->key() == key && pos->sfen() == before && proofPos->key() == key
                              && proofPos->sfen() == before) << '\t'
                          << (result.status == HistoryDfpnStatus::Mate ? USIEngine::move(result.witness) : "none") << '\t'
                          << (result.optimal ? USIEngine::move(result.optimal_line) : "none") << '\n';
                // 試験用: 別実装で全応手を検証するため証明木を出力する。
                if ((requestedMode == "historydfpn23certificate" || requestedMode == "historydfpn21certificate" || requestedMode == "historydfpn19certificateexport")
                    && certificate.status == HistoryMateCertificateExportStatus::Complete)
                    for (std::size_t i = 0; i < certificate.nodes.size(); ++i) {
                        const auto& node = certificate.nodes[i];
                        std::cout << "certificate\t" << i << '\t' << (i ? USIEngine::move(node.move) : "root");
                        for (const auto child : node.children) std::cout << '\t' << child;
                        std::cout << '\n';
                    }
#if defined(GPS_DFPN_REFUTATION_STUDY)
                if (refutationHistoryDfpn && refutation.status == HistoryMateCertificateExportStatus::Complete)
                    for (std::size_t i = 0; i < refutation.nodes.size(); ++i) {
                        const auto& node = refutation.nodes[i];
                        std::cout << "refutation\t" << i << '\t' << (i ? USIEngine::move(node.move) : "root");
                        for (const auto child : node.children) std::cout << '\t' << child;
                        std::cout << '\n';
                    }
#endif // defined(GPS_DFPN_REFUTATION_STUDY)
                continue;
            }
            HistoryBoundedProof proof;
            Move hint = rootHintMode && !hint_text.empty() ? USIEngine::to_move(*proofPos, hint_text) : Move::none();
            u64 hintNodes = 0;
            if (gpsHintMode)
            {
                // 履歴を消した局面で得たGPSの手は、証明に使わず順序付けの参考に限る。
                auto freshRoot = std::make_unique<Position>();
                if (freshRoot->set(proofPos->sfen()).has_value()) return 1;
                ExperimentalEngineSolver gps;
                gps.alloc(hashMiB);
                hint = gps.mate_dfpn(*freshRoot, sharedBudgetMode ? std::min<u64>(nodeLimit, 4096) : 4096);
                hintNodes = gps.get_nodes_searched();
                if (sharedBudgetMode && hintNodes > nodeLimit) return 1;
            }
            const auto proofLimit = sharedBudgetMode ? nodeLimit - hintNodes : nodeLimit;
            const auto line = proof.run(*proofPos, boundedPlies, proofLimit, fullHistoryMode ? fullHistoryLimit : 16, nullptr,
                                        exactHistoryMode ? &replayedHistory : nullptr, adjudicateHistoryMode, nullptr, hint);
            std::cerr << "line=" << index + 1 << " history=" << proofPos->rep_window()
                      << " status=" << proof_line_status_name(line.status);
            if (adjudicateHistoryMode) std::cerr << " adjudicated=" << proof.repetitions_adjudicated();
            if (fullHistoryMode) std::cerr << " copy=full";
            if (rootHintMode) std::cerr << " hint-used=" << proof.root_hint_used();
            if (gpsHintMode) std::cerr << " gps-hint=" << (hint.is_ok() ? USIEngine::move(hint) : "none")
                                       << " gps-nodes=" << hintNodes << " hint-used=" << proof.root_hint_used();
            std::cerr << '\n';
            std::cout << index++ << '\t' << proof.nodes_searched() << '\t'
                      << (pos->key() == key && pos->sfen() == before
                          && proofPos->key() == key && proofPos->sfen() == before) << '\t'
                      << (line.status == ProofLineStatus::Complete ? USIEngine::move(line.moves) : "none") << '\n';
            continue;
        }
        if (mode == "estimate")
        {
            const Move move = USIEngine::to_move(*pos, moves_text);
            if (!move.is_ok() || pos->square<KING>(~pos->side_to_move()) == SQ_NB
                || !pos->pseudo_legal(move, true) || !pos->legal(move) || !pos->gives_check(move))
            {
                std::cerr << "estimate requires a legal checking move on line " << index + 1 << '\n';
                return 1;
            }
            const auto mask = king_liberty_mask(*pos, pos->side_to_move(), true);
            const auto liberty = liberty_proof_estimate(*pos, move, mask);
            if (!liberty) return 1;
            const auto estimate = attack_frontier_estimate(*pos, move, *liberty);
            std::cout << unsigned(mask) << ' ' << *liberty << ' ' << estimate.proof() << ' '
                      << estimate.disproof() << ' ' << unsigned(attack_proof_cost(*pos, move)) << '\n';
            ++index;
            continue;
        }
        if (mode == "escape-generated" || mode == "escape-cheap" || mode == "escape-dfpn")
        {
            const auto escapes = generate_escape_moves(*pos);
            const auto numbers = mode == "escape-dfpn" ? OslPieceNumbers::from_position(*pos) : std::nullopt;
            const auto ordered = !escapes.in_check ? std::nullopt
                               : mode == "escape-dfpn" ? (numbers ? osl_escape_dfpn_order(*pos, *numbers, escapes.moves) : std::nullopt)
                               : mode == "escape-cheap" ? osl_escape_cheap_order(*pos, escapes.moves)
                               : osl_escape_generated_order(*pos, escapes.moves);
            std::cout << index++ << '\t' << bool(ordered) << '\t'
                      << (pos->key() == key && pos->sfen() == before) << '\t';
            if (ordered) std::cout << USIEngine::move(*ordered);
            std::cout << '\n';
            continue;
        }
        if (mode == "escape-phases")
        {
            for (Move move : generate_escape_moves(*pos).moves)
            {
                const auto phase = osl_escape_phase(*pos, move);
                std::cout << USIEngine::move(move) << ':';
                if (phase) std::cout << int(phase->first) << ',' << phase->second;
                else std::cout << -1;
                std::cout << ' ';
            }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "direct-complete-checks" || mode == "direct-canonical-checks")
        {
#if defined(GPS_PACKED_EFFECT_STUDY)
            const auto checks = mode == "direct-complete-checks"
                              ? osl_complete_checks_study(*pos) : osl_canonical_checks_study(*pos);
            std::cout << index++ << '\t' << bool(checks) << '\t';
            if (checks)
                for (Move move : checks->moves) std::cout << USIEngine::move(move) << ' ';
            std::cout << '\t' << (checks && checks->has_pawn_checkmate) << '\n';
#else
            std::cout << index++ << "\t0\t\t0\n";
#endif
            continue;
        }
        if (mode == "direct-knight-checks")
        {
            std::cout << index++;
            for (const bool left : {true, false}) {
#if defined(GPS_PACKED_EFFECT_STUDY)
                const auto checks = osl_knight_board_checks(*pos, left);
                std::cout << '\t' << bool(checks) << '\t';
                if (checks)
                    for (std::size_t i = 0; i < checks->size; ++i)
                        std::cout << USIEngine::move(checks->moves[i]) << ' ';
#else
                (void) left;
                std::cout << "\t0\t";
#endif
            }
            std::cout << '\n';
            continue;
        }
        if (mode == "direct-adjacent-checks")
        {
            std::cout << index++;
            constexpr OslCheckPhase phases[] = {OslCheckPhase::Up, OslCheckPhase::UpLeft, OslCheckPhase::UpRight,
                OslCheckPhase::Left, OslCheckPhase::Right, OslCheckPhase::Down,
                OslCheckPhase::DownLeft, OslCheckPhase::DownRight};
            for (const auto phase : phases) {
#if defined(GPS_PACKED_EFFECT_STUDY)
                const auto checks = osl_adjacent_board_checks(*pos, phase);
                std::cout << '\t' << bool(checks) << '\t';
                if (checks)
                    for (std::size_t i = 0; i < checks->size; ++i)
                        std::cout << USIEngine::move(checks->moves[i]) << ' ';
#else
                (void) phase;
                std::cout << "\t0\t";
#endif
            }
            std::cout << '\n';
            continue;
        }
        if (mode == "direct-front-checks")
        {
#if defined(GPS_PACKED_EFFECT_STUDY)
            const auto checks = osl_front_board_checks(*pos);
            std::cout << index++ << '\t' << bool(checks) << '\t';
            if (checks)
                for (std::size_t i = 0; i < checks->size; ++i)
                    std::cout << USIEngine::move(checks->moves[i]) << ' ';
            std::cout << '\n';
#else
            std::cout << index++ << "\t0\t\n";
#endif
            continue;
        }
        if (mode == "direct-check-drops")
        {
            const auto drops = osl_check_drops(*pos);
            std::cout << index++ << '\t' << bool(drops) << '\t';
            if (drops)
                for (std::size_t i = 0; i < drops->size; ++i)
                    std::cout << USIEngine::move(drops->moves[i]) << ' ';
            std::cout << '\t' << (drops && drops->has_pawn_checkmate) << '\n';
            continue;
        }
        if (mode == "raw-sort" || mode == "raw-segment" || mode == "generated-segment")
        {
            auto checks = generate_check_moves(*pos);
            const auto numbers = OslPieceNumbers::from_position(*pos);
            const bool supported = numbers && (mode == "generated-segment"
                ? order_osl_generated_checks(*pos, *numbers, checks.moves)
                : order_osl_raw_checks(*pos, *numbers, checks.moves));
            if (supported && mode != "raw-sort")
                order_osl_segments(*pos, checks.moves);
            std::cout << index++ << '\t' << supported << '\t'
                      << (pos->key() == key && pos->sfen() == before) << '\t'
                      << USIEngine::move(checks.moves) << '\n';
            continue;
        }
        if (mode == "raw-keys")
        {
            const auto numbers = OslPieceNumbers::from_position(*pos);
            for (Move move : generate_check_moves(*pos).moves)
            {
                const auto raw = numbers ? osl_check_raw_key(*pos, move, *numbers) : std::nullopt;
                std::cout << USIEngine::move(move) << ':';
                if (raw)
                    std::cout << std::get<0>(*raw) << ',' << std::get<1>(*raw) << ',' << std::get<2>(*raw)
                              << ',' << std::get<3>(*raw) << ',' << std::get<4>(*raw) << ',' << std::get<5>(*raw);
                else
                    std::cout << -1;
                std::cout << ' ';
            }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "generators")
        {
            for (Move move : generate_check_moves(*pos).moves)
                if (!move.is_drop())
                {
                    const auto phase = osl_check_board_phase(*pos, move);
                    const auto square = phase ? osl_check_long_generator(*pos, move, *phase) : std::nullopt;
                    std::cout << USIEngine::move(move) << ':' << (square ? int(*square) : -1) << ' ';
                }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "subphases")
        {
            for (Move move : generate_check_moves(*pos).moves)
            {
                const auto phase = move.is_drop() ? osl_check_drop_phase(move) : osl_check_board_phase(*pos, move);
                const auto subphase = phase ? osl_check_subphase(*pos, move, *phase) : std::nullopt;
                std::cout << USIEngine::move(move) << ':' << (subphase ? *subphase : -1) << ' ';
            }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "board-phases")
        {
            for (Move move : generate_check_moves(*pos).moves)
                if (!move.is_drop())
                {
                    const auto phase = osl_check_board_phase(*pos, move);
                    std::cout << USIEngine::move(move) << ':' << (phase ? int(*phase) : -1) << ' ';
                }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "drop-phases")
        {
            for (Move move : generate_check_moves(*pos).moves)
                if (move.is_drop())
                {
                    const auto phase = osl_check_drop_phase(move);
                    if (!phase)
                        return 5;
                    std::cout << USIEngine::move(move) << ':' << int(*phase) << ' ';
                }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "numbertrace" || mode == "checktrace" || mode == "suittrace" || mode == "escapetrace" || mode == "escapetrace-delay" || mode == "escapetrace-cheap")
        {
            auto numbers = OslPieceNumbers::from_position(*pos);
            if (!numbers)
            {
                std::cout << "unsupported\n";
                ++index;
                continue;
            }
            std::vector<Move> moves;
            std::vector<OslPieceNumbers::Undo> undos;
            std::vector<OslHistoryMove> trace_history;
            std::istringstream input(moves_text);
            std::string token;
            const auto print_checks = [&]() {
                auto checks = generate_check_moves(*pos);
                if (!order_osl_generated_checks(*pos, *numbers, checks.moves))
                    std::cout << "unsupported";
                else
                {
                    order_osl_segments(*pos, checks.moves);
                    std::cout << checks.has_pawn_checkmate << ':' << USIEngine::move(checks.moves);
                }
            };
            const auto print_escapes = [&]() {
                const auto escapes = generate_escape_moves(*pos);
                const Square last_to = (mode == "escapetrace-delay" || mode == "escapetrace-cheap") && !moves.empty()
                                     ? moves.back().to_sq() : SQ_NB;
                const auto ordered = escapes.in_check ? osl_escape_dfpn_order(*pos, *numbers, escapes.moves, last_to,
                                                                               mode != "escapetrace-cheap") : std::nullopt;
                if (!ordered) std::cout << "unsupported";
                else std::cout << "0:" << USIEngine::move(*ordered);
            };
            if (mode == "checktrace") print_checks();
            else if (mode == "suittrace") std::cout << "0:";
            else if (mode == "escapetrace" || mode == "escapetrace-delay" || mode == "escapetrace-cheap") print_escapes();
            else print_piece_numbers(*numbers);
            while (input >> token)
            {
                if (!pos->remaining_state_capacity())
                    return 4;
                const Move move = USIEngine::to_move(*pos, token);
                if (!move.is_ok() || !pos->pseudo_legal(move, true) || !pos->legal(move))
                    return 2;
                const auto undo = numbers->apply(move);
                if (!undo)
                    return 3;
                trace_history.push_back({move, !move.is_drop() && pos->piece_on(move.to_sq()) != NO_PIECE});
                pos->do_move(move);
                moves.push_back(move);
                undos.push_back(*undo);
                std::cout << '|';
                if (mode == "checktrace") print_checks();
                else if (mode == "suittrace") std::cout << osl_grandparent_suitable(trace_history) << ':';
                else if (mode == "escapetrace" || mode == "escapetrace-delay" || mode == "escapetrace-cheap") print_escapes();
                else print_piece_numbers(*numbers);
            }
            while (!moves.empty())
            {
                pos->undo_move(moves.back());
                numbers->undo(undos.back());
                moves.pop_back();
                undos.pop_back();
                if (mode == "numbertrace")
                {
                    std::cout << '|';
                    print_piece_numbers(*numbers);
                }
            }
            std::cout << '|' << (pos->key() == key && pos->sfen() == before) << '\n';
            ++index;
            continue;
        }
        if (mode == "numbers")
        {
            const auto numbers = OslPieceNumbers::from_position(*pos);
            if (!numbers)
                std::cout << "unsupported";
            else
            {
                print_piece_numbers(*numbers);
            }
            std::cout << '\n';
            ++index;
            continue;
        }
        if (mode == "cyclerootcheck")
        {
            std::cout << index++ << '\t' << cycle_root_status_name(check_cycle_root_structure(*pos))
                      << '\t' << (pos->key() == key && pos->sfen() == before) << '\n';
            continue;
        }
        if (mode == "cyclegraphshared")
        {
            std::vector<std::string> witness;
            const auto graph = analyze_bounded_cycle_graph(*pos, *graphWorkArena,
                static_cast<std::size_t>(std::min<std::uint64_t>(nodeLimit, std::numeric_limits<std::size_t>::max())),
                static_cast<std::size_t>(std::min<std::uint64_t>(edgeLimit, std::numeric_limits<std::size_t>::max())),
                nullptr, nullptr, static_cast<std::size_t>(std::min<std::uint64_t>(graphEarlyCheck, std::numeric_limits<std::size_t>::max())),
                sharedWitness ? &witness : nullptr);
            const char* status = graph.status == CycleGraphStatus::NoMate ? "nomate"
                               : graph.status == CycleGraphStatus::Unknown ? "unknown"
                               : graph.status == CycleGraphStatus::Stopped ? "stopped" : "invalid";
            if (sharedWitness)
            {
                std::cout << index++ << '\t' << status << '\t' << graph.early_proven << '\t';
                if (graph.status != CycleGraphStatus::NoMate) std::cout << "null";
                else
                {
                    std::cout << "{\"format\":\"gps-nomate-graph-v1\",\"root\":\"" << before
                              << "\",\"positions\":[";
                    for (std::size_t i = 0; i < witness.size(); ++i)
                        std::cout << (i ? ",\"" : "\"") << witness[i] << '\"';
                    std::cout << "]}";
                }
                std::cout << '\n';
                continue;
            }
            std::cout << index++ << '\t' << graph.states << '\t' << graph.edges << '\t' << status
                      << '\t' << (pos->key() == key && pos->sfen() == before) << '\t' << graph.limit_reached;
            if (argc == 6) std::cout << '\t' << graph.expanded << '\t' << graph.early_checks << '\t' << graph.early_proven;
            std::cout << '\n';
            continue;
        }
        if (cycleGraphMode)
        {
            std::vector<std::string> witness;
            const auto graph = analyze_cycle_graph(*pos, static_cast<std::size_t>(
                std::min<std::uint64_t>(nodeLimit, std::numeric_limits<std::size_t>::max())), nullptr,
                static_cast<std::size_t>(std::min<std::uint64_t>(edgeLimit, std::numeric_limits<std::size_t>::max())),
                nullptr, static_cast<std::size_t>(std::min<std::uint64_t>(graphEarlyCheck, std::numeric_limits<std::size_t>::max())),
                mode == "cyclegraphwitness" ? &witness : nullptr, graphWorkArena.get());
            const char* status = graph.status == CycleGraphStatus::NoMate ? "nomate"
                               : graph.status == CycleGraphStatus::Unknown ? "unknown"
                               : graph.status == CycleGraphStatus::Stopped ? "stopped" : "invalid";
            if (mode == "cyclegraphwitness")
            {
                std::cout << index++ << '\t' << status << '\t' << graph.early_proven << '\t';
                if (graph.status != CycleGraphStatus::NoMate) std::cout << "null";
                else
                {
                    std::cout << "{\"format\":\"gps-nomate-graph-v1\",\"root\":\"" << before
                              << "\",\"positions\":[";
                    for (std::size_t i = 0; i < witness.size(); ++i)
                        std::cout << (i ? ",\"" : "\"") << witness[i] << '\"';
                    std::cout << "]}";
                }
                std::cout << '\n';
                continue;
            }
            std::cout << index++ << '\t' << graph.states << '\t' << graph.frontier << '\t' << graph.edges
                      << '\t' << status << '\t' << (pos->key() == key && pos->sfen() == before);
            if (argc >= 4) std::cout << '\t' << graph.edge_limit_reached;
            if ((mode != "cyclegraphbounded" && argc == 5) || mode == "cyclegraphbounded")
                std::cout << '\t' << graph.expanded << '\t' << graph.early_checks << '\t' << graph.early_proven;
            if (mode == "cyclegraphbounded") std::cout << '\t' << graph.work_limit_reached;
            std::cout << '\n';
            continue;
        }
        if (mode == "graphmoves")
        {
            if (moves_text != "A" && moves_text != "D")
                return 1;
            const bool checked = bool(pos->checkers());
            const auto moves = moves_text == "A" ? generate_check_moves(*pos).moves
                                                  : generate_escape_moves(*pos).moves;
            std::ostringstream transitions;
            for (Move move : moves)
            {
                const auto usi = USIEngine::move(move);
                pos->do_move(move);
                transitions << '\t' << usi << ';' << bool(pos->checkers()) << ';' << pos->sfen();
                pos->undo_move(move);
            }
            std::cout << index++ << '\t' << checked << '\t'
                      << (pos->key() == key && pos->sfen() == before) << transitions.str() << '\n';
            continue;
        }
        if (mode == "checks" || mode == "oslsort")
        {
            auto checks = generate_check_moves(*pos);
            if (mode == "oslsort")
                order_osl_segments(*pos, checks.moves);
            std::cout << index++ << '\t' << checks.has_pawn_checkmate << '\t'
                      << (pos->key() == key && pos->sfen() == before) << '\t'
                      << USIEngine::move(checks.moves) << '\n';
            continue;
        }
        if (mode == "escapes" || mode == "oslescapes")
        {
            auto escapes = generate_escape_moves(*pos);
            if (mode == "oslescapes")
                order_osl_segments(*pos, escapes.moves);
            std::cout << index++ << '\t' << escapes.in_check << '\t'
                      << (pos->key() == key && pos->sfen() == before) << '\t'
                      << USIEngine::move(escapes.moves) << '\n';
            continue;
        }
        const auto maxPly = std::min<std::int64_t>(std::int64_t(pos->game_ply()) + 49,
                                                    std::numeric_limits<int>::max());
        solver.set_max_game_ply(static_cast<int>(maxPly));
        std::string result;
        std::uint64_t nodes;
        if (mode == "default")
        {
            const Move move = solver.mate_dfpn(*pos, nodeLimit);
            result = move == Move::none() ? "none"
                   : move == Move::null() ? "nomate" : USIEngine::move(solver.get_pv());
            nodes = solver.get_nodes_searched();
        }
        else
        {
            std::vector<std::string> fallbackWitness;
            CycleGraphProgress cycleProfile;
            const auto outcome = run_engine_search(*pos, experiment, config, nullptr, nullptr, nullptr,
                                                   nullptr, sharedFallbackProfile ? &cycleProfile : nullptr,
                                                   sharedFallbackWitness ? &fallbackWitness : nullptr);
            if (mode == "diagnostic" || mode == "tiny" || mode == "small" || mode == "root3"
                || mode == "defense3" || mode == "defense3cap" || mode == "defense3budget" || mode == "defense3small"
                || mode == "partialsearch" || mode == "partialdag" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall" || mode == "partialdagtree" || mode == "partialdagsmall" || mode == "partialiterate" || mode == "partialsmall" || mode == "partialboth" || mode == "partialtree" || mode == "partial3" || mode == "partial3tree")
            {
                const auto value = outcome.search.record.proof_disproof;
                std::cerr << "line=" << index + 1 << " status=" << status_name(outcome.search.status)
                          << " proof=" << value.proof() << " disproof=" << value.disproof()
                          << " loop=" << value.is_loop_detection();
                if (mode == "tiny" || mode == "small" || mode == "defense3small" || mode == "partialsmall" || mode == "partialdagsmall" || mode == "partialdagoraclesmall")
                    std::cerr << " path-collected=" << outcome.search.path_records_collected
                              << " position-collected=" << outcome.search.records_collected;
                if (mode == "root3" || mode == "defense3" || mode == "defense3cap" || mode == "defense3budget" || mode == "defense3small")
                    std::cerr << " short-nodes=" << outcome.search.short_search_nodes;
                if (mode == "defense3" || mode == "defense3cap" || mode == "defense3budget" || mode == "defense3small")
                    std::cerr << " cached=" << outcome.search.defense_children_cached
                              << " three-calls=" << outcome.search.defense_three_ply_calls
                              << " three-proven=" << outcome.search.defense_three_ply_proven
                              << " three-capped=" << outcome.search.defense_three_ply_capped
                              << " three-total-capped=" << outcome.search.defense_three_ply_total_capped;
                if (mode == "partialsearch" || mode == "partialdag" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall" || mode == "partialdagtree" || mode == "partialdagsmall" || mode == "partialiterate" || mode == "partialsmall" || mode == "partialboth" || mode == "partialtree" || mode == "partial3" || mode == "partial3tree")
                    std::cerr << " partial=" << outcome.search.partial_defense_nodes
                              << " widened=" << outcome.search.partial_defense_widened
                              << " empty=" << outcome.search.partial_defense_empty;
                if (mode == "partialdag" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall" || mode == "partialdagtree" || mode == "partialdagsmall")
                    std::cerr << " dag-attempts=" << outcome.search.dag_trace_attempts
                              << " dag-found=" << outcome.search.dag_trace_found
                              << " dag-final-attempts=" << outcome.search.dag_final_attempts
                              << " dag-final-found=" << outcome.search.dag_final_found
                              << " dag-self-attempts=" << outcome.search.dag_self_attempts
                              << " dag-self-found=" << outcome.search.dag_self_found;
                if (mode == "partial3" || mode == "partial3tree")
                    std::cerr << " three-calls=" << outcome.search.defense_three_ply_calls
                              << " three-proven=" << outcome.search.defense_three_ply_proven
                              << " three-capped=" << outcome.search.defense_three_ply_capped
                              << " three-total-capped=" << outcome.search.defense_three_ply_total_capped;
                if (mode == "partialboth" || mode == "partialdagoracle" || mode == "partialdagoraclecycle" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagoraclesmall")
                    std::cerr << " blocking-attempts=" << outcome.search.blocking_oracle_attempts
                              << " blocking-proven=" << outcome.search.blocking_oracle_proven
                              << " grandparent-attempts=" << outcome.search.grandparent_oracle_attempts
                              << " grandparent-proven=" << outcome.search.grandparent_oracle_proven;
                if (mode == "partialdagoraclecycle")
                {
                    std::cerr << " cycle-attempt=" << outcome.cycle_attempted
                              << " cycle-proven=" << (outcome.cycle_attempted && outcome.cycle.status == CycleGraphStatus::NoMate)
                              << " cycle-states=" << outcome.cycle.states << " cycle-edges=" << outcome.cycle.edges;
                    if (sharedFallback) std::cerr << " cycle-shared-limit=" << outcome.cycle_shared_limit;
                    else std::cerr << " cycle-edge-limit=" << outcome.cycle.edge_limit_reached;
                    if (checkedFallback)
                        std::cerr << " cycle-root=" << cycle_root_status_name(outcome.cycle_root_status);
                    if (sharedFallbackProfile)
                        std::cerr << " cycle-peak-bytes=" << cycleProfile.arena_peak.load(std::memory_order_relaxed)
                                  << " cycle-peak-available=" << cycleProfile.arena_peak_available.load(std::memory_order_relaxed);
                }
                if ((mode == "partialdagoraclecycle" && argc == 6 && !sharedFallback)
                    || (sharedFallback && argc == 7))
                    std::cerr << " cycle-expanded=" << outcome.cycle.expanded
                              << " cycle-early-checks=" << outcome.cycle.early_checks
                              << " cycle-early-proven=" << outcome.cycle.early_proven;
                if (proofTreeOracleMode)
                    std::cerr << " tree-oracle-attempts=" << outcome.search.proof_tree_oracle_attempts
                              << " tree-oracle-moves=" << outcome.search.proof_tree_oracle_moves;
                if (proofTreeSevenMode)
                    std::cerr << " tree-status=" << proof_line_status_name(outcome.search.line.status)
                              << " tree-nodes=" << outcome.search.proof_tree_nodes;
                if (proofTreeElevenOrderMode)
                    std::cerr << " tree-descendant-orders=" << outcome.search.proof_tree_descendant_orders;
                if (dagOracleThreeMode)
                    std::cerr << " three-calls=" << outcome.search.defense_three_ply_calls
                              << " three-proven=" << outcome.search.defense_three_ply_proven
                              << " three-capped=" << outcome.search.defense_three_ply_capped
                              << " three-total-capped=" << outcome.search.defense_three_ply_total_capped;
                std::cerr << '\n';
            }
            if ((mode == "tree" || mode == "root3tree" || mode == "defense3captree" || mode == "partialtree" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagtree" || mode == "partial3tree")
                && outcome.search.status == ExperimentalStatus::Complete
                && outcome.search.record.proof_disproof.is_checkmate_success())
            {
                ++treeMates;
                if (outcome.search.line.status == ProofLineStatus::Complete)
                    ++treeComplete;
                const auto count = outcome.search.proof_tree_nodes;
                treeNodes += std::min(count, std::numeric_limits<std::uint64_t>::max() - treeNodes);
                maxTreeNodes = std::max(maxTreeNodes, count);
                const auto hits = outcome.search.proof_tree_cache_hits;
                treeCacheHits += std::min(hits, std::numeric_limits<std::uint64_t>::max() - treeCacheHits);
                treeCachePositions += hits != 0;
            }
            if (sharedFallbackWitness)
            {
                std::cout << index++ << '\t' << (fallbackWitness.empty() ? "unknown" : "nomate")
                          << '\t' << (fallbackWitness.empty() ? false : outcome.cycle.early_proven) << '\t';
                if (fallbackWitness.empty()) std::cout << "null";
                else
                {
                    std::cout << "{\"format\":\"gps-nomate-graph-v1\",\"root\":\"" << before
                              << "\",\"positions\":[";
                    for (std::size_t i = 0; i < fallbackWitness.size(); ++i)
                        std::cout << (i ? ",\"" : "\"") << fallbackWitness[i] << '\"';
                    std::cout << "]}";
                }
                std::cout << '\n';
                continue;
            }
            result = outcome.result.status == EngineResultStatus::Mate ? USIEngine::move(outcome.result.line)
                   : outcome.result.status == EngineResultStatus::NoMate ? "nomate" : "none";
            nodes = countGraphNodes ? outcome.nodes_with_cycle() : outcome.search.nodes;
        }
        std::cout << index++ << '\t' << nodes << '\t'
                  << (pos->key() == key && pos->sfen() == before) << '\t' << result << '\n';
    }
    if (mode == "tree" || mode == "root3tree" || mode == "defense3captree" || mode == "partialtree" || mode == "partialdagoracletree" || mode == "partialdagoracletreeshort" || mode == "partialdagoracletreecache" || mode == "partialdagtree" || mode == "partial3tree")
    {
        std::cerr << "proof-tree mates=" << treeMates << " complete=" << treeComplete
                  << " nodes=" << treeNodes << " max-nodes=" << maxTreeNodes;
        if (mode == "partialdagoracletreecache" || proofTreeSevenCacheMode)
            std::cerr << " cache-hits=" << treeCacheHits << " cache-positions=" << treeCachePositions;
        std::cerr << '\n';
    }
}
