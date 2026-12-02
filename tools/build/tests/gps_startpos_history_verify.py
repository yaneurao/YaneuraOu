"""Verify the startpos history proof emitted by the mate-engine instance smoke test."""

import argparse
import subprocess

import cshogi

try:
    from .gps_verify_history_mate import HistoryVerifier, UNKNOWN
except ImportError:
    from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--dfpn-binary", help="compare seven-, nine- and eleven-ply histories with the df-pn prototype")
    args = parser.parse_args()
    result = subprocess.run([args.binary], check=True, text=True, capture_output=True, timeout=120)
    for input_key, proof_key, history_length, mate_length in (
        ("GPS_HISTORY_INPUT ", "GPS_HISTORY_THREE ", 83, 3),
        ("GPS_HISTORY_FIVE_INPUT ", "GPS_HISTORY_FIVE ", 81, 5),
        ("GPS_HISTORY_SEVEN_INPUT ", "GPS_HISTORY_SEVEN ", 75, 7),
        ("GPS_HISTORY_NINE_INPUT ", "GPS_HISTORY_NINE ", 83, 9),
        ("GPS_HISTORY_ELEVEN_INPUT ", "GPS_HISTORY_ELEVEN ", 94, 11),
    ):
        histories = [line[len(input_key):] for line in result.stdout.splitlines() if line.startswith(input_key)]
        lines = [line[len(proof_key):] for line in result.stdout.splitlines() if line.startswith(proof_key)]
        if len(histories) != 1 or len(lines) != 1:
            raise SystemExit("missing or duplicate startpos history proof")
        history, moves = histories[0].split(), lines[0].split()
        if len(history) != history_length or len(moves) != mate_length:
            raise SystemExit("unexpected history or proof length")
        verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
        status = verifier.verify(moves)
        if status != "exact":
            raise SystemExit(f"startpos history proof was {status}: {lines[0]}")
        print(f"startpos history: {history_length} plies, exact {mate_length}-ply proof: "
              f"{lines[0]}, verified nodes: {verifier.nodes}")
        if args.dfpn_binary and mate_length in (7, 9, 11):
            row = cshogi.STARTING_SFEN + "\t" + " ".join(history) + "\n"
            found = subprocess.run([args.dfpn_binary, f"historydfpn{mate_length}", "1000000"], input=row,
                                   check=True, text=True, capture_output=True, timeout=120)
            fields = found.stdout.rstrip("\n").split("\t")
            if len(fields) != 5 or fields[2] != "1" or "status=mate" not in found.stderr:
                raise SystemExit(f"history df-pn did not prove the {mate_length}-ply fixture")
            witness = fields[3].split()
            verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
            if not witness or len(witness) > mate_length:
                raise SystemExit("invalid history df-pn witness")
            board = cshogi.Board(verifier.board.sfen())
            for index, token in enumerate(witness):
                move = board.move_from_usi(token)
                if not board.is_legal(move):
                    raise SystemExit("illegal history df-pn witness")
                board.push(move)
                if index % 2 == 0 and not board.is_check():
                    raise SystemExit("history df-pn witness misses a check")
            if not board.is_check() or list(board.legal_moves):
                raise SystemExit("history df-pn witness does not end in mate")
            move = verifier.board.move_from_usi(witness[0])
            if not verifier.board.is_legal(move):
                raise SystemExit("illegal history df-pn first move")
            verifier.push(move)
            forced = verifier.search(mate_length - 1)
            if not verifier.board.is_check() or forced is UNKNOWN or forced is None:
                raise SystemExit("history df-pn first move was not independently proved")
            if fields[4] != "none":
                verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
                if verifier.verify(fields[4].split()) != "exact":
                    raise SystemExit("history df-pn optimal line was not independently verified")
            print(f"startpos history: df-pn first move verified in {mate_length}-ply fixture: {witness[0]}")
            refined = subprocess.run([args.dfpn_binary, f"historydfpn{mate_length}refine", "1000000"], input=row,
                                     check=True, text=True, capture_output=True, timeout=120)
            refined_fields = refined.stdout.rstrip("\n").split("\t")
            if (len(refined_fields) != 5 or refined_fields[2] != "1" or int(refined_fields[1]) > 1000000
                    or "status=mate" not in refined.stderr or refined_fields[4] == "none"):
                raise SystemExit("history df-pn refinement did not prove an optimal line")
            verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
            if verifier.verify(refined_fields[4].split()) != "exact":
                raise SystemExit("refined history df-pn line was not independently verified")
            print(f"startpos history: df-pn refined optimal line independently verified: {refined_fields[4]}")
            solver = subprocess.run([args.dfpn_binary, f"historydfpn{mate_length}solver", "1000000"], input=row,
                                    check=True, text=True, capture_output=True, timeout=120)
            solver_fields = solver.stdout.rstrip("\n").split("\t")
            if (len(solver_fields) != 5 or solver_fields[2] != "1" or int(solver_fields[1]) > 1000000
                    or "status=mate" not in solver.stderr or solver_fields[4] == "none"):
                raise SystemExit("history df-pn solver did not prove an optimal line")
            verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
            if verifier.verify(solver_fields[4].split()) != "exact":
                raise SystemExit("history df-pn solver line was not independently verified")
            print(f"startpos history: df-pn solver optimal line independently verified: {solver_fields[4]}")

    cycle_rows = [line[len("GPS_HISTORY_CYCLE_INPUT "):] for line in result.stdout.splitlines()
                  if line.startswith("GPS_HISTORY_CYCLE_INPUT ")]
    count_rows = [line[len("GPS_HISTORY_CYCLE_COUNT "):] for line in result.stdout.splitlines()
                  if line.startswith("GPS_HISTORY_CYCLE_COUNT ")]
    if len(cycle_rows) != 1 or len(count_rows) != 1 or int(count_rows[0]) < 1:
        raise SystemExit("missing checking repetition result")
    history = cycle_rows[0].split()
    if len(history) != 74:
        raise SystemExit("unexpected checking repetition history length")
    verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
    fresh = HistoryVerifier(verifier.board.sfen(), [], 1000000)
    if verifier.search(5) is not None or fresh.search(5) is not None:
        raise SystemExit("checking repetition root differs from independently verified result")
    for index, token in enumerate(("8b7a", "6b7c", "7a8b", "7c6b")):
        move = verifier.board.move_from_usi(token)
        if not verifier.board.is_legal(move):
            raise SystemExit("checking repetition contains an illegal move")
        verifier.push(move)
        fresh_move = fresh.board.move_from_usi(token)
        if not fresh.board.is_legal(fresh_move):
            raise SystemExit("checking repetition is illegal in fresh history")
        fresh.push(fresh_move)
        if fresh.fourfold() is not None:
            raise SystemExit("fresh history unexpectedly reaches repetition")
        if index in (0, 2) and not verifier.board.is_check():
            raise SystemExit("attacker failed to give check during cycle")
        if index < 3 and verifier.fourfold() is not None:
            raise SystemExit("unexpected early repetition")
    if verifier.fourfold() != "not-mate" or fresh.fourfold() is not None:
        raise SystemExit("checking repetition classification differs")
    positions = [i for i, state in enumerate(verifier.states) if state[0] == verifier.states[-1][0]]
    interval = verifier.states[positions[-4] + 1:]
    if not all(checked for _, turn, checked in interval if turn == cshogi.WHITE):
        raise SystemExit("black did not check continuously")
    if all(checked for _, turn, checked in interval if turn == cshogi.BLACK):
        raise SystemExit("white also checked continuously")
    print(f"startpos history: 74 plies, checking repetition independently classified; "
          f"search adjudications: {count_rows[0]}")

    sensitive_input = "GPS_HISTORY_SENSITIVE_INPUT "
    sensitive_mate = "GPS_HISTORY_SENSITIVE_MATE "
    sensitive_histories = [line[len(sensitive_input):] for line in result.stdout.splitlines()
                           if line.startswith(sensitive_input)]
    sensitive_lines = [line[len(sensitive_mate):] for line in result.stdout.splitlines()
                       if line.startswith(sensitive_mate)]
    if len(sensitive_histories) != 1 or len(sensitive_lines) != 1:
        raise SystemExit("missing history-sensitive checking move fixture")
    history = sensitive_histories[0].split()
    verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
    if (len(history) != 118 or len(sensitive_lines[0].split()) != 1
            or verifier.verify(sensitive_lines[0].split()) != "exact"):
        raise SystemExit("history-sensitive mate is not exact")
    # verify() advances the position; reconstruct the root for the comparison.
    verifier = HistoryVerifier(cshogi.STARTING_SFEN, history, 1000000)
    fresh = HistoryVerifier(verifier.board.sfen(), [], 1000000)
    for item in (verifier, fresh):
        move = item.board.move_from_usi("3c4b")
        if not item.board.is_legal(move):
            raise SystemExit("history-sensitive move is illegal")
        item.push(move)
        if not item.board.is_check():
            raise SystemExit("history-sensitive move does not check")
    if verifier.fourfold() != "not-mate" or fresh.fourfold() is not None:
        raise SystemExit("same checking move did not depend on history")
    occurrences = [i for i, state in enumerate(verifier.states) if state[0] == verifier.states[-1][0]]
    interval = verifier.states[occurrences[-4] + 1:]
    if (not all(checked for _, turn, checked in interval if turn == cshogi.WHITE)
            or all(checked for _, turn, checked in interval if turn == cshogi.BLACK)):
        raise SystemExit("history-sensitive repetition is not black-only continuous check")
    print(f"startpos history: 118 plies, checking move is a repetition only with history; "
          f"exact 1-ply proof: {sensitive_lines[0]}")


if __name__ == "__main__":
    main()
