"""Compare legal mate lines and independently verified shortest lines up to eleven plies."""

import argparse
from collections import Counter
from pathlib import Path

import cshogi

try:
    from .gps_shortest_eleven_verify import legal_move, verify
except ImportError:
    from gps_shortest_eleven_verify import legal_move, verify


def read_results(path, count):
    rows = path.read_text(encoding="utf-8").splitlines()
    if len(rows) != count:
        raise ValueError("corpus and results must have the same number of lines")
    results = []
    for index, row in enumerate(rows):
        fields = row.split("\t")
        if len(fields) != 4 or fields[0] != str(index) or fields[2] not in ("1", "-"):
            raise ValueError(f"line {index + 1}: invalid result format")
        results.append(fields[3].strip())
    return results


def legal_line(sfen, tokens):
    board = cshogi.Board(sfen)
    if not board.is_ok() or not tokens or len(tokens) % 2 == 0:
        return False
    for index, token in enumerate(tokens):
        move = legal_move(board, token)
        if move is None:
            return False
        board.push(move)
        if index % 2 == 0 and not board.is_check():
            return False
    return board.is_check() and not list(board.legal_moves)


def classify(sfen, result):
    if result in ("none", "nomate", "timeout"):
        return result
    tokens = result.split()
    if not legal_line(sfen, tokens):
        return "invalid-line"
    if len(tokens) > 11:
        return "legal-over-eleven"
    return verify(sfen, tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    positions = args.corpus.read_text(encoding="utf-8").splitlines()
    if not positions:
        raise ValueError("corpus must not be empty")
    candidates = read_results(args.candidate, len(positions))
    references = read_results(args.reference, len(positions))
    counts = Counter()
    for sfen, candidate, reference in zip(positions, candidates, references):
        candidate_status = classify(sfen, candidate)
        reference_status = classify(sfen, reference)
        counts["candidate-" + candidate_status] += 1
        counts["reference-" + reference_status] += 1
        if reference_status == "exact" and candidate_status == "nomate":
            counts["candidate-nomate-against-verified-mate"] += 1
        if candidate_status == "exact" and reference_status == "nomate":
            counts["reference-nomate-against-verified-mate"] += 1
        if reference_status == "exact" and candidate_status not in ("none", "nomate", "timeout", "invalid-line"):
            if len(candidate.split()) > len(reference.split()):
                counts["candidate-longer-than-verified-reference"] += 1
    print(" ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    if (counts["candidate-invalid-line"] or counts["reference-invalid-line"]
        or counts["candidate-nomate-against-verified-mate"] or counts["reference-nomate-against-verified-mate"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
