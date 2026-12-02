"""Verify each newly proved GPS cycle fallback result and its witness."""

import argparse
from pathlib import Path

if __package__:
    from .gps_cycle_verify_certificate import verify_witness_rows
else:
    from gps_cycle_verify_certificate import verify_witness_rows


def verify_fallback(positions, baseline, combined, witnesses, yaneuraou_reference=None,
                    require_structural=False, graph_node_limit=None):
    if not positions or not (len(positions) == len(baseline) == len(combined) == len(witnesses)):
        raise ValueError("input and output counts differ or are empty")
    if graph_node_limit is not None and graph_node_limit <= 0:
        raise ValueError("graph node limit must be positive")
    newly_proved = 0
    for index, (before_line, after_line, witness_line) in enumerate(zip(baseline, combined, witnesses)):
        before, after, witness = (line.split("\t") for line in (before_line, after_line, witness_line))
        if (len(before) != 4 or len(after) != 4 or len(witness) != 4
                or before[0] != str(index) or after[0] != str(index) or witness[0] != str(index)
                or not before[1].isdigit() or not after[1].isdigit()
                or before[2] != "1" or after[2] != "1"):
            raise ValueError(f"invalid result, changed nodes or unrestored position on line {index + 1}")
        old, new = before[3].strip(), after[3].strip()
        if not old or not new:
            raise ValueError(f"empty result on line {index + 1}")
        before_nodes, after_nodes = int(before[1]), int(after[1])
        if graph_node_limit is None:
            if before_nodes != after_nodes:
                raise ValueError(f"changed nodes on line {index + 1}")
        elif (before_nodes > graph_node_limit or after_nodes > graph_node_limit
              or after_nodes < before_nodes or (old != "none" and after_nodes != before_nodes)):
            raise ValueError(f"invalid combined node count on line {index + 1}")
        if old != new and (old != "none" or new != "nomate"):
            raise ValueError(f"unexpected search result change on line {index + 1}")
        changed = old == "none" and new == "nomate"
        if (witness[1] == "nomate") != changed:
            raise ValueError(f"missing or unexpected fallback witness on line {index + 1}")
        newly_proved += changed
    verified, unknown, early, states = verify_witness_rows(witnesses, yaneuraou_reference, positions, require_structural)
    if verified != newly_proved:
        raise ValueError("verified witness count differs from changed results")
    return newly_proved, unknown, early, states


def verify_reference_results(combined, reference):
    """Compare definitive outcomes with a reference that emits 0/1/2 and node counts."""
    if not combined or len(combined) != len(reference):
        raise ValueError("reference and output counts differ or are empty")
    mates = nomates = inconclusive = 0
    for index, (result_line, reference_line) in enumerate(zip(combined, reference)):
        result, expected = result_line.split("\t"), reference_line.split()
        if (len(result) != 4 or result[0] != str(index) or len(expected) != 2
                or expected[0] not in ("0", "1", "2") or not expected[1].isdigit()):
            raise ValueError(f"invalid reference result on line {index + 1}")
        move = result[3].strip()
        if not move:
            raise ValueError(f"empty result on line {index + 1}")
        actual = "0" if move == "none" else "2" if move == "nomate" else "1"
        if actual == "0" or expected[0] == "0":
            inconclusive += 1
        elif actual != expected[0]:
            raise ValueError(f"reference result differs on line {index + 1}")
        elif actual == "1":
            mates += 1
        else:
            nomates += 1
    return mates, nomates, inconclusive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", help="input corpus, one SFEN per line")
    parser.add_argument("baseline", help="partialdagoracle TSV results")
    parser.add_argument("combined", help="partialdagoracleshared TSV results")
    parser.add_argument("witnesses", help="partialdagoraclesharedwitness TSV results")
    parser.add_argument("--yaneuraou-reference", help="GPS corpus reference executable")
    parser.add_argument("--reference-results", help="reference results: 0/1/2 and node count, one per line")
    parser.add_argument("--require-structural", action="store_true", help="check necessary board conditions on every proof position")
    parser.add_argument("--graph-node-limit", type=int, help="combined search and graph node limit")
    args = parser.parse_args()
    contents = [Path(path).read_text(encoding="utf-8").splitlines()
                for path in (args.positions, args.baseline, args.combined, args.witnesses)]
    changed, unknown, early, states = verify_fallback(*contents, yaneuraou_reference=args.yaneuraou_reference,
                                                     require_structural=args.require_structural,
                                                     graph_node_limit=args.graph_node_limit)
    print(f"verified changes={changed} without-witness={unknown} early={early} positions={states}")
    if args.reference_results:
        reference = Path(args.reference_results).read_text(encoding="utf-8").splitlines()
        mates, nomates, inconclusive = verify_reference_results(contents[2], reference)
        print(f"reference agreement mate={mates} nomate={nomates} inconclusive={inconclusive}")


if __name__ == "__main__":
    main()
