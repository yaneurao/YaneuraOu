"""Compare checking-move ordering after each move in reproducible traces."""

from collections import Counter
from pathlib import Path
import subprocess
import sys


def main(path, gps, reference, escapes=False, delay=False, cheap=False, suitability=False):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or any("\t" not in line for line in lines):
        raise ValueError("expected SFEN and move trace separated by a tab")
    data = "\n".join(lines) + "\n"
    results = []
    for executable in (gps, reference):
        mode = "suittrace" if suitability else "escapetrace-cheap" if cheap else "escapetrace-delay" if delay else "escapetrace" if escapes else "checktrace"
        result = subprocess.run([executable, mode], input=data, text=True,
                                capture_output=True, check=True, timeout=120)
        rows = result.stdout.splitlines()
        if len(rows) != len(lines):
            raise ValueError("unexpected number of traces")
        parsed = []
        for index, (line, row) in enumerate(zip(lines, rows)):
            parts = row.split("|")
            if row == "unsupported":
                parsed.append(None)
            elif len(parts) != len(line.split("\t", 1)[1].split()) + 2 or parts[-1] != "1":
                raise ValueError(f"invalid or unrestored trace on line {index + 1}")
            else:
                parsed.append(parts[:-1])
        results.append(parsed)
    counts = Counter()
    for index, (actual, expected) in enumerate(zip(*results)):
        if actual is None or expected is None:
            counts["unsupported_traces"] += 1
            continue
        for ply, (a, b) in enumerate(zip(actual, expected)):
            if a == "unsupported" or b == "unsupported":
                counts["unsupported_positions"] += 1
                if a == "unsupported" and b != "unsupported":
                    counts["gps_only_unsupported"] += 1
                elif b == "unsupported" and a != "unsupported":
                    counts["reference_only_unsupported"] += 1
                continue
            a_flag, a_moves = a.split(":", 1)
            b_flag, b_moves = b.split(":", 1)
            if suitability:
                counts["suitable"] += b_flag == "1"
            a_moves, b_moves = a_moves.split(), b_moves.split()
            counts["checking_moves"] += len(b_moves)
            counts["multiple_moves"] += len(b_moves) >= 2
            if a_flag != b_flag or sorted(a_moves) != sorted(b_moves):
                print(f"move-set or pawn-candidate difference: trace={index + 1} ply={ply}")
                counts["set_conflicts"] += 1
            elif a_moves != b_moves:
                print(f"order difference: trace={index + 1} ply={ply}")
                counts["order_conflicts"] += 1
            else:
                counts["equal"] += 1
    label = "escape_moves" if escapes or delay or cheap else "checking_moves"
    print(f"traces={len(lines)} equal={counts['equal']} {label}={counts['checking_moves']} "
          f"multiple_moves={counts['multiple_moves']} unsupported_traces={counts['unsupported_traces']} "
          f"unsupported_positions={counts['unsupported_positions']} gps_only_unsupported={counts['gps_only_unsupported']} "
          f"reference_only_unsupported={counts['reference_only_unsupported']} set_conflicts={counts['set_conflicts']} "
          f"order_conflicts={counts['order_conflicts']}")
    if suitability:
        print(f"suitable={counts['suitable']}")
    if counts["set_conflicts"] or counts["order_conflicts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] not in ("--escapes", "--delay", "--cheap", "--suitability")):
        raise SystemExit("usage: python gps_osl_check_trace_compare.py TRACES.tsv GPS_REFERENCE CSHOGI_REFERENCE [--escapes|--delay|--cheap|--suitability]")
    main(*sys.argv[1:4], escapes=sys.argv[4:] == ["--escapes"], delay=sys.argv[4:] == ["--delay"], cheap=sys.argv[4:] == ["--cheap"], suitability=sys.argv[4:] == ["--suitability"])
