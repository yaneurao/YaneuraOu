"""Compare existence-only verification with the shortest-mate verifier."""

import argparse
from pathlib import Path

from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions', type=Path, help='7-ply SFEN problem file')
    args = parser.parse_args()
    positions = args.positions.read_text(encoding='utf-8').splitlines()[:20]
    if len(positions) != 20:
        raise ValueError('at least 20 positions are required')
    for index, position in enumerate(positions, 1):
        for depth in (5, 7):
            full = HistoryVerifier(position, [], 1000000, prune_longer_attacks=True)
            existence = HistoryVerifier(position, [], 1000000, any_mate=True)
            shortest, found = full.search(depth), existence.search(depth)
            if (shortest is UNKNOWN or found is UNKNOWN or (shortest is None) != (found is None)
                    or (shortest is not None and found < shortest)):
                raise RuntimeError(f'line {index}, depth {depth}: inconsistent results')
        if HistoryVerifier(position, [], 1, any_mate=True).search(7) is not UNKNOWN:
            raise RuntimeError(f'line {index}: node limit did not leave result unknown')
    try:
        HistoryVerifier(positions[0], [], 1, any_mate=True).verify(['invalid'])
    except ValueError:
        pass
    else:
        raise RuntimeError('existence-only search cannot verify optimality')
    print('20 positions: existence agrees with shortest search at 5 and 7 plies; limits checked')


if __name__ == '__main__':
    main()
