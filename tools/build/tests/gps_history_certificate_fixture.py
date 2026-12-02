"""Regenerate the cshogi-derived certificate for the history-sensitive fixture."""

import argparse
from pathlib import Path

import cshogi

from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare against the checked-in fixture')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    row = (Path(__file__).with_name('data') / 'gps_history_sensitive_sfen.tsv').read_text().splitlines()[0]
    sfen, history, known = row.split('\t')
    historical = HistoryVerifier(sfen, history.split(), 1000000)
    fresh = HistoryVerifier(historical.board.sfen(), [], 10000000)
    if fresh.verify(known.split()) != 'exact':
        raise RuntimeError('independent verifier did not confirm the 7-ply line')
    fresh = HistoryVerifier(historical.board.sfen(), [], 10000000)
    rows = []

    def edge(parent, move, remaining):
        fresh.push(move)
        if fresh.fourfold() is not None:
            raise RuntimeError('certificate contains a repetition')
        index = len(rows) + 1
        rows.append((parent, cshogi.move_to_usi(move)))
        if fresh.board.turn == fresh.attacker:
            if remaining <= 0:
                raise RuntimeError('attack exceeds the depth limit')
            for candidate in list(fresh.board.legal_moves):
                fresh.push(candidate)
                checking = fresh.board.is_check() and fresh.fourfold() is None
                result = fresh.search(remaining - 1) if checking else None
                fresh.pop()
                if result is not None and result is not UNKNOWN:
                    edge(index, candidate, remaining - 1)
                    break
            else:
                raise RuntimeError('attack certificate missing')
        else:
            if not fresh.board.is_check():
                raise RuntimeError('defender is not in check')
            for candidate in list(fresh.board.legal_moves):
                if remaining <= 0:
                    raise RuntimeError('defense exceeds the depth limit')
                edge(index, candidate, remaining - 1)
        fresh.pop()

    first = fresh.board.move_from_usi(known.split()[0])
    if not first or not fresh.board.is_legal(first):
        raise RuntimeError('initial move is illegal')
    edge(0, first, 6)
    output = 'R"CERT(\n' + ''.join(f'{parent} {move}\n' for parent, move in rows) + ')CERT"\n'
    fixture = root / 'source/testcmd/data/gps_history_certificate.inc'
    if args.check:
        if fixture.read_text() != output:
            raise RuntimeError('checked-in certificate differs from regenerated fixture')
        print(f'certificate matches: {len(rows) + 1} nodes')
    else:
        fixture.write_text(output)
        print(f'wrote {fixture}: {len(rows) + 1} nodes')


if __name__ == '__main__':
    main()
