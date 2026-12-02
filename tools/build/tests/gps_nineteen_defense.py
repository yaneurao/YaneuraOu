"""Check a published 19-ply position whose strongest defenses need investigation."""

import argparse
import os
from pathlib import Path
import subprocess

import cshogi

from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experimental', help='corpus executable with GPS_DFPN_NINETEEN_STUDY')
    args = parser.parse_args()
    # 金少桂「双玉香歩①類型紹介」、詰将棋メーカー zubaj1kruo。
    position = (Path(__file__).with_name('data') / 'gps_nineteen_kinsyokei.sfen').read_text().strip()
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    for mode, limit, expected in (('historydfpn19frontier', 1000000, 'refuted-within-depth'),
                                  ('historybounded19full', 200000000, 'missing-proof')):
        result = subprocess.run([args.experimental, mode, str(limit)], input=position + '\t\n', text=True,
                                capture_output=True, check=True, timeout=180, env=env)
        fields = result.stdout.strip().split('\t')
        if (len(fields) not in (4, 5) or fields[2] != '1' or int(fields[1]) > limit
                or any(field != 'none' for field in fields[3:]) or f'status={expected}' not in result.stderr):
            raise RuntimeError(f'{mode}: unexpected result: {result.stdout} {result.stderr}')
        print(f'{mode}: {expected}, {fields[1]} nodes', flush=True)

    # 21手の一例の19手目では、合駒がなければ詰むが、合法な合駒が6種類ある。
    # いずれも直後に取って詰む。これは特定の手順の観察であり、作意の断定ではない。
    prefix = ('7e6c 7a8a 4g8g 7f8g L*8d S*8c P*8b 8a9a P*9b 8c9b '
              '8b8a+ 9b8a 8d8a+ 9a8a 6c7a+ 8a9b S*8c 9b9c 6d7e').split()
    path = HistoryVerifier(position, [], 1)
    for index, token in enumerate(prefix):
        move = legal_move(path.board, token)
        if move is None:
            raise RuntimeError(f'illegal prefix move: {token}')
        path.push(move)
        if (index % 2 == 0 and not path.board.is_check()) or path.fourfold() is not None:
            raise RuntimeError(f'non-check or repetition in prefix: {token}')
    replies = list(path.board.legal_moves)
    if {cshogi.move_to_usi(move) for move in replies} != {
            'R*8d', 'G*8d', 'S*8d', 'L*8d', 'P*8d', 'N*8d'}:
        raise RuntimeError('unexpected 19th-ply defenses')
    for reply in replies:
        path.push(reply)
        capture = legal_move(path.board, '7e8d')
        if capture is None:
            raise RuntimeError('cannot capture interposed piece')
        path.push(capture)
        if path.fourfold() is not None or not path.board.is_check() or list(path.board.legal_moves):
            raise RuntimeError('capturing the interposed piece does not mate')
        path.pop()
        path.pop()
    print('19th-ply check: all six legal interpositions are captured for mate', flush=True)

    # cshogi df-pnの手順は証明済み最善手順とは扱わず、合法な詰みの一例だけを検証する。
    board = cshogi.Board(position)
    engine = cshogi.DfPn()
    engine.set_max_depth(21)
    engine.set_max_search_node(3000000)
    if not engine.search(board):
        raise RuntimeError('cshogi df-pn did not find its 21-ply proof')
    line = [cshogi.move_to_usi(move) for move in engine.get_pv(board)]
    if len(line) != 21:
        raise RuntimeError(f'unexpected witness length: {len(line)}')
    path = HistoryVerifier(position, [], 1)
    for index, token in enumerate(line):
        move = legal_move(path.board, token)
        if move is None:
            raise RuntimeError(f'illegal witness move: {token}')
        path.push(move)
        if (index % 2 == 0 and not path.board.is_check()) or path.fourfold() is not None:
            raise RuntimeError(f'non-check or repetition in witness: {token}')
    if not path.board.is_check() or list(path.board.legal_moves):
        raise RuntimeError('witness does not end in mate')
    print(f'cshogi df-pn: 21-ply legal mating witness ({engine.searched_node} nodes); optimality not checked',
          flush=True)


if __name__ == '__main__':
    main()
