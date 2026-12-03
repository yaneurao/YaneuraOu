"""Cross-check the unresolved 11-ply sample with cshogi's separate df-pn."""

import argparse
from pathlib import Path

import cshogi

from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('positions', type=Path, help='11-ply SFEN problem file')
    args = parser.parse_args()
    position = args.positions.read_text(encoding='utf-8').splitlines()[4].strip()
    path = HistoryVerifier(position, [], 1)
    for token in ('G*5i', '5h4g'):
        move = legal_move(path.board, token)
        if move is None:
            raise RuntimeError(f'illegal move: {token}')
        if token == '5h4g' and len(list(path.board.legal_moves)) != 1:
            raise RuntimeError('the first move has more than one legal defense')
        path.push(move)
        if token == 'G*5i' and not path.board.is_check():
            raise RuntimeError('first move is not check')
        if path.fourfold() is not None:
            raise RuntimeError('repetition in prefix')
    if path.board.is_check():
        raise RuntimeError('unexpected check after defense')
    solver = cshogi.DfPn()
    solver.set_max_depth(17)
    solver.set_max_search_node(3000000)
    if not solver.search(path.board):
        raise RuntimeError('cshogi df-pn did not find a mate')
    line = [cshogi.move_to_usi(move) for move in solver.get_pv(path.board)]
    for index, token in enumerate(line):
        move = legal_move(path.board, token)
        if move is None:
            raise RuntimeError(f'illegal PV move: {token}')
        path.push(move)
        if (index % 2 == 0 and not path.board.is_check()) or path.fourfold() is not None:
            raise RuntimeError(f'non-check or repetition in PV: {token}')
    if not path.board.is_check() or list(path.board.legal_moves):
        raise RuntimeError('PV does not end in mate')
    print(f'cshogi: {solver.searched_node} nodes; legal {len(line) + 2}-ply witness')
    print('G*5i 5h4g ' + ' '.join(line))
    print('Witness legality checked; full defense tree and optimality not independently verified.')


if __name__ == '__main__':
    main()
