"""Independently check completed short history-GPS results with cshogi.

Usage: python3 tools/tests/mate/gps_history_gps_short_corpus.py CORPUS_BINARY POSITIONS.sfen [--depth 1|3|5|7]
Requires cshogi and the GPS_ENGINE_INTERFACE_CORPUS=1 build. Each line must be
a legal two-king position; SFEN is treated as the start of the known history.
Unknown results are counted, not treated as no mate.
"""
import argparse
import os
import subprocess

import cshogi


def forced_mate(board, remaining, attacker):
    moves = list(board.legal_moves)
    if board.turn != attacker and board.is_check() and not moves:
        return True
    if remaining == 0:
        return False
    if board.turn == attacker:
        for move in moves:
            board.push(move)
            matched = board.is_check() and forced_mate(board, remaining - 1, attacker)
            board.pop()
            if matched:
                return True
        return False
    if not board.is_check() or not moves:
        return False
    for move in moves:
        board.push(move)
        matched = forced_mate(board, remaining - 1, attacker)
        board.pop()
        if not matched:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions')
    parser.add_argument('--depth', type=int, choices=(1, 3, 5, 7), default=1)
    parser.add_argument('--nodes', type=int, default=10000, help='solver node limit per position')
    parser.add_argument('--timeout', type=int, default=120, help='solver timeout in seconds')
    parser.add_argument('--table-mib', type=int, default=0, help='bounded record-table size; 0 uses the existing table')
    parser.add_argument('--compare-unbounded', action='store_true', help='compare all outputs with the existing table')
    parser.add_argument('--compare-linear', action='store_true', help='compare with the same bounded table without an index')
    parser.add_argument('--full-line', action='store_true', help='reconstruct and verify a complete mate line')
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error('--timeout must be positive')
    if args.nodes < 1:
        parser.error('--nodes must be positive')
    if args.table_mib < 0 or ((args.compare_unbounded or args.compare_linear) and not args.table_mib):
        parser.error('--table-mib must be nonnegative and positive for table comparisons')
    with open(args.positions, encoding='utf-8') as source:
        positions = [line.strip() for line in source if line.strip()]
    if not positions:
        raise ValueError('no positions supplied')
    for position in positions:
        if not cshogi.Board(position).is_ok():
            raise ValueError(f'not a legal two-king position: {position}')
    environment = dict(os.environ, GPS_HISTORY_GPS_DEPTH=str(args.depth))
    environment.pop('GPS_HISTORY_GPS_RECORD_BYTES', None)
    environment.pop('GPS_HISTORY_GPS_INDEX_SLOTS', None)
    environment.pop('GPS_HISTORY_GPS_LINE', None)
    if args.full_line:
        environment['GPS_HISTORY_GPS_LINE'] = '1'
    if args.table_mib:
        environment['GPS_HISTORY_GPS_RECORD_BYTES'] = str(args.table_mib * 1024 * 1024)
    result = subprocess.run([args.engine, 'historygpsstudy', str(args.nodes)], env=environment,
                            input='\n'.join(positions) + '\n', text=True,
                            capture_output=True, check=True, timeout=args.timeout)
    lines = result.stdout.splitlines()
    if args.compare_unbounded:
        unbounded_environment = dict(environment)
        del unbounded_environment['GPS_HISTORY_GPS_RECORD_BYTES']
        unbounded = subprocess.run([args.engine, 'historygpsstudy', str(args.nodes)], env=unbounded_environment,
                                   input='\n'.join(positions) + '\n', text=True, capture_output=True,
                                   check=True, timeout=args.timeout)
        if lines != unbounded.stdout.splitlines():
            raise AssertionError('bounded and unbounded record tables produced different results')
    if args.compare_linear:
        linear_environment = dict(environment, GPS_HISTORY_GPS_INDEX_SLOTS='0')
        linear = subprocess.run([args.engine, 'historygpsstudy', str(args.nodes)], env=linear_environment,
                                input='\n'.join(positions) + '\n', text=True, capture_output=True,
                                check=True, timeout=args.timeout)
        if lines != linear.stdout.splitlines():
            raise AssertionError('indexed and linear bounded record tables produced different results')
    if len(lines) != len(positions):
        raise AssertionError(f'expected {len(positions)} results, got {len(lines)}: {result.stderr}')
    counts = {'mate': 0, 'no-mate-within-depth': 0, 'unknown': 0}
    for index, (position, line) in enumerate(zip(positions, lines), 1):
        status, nodes, text = line.split('\t')
        if status not in counts or not 0 <= int(nodes) <= args.nodes:
            raise AssertionError(f'{index}: invalid result {line}')
        board = cshogi.Board(position)
        if status == 'mate':
            moves = text.split()
            if not moves or (not args.full_line and len(moves) != 1):
                raise AssertionError(f'{index}: invalid mate line {text}')
            move = board.move_from_usi(moves[0])
            if not board.is_legal(move):
                raise AssertionError(f'{index}: invalid mate move {text}: {position}')
            attacker = board.turn
            board.push(move)
            mate = board.is_check() and forced_mate(board, args.depth - 1, attacker)
            board.pop()
            if not mate:
                raise AssertionError(f'{index}: move does not force mate within {args.depth}: {text}: {position}')
            if args.full_line:
                if len(moves) > args.depth or len(moves) % 2 != 1:
                    raise AssertionError(f'{index}: invalid mate line length: {text}')
                for item in moves:
                    move = board.move_from_usi(item)
                    if not board.is_legal(move):
                        raise AssertionError(f'{index}: illegal move in line: {text}: {position}')
                    attacking = board.turn == attacker
                    board.push(move)
                    if attacking and not board.is_check():
                        raise AssertionError(f'{index}: attacking move is not check: {text}: {position}')
                if not board.is_check() or any(board.legal_moves):
                    raise AssertionError(f'{index}: line does not end in mate: {text}: {position}')
        elif status == 'no-mate-within-depth':
            if forced_mate(board, args.depth, board.turn):
                raise AssertionError(f'{index}: mate within {args.depth} exists: {position}')
        counts[status] += 1
    print(f"{len(positions)} positions: {counts['mate']} mate, "
          f"{counts['no-mate-within-depth']} no mate within {args.depth}, {counts['unknown']} unknown")


if __name__ == '__main__':
    main()
