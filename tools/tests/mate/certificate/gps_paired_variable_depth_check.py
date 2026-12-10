"""Check paired certificates at multiple depths with independent move generation."""

import os
from pathlib import Path
import re
import subprocess
import sys

import cshogi

from gps_combine_mate_refutation import combine_verified_trees
from gps_shortest_five_verify import legal_move
from gps_verify_certificate_cshogi import verify_certificate
from gps_verify_refutation_cshogi import verify_refutation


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


def main():
    data = Path(__file__).parent.parent / 'data'
    env = dict(os.environ, GPS_CORPUS_HISTORY_TREE_BYTES='134217728',
               GPS_CORPUS_HISTORY_TREE_NODES='3000000')

    def run(position, depth, *, auto=False):
        mode = 'historydfpnpairedauto' if auto else 'historydfpnpairedbudget'
        result = subprocess.run([sys.argv[1], mode, '10000000'],
                                input=position + '\t\n', text=True, capture_output=True,
                                env=dict(env, GPS_CORPUS_PAIR_DEPTH=str(depth)), timeout=120)
        return result

    for filename, depth, upper, auto in (('gps_certificate_apply_11.sfen', 11, 11, False),
                                         ('gps_certificate_apply_11.sfen', 11, 13, True),
                                         ('gps_nineteen_okamoto.sfen', 19, 19, False),
                                         ('gps_nineteen_okamoto.sfen', 19, 21, True)):
        position = (data / filename).read_text().strip()
        result = run(position, upper, auto=auto)
        result.check_returncode()
        lines = result.stdout.splitlines()
        fields = lines[0].split('\t')
        if len(fields) != 5 or fields[2] != '1' or 'paired=candidate' not in result.stderr:
            raise AssertionError(result.stderr)
        if auto and f'final-candidate-depth={depth} ' not in result.stderr:
            raise AssertionError(result.stderr)
        trees = {'paired-mate': [], 'paired-refutation': []}
        for line in lines[1:]:
            cells = line.split('\t')
            if cells[0] not in trees or int(cells[1]) != len(trees[cells[0]]):
                raise AssertionError(line)
            trees[cells[0]].append((cells[2], [int(child) for child in cells[3:]]))
        mate, refutation = trees['paired-mate'], trees['paired-refutation']
        verify_certificate(position, mate, depth)
        verify_refutation(position, refutation, depth - 2)
        line = combine_verified_trees(mate, refutation, depth - 2)
        if line != fields[4].split() or len(line) != depth or not legal_line(position, line):
            raise AssertionError(fields)
        print(f'{depth} plies (upper bound {upper}): mate tree {len(mate)}, refutation tree {len(refutation)}')

    position = (data / 'gps_certificate_apply_11.sfen').read_text().strip()
    for depth in (9, 13):
        result = run(position, depth)
        result.check_returncode()
        fields = result.stdout.splitlines()[0].split('\t')
        if fields[4] != 'none' or 'paired=unresolved' not in result.stderr:
            raise AssertionError(result.stderr)
        if depth == 13 and fields[3] == 'none':
            raise AssertionError('known mating move was lost')
    for depth in (0, 2, 4, 33, 'invalid'):
        if run(position, depth).returncode == 0:
            raise AssertionError(f'invalid depth {depth} was accepted')
    stopped = subprocess.run([sys.argv[1], 'historydfpnpairedautostop', '10000000'],
                             input=position + '\t\n', text=True, capture_output=True,
                             env=dict(env, GPS_CORPUS_PAIR_DEPTH='13'), timeout=120, check=True)
    fields = stopped.stdout.splitlines()[0].split('\t')
    if (len(fields) != 5 or fields[2] != '1' or fields[3] == 'none' or fields[4] != 'none'
            or not legal_line(position, fields[3].split()) or 'paired=unresolved' not in stopped.stderr):
        raise AssertionError(stopped.stderr)
    for limit in (70000, 10000000):
        def with_mode(mode):
            return subprocess.run([sys.argv[1], mode, str(limit)], input=position + '\t\n',
                                  text=True, capture_output=True, env=dict(env, GPS_CORPUS_PAIR_DEPTH='13'),
                                  timeout=120, check=True)
        expected = with_mode('historydfpnpairedauto')
        monitored = with_mode('historydfpnpairedautoprogress')
        match = re.search(r'progress-observations=(\d+)', monitored.stderr)
        if expected.stdout != monitored.stdout or not match or int(match.group(1)) == 0:
            raise AssertionError(monitored.stderr)
    print('shorter/longer bounds and invalid depths passed')


if __name__ == '__main__':
    main()
