"""Compare bounded USI mate searches and independently check their returned moves.

Example: python3 tools/tests/mate/gps_public_corpus.py ENGINE POSITIONS.sfen --solver GPSdfpn --output /tmp/gps-results.tsv
Requires cshogi. Only two-king legal SFENs are accepted; each SFEN begins the known history.
An independent verification limit is reported as unresolved, not as a solver failure.
TanukiMate ignores the depth setting, so its results are not a same-depth comparison.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

import cshogi

sys.path.insert(0, str(Path(__file__).parent / 'certificate'))
from gps_verify_history_mate import HistoryVerifier, UNKNOWN


def validate(sfen, moves, depth, verify_limit, require_bound=True):
    if not moves or len(moves) % 2 != 1 or len(moves) > depth:
        raise AssertionError(f'invalid line length: {moves}')
    path = HistoryVerifier(sfen, [], verify_limit, any_mate=True)
    for text in moves:
        move = path.board.move_from_usi(text)
        if not path.board.is_legal(move):
            raise AssertionError(f'illegal move: {text}: {sfen}')
        attacking = path.board.turn == path.attacker
        path.push(move)
        if (attacking and not path.board.is_check()) or path.fourfold() is not None:
            raise AssertionError(f'invalid check or repetition: {text}: {sfen}')
    if not path.board.is_check() or any(path.board.legal_moves):
        raise AssertionError(f'line does not end in mate: {moves}: {sfen}')
    proof = HistoryVerifier(sfen, [], verify_limit, any_mate=True)
    proof.push(proof.board.move_from_usi(moves[0]))
    result = proof.search(depth - 1)
    if result is UNKNOWN:
        return 'unresolved'
    if result is None:
        if not require_bound:
            return 'not-proven-within-depth'
        raise AssertionError(f'first move does not force mate within {depth}: {moves[0]}: {sfen}')
    return 'verified'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--solver', choices=('32bitNodeSolver', '64bitNodeSolver', 'GPSHistoryExperimental',
                                           'GPSdfpn', 'TanukiMate'),
                        default='GPSdfpn')
    parser.add_argument('--depth', type=int, default=7)
    parser.add_argument('--nodes', type=int, default=50000, help='0 leaves the node count unrestricted')
    parser.add_argument('--hash-mib', type=int, default=64)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--verify-nodes', type=int, default=1000000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.depth, args.hash_mib, args.verify_nodes, args.threads) < 1 or args.nodes < 0:
        parser.error('depth, hash, threads and verification limits must be positive; nodes must be nonnegative')
    if args.positions.resolve() == args.output.resolve():
        parser.error('output must differ from the input positions file')
    positions = [line.strip() for line in args.positions.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not positions or any(not cshogi.Board(sfen).is_ok() for sfen in positions):
        raise ValueError('positions must be nonempty legal two-king SFENs')
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    output = queue.Queue()

    def reader():
        for line in process.stdout:
            output.put(line.rstrip())
        output.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def send(text):
        process.stdin.write(text + '\n')
        process.stdin.flush()

    def until(prefix):
        lines = []
        while True:
            line = output.get(timeout=60)
            if line is None:
                raise RuntimeError(f'engine exited: {lines[-10:]}')
            lines.append(line)
            if line.startswith(prefix):
                return lines

    counts = Counter()
    results_file = None
    try:
        results_file = args.output.open('w', encoding='utf-8')
        send('usi')
        advertised = until('usiok')
        if args.solver != 'TanukiMate' and not any(
                line.startswith('option name SolverType ') and args.solver in line.split(' var ')[1:]
                for line in advertised):
            raise RuntimeError(f'engine does not advertise solver {args.solver}')
        options = [f'Threads value {args.threads}', f'USI_Hash value {args.hash_mib}']
        if args.solver != 'TanukiMate':
            options.append(f'SolverType value {args.solver}')
        for option in options:
            send('setoption name ' + option)
        send('isready')
        until('readyok')
        for index, sfen in enumerate(positions, 1):
            send('position sfen ' + sfen)
            depth_option = '' if args.solver == 'TanukiMate' else f' depth {args.depth}'
            nodes_option = f' nodes {args.nodes}' if args.nodes else ''
            send('go mate 30000' + nodes_option + depth_option)
            lines = until('checkmate ')
            tokens = lines[-1].split()[1:]
            matches = [re.search(r'\bnodes (\d+)', line) for line in lines if re.match(r'info\s+time\s+', line)]
            matches = [match for match in matches if match]
            # tanukiは制限到達時にinfo timeを出さず、独自の情報行だけを出すことがある。
            if not matches and args.solver == 'TanukiMate':
                matches = [match for line in lines
                           if (match := re.search(r'\bnodes_searched (\d+)', line))]
            if not matches:
                raise AssertionError(f'{index}: missing final node count: {lines}')
            nodes = int(matches[-1].group(1))
            reasons = [line.removeprefix('info string ') for line in lines if line.startswith('info string ')]
            reason = ' | '.join(reasons).replace('\t', ' ') if reasons else '-'
            if tokens in (['none'], ['timeout']):
                status, check, text = tokens[0], '-', '-'
            elif tokens == ['nomate']:
                status, check, text = 'nomate', '-', '-'
            else:
                outside_depth = args.solver == 'TanukiMate' and len(tokens) > args.depth
                status, text = ('mate-outside-depth' if outside_depth else 'mate'), ' '.join(tokens)
                check = validate(sfen, tokens, max(args.depth, len(tokens)) if outside_depth else args.depth,
                                 args.verify_nodes, args.solver != 'TanukiMate')
            counts[(status, check)] += 1
            digest = hashlib.sha256(sfen.encode('utf-8')).hexdigest()
            results_file.write(f'{index}\t{status}\t{nodes}\t{check}\t{text}\t{reason}'
                               f'\t{digest}\t{args.solver}\t{args.depth}\n')
            results_file.flush()
        send('quit')
        if process.wait(timeout=10):
            raise RuntimeError('engine exited with an error')
    finally:
        if results_file is not None:
            results_file.close()
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
    print(f'{args.solver}: {len(positions)} positions, {dict(counts)}')


if __name__ == '__main__':
    main()
