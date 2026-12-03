"""Exercise the experimental 21-ply history df-pn with a known longer mate."""

import argparse
import os
from pathlib import Path
import subprocess
import threading

import cshogi
from gps_history_dfpn_compare import check_witness
from gps_shortest_five_verify import legal_move
from gps_verify_history_mate import HistoryVerifier
from gps_verify_certificate_cshogi import verify_certificate


def valid_witness(position, moves):
    if len(moves) != 21 or not check_witness(position, moves, 21):
        return False
    path = HistoryVerifier(position, [], 1)
    for token in moves:
        path.push(legal_move(path.board, token))
        if path.fourfold() is not None:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', help='GPS_ENGINE_INTERFACE_CORPUS executable')
    parser.add_argument('engine', help='USI mate engine')
    args = parser.parse_args()
    position = (Path(__file__).with_name('data') / 'gps_nineteen_kinsyokei.sfen').read_text().strip()
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128')
    for mode, limit, status in (('historydfpn19frontier', 1000000, 'refuted-within-depth'),
                                ('historydfpn21frontier', 1, 'node-limit'),
                                ('historydfpn21frontier', 1000000, 'mate')):
        result = subprocess.run([args.corpus, mode, str(limit)], input=position + '\t\n', text=True,
                                capture_output=True, check=True, timeout=120, env=env)
        fields = result.stdout.strip().split('\t')
        if (len(fields) != 5 or fields[2] != '1' or int(fields[1]) > limit
                or f'status={status}' not in result.stderr):
            raise RuntimeError(f'{mode}: {result.stdout} {result.stderr}')
        if status != 'mate':
            if fields[3:] != ['none', 'none']:
                raise RuntimeError(f'{mode}: unexpected proof')
        elif (not valid_witness(position, fields[3].split())
              or fields[4] != 'none' or 'optimal=0' not in result.stderr):
            raise RuntimeError(f'{mode}: invalid or claimed optimal witness')
    result = subprocess.run([args.corpus, 'historydfpn21certificate', '1000000'],
                            input=position + '\t\n', text=True, capture_output=True,
                            check=True, timeout=120, env=env)
    output = result.stdout.splitlines()
    if 'certificate-export=complete' not in result.stderr or 'certificate-verify=verified' not in result.stderr:
        raise RuntimeError(f'certificate unavailable: {result.stderr}')
    tree = []
    for line in output[1:]:
        fields = line.split('\t')
        if len(fields) < 3 or fields[0] != 'certificate' or int(fields[1]) != len(tree):
            raise RuntimeError('malformed certificate')
        tree.append((fields[2], [int(index) for index in fields[3:]]))
    count, bound = verify_certificate(position, tree, 21)
    if count < 1 or bound != 21:
        raise RuntimeError(f'unexpected proof tree: {count} nodes, depth {bound}')
    # Removing or duplicating a defense must never validate.
    defender = next(i for i, (_, children) in enumerate(tree) if len(children) >= 2)
    for children in (tree[defender][1][1:],
                     tree[defender][1][:1] + tree[defender][1][1:-1] + tree[defender][1][:1]):
        bad = list(tree)
        bad[defender] = (tree[defender][0], children)
        try:
            verify_certificate(position, bad, 21)
        except ValueError:
            pass
        else:
            raise RuntimeError('damaged certificate was accepted')
    print(f'cshogi independently verified all defenses in {count} certificate nodes', flush=True)
    reference = cshogi.DfPn()
    reference.set_max_depth(21)
    reference.set_max_search_node(3000000)
    board = cshogi.Board(position)
    if not reference.search(board):
        raise RuntimeError('cshogi did not find its 21-ply proof')
    pv = [cshogi.move_to_usi(move) for move in reference.get_pv(board)]
    if not valid_witness(position, pv):
        raise RuntimeError('cshogi witness is invalid')
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(120, process.kill)
    watchdog.start()
    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()
    def read_until(prefix):
        lines = []
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f'engine exited: {lines[-8:]}')
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
    try:
        send('usi')
        read_until('usiok')
        send('setoption name SolverType value HistoryDfpnFrontierSfenExperimental')
        send('setoption name HistoryDfpnGoal value AnyMate')
        send('setoption name HistoryDfpnTreeNodes value 1000000')
        send('setoption name USI_Hash value 128')
        send('setoption name Threads value 1')
        send('isready')
        read_until('readyok')
        for depth, limit, mate in ((19, 1000000, False), (21, 1, False), (21, 1000000, True)):
            send('position sfen ' + position)
            send(f'go mate 30000 nodes {limit} depth {depth}')
            lines = read_until('checkmate ')
            pv = lines[-1].split()[1:]
            if mate:
                if not valid_witness(position, pv):
                    raise RuntimeError(f'USI: invalid witness: {lines}')
            elif pv != ['none']:
                raise RuntimeError(f'USI: unexpected proof: {lines}')
        send('quit')
        if process.wait(timeout=5):
            raise RuntimeError('engine exited with error')
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
    print(f'21-ply witness, 19-ply and node limits passed; cshogi witness {reference.searched_node} nodes; optimality not checked')


if __name__ == '__main__':
    main()
