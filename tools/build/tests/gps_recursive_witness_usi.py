#!/usr/bin/env python3
"""Exercise the experimental recursive witness solver over USI."""
import argparse
from pathlib import Path
import subprocess
import threading

import cshogi
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine')
    parser.add_argument('--study-engine', help='optional MATE_ENGINE_INSTANCE_SMOKE executable')
    args = parser.parse_args()
    proc = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(45, proc.kill)
    watchdog.start()

    def send(command):
        proc.stdin.write(command + '\n')
        proc.stdin.flush()

    def read_until(prefix):
        lines = []
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f'engine exited: {lines[-8:]}')
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines

    def ready(solver):
        send('setoption name SolverType value ' + solver)
        send('isready')
        return read_until('readyok')

    def search(sfen, history='', nodes=20000, depth=3):
        send('position sfen ' + sfen + (' moves ' + history if history else ''))
        send(f'go mate 10000 nodes {nodes} depth {depth}')
        return read_until('checkmate ')

    def verify(sfen, history, lines, depth=3):
        answer = lines[-1].split()[1:]
        if not answer or answer[0] in ('none', 'nomate', 'timeout'):
            raise RuntimeError(f'expected mate: {lines}')
        board = cshogi.Board(sfen)
        prior = history.split()
        for token in prior:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal history: {token}')
            board.push(move)
        attacker = board.turn
        for token in answer:
            move = board.move_from_usi(token)
            if not move or not board.is_legal(move):
                raise RuntimeError(f'illegal mate line: {token}')
            attacking = board.turn == attacker
            board.push(move)
            if attacking and not board.is_check():
                raise RuntimeError('non-checking attack')
        if not board.is_check() or list(board.legal_moves):
            raise RuntimeError('line does not end in mate')
        check = HistoryVerifier(sfen, prior + answer[:1], 200000, prune_longer_attacks=True)
        check.attacker = attacker
        length = check.search(depth - 1)
        if not isinstance(length, int) or length + 1 != len(answer):
            raise RuntimeError(f'fixed first move not independently verified: {lines}')

    try:
        send('usi')
        options = read_until('usiok')
        for name in ('RecursiveWitnessExperimental', 'RecursiveWitnessSfenExperimental'):
            if not any(name in line for line in options):
                raise RuntimeError(f'missing option {name}')
        if not any('RecursiveWitnessGoal' in line and 'OptimalLine' in line for line in options):
            raise RuntimeError('missing recursive witness goal option')
        if not any('HistoryDfpnGoal' in line and 'default OptimalLine' in line for line in options):
            raise RuntimeError('missing history dfpn goal option or changed default')
        send('setoption name Threads value 1')
        send('setoption name NumaPolicy value none')
        sfen = ('l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/'
                'NP2+nPPR1/2+bS2GK1/L6NL b 3GSP4p 93')
        ready('RecursiveWitnessExperimental')
        if search(sfen)[-1] != 'checkmate none':
            raise RuntimeError('unvalidated SFEN history accepted')
        long_history = Path(__file__).with_name('data').joinpath('gps_recursive_root_long_history.tsv')
        for row in long_history.read_text().splitlines():
            initial, moves = row.split('\t')
            send('position startpos moves ' + moves)
            send('go mate 10000 nodes 20000 depth 3')
            verify(initial, moves, read_until('checkmate '))
        ready('RecursiveWitnessSfenExperimental')
        any_result = search(sfen)
        verify(sfen, '', any_result)
        info = [line.split() for line in any_result if line.startswith('info time ') and 'nodes' in line]
        any_nodes = int(info[-1][info[-1].index('nodes') + 1])
        send('setoption name RecursiveWitnessGoal value OptimalLine')
        limited_optimal = search(sfen, nodes=any_nodes)
        if limited_optimal[-1] != 'checkmate none':
            raise RuntimeError(f'unverified optimal line returned: {limited_optimal}')
        send('setoption name RecursiveWitnessGoal value PreferShort')
        verify(sfen, '', search(sfen, nodes=any_nodes))
        send('setoption name RecursiveWitnessGoal value OptimalLine')
        optimal = search(sfen, nodes=100000)
        verify(sfen, '', optimal)
        exact = HistoryVerifier(sfen, [], 200000, prune_longer_attacks=True).verify(optimal[-1].split()[1:])
        if exact != 'exact':
            raise RuntimeError(f'optimal line not independently verified: {exact}')
        send('setoption name RecursiveWitnessGoal value AnyMate')
        longer_witness = ('l3p1Bnl/8k/p4R1p1/1p+B2Lp1p/2p1P1P2/3P3sP/'
                          'PP3PN2/3S1GK2/3G4L b 2G2NPr2s3p 135')
        fallback = search(longer_witness)
        verify(longer_witness, '', fallback)
        if fallback[-1].split()[1] == '4c4b+':
            raise RuntimeError('accepted a first move whose ordinary witness exceeds the depth limit')
        info = [line.split() for line in fallback if line.startswith('info time ') and 'nodes' in line]
        nodes = int(info[-1][info[-1].index('nodes') + 1])
        if nodes < 2:
            raise RuntimeError('missing fallback node count')
        verify(longer_witness, '', search(longer_witness, nodes=nodes))
        if search(longer_witness, nodes=nodes - 1)[-1] != 'checkmate none':
            raise RuntimeError('fallback exceeded its shared node limit')
        limited = search(sfen, nodes=1)
        if limited[-1] != 'checkmate none' or not any('node limit reached' in line for line in limited):
            raise RuntimeError(f'node limit failed: {limited}')
        history_sfen = ('l1+B2k1nl/4s1g2/p3G4/4p1p1p/PP1p1N1n1/2P1P1PSP/'
                        '1G1P1P1s1/3+p5/LN1b3KL w 2RGS2P2p 116')
        verify(history_sfen, '6i4g+ 2i3i', search(history_sfen, '6i4g+ 2i3i'))
        cycle_sfen = 'k8/9/9/9/4R4/9/9/9/8K b P 1'
        cycle = '1i1h 9a9b 1h1i 9b9a'
        if search(cycle_sfen, ' '.join([cycle] * 3))[-1] != 'checkmate none':
            raise RuntimeError('fourfold history accepted as mate')
        sensitive = Path(__file__).with_name('data').joinpath('gps_history_sensitive_sfen.tsv')
        history_sfen, prior, _ = sensitive.read_text().splitlines()[2].split('\t')
        unresolved = search(history_sfen, prior, nodes=200000, depth=7)
        if unresolved[-1] != 'checkmate none' or not any('line not completed' in line for line in unresolved):
            raise RuntimeError(f'history-sensitive search should remain unresolved: {unresolved}')
        reports = [line.split() for line in unresolved if line.startswith('info time ') and 'nodes' in line]
        used = int(reports[-1][reports[-1].index('nodes') + 1])
        if not 1 < used < 200000:
            raise RuntimeError(f'unexpected node count: {unresolved}')
        if args.study_engine:
            prefix = subprocess.run([args.study_engine, '--gps-root-corpus', '7', '200000'],
                                    input=history_sfen + '\t' + prior + '\n', text=True,
                                    capture_output=True, check=True, timeout=30).stdout.strip().split('\t')
            if len(prefix) != 3 or prefix[0] != 'unknown' or not 0 < int(prefix[2]) < used:
                raise RuntimeError(f'additional search not confirmed: {prefix}, total={used}')
        limited = search(history_sfen, prior, nodes=used - 1, depth=7)
        if limited[-1] != 'checkmate none' or not any('node limit reached' in line for line in limited):
            raise RuntimeError(f'additional search did not share the node limit: {limited}')
        send('position sfen ' + sfen)
        send('go mate 30000 depth 9')
        send('stop')
        stopped = read_until('checkmate ')
        if stopped[-1] != 'checkmate none':
            verify(sfen, '', stopped, depth=9)
        verify(sfen, '', search(sfen))
        ready('HistoryDfpnSfenExperimental')
        for goal in ('AnyMate', 'PreferShort', 'OptimalLine'):
            send('setoption name HistoryDfpnGoal value ' + goal)
            if search(sfen, nodes=1)[-1] != 'checkmate none':
                raise RuntimeError(f'history dfpn {goal} exceeded node limit')
            verify(sfen, '', search(sfen))
        ready('32bitNodeSolver')
        ready('RecursiveWitnessSfenExperimental')
        verify(sfen, '', search(sfen))
        send('quit')
        if proc.wait(timeout=5):
            raise RuntimeError('engine exited with error')
        print('experimental USI: history assumption, limits, legal mate and solver switching passed')
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == '__main__':
    main()
