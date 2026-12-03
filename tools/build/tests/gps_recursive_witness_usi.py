#!/usr/bin/env python3
"""Exercise the experimental recursive witness solver over USI."""
import argparse
import subprocess
import threading

import cshogi
from gps_verify_history_mate import HistoryVerifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('engine')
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

    def search(sfen, history='', nodes=20000):
        send('position sfen ' + sfen + (' moves ' + history if history else ''))
        send(f'go mate 10000 nodes {nodes} depth 3')
        return read_until('checkmate ')

    def verify(sfen, history, lines):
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
        length = check.search(2)
        if not isinstance(length, int) or length + 1 != len(answer):
            raise RuntimeError(f'fixed first move not independently verified: {lines}')

    try:
        send('usi')
        options = read_until('usiok')
        for name in ('RecursiveWitnessExperimental', 'RecursiveWitnessSfenExperimental'):
            if not any(name in line for line in options):
                raise RuntimeError(f'missing option {name}')
        send('setoption name Threads value 1')
        send('setoption name NumaPolicy value none')
        sfen = ('l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/'
                'NP2+nPPR1/2+bS2GK1/L6NL b 3GSP4p 93')
        ready('RecursiveWitnessExperimental')
        if search(sfen)[-1] != 'checkmate none':
            raise RuntimeError('unvalidated SFEN history accepted')
        ready('RecursiveWitnessSfenExperimental')
        verify(sfen, '', search(sfen))
        longer_witness = ('l3p1Bnl/8k/p4R1p1/1p+B2Lp1p/2p1P1P2/3P3sP/'
                          'PP3PN2/3S1GK2/3G4L b 2G2NPr2s3p 135')
        if search(longer_witness)[-1] != 'checkmate none':
            raise RuntimeError('incomplete ordinary witness was accepted')
        limited = search(sfen, nodes=1)
        if limited[-1] != 'checkmate none' or not any('node limit reached' in line for line in limited):
            raise RuntimeError(f'node limit failed: {limited}')
        history_sfen = ('l1+B2k1nl/4s1g2/p3G4/4p1p1p/PP1p1N1n1/2P1P1PSP/'
                        '1G1P1P1s1/3+p5/LN1b3KL w 2RGS2P2p 116')
        verify(history_sfen, '6i4g+ 2i3i', search(history_sfen, '6i4g+ 2i3i'))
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
