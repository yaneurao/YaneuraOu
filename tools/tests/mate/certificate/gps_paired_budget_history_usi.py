"""Check paired solver node boundaries on a one-king history fixture.

Usage: python3 tools/tests/mate/certificate/gps_paired_budget_history_usi.py ENGINE
Requires cshogi, python-shogi 1.1.1 and a mate engine built with
GPS_DFPN_REFUTATION_STUDY, GPS_DFPN_FLAT_CERTIFICATE_STUDY and
GPS_DFPN_LONG_DEPTH_STUDY. This tests the flat experimental solver.
"""
import argparse
from pathlib import Path
import subprocess
import threading

from gps_verify_one_king_shogi import legal_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    args = parser.parse_args()
    fixture = (Path(__file__).parent.parent / 'data' / 'gps_one_king_history21.tsv').read_text().strip()
    position, moves = fixture.split('\t')
    history = moves.split()
    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(180, process.kill)
    watchdog.start()

    def send(line):
        process.stdin.write(line + '\n')
        process.stdin.flush()

    def until(prefix):
        lines = []
        for line in process.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f'engine exited awaiting {prefix}: {lines[-10:]}')

    def search(goal, limit):
        send('setoption name HistoryDfpnGoal value ' + goal)
        send('position sfen ' + position + ' moves ' + moves)
        send(f'go mate 30000 nodes {limit} depth 21')
        lines = until('checkmate ')
        info = [line for line in lines if line.startswith('info time ') and ' nodes ' in line]
        if not info:
            raise AssertionError('missing node count')
        nodes = int(info[-1].split(' nodes ')[1].split()[0])
        if nodes > limit:
            raise AssertionError(f'node limit exceeded: {nodes} > {limit}')
        answer = lines[-1].split()[1:]
        if answer == ['none']:
            return None, nodes
        if answer in (['timeout'], ['nomate']) or not legal_line(position, answer, history):
            raise AssertionError(f'invalid answer: {answer}')
        return answer, nodes

    try:
        send('usi')
        if not any('HistoryDfpnPairedFlatSfenExperimental' in line for line in until('usiok')):
            raise AssertionError('flat paired solver missing')
        for option in ('NumaPolicy value none', 'Threads value 1', 'USI_Hash value 1024',
                       'HistoryDfpnTreeNodes value 10000000',
                       'SolverType value HistoryDfpnPairedFlatSfenExperimental'):
            send('setoption name ' + option)
        send('isready')
        until('readyok')
        complete, total = search('OptimalLine', 10000000)
        if complete is None or len(complete) != 21 or total < 2:
            raise AssertionError(f'21-ply proof not completed: {complete}, {total}')
        before, _ = search('OptimalLine', total - 1)
        boundary, boundary_nodes = search('OptimalLine', total)
        if before is not None or boundary != complete or boundary_nodes != total:
            raise AssertionError('optimal-line node boundary changed')
        low, high = 1, total
        while low < high:
            middle = (low + high) // 2
            answer, _ = search('PreferShort', middle)
            if answer is None:
                low = middle + 1
            else:
                high = middle
        first = low
        if first >= total:
            raise AssertionError('no earlier witness found')
        no_witness, _ = search('PreferShort', first - 1)
        witness, witness_nodes = search('PreferShort', first)
        no_optimal, _ = search('OptimalLine', first)
        if no_witness is not None or witness is None or witness_nodes != first or no_optimal is not None:
            raise AssertionError('witness node boundary changed')
        print(f'history 21-ply: witness at {first}, optimal line at {total}; limits respected')
    finally:
        if process.poll() is None:
            send('quit')
            process.wait(timeout=10)
        watchdog.cancel()


if __name__ == '__main__':
    main()
