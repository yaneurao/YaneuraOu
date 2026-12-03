"""Check the 23-ply depth experiment and its independently replayed proof tree."""

import argparse
import os
from pathlib import Path
import subprocess
import threading

from gps_compare_mate_lines import legal_line
from gps_verify_certificate_cshogi import verify_certificate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', help='corpus binary compiled with GPS_DFPN_LONG_DEPTH_STUDY')
    parser.add_argument('engine', help='mate engine compiled with the same study flag')
    parser.add_argument('--normal-corpus', help='optional ordinary corpus binary, without the study flag')
    args = parser.parse_args()
    sfen = (Path(__file__).with_name('data') / 'gps_twenty_three_added_king.sfen').read_text().strip()
    env = dict(os.environ, GPS_CORPUS_HASH_MB='128', GPS_CORPUS_HISTORY_TREE_BYTES='134217728',
               GPS_CORPUS_HISTORY_TREE_NODES='2000000')

    def corpus(binary, mode, nodes):
        return subprocess.run([binary, mode, str(nodes)], input=sfen + '\t\n', text=True,
                              capture_output=True, env=env, check=True, timeout=120)

    if args.normal_corpus:
        normal = corpus(args.normal_corpus, 'historydfpn23frontier', 500000)
        fields = normal.stdout.strip().split('\t')
        if len(fields) != 5 or fields[3:] != ['none', 'none'] or 'status=unsupported' not in normal.stderr:
            raise RuntimeError(f'normal build unexpectedly changed: {normal.stdout} {normal.stderr}')
    limited = corpus(args.corpus, 'historydfpn23frontier', 1)
    fields = limited.stdout.strip().split('\t')
    if len(fields) != 5 or fields[2:] != ['1', 'none', 'none'] or 'status=node-limit' not in limited.stderr:
        raise RuntimeError(f'one-node limit not honored: {limited.stdout} {limited.stderr}')
    result = corpus(args.corpus, 'historydfpn23certificate', 500000)
    lines = result.stdout.splitlines()
    fields = lines[0].split('\t') if lines else []
    if (len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 500000 or 'status=mate' not in result.stderr
            or 'certificate-export=complete' not in result.stderr or 'certificate-verify=verified' not in result.stderr):
        raise RuntimeError(f'proof not available: {result.stdout[:200]} {result.stderr}')
    witness = fields[3].split()
    if not legal_line(sfen, witness):
        raise RuntimeError('invalid mating witness')
    tree = []
    for line in lines[1:]:
        cells = line.split('\t')
        if len(cells) < 3 or cells[0] != 'certificate' or int(cells[1]) != len(tree):
            raise RuntimeError('malformed certificate')
        tree.append((cells[2], [int(child) for child in cells[3:]]))
    count, depth = verify_certificate(sfen, tree, 23)
    if not tree[0][1] or tree[tree[0][1][0]][0] != witness[0]:
        raise RuntimeError('certificate and witness disagree on the first move')
    print(f'independent certificate: {count} nodes, mate bound {depth}; optimal={fields[4].strip()}', flush=True)

    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    def send(line):
        process.stdin.write(line + '\n')
        process.stdin.flush()
    def read_until(prefix):
        lines = []
        for line in process.stdout:
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f'engine exited before {prefix}: {lines[-5:]}')
    try:
        send('usi')
        read_until('usiok')
        for option in ('USI_Hash value 128', 'Threads value 1', 'HistoryDfpnTreeNodes value 2000000',
                       'SolverType value HistoryDfpnIterativeSfenExperimental', 'HistoryDfpnGoal value AnyMate'):
            send('setoption name ' + option)
        send('isready')
        read_until('readyok')
        send('position sfen ' + sfen)
        send('go mate 30000 nodes 500000 depth 23')
        output = read_until('checkmate ')
        moves = output[-1].split()[1:]
        if not moves or moves[0] != witness[0] or not legal_line(sfen, moves):
            raise RuntimeError(f'USI witness differs from the certified first move: {output}')
        send('quit')
        if process.wait(timeout=5):
            raise RuntimeError('engine exited with an error')
        print(f'USI AnyMate: legal {len(moves)}-ply witness with the certified first move', flush=True)
    finally:
        watchdog.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        process.stdout.close()


if __name__ == '__main__':
    main()
