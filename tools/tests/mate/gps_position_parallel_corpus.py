"""Check returned lines from the GPS parallel solver, including one-king SFENs.

Usage: python3 tools/tests/mate/gps_position_parallel_corpus.py ENGINE POSITIONS --output RESULTS
POSITIONS contains one SFEN per line, optionally prefixed by a label and a tab.
Requires python-shogi. Runs one engine process and searches positions sequentially.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import shogi


def verify_line(sfen, moves):
    """Validate the supplied line, not the entire forced-mate proof."""
    board = shogi.Board(sfen)
    attack = board.turn
    seen = {board.sfen().rsplit(' ', 1)[0]}
    for token in moves:
        move = shogi.Move.from_usi(token)
        if not board.is_legal(move):
            return 'illegal move: ' + token
        attacking = board.turn == attack
        board.push(move)
        if attacking and not board.is_check():
            return 'non-checking attack: ' + token
        state = board.sfen().rsplit(' ', 1)[0]
        if state in seen:
            return 'repetition'
        seen.add(state)
    if len(moves) % 2 != 1 or not board.is_checkmate():
        return 'line does not end in mate'
    return 'verified line'


def verify_nomate_one_reply(sfen):
    """Prove non-mate when each checking move has a reply with no further checks.

    Returning unresolved does not mean the position is mate. The proof applies
    only to valid two-king positions and uses cshogi's legal move generator.
    """
    import cshogi

    board = cshogi.Board(sfen)
    if any(board.king_square(color) >= 81 for color in (cshogi.BLACK, cshogi.WHITE)) or not board.is_ok():
        return 'unsupported', []

    def checking_moves():
        result = []
        for move in list(board.legal_moves):
            board.push(move)
            is_check = board.is_check()
            board.pop()
            if is_check:
                result.append(move)
        return result

    witnesses = []
    for attack in checking_moves():
        board.push(attack)
        reply = None
        for defense in list(board.legal_moves):
            board.push(defense)
            has_check = bool(checking_moves())
            board.pop()
            if not has_check:
                reply = defense
                break
        board.pop()
        if reply is None:
            return 'unresolved', []
        witnesses.append([cshogi.move_to_usi(attack), cshogi.move_to_usi(reply)])
    return 'verified', witnesses


def verify_nomate_graph_data(sfen, certificate):
    """Verify a graph certificate and ensure it belongs to this position."""
    import cshogi
    from certificate.gps_cycle_verify_certificate import verify_certificate

    states = verify_certificate(certificate, require_structural=True)
    expected = cshogi.Board(sfen).sfen().split()[:3]
    actual = cshogi.Board(certificate['root']).sfen().split()[:3]
    if expected != actual:
        raise ValueError('graph certificate root differs from input position')
    return states


def verify_nomate_graph(sfen, certificate_path):
    certificate = json.loads(certificate_path.read_text(encoding='utf-8'))
    return verify_nomate_graph_data(sfen, certificate)


def verify_nomate_graphs(positions, certificate_path):
    rows = [json.loads(line) for line in certificate_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != len(positions):
        raise ValueError('graph certificate count differs from input positions')
    states = []
    for (label, sfen), row in zip(positions, rows):
        if row.get('label') != label:
            raise ValueError('graph certificate label differs from input position')
        states.append(verify_nomate_graph_data(sfen, row['certificate']))
    return states


def verify_known_mate(sfen, depth, node_limit):
    """Prove existence of mate without allowing any repeated position."""
    from certificate.gps_verify_history_mate import HistoryVerifier, UNKNOWN

    class NoRepeatedPosition(HistoryVerifier):
        def fourfold(self):
            key = self.states[-1][0]
            return 'not-mate' if any(state[0] == key for state in self.states[:-1]) else None

    verifier = NoRepeatedPosition(sfen, [], node_limit, any_mate=True)
    result = verifier.search(depth)
    if result is UNKNOWN:
        return 'unresolved', verifier.nodes
    if result is None:
        return 'not-proven', verifier.nodes
    return 'verified', verifier.nodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine')
    parser.add_argument('positions', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--hash-mib', type=int, default=64)
    parser.add_argument('--nodes', type=int, default=0, help='total search-node limit; 0 means unlimited')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--require-mate', action='store_true',
                        help='fail unless every response is a verified mating line')
    parser.add_argument('--verify-no-mate-reply', action='store_true',
                        help='independently check a limited class of no-mate results with cshogi')
    graphs = parser.add_mutually_exclusive_group()
    graphs.add_argument('--verify-no-mate-graph', type=Path,
                        help='verify a non-mate graph certificate for a single input position')
    graphs.add_argument('--verify-no-mate-graphs', type=Path,
                        help='verify labeled non-mate graph certificates in JSON Lines')
    graphs.add_argument('--verify-known-mate-depth', type=int,
                        help='prove every input is mate within this many plies with cshogi')
    parser.add_argument('--verify-known-mate-nodes', type=int, default=100000,
                        help='node limit per independent known-mate proof')
    args = parser.parse_args()
    if (not 1 <= args.threads <= 32 or args.hash_mib < 1 or args.nodes < 0 or args.repeat < 1
            or args.verify_known_mate_nodes < 1
            or (args.verify_known_mate_depth is not None and args.verify_known_mate_depth < 1)):
        parser.error('threads must be 1..32, hash and repeat positive, nodes nonnegative')
    if args.require_mate and (args.verify_no_mate_graph or args.verify_no_mate_graphs or args.verify_no_mate_reply):
        parser.error('--require-mate conflicts with non-mate verification')
    if args.positions.resolve() == args.output.resolve():
        parser.error('output must differ from input')
    positions = []
    for index, raw in enumerate(args.positions.read_text(encoding='utf-8').splitlines(), 1):
        if not raw.strip():
            continue
        label, sfen = raw.split('\t', 1) if '\t' in raw else (str(index), raw)
        sfen = sfen.strip()
        shogi.Board(sfen)  # Reject malformed input before starting the engine.
        positions.append((label, sfen))
    if not positions:
        parser.error('positions file is empty')
    graph_states = None
    if args.verify_no_mate_graph:
        if len(positions) != 1:
            parser.error('--verify-no-mate-graph requires exactly one input position')
        graph_states = [verify_nomate_graph(positions[0][1], args.verify_no_mate_graph)]
    elif args.verify_no_mate_graphs:
        graph_states = verify_nomate_graphs(positions, args.verify_no_mate_graphs)
    known_mate_nodes = None
    if args.verify_known_mate_depth is not None:
        known_mate_nodes = []
        for label, sfen in positions:
            status, nodes = verify_known_mate(sfen, args.verify_known_mate_depth, args.verify_known_mate_nodes)
            if status != 'verified':
                raise ValueError(f'independent mate proof {status}: {label}')
            known_mate_nodes.append(nodes)

    process = subprocess.Popen([args.engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)

    def send(command):
        process.stdin.write(command + '\n')
        process.stdin.flush()

    def until(prefix):
        output = []
        for raw in process.stdout:
            line = raw.rstrip()
            output.append(line)
            if line.startswith(prefix):
                return output
        raise RuntimeError(f'engine exited ({process.poll()}): {output[-10:]}')

    failed = False
    try:
        send('usi')
        options = until('usiok')
        if not any('GPSdfpn' in line for line in options):
            raise RuntimeError('GPSdfpn is unavailable in this build')
        send('setoption name SolverType value GPSdfpn')
        send(f'setoption name Threads value {args.threads}')
        send(f'setoption name USI_Hash value {args.hash_mib}')
        send('setoption name PvInterval value 0')
        send('isready')
        ready = until('readyok')
        if not any(line.startswith('info string USI_Hash limits GPS table arenas;') for line in ready):
            raise RuntimeError('GPSdfpn was not activated')
        with args.output.open('w', encoding='utf-8') as output_file:
            for repetition in range(args.repeat):
                for position_index, (label, sfen) in enumerate(positions):
                    send('position sfen ' + sfen)
                    send('go mate infinite' + (f' nodes {args.nodes}' if args.nodes else ''))
                    lines = until('checkmate ')
                    moves = lines[-1].split()[1:]
                    if not moves or moves[0] in ('none', 'nomate', 'timeout', 'notimplemented'):
                        status = moves[0] if moves else 'empty response'
                    else:
                        try:
                            status = verify_line(sfen, moves)
                        except (ValueError, IndexError, TypeError, AssertionError) as error:
                            status = 'invalid line: ' + str(error)
                    observed = [int(m.group(1)) for line in lines if (m := re.search(r'\bnodes (\d+)', line))]
                    if not observed:
                        status = 'missing node count'
                    elif args.nodes and max(observed) > args.nodes:
                        status = 'node limit exceeded'
                    elif graph_states is not None and status == 'verified line':
                        status = 'mate line contradicts independent non-mate graph'
                    elif known_mate_nodes is not None and status == 'nomate':
                        status = 'non-mate contradicts independent mate proof'
                    if status != 'verified line' and (args.require_mate or status not in ('none', 'nomate', 'timeout')):
                        failed = True
                    proof = None
                    if status == 'nomate' and args.verify_no_mate_reply:
                        proof_status, witnesses = verify_nomate_one_reply(sfen)
                        proof = dict(status=proof_status, witnesses=witnesses)
                    elapsed = next((int(m[1]) for line in reversed(lines)
                                    if (m := re.match(r'info time (\d+)\b', line))), None)
                    record = dict(label=label, sfen=sfen, repetition=repetition + 1, threads=args.threads,
                                  hash_mib=args.hash_mib, time_ms=elapsed,
                                  status=status, nodes=observed[-1] if observed else None, moves=moves,
                                  diagnostics=[line for line in lines if line.startswith('info string')])
                    if proof is not None:
                        record['nomate_proof'] = proof
                    if graph_states is not None:
                        record['independent_nomate_graph_states'] = graph_states[position_index]
                    if known_mate_nodes is not None:
                        record['independent_mate_proof_nodes'] = known_mate_nodes[position_index]
                    output_file.write(json.dumps(record, ensure_ascii=False) + '\n')
                    output_file.flush()
                    print(label, repetition + 1, status, record['nodes'], flush=True)
    finally:
        if process.poll() is None:
            try:
                send('quit')
            except (BrokenPipeError, OSError):
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
