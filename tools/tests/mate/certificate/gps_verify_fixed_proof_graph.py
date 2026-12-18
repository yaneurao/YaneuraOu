"""Independently verify a fixed-witness proof graph using python-shogi.

Usage: gps_verify_fixed_proof_graph.py ROOT_SFEN_FILE GRAPH_TSV
ROOT_SFEN_FILE contains one SFEN, optionally preceded by a label and tab.
GRAPH_TSV contains SFEN, selected USI move (or - for mate), and depth, tab-separated.
The graph must include every legal defense of every defender position.
"""
import json
import sys
import time
import shogi

start = time.monotonic()
root_line = open(sys.argv[1], encoding='utf-8').readline().strip()
root_sfen = root_line.split('\t', 1)[-1]
root_board = shogi.Board(root_sfen)
attacker = root_board.turn
root_key = root_board.sfen().rsplit(' ', 1)[0]
entries = {}
with open(sys.argv[2], encoding='utf-8') as stream:
    for number, line in enumerate(stream, 1):
        sfen, move, depth = line.rstrip('\n').split('\t')
        key = shogi.Board(sfen).sfen().rsplit(' ', 1)[0]
        if key in entries:
            raise SystemExit(f'duplicate node at line {number}')
        entries[key] = (move, int(depth))
if root_key not in entries:
    raise SystemExit('missing root')
edge_count = 0
for number, (key, (selected, depth)) in enumerate(entries.items(), 1):
    board = shogi.Board(key + ' 1')
    if depth < 0:
        raise SystemExit(f'negative depth: {key}')
    attacking = board.turn == attacker
    if attacking:
        if selected == '-' or depth == 0:
            raise SystemExit(f'missing attacking move: {key}')
        move = shogi.Move.from_usi(selected)
        if not board.is_legal(move):
            raise SystemExit(f'illegal attack: {key} {selected}')
        board.push(move)
        if not board.is_check():
            raise SystemExit(f'attack is not check: {key} {selected}')
        moves_and_keys = [(selected, board.sfen().rsplit(' ', 1)[0])]
    else:
        if not board.is_check():
            raise SystemExit(f'defender not in check: {key}')
        moves = list(board.legal_moves)
        if not moves:
            if selected != '-' or depth != 0:
                raise SystemExit(f'invalid terminal: {key}')
            continue
        if selected == '-' or depth == 0 or selected not in [m.usi() for m in moves]:
            raise SystemExit(f'invalid defense choice: {key} {selected}')
        moves_and_keys = []
        for move in moves:
            board.push(move)
            moves_and_keys.append((move.usi(), board.sfen().rsplit(' ', 1)[0]))
            board.pop()
    depths = []
    for move, child in moves_and_keys:
        if child not in entries:
            raise SystemExit(f'missing child: {key} {move} {child}')
        child_depth = entries[child][1]
        if child_depth >= depth:
            raise SystemExit(f'cycle or inconsistent depth: {key} {move}')
        depths.append(child_depth)
        edge_count += 1
    if depth != max(depths) + 1:
        raise SystemExit(f'invalid depth: {key} {depth} {depths}')
    if not attacking:
        selected_depth = next(entries[child][1] for move, child in moves_and_keys if move == selected)
        if selected_depth != max(depths):
            raise SystemExit(f'defense is not a longest line: {key} {selected}')
    if number % 10000 == 0:
        print(f'verified {number}/{len(entries)} nodes, {edge_count} edges', flush=True)
print(json.dumps({'nodes': len(entries), 'edges': edge_count, 'root_depth': entries[root_key][1],
                  'seconds': time.monotonic()-start}), flush=True)
