"""Check certificate node limits without treating partial proofs as complete."""

import os
from pathlib import Path
import subprocess
import sys

from gps_compare_mate_lines import legal_line
from gps_verify_certificate_cshogi import verify_certificate
from gps_verify_refutation_cshogi import verify_refutation


def main():
    position = (Path(__file__).with_name('data') / 'gps_certificate_apply_11.sfen').read_text().strip()
    env = dict(os.environ, GPS_CORPUS_PAIR_DEPTH='11', GPS_CORPUS_HISTORY_TREE_BYTES='134217728',
               GPS_CORPUS_HISTORY_TREE_NODES='3000000')

    def run(mate_limit, ref_limit, candidate_bytes=None):
        options = dict(env, GPS_CORPUS_MATE_CERTIFICATE_NODES=str(mate_limit),
                       GPS_CORPUS_REFUTATION_CERTIFICATE_NODES=str(ref_limit))
        if candidate_bytes is not None:
            options['GPS_CORPUS_CANDIDATE_BYTES'] = str(candidate_bytes)
        result = subprocess.run([sys.argv[1], 'historydfpnpairedauto', '10000000'],
                                input=position + '\t\n', text=True, capture_output=True,
                                env=options, timeout=120, check=True)
        lines = result.stdout.splitlines()
        fields = lines[0].split('\t')
        if len(fields) != 5 or fields[2] != '1' or int(fields[1]) > 10000000 or fields[3] == 'none':
            raise AssertionError(result.stderr)
        if not legal_line(position, fields[3].split()):
            raise AssertionError('mating witness is not legal')
        trees = {'paired-mate': [], 'paired-refutation': []}
        for row in lines[1:]:
            cells = row.split('\t')
            if cells[0] not in trees or int(cells[1]) != len(trees[cells[0]]):
                raise AssertionError(row)
            trees[cells[0]].append((cells[2], [int(child) for child in cells[3:]]))
        return result.stderr, fields, trees

    log, complete, trees = run(100000, 5000000)
    mate, ref = trees['paired-mate'], trees['paired-refutation']
    if complete[4] == 'none' or not mate or not ref:
        raise AssertionError(log)
    verify_certificate(position, mate, 11)
    verify_refutation(position, ref, 9)
    for mate_limit, ref_limit in ((0, len(ref)), (len(mate) - 1, len(ref)),
                                  (len(mate), 0), (len(mate), len(ref) - 1)):
        log, partial, partial_trees = run(mate_limit, ref_limit)
        if (partial[4] != 'none' or any(partial_trees.values()) or 'paired=unresolved' not in log
                or ('mate-export=node-limit' not in log and 'refutation-export=node-limit' not in log)):
            raise AssertionError(log)
    _, exact, exact_trees = run(len(mate), len(ref))
    if exact[4] != complete[4] or exact_trees != trees:
        raise AssertionError('exact limits changed the verified result')
    print(f'certificate limits: mate={len(mate)}, refutation={len(ref)}; boundaries passed')

    low, high = 0, 4096
    while low < high:
        middle = (low + high) // 2
        log, fields, partial_trees = run(len(mate), len(ref), middle)
        if 'candidate-memory-limited=1' in log:
            if fields[4] != 'none' or any(partial_trees.values()):
                raise AssertionError(log)
            low = middle + 1
        else:
            if fields[4] != complete[4]:
                raise AssertionError(log)
            high = middle
    log, fields, exact_trees = run(len(mate), len(ref), low)
    if fields[4] != complete[4] or exact_trees != trees or 'candidate-memory-limited=1' in log:
        raise AssertionError(log)
    if low:
        log, fields, _ = run(len(mate), len(ref), low - 1)
        if 'candidate-memory-limited=1' not in log or fields[4] != 'none':
            raise AssertionError(log)
    print(f'candidate scratch: exact boundary {low} bytes passed')


if __name__ == '__main__':
    main()
