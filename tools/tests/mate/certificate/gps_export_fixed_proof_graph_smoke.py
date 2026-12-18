"""Exercise a diagnostic graph exporter and independently verify its output.

Usage: python3 gps_export_fixed_proof_graph_smoke.py EXPORTER
The exporter is invoked sequentially. Requires python-shogi.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = 'l5+R1l/4kS3/p4pnpp/2Pppb3/6p1P/P2s5/NP2+nPPR1/2+bS2G2/L6NL b 3GSP4p 93'


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    exporter = Path(sys.argv[1]).resolve()
    verifier = Path(__file__).with_name('gps_verify_fixed_proof_graph.py')
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        root = directory / 'root.sfen'
        graph = directory / 'graph.tsv'
        root.write_text(ROOT + '\n', encoding='utf-8')
        run = subprocess.run([str(exporter), str(root), str(graph), '64'],
                             capture_output=True, text=True)
        if run.returncode:
            raise SystemExit('export failed: ' + run.stderr)
        checked = subprocess.run([sys.executable, str(verifier), str(root), str(graph)],
                                 capture_output=True, text=True, check=True)
        summary = json.loads(checked.stdout)
        if summary['root_depth'] != 3:
            raise SystemExit('unexpected proof depth')
        alternate_graph = directory / 'alternate.tsv'
        run = subprocess.run([str(exporter), str(root), str(alternate_graph), '64', '--alternates'],
                             capture_output=True, text=True)
        if run.returncode:
            raise SystemExit('alternate export failed: ' + run.stderr)
        subprocess.run([sys.executable, str(verifier), str(root), str(alternate_graph)],
                       capture_output=True, text=True, check=True)
        parallel_graph = directory / 'parallel.tsv'
        run = subprocess.run([str(exporter), str(root), str(parallel_graph), '64',
                              '--alternates', '--threads', '4'], capture_output=True, text=True)
        if run.returncode:
            raise SystemExit('parallel export failed: ' + run.stderr)
        checked = subprocess.run([sys.executable, str(verifier), str(root), str(parallel_graph)],
                                 capture_output=True, text=True, check=True)
        depth = json.loads(checked.stdout)['root_depth']
        if depth < 1 or depth % 2 != 1:
            raise SystemExit('unexpected parallel proof depth')
        original = graph.read_bytes()
        refused = subprocess.run([str(exporter), str(root), str(graph), '64'],
                                 capture_output=True, text=True)
        if refused.returncode != 2 or graph.read_bytes() != original:
            raise SystemExit('existing output was not preserved')
        dangling = directory / 'dangling.tsv'
        dangling.symlink_to(directory / 'missing-target')
        refused = subprocess.run([str(exporter), str(root), str(dangling), '64'],
                                 capture_output=True, text=True)
        if refused.returncode != 2 or not dangling.is_symlink():
            raise SystemExit('existing dangling symlink was not preserved')
        blocked = directory / 'blocked.tsv'
        partial_link = Path(str(blocked) + '.partial')
        partial_link.symlink_to(directory / 'missing-partial-target')
        refused = subprocess.run([str(exporter), str(root), str(blocked), '64'],
                                 capture_output=True, text=True)
        if refused.returncode != 2 or not partial_link.is_symlink():
            raise SystemExit('existing partial symlink was not preserved')
        incomplete = directory / 'incomplete.tsv'
        limited = subprocess.run([str(exporter), str(root), str(incomplete), '64', '1'],
                                 capture_output=True, text=True)
        if limited.returncode != 1 or incomplete.exists() or Path(str(incomplete) + '.partial').exists():
            raise SystemExit('incomplete output was not discarded')
        capped = directory / 'capped.tsv'
        limited_graph = subprocess.run([str(exporter), str(root), str(capped), '64',
                                        '--alternates', '--graph-nodes', '1'],
                                       capture_output=True, text=True)
        if (limited_graph.returncode != 1 or 'fallback=1' not in limited_graph.stderr
                or 'graph_status=node-limit' not in limited_graph.stderr
                or capped.exists() or Path(str(capped) + '.partial').exists()):
            raise SystemExit('graph sublimit did not invoke fallback safely')
        capped_parallel = directory / 'capped-parallel.tsv'
        limited_graph = subprocess.run([str(exporter), str(root), str(capped_parallel), '64',
                                        '--alternates', '--graph-nodes', '1', '--threads', '4'],
                                       capture_output=True, text=True)
        if (limited_graph.returncode != 1 or 'fallback=1' not in limited_graph.stderr
                or 'graph_status=node-limit' not in limited_graph.stderr
                or capped_parallel.exists() or Path(str(capped_parallel) + '.partial').exists()):
            raise SystemExit('parallel graph sublimit did not invoke fallback safely')
        for args in (('--graph-nodes', '0'), ('--graph-nodes',),
                     ('--graph-nodes', '1', '--graph-nodes', '2'),
                     ('--threads', '0'), ('--threads', '33'), ('--threads',)):
            invalid = directory / 'invalid.tsv'
            result = subprocess.run([str(exporter), str(root), str(invalid), '64', *args],
                                    capture_output=True, text=True)
            if result.returncode != 2 or invalid.exists() or Path(str(invalid) + '.partial').exists():
                raise SystemExit('invalid graph sublimit was accepted')
        print('graph verified; existing output preserved; incomplete output discarded')


if __name__ == '__main__':
    main()
