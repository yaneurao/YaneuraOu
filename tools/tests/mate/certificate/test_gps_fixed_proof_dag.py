"""Check a fixed-witness proof DAG model against exhaustive tree traversal.

This is an abstract graph model, not a test of the engine's legal move generator,
mutable transposition table, short-mate fallback or proof reconstruction.
"""
from itertools import product
import unittest


def tree(edges, terminal, node, path):
    """Return longest verified depth, or None for a cycle/incomplete proof."""
    if node in terminal:
        return 0
    if node in path or not edges[node]:
        return None
    path.add(node)
    depths = []
    for child in edges[node]:
        depth = tree(edges, terminal, child, path)
        if depth is None:
            path.remove(node)
            return None
        depths.append(depth)
    path.remove(node)
    return 1 + max(depths)


def dag(edges, terminal, node, gray, done):
    """Reuse a completed node only for this graph's fixed outgoing edges."""
    if node in terminal:
        return 0
    if node in gray or not edges[node]:
        return None
    if node in done:
        return done[node]
    gray.add(node)
    depths = []
    for child in edges[node]:
        depth = dag(edges, terminal, child, gray, done)
        if depth is None:
            gray.remove(node)
            return None
        depths.append(depth)
    gray.remove(node)
    done[node] = 1 + max(depths)
    return done[node]


class FixedProofDagTest(unittest.TestCase):
    def test_exhaustive_small_graphs(self):
        # Each node is terminal, or has any subset of the n fixed successors.
        # Every edge is mandatory: an attack node's witness has been selected
        # beforehand; a defense node includes all legal replies.
        tested = 0
        for n in (3, 4):
            for kinds in product(range(-1, 1 << n), repeat=n):
                edges = [[j for j in range(n) if mask >= 0 and mask & (1 << j)]
                         for mask in kinds]
                terminal = {i for i, mask in enumerate(kinds) if mask == -1}
                for root in range(n):
                    expected = tree(edges, terminal, root, set())
                    actual = dag(edges, terminal, root, set(), {})
                    if actual != expected:
                        self.fail(f'{edges=} {terminal=} {root=} {expected=} {actual=}')
                    tested += 1
        self.assertEqual(tested, 336271)

    def test_shared_subtree_and_cycle(self):
        # Two defense branches share node 3; the longest path has three edges.
        edges = [[1, 2], [3], [3], [4], []]
        self.assertEqual(dag(edges, {4}, 0, set(), {}), 3)
        # Once node 3 points back to node 0, no completed proof is possible.
        edges[3] = [0, 4]
        self.assertIsNone(dag(edges, {4}, 0, set(), {}))

    def test_state_only_cache_is_unsafe_for_contextual_witnesses(self):
        # Nodes 3 and 4 represent the same position reached through different
        # paths. An oracle picks different moves for the two arrivals.
        edges = [[1, 2], [3], [4], [5], [2], []]
        self.assertIsNone(tree(edges, {5}, 0, set()))

        # This intentionally unsafe cache merges those arrivals by position,
        # reusing the first witness even though the second one cycles.
        def unsafe(node, path, done):
            key = 3 if node == 4 else node
            if node == 5:
                return 0
            if key in path:
                return None
            if key in done:
                return done[key]
            path.add(key)
            depths = []
            for child in edges[node]:
                depth = unsafe(child, path, done)
                if depth is None:
                    path.remove(key)
                    return None
                depths.append(depth)
            path.remove(key)
            done[key] = 1 + max(depths)
            return done[key]

        self.assertEqual(unsafe(0, set(), {}), 3)


if __name__ == '__main__':
    unittest.main()
