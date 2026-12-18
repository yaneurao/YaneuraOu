"""Model alternative attack witnesses and rollback in a bounded proof DAG.

The abstract graph fixes the legal edges in advance. It does not model shogi
move generation, mutable transposition records, eviction or node limits.
"""
from itertools import product
import unittest


def tree(node, edges, attacker, terminal, path):
    if node in terminal:
        return True
    if node in path or not edges[node]:
        return False
    path = path | {node}
    results = (tree(child, edges, attacker, terminal, path) for child in edges[node])
    return any(results) if node in attacker else all(results)


def graph(node, edges, attacker, terminal, active, done):
    # Done entries are never modified or evicted. An active node belongs to
    # the current recursion and cannot itself serve as a proof.
    if node in active:
        return False
    if node in done:
        return True
    if node in terminal:
        done[node] = ()
        return True
    if not edges[node]:
        return False
    active.add(node)
    if node in attacker:
        for child in edges[node]:
            if graph(child, edges, attacker, terminal, active, done):
                active.remove(node)
                done[node] = (child,)
                return True
        active.remove(node)
        return False
    for child in edges[node]:
        if not graph(child, edges, attacker, terminal, active, done):
            active.remove(node)
            return False
    active.remove(node)
    done[node] = tuple(edges[node])
    return True


def validate(node, edges, attacker, terminal, done, path):
    """Independently check the selected witness and all mandatory edges."""
    if node in path:
        return False
    if node in terminal:
        return node in done and done[node] == ()
    if node not in done or not edges[node]:
        return False
    chosen = done[node]
    if node in attacker:
        if len(chosen) != 1 or chosen[0] not in edges[node]:
            return False
    elif chosen != tuple(edges[node]):
        return False
    return all(validate(child, edges, attacker, terminal, done, path | {node})
               for child in chosen)


class AlternateProofDagTest(unittest.TestCase):
    def test_cycle_then_alternate_and_shared_subtree(self):
        # The first attack leads back to root. A second attack uses a proven
        # subtree, also required by the other defense of root.
        edges = [[1, 2], [0, 3], [3], []]
        attacker, terminal = {1}, {3}
        done = {}
        self.assertTrue(graph(0, edges, attacker, terminal, set(), done))
        self.assertEqual(done[1], (3,))
        self.assertTrue(validate(0, edges, attacker, terminal, done, set()))
        edges[1] = [0]
        self.assertFalse(graph(0, edges, attacker, terminal, set(), {}))

    def test_exhaustive_three_and_four_nodes(self):
        count = 0
        for n in (3, 4):
            choices = 1 << n
            # -1 is a terminal. Otherwise low/high half select attack/defense,
            # and the remaining bits select an arbitrary set of outgoing edges.
            for kinds in product(range(-1, 2 * choices), repeat=n):
                terminal = {i for i, kind in enumerate(kinds) if kind == -1}
                attacker = {i for i, kind in enumerate(kinds) if 0 <= kind < choices}
                edges = [[j for j in range(n) if kind >= 0 and (kind % choices) & (1 << j)]
                         for kind in kinds]
                for root in range(n):
                    expected = tree(root, edges, attacker, terminal, set())
                    done = {}
                    actual = graph(root, edges, attacker, terminal, set(), done)
                    if actual != expected or (actual and not validate(root, edges, attacker, terminal, done, set())):
                        self.fail(f'{kinds=} {root=} {expected=} {actual=} {done=}')
                    count += 1
        self.assertEqual(count, 4_758_423)


if __name__ == '__main__':
    unittest.main()
