"""Derive an optimal line from independently verified mate and refutation trees.

Both trees must concern exactly the same root, history and checking-move rules.
The refutation must cover all attacks through an odd number of plies, and the
mate tree must prove mate within two additional plies. This function only
combines their structure: callers must independently validate both trees first.
"""


def combine_verified_trees(mate, refutation, refuted_plies):
    if (refuted_plies < 1 or refuted_plies % 2 != 1 or not mate or not refutation
            or mate[0][0] != 'root' or refutation[0][0] != 'root'):
        raise ValueError('invalid roots or refutation depth')
    mate_index = ref_index = 0
    line = []

    def child_with_move(tree, parent, token):
        children = tree[parent][1]
        if any(not 0 <= child < len(tree) for child in children):
            raise ValueError('invalid child index')
        matching = [child for child in children if tree[child][0] == token]
        if len(matching) != 1:
            raise ValueError('trees disagree on a move')
        return matching[0]

    for ply in range(refuted_plies + 2):
        mate_children = mate[mate_index][1]
        if any(not 0 <= child < len(mate) for child in mate_children):
            raise ValueError('invalid mate child index')
        if ply % 2 == 0:
            if len(mate_children) != 1:
                raise ValueError('mate attack must have one child')
            next_mate = mate_children[0]
            token = mate[next_mate][0]
            if ply < refuted_plies:
                next_ref = child_with_move(refutation, ref_index, token)
        elif ply < refuted_plies:
            ref_children = refutation[ref_index][1]
            if len(ref_children) != 1 or not 0 <= ref_children[0] < len(refutation):
                raise ValueError('refutation defense must have one child')
            next_ref = ref_children[0]
            token = refutation[next_ref][0]
            next_mate = child_with_move(mate, mate_index, token)
        else:
            if refutation[ref_index][1] or not mate_children:
                raise ValueError('missing final defense or invalid refutation leaf')
            next_mate = mate_children[0]
            token = mate[next_mate][0]
        line.append(token)
        mate_index = next_mate
        if ply < refuted_plies:
            ref_index = next_ref
    if mate[mate_index][1]:
        raise ValueError('mate line does not end at a proof leaf')
    return line
