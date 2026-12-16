"""Compare endpoint and full-chain directions."""

import numpy as np

from core.contribution_matrix import matrices
from core.cross_validation import cross_scores
from core.inner_solver import query
from core.weighting import allocate

ARMS = ("uniform", "shuffled", "fo_rank", "chain_rank", "gap_descent", "certified_rank")


def direction(arm, phi, bank, draws, game, spec):
    target = spec["target"]
    if arm == "gap_descent":
        dg = matrices(phi, bank, game, target)[0]
        return -dg.mean(axis=(0, 1))
    q, grad, _ = query(phi, bank, draws[0], game, target, arm in ("fo_rank", "certified_rank"))
    if arm == "uniform":
        return q.mean(axis=0)
    ladder = np.broadcast_to(np.asarray(spec["ladder"]), q.shape[:2])
    if arm == "shuffled":
        weights = np.take_along_axis(ladder, draws[3], axis=1)
    else:
        if arm == "chain_rank":
            grad = matrices(phi, bank, game, target)[0].mean(axis=1)
        score = cross_scores(q, grad, draws[1])
        weights = allocate("reuse_group", q, ladder, score, draws[2], draws[3])
    return np.mean(q * weights[:, :, None], axis=0)
