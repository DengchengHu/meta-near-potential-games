"""Two-fold scoring inside the training batch, independent of hyperparameter selection."""

import numpy as np


def fold_pairs(permutation, size):
    """Yield (tasks proposing updates, tasks evaluating those updates), then swap."""
    order = np.asarray(permutation)
    if size < 2 or order.shape != (size,) or not np.issubdtype(order.dtype, np.integer):
        raise ValueError("Two folds require a permutation of at least two task indices")
    if not np.array_equal(np.sort(order), np.arange(size)):
        raise ValueError("Each task must belong to exactly one fold")
    left, right = np.array_split(order, 2)
    return ((left, right), (right, left))


def cross_scores(q, gradient, permutation):
    """Compute row means directly using the other fold's mean gap gradient."""
    if q.ndim != 3 or gradient.shape != q.shape:
        raise ValueError("Expected matching [task, player, state] arrays")
    scores = np.empty(q.shape[:2])
    for target, source in fold_pairs(permutation, len(q)):
        opposite = gradient[source].mean(axis=0)
        scores[target] = -np.einsum("bis,is->bi", q[target], opposite)
    return scores
