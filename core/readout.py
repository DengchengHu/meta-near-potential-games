from itertools import product

import numpy as np

from core.service import ROOT2


def readout_gradients(task, game, processed, cache, *, per_player=False):
    """Endpoint derivatives. Optionally retain each affected player's gap."""
    grad, _, _, conditional, _ = processed
    pa, pb, joint, diff_v, occ = cache
    a = task["a"]
    gamma = game["gamma"]
    ra, rb, ha, hb = conditional
    batch, _, n = pa.shape

    # For each beneficiary choose a two-state optimal deterministic policy.
    # At exact ties choose the first active policy in the enumeration.
    best = np.full((batch, n), -np.inf)
    action = np.zeros((batch, 2, n), dtype=bool)
    br_hot = np.zeros_like(best)
    br_dv = np.zeros_like(best)
    for u, v in product((0, 1), repeat=2):
        r0, r1 = (ra if u else rb)[:, 0], (ra if v else rb)[:, 1]
        h0, h1 = (ha if u else hb)[:, 0], (ha if v else hb)[:, 1]
        denom = 1 - gamma * (h1 - h0)
        hot = ((1 - gamma) * game["mu_hot"] + gamma * h0) / denom
        value = ((1 - hot) * r0 + hot * r1) / (1 - gamma)
        take = value > best
        action[:, 0] = np.where(take, u, action[:, 0])
        action[:, 1] = np.where(take, v, action[:, 1])
        br_hot = np.where(take, hot, br_hot)
        br_dv = np.where(take, (r1 - r0) / denom, br_dv)
        best = np.maximum(best, value)

    # Discounted policy-gradient identity for the average original return.
    # The state-independent value offset cancels against the policy score.
    score = ROOT2 * (a[None, None, :, :] - pa[:, :, None, :])
    transition = task["trans"]

    # Replace beneficiary j's action with its best response. Its BR value
    # depends on opponents' policies only, so remove its own score term.
    ratio = (a[None, None, :, :] == action[:, :, None, :]) / np.where(action, pa, pb)[:, :, None, :]
    br_occ = np.stack([1 - br_hot, br_hot], axis=1)
    br_q = task["reward"] + gamma * transition[None, :, :, None] * br_dv[:, None, None, :]
    terms = joint[:, :, :, None] * ratio * br_q * br_occ[:, :, None, :]
    if per_player:
        # Player j's optimal value depends on opponents, never on its own logits.
        best_deriv = np.einsum("bsaj,bsai->bjis", terms, score)
        indices = np.arange(n)
        best_deriv[:, indices, indices, :] = 0
        q_all = task["reward"] + gamma * transition[None, :, :, None] * diff_v[:, None, None, :]
        current_terms = joint[:, :, :, None] * q_all * occ[:, :, None, None]
        current_deriv = np.einsum("bsaj,bsai->bjis", current_terms, score)
        return (best_deriv - current_deriv) / (1 - gamma)
    q_mean = task["reward"].mean(axis=3) + gamma * transition * diff_v.mean(axis=1)[:, None, None]
    current = np.einsum("bsa,bsai->bsi", joint * q_mean, score) * occ[:, :, None]
    all_scores = np.einsum("bsa,bsai->bsi", terms.sum(axis=3), score)
    diagonal = (terms * score).sum(axis=2)
    group = ((all_scores - diagonal) / n - current) / (1 - gamma)
    return (-grad).transpose(0, 2, 1), group.transpose(0, 2, 1)
