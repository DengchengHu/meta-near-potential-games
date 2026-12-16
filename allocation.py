"""Allocation of a fixed total multiplier across the player blocks of each task."""
import numpy as np

from experiment import allocate, query
from readout import cross_scores
from weighting import reference_details

ARMS = ("uniform", "reuse_group", "fixed_ladder", "direct")


def direct(score, rho, lower, upper):
    if not (np.isfinite(rho) and rho > 0 and 0 < lower < 1 < upper):
        raise ValueError("Invalid penalty or box")
    if score.ndim != 2 or not np.isfinite(score).all():
        raise ValueError("Expected finite task-by-player scores")
    v = 1 + (score - score.mean(axis=1, keepdims=True)) / rho
    lo = v.min(axis=1, keepdims=True) - upper
    hi = v.max(axis=1, keepdims=True) - lower
    for _ in range(60):
        pivot = (lo + hi) / 2
        high_mass = np.clip(v - pivot, lower, upper).mean(axis=1, keepdims=True) > 1
        lo = np.where(high_mass, pivot, lo)
        hi = np.where(high_mass, hi, pivot)
    weights = np.clip(v - (hi + lo) / 2, lower, upper)
    if not np.allclose(weights.mean(axis=1), 1, rtol=0, atol=1e-10):
        raise ArithmeticError("Projection did not conserve the player budget")
    return weights


def ranked(q, candidates, score, draws):
    return allocate("reuse_group", q, candidates, score, draws[2], draws[3])


def weights_for(arm, q, score, draws, game, spec, ladder, rho):
    if arm == "uniform":
        return np.ones(q.shape[:2])
    if arm == "direct":
        return direct(score, rho, spec["floor"], spec["ceiling"])
    if arm == "fixed_ladder":
        candidates = np.broadcast_to(ladder, q.shape[:2])
    elif arm == "reuse_group":
        candidates = reference_details(q, game)[0]
    else:
        raise ValueError(arm)
    return ranked(q, candidates, score, draws)


def query_scores(phi, bank, draws, game, spec, use_score=True):
    q, grad, _ = query(phi, bank, draws[0], game, spec["target"], use_score)
    return q, cross_scores(q, grad, draws[1]) if use_score else None
