"""One common cross-fold score; different ways of generating player multipliers."""

import numpy as np

from core.weighting import reference_details

from .allocation import direct, ranked


def linear_levels(n, strength):
    if n < 1 or not 0 <= strength < 1:
        raise ValueError("Linear ranks require N >= 1 and 0 <= lambda < 1")
    if n == 1:
        return np.ones(1)
    rank = np.arange(1, n + 1, dtype=float)
    return 1 + strength * (2 * rank - n - 1) / (n - 1)


def needs_score(method, strength):
    return strength != 0 and method not in ("uniform", "geo_raw", "rank_shuffle")


def weights(method, strength, q, score, draws, game, spec):
    shape = q.shape[:2]
    if method == "uniform":
        return np.ones(shape)
    if method in ("rank", "rank_shuffle"):
        levels = np.broadcast_to(linear_levels(shape[1], strength), shape)
        if strength == 0 or shape[1] == 1:
            return np.ones(shape)
        if method == "rank_shuffle":
            return np.take_along_axis(levels, draws[3], axis=1)
        return ranked(q, levels, score, draws)
    if method not in ("direct", "direct_norm", "direct_positive", "geo_rank", "geo_raw"):
        raise ValueError(method)
    if not np.isfinite(strength) or strength < 0 or (method != "direct" and strength > 1):
        raise ValueError("Invalid generator strength")
    if strength == 0 or shape[1] == 1:
        return np.ones(shape)
    if method in ("geo_rank", "geo_raw"):
        candidates = reference_details(q, game)[0]
        if method == "geo_rank":
            candidates = ranked(q, candidates, score, draws)
        return 1 + strength * (candidates - 1)
    if method == "direct":
        return direct(score, spec["rho_legacy"] / strength, *spec["direct_bounds"])
    # A constant score in a task provides no information for proportional weighting.
    if method == "direct_norm":
        shifted = score - score[:, :1]
        centered = shifted - shifted.mean(axis=1, keepdims=True)
        scale = np.max(np.abs(centered), axis=1, keepdims=True)
        unit = np.divide(
            centered,
            scale,
            out=np.zeros_like(centered),
            where=(np.ptp(score, axis=1, keepdims=True) > 0) & (scale > 0),
        )
        return 1 + strength * unit
    positive = np.maximum(score, 0)
    total = positive.sum(axis=1, keepdims=True)
    normalized = np.divide(shape[1] * positive, total, out=np.ones_like(positive), where=total > 0)
    return (1 - strength) + strength * normalized


def formal_arms(selected):
    arms = {name: (name, value) for name, value in selected.items()}
    arms.update(
        uniform=("uniform", 0),
        rank_fixed075=("rank", 0.75),
        rank_shuffle=("rank_shuffle", selected["rank"]),
        direct_legacy=("direct", 1),
        geo_rank_original=("geo_rank", 1),
        geo_raw_original=("geo_raw", 1),
        norm_full=("direct_norm", 1),
        positive_full=("direct_positive", 1),
    )
    return arms
