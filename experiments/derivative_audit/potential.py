"""Finite-policy certificate for the same tasks, readouts and realized candidate policies."""

import numpy as np

from core.contribution_matrix import response_values, walk
from core.service import ROOT2, process


def prepare(bank):
    # Both implemented games have an exact stage potential. Each residual
    # r_j - psi is independent of j's own action conditional on s and a_-j.
    if bank["potential"] is None:
        raise ValueError("The stage certificate requires a symmetric ring or a queue.")
    shared = np.broadcast_to(bank["potential"][..., None], bank["reward"].shape)
    return dict(bank, reward=shared, r_a=shared * bank["a"], r_b=shared * (1 - bank["a"]))


def risk(phi, bank, proxy_bank, game, target, audit=False):
    proxy, radius, actual = [], [], []
    for x, proc in walk(phi, bank, game, target):
        p = process(x, proxy_bank, game)
        br, hot = response_values(p, game)
        player_proxy = br.max(axis=-1) - p[2]
        pa = np.exp(-np.logaddexp(0.0, -ROOT2 * x))
        residual_a = proc[3][0] - p[3][0]
        residual_b = proc[3][1] - p[3][1]
        residual = pa * residual_a + (1 - pa) * residual_b
        span = np.abs(residual[:, 1] - residual[:, 0])
        # A unilateral change can affect the discounted residual only through
        # state occupancy. Both BR objectives attain maxima at deterministic policies.
        delta_hot = np.abs(hot - proc[4][:, None, None]).max(axis=-1)
        bound = delta_hot * span / (1 - game["gamma"])
        proxy.append(player_proxy)
        radius.append(bound)
        if audit:
            g = response_values(proc, game)[0].max(axis=-1) - proc[2]
            if np.any(np.abs(g - player_proxy) > bound + 1e-8):
                raise ArithmeticError("Per-task/player certificate violation")
            actual.append(g)
    return dict(
        proxy=float(np.mean(proxy)),
        radius=float(np.mean(radius)),
        actual=float(np.mean(actual)) if audit else None,
    )


def decision(base, candidate):
    margin = base["proxy"] - candidate["proxy"]
    threshold = base["radius"] + candidate["radius"]
    return margin, threshold, bool(margin > threshold + 1e-10)
