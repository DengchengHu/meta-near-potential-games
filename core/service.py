from itertools import product

import numpy as np

ROOT2 = np.sqrt(2.0)


def bank(cfg, size, seed, split, scenario):
    n = cfg["players"]
    rng = np.random.default_rng(np.random.SeedSequence([cfg["master_seed"], seed, split]))
    roles = rng.permutation((np.arange(size) + rng.integers(n)) % n)
    mask = np.arange(n) == roles[:, None]
    quality = cfg["quality_mean"] + cfg["quality_sd"] * rng.normal(size=size).clip(-3, 3)
    private = rng.normal(size=(size, 2, n)).clip(-3, 3)
    private *= np.where(mask, cfg["special_sd"], cfg["ordinary_sd"])[:, None, :]
    a = np.array(list(product((0.0, 1.0), repeat=n)))  # 1 selects A, 0 selects B
    count = a.sum(axis=1)
    base_a = quality[:, None] - np.array([0.0, cfg["station_a_hot_penalty"]])
    cost_a, cost_b = cfg["station_a_queue_cost"], cfg["station_b_queue_cost"]
    val_a = base_a[:, :, None] - cost_a * (count - 1)
    val_b = -cost_b * (n - count - 1)
    reward = (val_a[:, :, :, None] + private[:, :, None, :]) * a + val_b[:, None] * (1 - a)
    # Sum of discrete marginal facility returns, including singleton private resources.
    potential = (
        base_a[:, :, None] * count
        - cost_a * count * (count - 1) / 2
        - cost_b * (n - count) * (n - count - 1) / 2
        + private @ a.T
    )
    trans = np.asarray(cfg["base_hot_probability"])[:, None] + cfg["feedback"][scenario] * (
        count / n - 0.5
    )
    if not np.all((0 <= trans) & (trans <= 1)):
        raise ValueError("Invalid transition probability")
    return dict(
        a=a,
        mask=mask,
        reward=reward,
        potential=potential,
        trans=trans,
        r_a=reward * a,
        r_b=reward * (1 - a),
    )


def softplus(x):
    if not np.iscomplexobj(x):
        return np.logaddexp(0.0, x)
    pos = x.real > 0
    return np.where(pos, x, 0.0) + np.log1p(np.exp(np.where(pos, -x, x)))


def process(x, task, cfg, cache_readout=False):
    """Original and regularized Bellman action differences, occupancy and own gradient."""
    a, trans = task["a"], task["trans"]
    z = ROOT2 * x
    pa, pb = np.exp(-softplus(-z)), np.exp(-softplus(z))
    joint = np.ones(x.shape[:2] + (len(a),), dtype=x.dtype)
    for i in range(x.shape[2]):
        joint *= np.where(a[:, i], pa[:, :, i, None], pb[:, :, i, None])
    r_a = np.einsum("bsj,bsji->bsi", joint, task["r_a"]) / pa
    r_b = np.einsum("bsj,bsji->bsi", joint, task["r_b"]) / pb
    joint_hot = joint * trans
    hot_a = (joint_hot @ a) / pa
    hot_b = (joint_hot @ (1 - a)) / pb
    hot = joint_hot.sum(axis=2)
    gamma = cfg["gamma"]
    denom = 1 - gamma * (hot[:, 1] - hot[:, 0])
    occ_hot = ((1 - gamma) * cfg["mu_hot"] + gamma * hot[:, 0]) / denom
    occ = np.stack([1 - occ_hot, occ_hot], axis=1)
    r = pa * r_a + pb * r_b
    diff_v = (r[:, 1] - r[:, 0]) / denom[:, None]
    response = r_a - r_b + gamma * (hot_a - hot_b) * diff_v[:, None, :]
    grad = ROOT2 * pa * pb * response * occ[:, :, None] / (1 - gamma)
    entropy = (pa * softplus(-z) + pb * softplus(z)).sum(axis=2)
    diff_bonus = cfg["tau"] * (entropy[:, 1] - entropy[:, 0]) / denom
    score = (response + gamma * (hot_a - hot_b) * diff_bonus[:, None, None]) / ROOT2 - cfg[
        "tau"
    ] * x
    value = (r * occ[:, :, None]).sum(axis=1) / (1 - gamma)
    result = (grad, score, value, (r_a, r_b, hot_a, hot_b), occ_hot)
    if cache_readout:
        return result, (pa, pb, joint, diff_v, occ)
    return result


def best_gaps(value, conditional, cfg):
    """Enumerate the four deterministic stationary policies of each unilateral MDP."""
    r_a, r_b, hot_a, hot_b = conditional
    gamma = cfg["gamma"]
    best = np.full_like(value, -np.inf)
    for u, v in product((0, 1), repeat=2):
        r0, r1 = (r_a if u else r_b)[:, 0], (r_a if v else r_b)[:, 1]
        p0, p1 = (hot_a if u else hot_b)[:, 0], (hot_a if v else hot_b)[:, 1]
        d1 = ((1 - gamma) * cfg["mu_hot"] + gamma * p0) / (1 - gamma * (p1 - p0))
        best = np.maximum(best, ((1 - d1) * r0 + d1 * r1) / (1 - gamma))
    gaps = best - value
    if np.min(gaps) < -1e-9:
        raise ArithmeticError("Best response below policy value")
    return np.maximum(gaps, 0.0)
