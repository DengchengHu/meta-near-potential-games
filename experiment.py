"""Finite two-state games and paired meta-updates; NumPy, Python 3.8."""
from itertools import product

import numpy as np

import service
from readout import cross_scores, readout_gradients
from weighting import reference_details, stream


def make_bank(game, cell, size, seed, split):
    """Splits 1/2/3/4 are train, test, diagnostic tasks, independent audit."""
    if cell["family"] == "queue":
        cfg = dict(game, special_sd=cell["private_sd"], feedback={"cell": cell["feedback"]})
        return service.bank(cfg, size, seed, split, "cell")
    if cell["family"] != "ring":
        raise ValueError("Unknown game family: " + cell["family"])
    n = game["players"]
    rng = np.random.default_rng(np.random.SeedSequence([game["master_seed"], seed, split, 900]))
    roles = rng.permutation((np.arange(size) + rng.integers(n)) % n)
    mask = np.arange(n) == roles[:, None]
    public = np.clip(rng.normal(0.32, 0.12, (size, 2)), -0.04, 0.68)
    private = rng.normal(size=(size, 2, n)).clip(-3, 3)
    private *= np.where(mask, cell["private_sd"], 0.07)[:, None, :]
    actions = np.asarray(list(product((0., 1.), repeat=n)))
    spin = 2 * actions - 1
    edges = spin * np.roll(spin, -1, axis=1)
    common = public[:, :, None] * spin.sum(axis=1) + cell["interaction"] * edges.sum(axis=1)
    reward = (common[:, :, :, None] + private[:, :, None, :] * spin
              + cell["asymmetry"] * edges)
    hot = np.broadcast_to(np.array([[0.], [1.]]), (2, len(actions)))
    return dict(a=actions, mask=mask, reward=reward, trans=hot,
                r_a=reward * actions, r_b=reward * (1 - actions))


def tail(budget):
    return list(range(budget // 2 + 1, budget + 1)) if budget else [0]


def initial(phi, bank):
    return np.broadcast_to(phi.T, (len(bank["mask"]), 2, len(phi))).copy()


def gaps_at(processed, cfg):
    return service.best_gaps(processed[2], processed[3], cfg)


def query(phi, bank, times, game, target, with_score):
    x = initial(phi, bank)
    ends = x.copy()
    readouts = tail(target) if with_score else []
    grad_list, gap_list = [], []
    last = max(int(times.max()), max(readouts, default=0))
    for t in range(last + 1):
        if t in readouts:
            processed, cache = service.process(x, bank, game, cache_readout=True)
            grad_list.append(readout_gradients(bank, game, processed, cache)[1])
            gap_list.append(gaps_at(processed, game))
        elif t < last:
            processed = service.process(x, bank, game)
        if t < last:
            x += game["inner_rate"] * processed[1]
            pick = times == t + 1
            ends[pick] = x[pick]
    q = service.process(ends, bank, game)[0].transpose(0, 2, 1)
    if with_score:
        return q, np.mean(grad_list, axis=0), np.mean(gap_list, axis=0)
    return q, None, None


def evaluate(phi, bank, budgets, game):
    """Mean of per-readout worst gaps preserves the order of max and time average."""
    x = initial(phi, bank)
    reads = {t for budget in budgets for t in tail(budget)}
    values = {}
    for t in range(max(budgets) + 1):
        proc = service.process(x, bank, game)
        if t in reads:
            values[t] = gaps_at(proc, game)
        if t < max(budgets):
            x += game["inner_rate"] * proc[1]
    result = {}
    for budget in budgets:
        by_time = np.stack([values[t] for t in tail(budget)])
        by_player = by_time.mean(axis=0)
        result[budget] = dict(mean=float(by_player.mean()), worst=float(by_time.max(axis=2).mean()),
                              special=float(by_player[bank["mask"]].mean()),
                              ordinary=float(by_player[~bank["mask"]].mean()))
    return result


def group_risk(phi, bank, game, target):
    return evaluate(phi, bank, [target], game)[target]["mean"]


def design(game, size, seed, k, diagnostic=False):
    shift = 2000 if diagnostic else 0
    rng = stream(game, seed, 101 + shift, k)
    budget = int(rng.choice(game["budgets"]))
    times = rng.integers(budget // 2 + 1, budget + 1, size=size)
    order = stream(game, seed, 1603 + shift, k).permutation(size)
    ties = stream(game, seed, 1162 + shift, k).random((size, game["players"]))
    shuffle = np.argsort(stream(game, seed, 1195 + shift, k).random(ties.shape), axis=1)
    return times, order, ties, shuffle


def allocate(arm, q, geom, score, ties, shuffle):
    if arm == "uniform":
        return np.ones(q.shape[:2])
    if arm == "reference":
        return geom
    if arm == "shuffled":
        return np.take_along_axis(geom, shuffle, axis=1)
    if arm != "reuse_group":
        raise ValueError(arm)
    order = np.lexsort((ties, -score), axis=1)
    weights = np.empty_like(geom)
    np.put_along_axis(weights, order, np.sort(geom, axis=1)[:, ::-1], axis=1)
    return weights


def move(phi, direction, game, length=None):
    if length is None:
        delta = game["outer_rate"] * direction
    else:
        norm = np.linalg.norm(direction)
        delta = direction * (length / norm) if norm else np.zeros_like(direction)
    proposal = np.clip(phi + delta, -game["outer_box"], game["outer_box"])
    return proposal


def train_step(phi, bank, game, spec, draws, arm):
    times, order, ties, shuffle = draws
    q, grad, _ = query(phi, bank, times, game, spec["target"], arm == "reuse_group")
    geom = None if arm == "uniform" else reference_details(q, game)[0]
    score = cross_scores(q, grad, order) if arm == "reuse_group" else None
    w = allocate(arm, q, geom, score, ties, shuffle)
    return move(phi, (w[:, :, None] * q).mean(axis=0), game)

