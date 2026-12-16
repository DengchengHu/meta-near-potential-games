"""Per-player gap derivatives and contribution matrices for the two-state games."""

from itertools import product

import numpy as np

from core.cross_validation import fold_pairs
from core.inner_solver import initial, tail
from core.service import process


def cross_contributions(q, gap_derivatives, permutation):
    """Return C[task, updating player i, affected player j] for opposite-fold tasks.

    gap_derivatives[y, j, i, s] differentiates player j's gap on task y
    in player i's state coordinate s. The caller chooses endpoint or full chain.
    """
    batch, players, states = q.shape
    if gap_derivatives.shape != (batch, players, players, states):
        raise ValueError("Expected derivatives shaped [task, affected, updating, state]")
    result = np.empty((batch, players, players))
    for target, source in fold_pairs(permutation, batch):
        opposite = gap_derivatives[source].mean(axis=0)
        result[target] = -np.einsum("bis,jis->bij", q[target], opposite)
    return result


def response_values(proc, game):
    ra, rb, ha, hb = proc[3]
    gamma = game["gamma"]
    values, occupations = [], []
    for u, v in product((0, 1), repeat=2):
        r0, r1 = (ra if u else rb)[:, 0], (ra if v else rb)[:, 1]
        p0, p1 = (ha if u else hb)[:, 0], (ha if v else hb)[:, 1]
        hot = ((1 - gamma) * game["mu_hot"] + gamma * p0) / (1 - gamma * (p1 - p0))
        values.append(((1 - hot) * r0 + hot * r1) / (1 - gamma))
        occupations.append(hot)
    return np.stack(values, axis=-1), np.stack(occupations, axis=-1)


def walk(phi, bank, game, target):
    x = initial(phi, bank)
    reads = tail(target)
    for t in range(target + 1):
        proc = process(x, bank, game)
        if t in reads:
            yield x.copy(), proc
        if t < target:
            x += game["inner_rate"] * proc[1]


def matrices(phi, bank, game, target, endpoint=False):
    """Per-task rows are beneficiaries; columns are varied player and state."""
    real = list(walk(phi, bank, game, target))
    values = np.stack([response_values(proc, game)[0] for _, proc in real])
    active = values.argmax(axis=-1)
    sorted_values = np.sort(values, axis=-1)
    margin = (sorted_values[..., -1] - sorted_values[..., -2]).min(axis=0)
    switched = np.any(active != active[:1], axis=0)
    shape = (len(bank["mask"]), len(phi), len(phi), 2)
    gap = np.empty(shape)
    returns = np.empty(shape)
    eps = 1e-20
    for i, state in np.ndindex(phi.shape):
        if endpoint:
            procs = []
            for x, _ in real:
                point = x.astype(complex)
                point[:, state, i] += 1j * eps
                procs.append(process(point, bank, game))
        else:
            point = phi.astype(complex)
            point[i, state] += 1j * eps
            procs = [proc for _, proc in walk(point, bank, game, target)]
        dg, dv = [], []
        for t, proc in enumerate(procs):
            branches, _ = response_values(proc, game)
            br = np.take_along_axis(branches, active[t, ..., None], axis=-1)[..., 0]
            dg.append((br - proc[2]).imag / eps)
            dv.append(proc[2].imag / eps)
        gap[:, :, i, state] = np.mean(dg, axis=0)
        returns[:, :, i, state] = np.mean(dv, axis=0)
    return gap, returns, margin, switched
