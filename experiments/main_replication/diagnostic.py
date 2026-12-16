"""Mechanism measurements at a common Uniform-FO initialization."""

import os

import numpy as np

from core.contribution_matrix import cross_contributions
from core.cross_validation import cross_scores
from core.inner_solver import design, group_risk, move, query
from core.weighting import allocate, reference_details


def audit_gradient(phi, bank, game, target, h):
    grad = np.empty_like(phi)
    for i, s in np.ndindex(phi.shape):
        step = np.zeros_like(phi)
        step[i, s] = h
        plus = group_risk(phi + step, bank, game, target)
        minus = group_risk(phi - step, bank, game, target)
        grad[i, s] = (plus - minus) / (2 * h)
    return grad


def switch_rows(weights, mask, gaps, tol, minimum, marginal):
    """Eligibility matches the example: same special identity, uniquely largest own gap."""
    top = gaps >= gaps.max(axis=1, keepdims=True) - tol
    eligible = mask & top & (top.sum(axis=1, keepdims=True) == 1)
    high = (weights >= weights.max(axis=1, keepdims=True) - tol) & (weights > 1 + tol)
    low = (weights <= weights.min(axis=1, keepdims=True) + tol) & (weights < 1 - tol)
    rows = []
    for i in range(weights.shape[1]):
        valid = eligible[:, i]
        n = int(valid.sum())
        nh = int((valid & high[:, i]).sum())
        nl = int((valid & low[:, i]).sum())
        hi_value = float(marginal[valid & high[:, i], i].mean()) if nh else None
        lo_value = float(marginal[valid & low[:, i], i].mean()) if nl else None
        rows.append(
            dict(
                player=i + 1,
                eligible=n,
                highest=nh,
                lowest=nl,
                other=n - nh - nl,
                evaluable=int(n >= minimum),
                both=int(nh > 0 and nl > 0),
                high_audit_value=hi_value,
                low_audit_value=lo_value,
            )
        )
    return rows


def run_probe(folder, cell, seed, k, phi, bank, audit, game, spec):
    n = len(bank["mask"])
    times, order, ties, shuffle = design(game, n, seed, k + 1, diagnostic=True)
    target = spec["target"]
    q, per_player, gaps = query(phi, bank, times, game, target, True, per_player=True)
    end = per_player.mean(axis=1)
    matrix = cross_contributions(q, per_player, order)
    score = cross_scores(q, end, order)
    np.testing.assert_allclose(matrix.mean(axis=2), score, atol=1e-12)
    geom, _, distance = reference_details(q, game)
    grad = audit_gradient(phi, audit, game, target, spec["finite_difference"])
    half_grad = audit_gradient(phi, audit, game, target, spec["finite_difference"] / 2.0)
    marginal = -np.einsum("is,zis->zi", grad, q)
    start = group_risk(phi, audit, game, target)
    raw = dict(
        q=q,
        tail_own_gap=gaps,
        score=score,
        fo_cross_contribution=matrix,
        fold_order=order,
        audit_marginal=marginal,
        audit_gradient=grad,
        audit_half_step_gradient=half_grad,
        endpoint_gradient=end,
        relative_distance=distance,
        query_time=times,
        fold0=order[: (n + 1) // 2],
        special=bank["mask"],
        phi=phi,
    )
    switches, outcomes = [], []
    for arm in spec["arms"]:
        w = allocate(arm, q, geom, score, ties, shuffle)
        direction = (w[:, :, None] * q).mean(axis=0)
        proposed = move(phi, direction, game, spec["equal_length"])
        dist = float(np.linalg.norm(proposed - phi))
        rows = switch_rows(
            w, bank["mask"], gaps, spec["tie_tol"], spec["minimum_eligible_tasks"], marginal
        )
        tags = dict(scenario=cell["name"], seed=seed, k=k, arm=arm)
        for row in rows:
            switches.append(dict(tags, **row))
        measured = [r for r in rows if r["evaluable"]]
        both = [r for r in measured if r["both"]]
        spread = [r["high_audit_value"] - r["low_audit_value"] for r in both]
        outcomes.append(
            dict(
                tags,
                matched_gain=start - group_risk(proposed, audit, game, target),
                norm=dist,
                length_matched=int(abs(dist - spec["equal_length"]) < 1e-9),
                high_minus_low_audit=float(np.mean(spread)) if spread else None,
                fd_max_abs_change=float(np.max(np.abs(grad - half_grad))),
                fd_linear_gain=float(np.mean(np.sum(w * marginal, axis=1))),
                extra_linear_gain=float(np.mean(np.sum((w - 1.0) * marginal, axis=1))),
                n_evaluable=len(measured),
                n_switched=sum(r["both"] for r in measured),
                eligible=sum(r["eligible"] for r in rows),
                high=sum(r["highest"] for r in rows),
                low=sum(r["lowest"] for r in rows),
            )
        )
        raw["weights_" + arm] = w
    path = folder / ("probe_%03d.npz" % k)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(temp), str(path))
    return switches, outcomes
