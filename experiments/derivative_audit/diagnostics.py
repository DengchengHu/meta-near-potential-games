"""Mechanism probes at the same uniform initialization and independent held-out tasks."""

import os

import numpy as np

from core.contribution_matrix import cross_contributions, matrices
from core.cross_validation import cross_scores
from core.inner_solver import design, group_risk, move, query

from .mechanism import direction
from .potential import decision, prepare, risk


def concordance(a, b, mask=None):
    i, j = np.triu_indices(a.shape[1], 1)
    x, y = a[:, i] - a[:, j], b[:, i] - b[:, j]
    keep = (np.abs(x) > 1e-12) & (np.abs(y) > 1e-12)
    if mask is not None:
        keep &= mask[:, None]
    return (float(np.mean((x[keep] * y[keep]) > 0)) if keep.any() else None, int(keep.sum()))


def probe(folder, k, phi, seed, banks, game, spec):
    bank, audit, certificate, hold = banks
    target = spec["target"]
    draws = design(game, len(bank["mask"]), seed, k + 1, diagnostic=True)
    q, _, _ = query(phi, bank, draws[0], game, target, False)
    data = {}
    for name, endpoint in (("fo", True), ("full", False)):
        dg, dv, margin, switch = matrices(phi, bank, game, target, endpoint)
        data[name + "_gap_contribution"] = -np.einsum("bjis,bis->bji", dg, q)
        data[name + "_return_contribution"] = np.einsum("bjis,bis->bji", dv, q)
        data[name + "_cross_score"] = cross_scores(q, dg.mean(axis=1), draws[1])
        matrix = cross_contributions(q, dg, draws[1])
        data[name + "_cross_contribution"] = matrix
        np.testing.assert_allclose(
            matrix.mean(axis=2), data[name + "_cross_score"], rtol=1e-10, atol=1e-12
        )
    data["fold_order"] = draws[1]
    ref = matrices(phi, audit, game, target)[0].mean(axis=(0, 1))
    oracle = -np.einsum("is,bis->bi", ref, q)
    data.update(q=q, oracle=oracle, br_margin=margin, br_switch=switch, special=bank["mask"])
    tmp = folder / ("matrix_%03d.tmp" % k)
    with tmp.open("wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, folder / ("matrix_%03d.npz" % k))
    local_fo = data["fo_gap_contribution"].mean(axis=1)
    local_full = data["full_gap_contribution"].mean(axis=1)
    near = margin.min(axis=1) < spec["near_margin"]
    metrics = dict(k=k, close_task_fraction=near.mean(), br_switched=switch.mean())
    for name, mask in (
        ("all", None),
        ("close", near),
        ("far", ~near),
        ("switch", switch.any(axis=1)),
        ("stable", ~switch.any(axis=1)),
    ):
        value, count = concordance(local_fo, local_full, mask)
        metrics["local_order_" + name] = value
        metrics["pairs_" + name] = count
    for name in ("fo", "full"):
        metrics[name + "_independent_order"] = concordance(data[name + "_cross_score"], oracle)[0]
        c = data[name + "_gap_contribution"]
        v = data[name + "_return_contribution"]
        players = np.arange(c.shape[-1])
        offdiag = ~np.eye(len(players), dtype=bool)
        metrics[name + "_other_return_negative"] = np.mean(v[:, offdiag] < -1e-10)
        metrics[name + "_own_return_positive"] = np.mean(v[:, players, players] > 1e-10)
        metrics[name + "_own_gap_reduction"] = float(c[:, players, players].mean())
        metrics[name + "_others_gap_reduction_sum"] = float(
            c.sum(axis=1).mean() - c[:, players, players].mean()
        )
        metrics[name + "_mean_gap_worsens"] = np.mean(c.mean(axis=1) < -1e-10)
        mass = np.abs(c).sum(axis=1)
        keep = mass > 1e-10
        metrics[name + "_column_cancellation"] = (
            float(np.mean(1 - np.abs(c.sum(axis=1))[keep] / mass[keep])) if keep.any() else None
        )
    pbank = prepare(certificate)
    base = direction("uniform", phi, bank, draws, game, spec)
    proposals = []
    for length in (None, spec["matched_length"]):
        p0 = move(phi, base, game, length)
        b = risk(p0, certificate, pbank, game, target, True)
        h0 = group_risk(p0, hold, game, target)
        for arm in ("shuffled", "fo_rank", "chain_rank", "gap_descent"):
            d = direction(arm, phi, bank, draws, game, spec)
            p = move(phi, d, game, length)
            measured = risk(p, certificate, pbank, game, target, True)
            margin, threshold, accept = decision(b, measured)
            actual = b["actual"] - measured["actual"]
            if actual < margin - threshold - 1e-8:
                raise ArithmeticError("Invalid lower bound")
            proposals.append(
                dict(
                    k=k,
                    arm=arm,
                    step="raw" if length is None else "matched",
                    length_ok=length is None
                    or max(abs(np.linalg.norm(v - phi) - length) for v in (p0, p)) < 1e-9,
                    candidate_length=np.linalg.norm(p - phi),
                    uniform_length=np.linalg.norm(p0 - phi),
                    proxy_gain=margin,
                    radius_sum=threshold,
                    certified=accept,
                    same_bank_gain=actual,
                    independent_gain=h0 - group_risk(p, hold, game, target),
                )
            )
    return dict(matrix=metrics, proposals=proposals)
