"""Seed-level paired inference and a compact, single-file analysis export."""

import os
from math import comb
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from core import storage


def sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n))


def holm(rows):
    order = sorted(rows, key=lambda r: r["sign_p"])
    adjusted = 0.0
    for i, row in enumerate(order):
        adjusted = max(adjusted, min(1.0, (len(order) - i) * row["sign_p"]))
        row["holm_sign_p"] = adjusted


def describe(sample, rng, reps, family=1):
    x = np.asarray(sample, dtype=float)
    if not len(x):
        return dict(n=0, mean=None, lo95=None, hi95=None, family_lo=None, family_hi=None)
    draws = rng.integers(len(x), size=(reps, len(x)))
    boot = x[draws].mean(axis=1)
    lo, hi, low_adj, high_adj = np.quantile(
        boot, [0.025, 0.975, 0.025 / family, 1 - 0.025 / family]
    )
    return dict(
        n=len(x), mean=float(x.mean()), lo95=lo, hi95=hi, family_lo=low_adj, family_hi=high_adj
    )


def report(out, spec, cfg, seeds):
    ev, switches, audit, examples = [], [], [], []
    for cell in spec["scenarios"]:
        for seed in seeds:
            folder = out / "jobs" / cell["name"] / str(seed)
            if not (folder / "complete.json").exists():
                raise RuntimeError("Incomplete cell: " + str(folder))
            ev.extend(storage.read_json(folder / "evaluation.json"))
            for k in cfg["probe_checkpoints"]:
                row = storage.read_json(folder / ("probe_%03d.json" % k))
                switches.extend(row["switches"])
                audit.extend(row["metrics"])
                if seed == seeds[0]:
                    with np.load(folder / ("probe_%03d.npz" % k)) as raw:
                        q = raw["q"]
                        fold0 = raw["fold0"]
                        other = np.ones(len(q), dtype=bool)
                        other[fold0] = False
                        endpoint = raw["endpoint_gradient"]
                        opposite = np.where(
                            other[:, None, None],
                            endpoint[~other].mean(axis=0),
                            endpoint[other].mean(axis=0),
                        )
                        gap, scores = raw["tail_own_gap"], raw["score"]
                        values, w, geo = (
                            raw["audit_marginal"],
                            raw["weights_reuse_group"],
                            raw["weights_reference"],
                        )
                        special, times = raw["special"], raw["query_time"]
                        for z in range(min(16, len(q))):
                            for i in range(q.shape[1]):
                                examples.append(
                                    dict(
                                        scenario=cell["name"],
                                        seed=seed,
                                        k=k,
                                        task=z + 1,
                                        player=i + 1,
                                        query_t=int(times[z]),
                                        special=int(special[z, i]),
                                        own_gap=gap[z, i],
                                        query_s0=q[z, i, 0],
                                        query_s1=q[z, i, 1],
                                        descent_s0=-opposite[z, i, 0],
                                        descent_s1=-opposite[z, i, 1],
                                        score=scores[z, i],
                                        audit_value=values[z, i],
                                        geometric_weight=geo[z, i],
                                        assigned_weight=w[z, i],
                                    )
                                )
    rng = np.random.default_rng(20261130)
    reps = spec["bootstrap"]
    target, end = spec["target"], max(cfg["checkpoints"])
    by_eval = {
        (r["scenario"], r["seed"], r["arm"]): r for r in ev if r["t"] == target and r["k"] == end
    }
    by_audit = {(r["scenario"], r["seed"], r["arm"], r["k"]): r for r in audit}
    main, mechanism, switch_summary, paired = [], [], [], []
    m = 2 * len(spec["scenarios"])
    for cell in spec["scenarios"]:
        name = cell["name"]
        for base in ("uniform", "shuffled", "reference"):
            diffs = []
            for seed in seeds:
                ref = by_eval[name, seed, base]["mean"]
                our = by_eval[name, seed, "reuse_group"]["mean"]
                diffs.append(ref - our)
                paired.append(
                    dict(
                        scenario=name,
                        seed=seed,
                        control=base,
                        control_risk=ref,
                        reuse_risk=our,
                        reduction=ref - our,
                    )
                )
            primary = base != "reference"
            stats = describe(diffs, rng, reps, m if primary else 1)
            wins = sum(d > spec["tie_tol"] for d in diffs)
            losses = sum(d < -spec["tie_tol"] for d in diffs)
            main.append(
                dict(
                    scenario=name,
                    control=base,
                    primary=int(primary),
                    wins=wins,
                    losses=losses,
                    ties=len(diffs) - wins - losses,
                    sign_p=sign_p(wins, losses),
                    **stats,
                )
            )
        for k in cfg["probe_checkpoints"]:
            for arm in spec["arms"]:
                rows = [by_audit[name, seed, arm, k] for seed in seeds]
                rates = [r["n_switched"] / r["n_evaluable"] for r in rows if r["n_evaluable"]]
                switch_summary.append(
                    dict(
                        scenario=name,
                        k=k,
                        arm=arm,
                        total_eligible=sum(r["eligible"] for r in rows),
                        total_evaluable_identities=sum(r["n_evaluable"] for r in rows),
                        total_switched_identities=sum(r["n_switched"] for r in rows),
                        highest=sum(r["high"] for r in rows),
                        lowest=sum(r["low"] for r in rows),
                        **describe(rates, rng, reps),
                    )
                )
            for metric in (
                "matched_gain",
                "fd_linear_gain",
                "switch_fraction",
                "high_minus_low_audit",
            ):
                for base in ("uniform", "shuffled", "reference"):
                    if metric == "high_minus_low_audit" and base == "uniform":
                        continue
                    diffs = []
                    for seed in seeds:
                        a, b = by_audit[name, seed, "reuse_group", k], by_audit[name, seed, base, k]
                        if metric == "switch_fraction":
                            if a["n_evaluable"] and b["n_evaluable"]:
                                diffs.append(
                                    a["n_switched"] / a["n_evaluable"]
                                    - b["n_switched"] / b["n_evaluable"]
                                )
                            continue
                        if metric == "matched_gain" and not (
                            a["length_matched"] and b["length_matched"]
                        ):
                            continue
                        if a[metric] is not None and b[metric] is not None:
                            diffs.append(a[metric] - b[metric])
                    mechanism.append(
                        dict(
                            scenario=name,
                            k=k,
                            control=base,
                            metric=metric,
                            **describe(diffs, rng, reps),
                        )
                    )
    holm([r for r in main if r["primary"]])
    reports = {
        "primary.csv": main,
        "paired_final.csv": paired,
        "adaptation_by_seed.csv": ev,
        "switch_by_identity.csv": switches,
        "switch_summary.csv": switch_summary,
        "audit_by_seed.csv": audit,
        "audit_contrasts.csv": mechanism,
        "fixed_examples.csv": examples,
    }
    for filename, rows in reports.items():
        storage.write_csv(out / "reports" / filename, rows)
    archive = out / "player_rate_analysis.zip"
    temp = archive.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for name in reports:
            z.write(out / "reports" / name, "reports/" + name)
        for name in ("config_snapshot.json", "manifest.json"):
            z.write(out / name, name)
    os.replace(str(temp), str(archive))
    return archive
