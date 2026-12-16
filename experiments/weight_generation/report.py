"""Seed-level pairing. Only the predeclared primary contrasts get simultaneous intervals."""

from collections import defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from core.storage import write_csv

from .generators import formal_arms


def svg(path, scenarios, means):
    arms = ["rank", "direct", "direct_norm", "direct_positive", "geo_rank", "uniform"]
    colors = ["#085d51", "#d2720b", "#8b3893", "#4464a0", "#ac384b", "#666666"]
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="710" viewBox="0 0 950 710">',
        '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="13">',
        '<text x="18" y="24" font-size="18">Held-out mean Nash gap after meta-training (lower is better)</text>',
    ]
    for i, (a, c) in enumerate(zip(arms, colors)):
        x = 20 + 151 * i
        s.append('<path d="M%d 48 h20" stroke="%s" stroke-width="3"/>' % (x, c))
        s.append('<text x="%d" y="52">%s</text>' % (x + 24, a))
    for i, scene in enumerate(scenarios):
        x, y = 55 + (i % 2) * 475, 95 + (i // 2) * 210
        group = [r for r in means if r["scenario"] == scene and r["arm"] in arms]
        lo, hi = min(r["mean_gap"] for r in group), max(r["mean_gap"] for r in group)
        s.append('<text x="%d" y="%d">%s</text>' % (x, y, scene))
        s.append('<path d="M%d %d v135 h370" fill="none" stroke="#666"/>' % (x, y + 12))
        for tick in (0, 4, 8, 12, 20):
            s.append('<text x="%d" y="%d">%d</text>' % (x + tick * 18, y + 165, tick))
        for frac in (0, 0.5, 1):
            s.append(
                '<text x="%d" y="%d">%.3f</text>'
                % (x - 47, y + 147 - frac * 135, lo + frac * (hi - lo))
            )
        for a, c in zip(arms, colors):
            points = sorted((r["t"], r["mean_gap"]) for r in group if r["arm"] == a)
            coords = " ".join(
                "%.1f,%.1f" % (x + t * 18, y + 147 - 135 * (v - lo) / max(hi - lo, 1e-12))
                for t, v in points
            )
            s.append(
                '<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (c, coords)
            )
    s.append(
        '<text x="475" y="695" text-anchor="middle">Inner adaptation budget T</text></g></svg>'
    )
    path.write_text("\n".join(s), encoding="utf-8")


def report(out, profile, spec, cfg, jobs, selected):
    folder = out / "analysis"
    folder.mkdir(exist_ok=True)

    def flatten(key):
        return [dict(scenario=j["scenario"], seed=j["seed"], **r) for j in jobs for r in j[key]]

    curves, weights, matched = [flatten(key) for key in ("curves", "weights", "matched")]
    write_csv(folder / "curves_by_seed.csv", curves)
    write_csv(folder / "weights_at_common_start.csv", weights)
    write_csv(folder / "matched_steps_by_seed.csv", matched)
    scenes = [c["name"] for c in spec["scenarios"]]
    seed_ids = list(range(cfg["test_start"], cfg["test_start"] + cfg["test_seeds"]))
    risks = defaultdict(dict)
    last = cfg["anchors"][-1]
    for r in curves:
        if r["k"] == last:
            risks[r["scenario"], r["arm"], r["t"]][r["seed"]] = r["mean"]
    means, contrasts = [], []
    rng = np.random.default_rng(20261203)
    n = len(seed_ids)
    samples = rng.integers(n, size=(cfg["bootstrap"], n))
    comparisons = len(scenes) * len(spec["primary_controls"])
    for scene in scenes:
        for arm in formal_arms(selected):
            for t in spec["eval_budgets"]:
                v = np.asarray([risks[scene, arm, t][seed] for seed in seed_ids])
                means.append(
                    dict(scenario=scene, arm=arm, t=t, mean_gap=v.mean(), seed_sd=v.std(ddof=1))
                )
                if arm == "rank" or t != spec["target"]:
                    continue
                rank = np.asarray([risks[scene, "rank", t][seed] for seed in seed_ids])
                d = v - rank
                boot = d[samples].mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                row = dict(
                    scenario=scene,
                    control=arm,
                    n=n,
                    rank_R4=rank.mean(),
                    control_R4=v.mean(),
                    control_minus_rank=d.mean(),
                    gain_pct=100 * d.mean() / max(v.mean(), 1e-12),
                    wins=int(sum(d > 1e-12)),
                    ties=int(sum(abs(d) <= 1e-12)),
                    ci_low=lo,
                    ci_high=hi,
                )
                if arm in spec["primary_controls"]:
                    tail = 0.025 / comparisons
                    row["sim_low"], row["sim_high"] = np.quantile(boot, [tail, 1 - tail])
                contrasts.append(row)
    write_csv(folder / "adaptation_means.csv", means)
    write_csv(folder / "paired_R4.csv", contrasts)
    svg(folder / "adaptation_curves.svg", scenes, means)
    summary = []
    for scene in scenes:
        for k in cfg["anchors"]:
            for arm in spec["primary_controls"]:
                rows = [
                    r for r in matched if (r["scenario"], r["k"], r["control"]) == (scene, k, arm)
                ]
                good = [r for r in rows if r["length_ok"]]
                summary.append(
                    dict(
                        scenario=scene,
                        k=k,
                        control=arm,
                        paired=len(rows),
                        length_matched=len(good),
                        mean_control_minus_rank=np.mean([r["gain"] for r in good])
                        if good
                        else None,
                        mean_common_rms=np.mean([r["mean_common_rms"] for r in good])
                        if good
                        else None,
                    )
                )
    write_csv(folder / "matched_steps_summary.csv", summary)
    archive = out / ("rank_weight_%s_analysis.zip" % profile)
    tmp = archive.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                z.write(path, "analysis/" + path.name)
        for name in (
            "selection.json",
            "validation_grid.csv",
            "validation_by_seed.csv",
            "manifest.json",
            "config_snapshot.json",
        ):
            z.write(out / name, name)
    tmp.replace(archive)
    return archive
