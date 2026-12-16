import os
from collections import defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from core.storage import read_json, write_csv

CONTRASTS = (
    ("fo_rank", "uniform"),
    ("fo_rank", "shuffled"),
    ("chain_rank", "fo_rank"),
    ("gap_descent", "chain_rank"),
    ("gap_descent", "uniform"),
    ("certified_rank", "fo_rank"),
    ("certified_rank", "uniform"),
)


def summarize(out, jobs, spec, cfg):
    report = out / "analysis"
    tables = defaultdict(list)
    primary = defaultdict(dict)
    for cell, seed in jobs:
        scene = cell["name"]
        tags = dict(scenario=scene, seed=seed)
        folder = out / "jobs" / scene / str(seed)
        state = read_json(folder / "training.json")
        for arm, seconds in state["seconds"].items():
            tables["training_cost"].append(dict(tags, arm=arm, seconds=seconds))
        for row in state["gates"]:
            tables["training_gate"].append(dict(tags, **row))
        for row in read_json(folder / "curves.json"):
            tables["curves"].append(dict(tags, **row))
            if row["k"] == cfg["anchors"][-1] and row["t"] == spec["target"]:
                primary[(scene, row["arm"])][seed] = row["mean"]
        for k in cfg["anchors"]:
            v = read_json(folder / ("probe_%03d.json" % k))
            tables["matrix_diagnostics"].append(dict(tags, **v["matrix"]))
            tables["candidate_audit"].extend(dict(tags, **r) for r in v["proposals"])
    rng = np.random.default_rng(92612)
    alpha = 0.05 / (len(spec["scenarios"]) * len(CONTRASTS))
    for cell in spec["scenarios"]:
        scene = cell["name"]
        for arm, baseline in CONTRASTS:
            a, b = primary[(scene, arm)], primary[(scene, baseline)]
            seeds = sorted(a)
            delta = np.array([b[s] - a[s] for s in seeds])
            boot = rng.choice(delta, (cfg["bootstrap"], len(delta))).mean(axis=1)
            low, hi = np.quantile(boot, [0.025, 0.975])
            adjlo, adjhi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
            tables["paired_primary"].append(
                dict(
                    scenario=scene,
                    arm=arm,
                    baseline=baseline,
                    n=len(delta),
                    mean_gain=delta.mean(),
                    relative_percent=100 * delta.mean() / np.mean(list(b.values())),
                    wins=int((delta > 0).sum()),
                    low95=low,
                    high95=hi,
                    adjusted_low=adjlo,
                    adjusted_high=adjhi,
                )
            )
    for name, rows in tables.items():
        write_csv(report / (name + ".csv"), rows)
    path = out / "gap_chain_potential_analysis.zip"
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name in tables:
            z.write(report / (name + ".csv"), name + ".csv")
        z.write(out / "manifest.json", "manifest.json")
    os.replace(tmp, path)
    return path
