"""Paired formal replication. One worker owns one scenario/seed job."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from core import storage
from core.cross_validation import cross_scores
from core.inner_solver import design, evaluate, make_bank, move, query
from core.storage import experiment_sources, output_lock
from core.weighting import allocate, reference_details

from .diagnostic import run_probe
from .report import report

ROOT = Path(__file__).resolve().parent


def train_step(phi, bank, game, spec, draws, arm):
    times, order, ties, shuffle = draws
    q, grad, _ = query(phi, bank, times, game, spec["target"], arm == "reuse_group")
    geom = None if arm == "uniform" else reference_details(q, game)[0]
    score = cross_scores(q, grad, order) if arm == "reuse_group" else None
    w = allocate(arm, q, geom, score, ties, shuffle)
    return move(phi, (w[:, :, None] * q).mean(axis=0), game)


def fit(path, cell, seed, train, game, spec, cfg, fingerprint, stop=None):
    arms = spec["arms"]
    scheduled = set(cfg["checkpoints"]) | set(cfg["probe_checkpoints"])
    final = max(cfg["checkpoints"])
    until = final if stop is None else min(final, stop)
    if path.exists():
        state = storage.read_json(path)
        if state["identity"] != [cell["name"], seed, fingerprint]:
            raise RuntimeError("Incompatible checkpoint")
    else:
        initial = {arm: np.zeros((game["players"], 2)).tolist() for arm in arms}
        state = dict(
            k=0, phi=initial, anchors={"0": initial}, identity=[cell["name"], seed, fingerprint]
        )
    phi = {arm: np.asarray(state["phi"][arm]) for arm in arms}
    for k in range(state["k"] + 1, until + 1):
        draws = design(game, len(train["mask"]), seed, k)
        phi = {arm: train_step(phi[arm], train, game, spec, draws, arm) for arm in arms}
        if not all(np.isfinite(p).all() for p in phi.values()):
            raise ArithmeticError("Nonfinite update")
        if k in scheduled:
            state["anchors"][str(k)] = phi
        if k % spec["checkpoint_every"] == 0 or k in scheduled or k == until:
            state.update(k=k, phi=phi)
            storage.save_json(path, state)
    return state


def job(out, cell, seed, game, spec, cfg, fingerprint):
    folder = out / "jobs" / cell["name"] / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        storage.verify_complete(done, fingerprint)
        return "cached"
    train = make_bank(game, cell, cfg["train"], seed, 1)
    state = fit(folder / "training.json", cell, seed, train, game, spec, cfg, fingerprint)
    test = make_bank(game, cell, cfg["test"], seed, 2)
    eval_file = folder / "evaluation.json"
    if not eval_file.exists():
        results = []
        for k in cfg["checkpoints"]:
            for arm, values in state["anchors"][str(k)].items():
                for t, row in evaluate(np.asarray(values), test, spec["budgets"], game).items():
                    results.append(dict(scenario=cell["name"], seed=seed, arm=arm, k=k, t=t, **row))
        storage.save_json(eval_file, results)
    probe = make_bank(game, cell, cfg["probe"], seed, 3)
    audit = make_bank(game, cell, cfg["audit"], seed, 4)
    artifacts = ["training.json", "evaluation.json"]
    for k in cfg["probe_checkpoints"]:
        base = "probe_%03d" % k
        meta = folder / (base + ".json")
        raw = folder / (base + ".npz")
        if not meta.exists() or not raw.exists():
            phi = np.asarray(state["anchors"][str(k)]["uniform"])
            rows, metrics = run_probe(folder, cell, seed, k, phi, probe, audit, game, spec)
            storage.save_json(
                meta, dict(switches=rows, metrics=metrics, raw_sha256=storage.digest(raw))
            )
        elif storage.read_json(meta)["raw_sha256"] != storage.digest(raw):
            raise RuntimeError("Corrupt diagnostic file: " + str(raw))
        artifacts.extend([meta.name, raw.name])
    storage.save_json(
        done,
        dict(fingerprint=fingerprint, sha256={f: storage.digest(folder / f) for f in artifacts}),
    )
    return "done"


def run(out, profile, workers):
    game = storage.read_json(ROOT.parents[1] / "game.json")
    spec = storage.read_json(ROOT / "protocol.json")
    cfg = spec["profiles"][profile]
    seeds = list(range(cfg["first_seed"], cfg["first_seed"] + cfg["seeds"]))
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out / "run.lock"):
        sources = experiment_sources(ROOT)
        fp = storage.freeze(out, dict(game=game, protocol=spec, profile=profile), sources)
        jobs = [(cell, seed) for cell in spec["scenarios"] for seed in seeds]
        print("START", profile, "jobs", len(jobs), "workers", workers, flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = {
                pool.submit(job, out, cell, seed, game, spec, cfg, fp): (cell["name"], seed)
                for cell, seed in jobs
            }
            for n, future in enumerate(as_completed(pending), 1):
                print("DONE", n, "/", len(jobs), *pending[future], future.result(), flush=True)
        archive = report(out, spec, cfg, seeds)
        print("COMPLETE", archive, flush=True)
