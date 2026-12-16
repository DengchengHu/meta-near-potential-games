"""Paired experiment, one CPU process per scenario/seed, with resumable checkpoints."""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from core.inner_solver import design, evaluate, make_bank, move
from core.storage import (
    digest,
    experiment_sources,
    freeze,
    output_lock,
    read_json,
    save_json,
    verify_complete,
)

from .diagnostics import probe
from .mechanism import ARMS, direction
from .potential import decision, prepare, risk
from .report import summarize

ROOT = Path(__file__).resolve().parent


def train(folder, cell, seed, game, spec, cfg, until=None):
    path = folder / "training.json"
    bank = make_bank(game, cell, cfg["train"], seed, 1)
    phi = {arm: np.zeros((game["players"], 2)) for arm in ARMS}
    state = dict(k=0, anchors={"0": phi.copy()}, seconds={arm: 0.0 for arm in ARMS}, gates=[])
    if path.exists():
        state = read_json(path)
        phi = {arm: np.array(v) for arm, v in state["phi"].items()}
    stop = cfg["anchors"][-1] if until is None else until
    for k in range(state["k"] + 1, stop + 1):
        draws = design(game, cfg["train"], seed, k)
        for arm in ARMS:
            start = perf_counter()
            update = direction(arm, phi[arm], bank, draws, game, spec)
            proposed = move(phi[arm], update, game)
            if arm == "certified_rank":
                cert = make_bank(game, cell, cfg["cert"], seed, 1000 + k)
                pbank = prepare(cert)
                uniform = move(
                    phi[arm], direction("uniform", phi[arm], bank, draws, game, spec), game
                )
                b = risk(uniform, cert, pbank, game, spec["target"])
                c = risk(proposed, cert, pbank, game, spec["target"])
                gain, bound, accept = decision(b, c)
                state["gates"].append(dict(k=k, proxy_gain=gain, radius_sum=bound, accepted=accept))
                if not accept:
                    proposed = uniform
            if not np.isfinite(proposed).all():
                raise ArithmeticError("Nonfinite update")
            phi[arm] = proposed
            state["seconds"][arm] += perf_counter() - start
        if k in cfg["anchors"]:
            state["anchors"][str(k)] = phi.copy()
        if k % spec["checkpoint_every"] == 0 or k in cfg["anchors"] or k == stop:
            state.update(k=k, phi=phi)
            save_json(path, state)
    return state


def job(out, cell, seed, game, spec, cfg, fp):
    folder = out / "jobs" / cell["name"] / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "complete.json"
    if done.exists():
        verify_complete(done, fp)
        return
    state = train(folder, cell, seed, game, spec, cfg)
    test = make_bank(game, cell, cfg["test"], seed, 2)
    banks = [
        make_bank(game, cell, cfg[key], seed, split)
        for key, split in (("probe", 3), ("audit", 4), ("cert", 5), ("hold", 6))
    ]
    results = []
    files = ["training.json", "curves.json"]
    for k in cfg["anchors"]:
        anchor = state["anchors"][str(k)]
        for arm in ARMS:
            for t, row in evaluate(np.asarray(anchor[arm]), test, spec["budgets"], game).items():
                results.append(dict(k=k, t=t, arm=arm, **row))
        diag = folder / ("probe_%03d.json" % k)
        matrix = folder / ("matrix_%03d.npz" % k)
        if not diag.exists() or not matrix.exists():
            v = probe(folder, k, np.asarray(anchor["uniform"]), seed, banks, game, spec)
            save_json(diag, dict(v, matrix_sha256=digest(matrix)))
        elif read_json(diag)["matrix_sha256"] != digest(matrix):
            raise ValueError("Damaged probe: " + str(matrix))
        files.extend([diag.name, matrix.name])
    save_json(folder / "curves.json", results)
    save_json(done, dict(fingerprint=fp, sha256={f: digest(folder / f) for f in files}))


def run(out, profile, workers):
    spec = read_json(ROOT / "protocol.json")
    cfg = spec[profile]
    game = read_json(ROOT.parents[1] / "game.json")
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out / "run.lock"):
        fp = freeze(out, dict(profile=profile, game=game, spec=spec), experiment_sources(ROOT))
        jobs = [
            (cell, s)
            for cell in spec["scenarios"]
            for s in range(cfg["first_seed"], cfg["first_seed"] + cfg["seeds"])
        ]
        print("START", profile, len(jobs), "paired jobs", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(job, out, c, s, game, spec, cfg, fp): (c["name"], s) for c, s in jobs
            }
            for n, f in enumerate(as_completed(futures), 1):
                f.result()
                print("DONE", n, "/", len(jobs), *futures[f], flush=True)
        print("COMPLETE", summarize(out, jobs, spec, cfg), flush=True)
