"""Select strengths on validation tasks, freeze them, and run the paired experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from allocation import query_scores
from diagnostics import audit
from experiment import design, evaluate, group_risk, make_bank, move
from generators import formal_arms, needs_score, weights
from report import report
from storage import freeze, read_json, save_json, write_csv

ROOT = Path(__file__).resolve().parent


@contextmanager
def output_lock(path):
    # OS releases the lock even if the server terminates the process.
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def train(folder, method, strength, train_bank, seed, game, spec, cfg):
    if strength == 0:
        method = "uniform"
    key = "%s_%g" % (method, strength)
    checkpoint = folder / (key + ".json")
    if checkpoint.exists():
        state = read_json(checkpoint)
    else:
        phi = np.zeros((game["players"], 2))
        state = dict(k=0, phi=phi, anchors={"0": phi})
    phi = np.asarray(state["phi"])
    for k in range(state["k"] + 1, cfg["anchors"][-1] + 1):
        draws = design(game, len(train_bank["mask"]), seed, k)
        q, s = query_scores(phi, train_bank, draws, game, spec, needs_score(method, strength))
        w = weights(method, strength, q, s, draws, game, spec)
        if not np.allclose(w.mean(axis=1), 1, atol=1e-10, rtol=0) or np.min(w) < -1e-12:
            raise ArithmeticError("Invalid player weights")
        phi = move(phi, (w[:, :, None] * q).mean(axis=0), game)
        if not np.isfinite(phi).all():
            raise ArithmeticError("Nonfinite meta-parameters")
        if k in cfg["anchors"]:
            state["anchors"][str(k)] = phi
        if k % spec["checkpoint_every"] == 0 or k in cfg["anchors"]:
            state.update(k=k, phi=phi)
            save_json(checkpoint, state)
    return {int(k): np.asarray(x) for k, x in state["anchors"].items()}


def one_job(phase, out, cell, seed, game, spec, cfg, selected):
    folder = out / phase / cell["name"] / str(seed)
    done = folder / "result.json"
    if done.exists():
        return read_json(done)
    def bank(size, split):
        return make_bank(game, cell, cfg[size], seed, split)
    train_bank = bank("train", 1)
    def fit(method, value):
        return train(folder, method, value, train_bank, seed, game, spec, cfg)
    uniform = fit("uniform", 0)
    result = dict(scenario=cell["name"], seed=seed)
    if phase == "validation":
        val = bank("validation", 12)
        last = cfg["anchors"][-1]
        risk = group_risk(uniform[last], val, game, spec["target"])
        rows = []
        for method, grid in spec["grids"].items():
            for value in grid:
                score = risk if value == 0 else group_risk(fit(method, value)[last], val, game, spec["target"])
                rows.append(dict(arm=method, strength=value, R4=score, uniform_R4=risk,
                                 relative_gain=(risk-score)/max(risk, 1e-12)))
        result["validation"] = rows
    else:
        test = bank("test", 2)
        arms = formal_arms(selected)
        curves, sets, pairs = [], [], []
        seen = {}
        for label, (method, value) in arms.items():
            key = (method, value) if value else ("uniform", 0)
            if key not in seen:
                states = uniform if not value else fit(method, value)
                seen[key] = [dict(k=k, t=t, **row) for k, phi in states.items()
                             for t, row in evaluate(phi, test, spec["eval_budgets"], game).items()]
            curves.extend(dict(arm=label, **row) for row in seen[key])
        probe, hold = bank("probe", 3), bank("hold", 5)
        for k, phi in uniform.items():
            path = folder / ("audit_%03d.json" % k)
            if not path.exists():
                save_json(path, audit(phi, k, seed, probe, hold, arms, game, spec))
            weight_rows, pair_rows = read_json(path)
            sets.extend(weight_rows)
            pairs.extend(pair_rows)
        result.update(curves=curves, weights=sets, matched=pairs)
    save_json(done, result)
    return result


def jobs(pool, phase, out, game, spec, cfg, selected=None):
    first = cfg[phase + "_start"]
    futures = {pool.submit(one_job, phase, out, cell, seed, game, spec, cfg, selected):
               (cell["name"], seed) for cell in spec["scenarios"]
               for seed in range(first, first + cfg[phase + "_seeds"])}
    rows = []
    for i, future in enumerate(as_completed(futures), 1):
        rows.append(future.result())
        print("%s %d/%d" % (phase, i, len(futures)), *futures[future], flush=True)
    return sorted(rows, key=lambda r: (r["scenario"], r["seed"]))


def select(records, spec):
    selected, rows = {}, []
    for method, grid in spec["grids"].items():
        values = []
        for value in grid:
            gains = [r["relative_gain"] for job in records for r in job["validation"]
                     if r["arm"] == method and r["strength"] == value]
            if len(gains) != len(records) or not np.isfinite(gains).all():
                raise ValueError("Incomplete validation grid")
            mean = float(np.mean(gains))
            rows.append(dict(arm=method, strength=value, relative_gain=mean, pairs=len(gains)))
            values.append((mean, -value))
        selected[method] = -max(values)[1]
    return selected, rows


def run(out, profile, workers):
    spec = read_json(ROOT / "protocol.json")
    game = read_json(ROOT / "game.json")
    cfg = spec["profiles"][profile]
    out.mkdir(exist_ok=True, parents=True)
    with output_lock(out / "run.lock"):
        sources = {p.name: p for p in ROOT.iterdir() if p.suffix in (".py", ".json")}
        freeze(out, dict(profile=profile, game=game, spec=spec), sources)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            val = jobs(pool, "validation", out, game, spec, cfg)
            selected, grid = select(val, spec)
            path = out / "selection.json"
            if path.exists() and read_json(path) != selected:
                raise RuntimeError("Validation no longer matches locked selection")
            save_json(path, selected)
            write_csv(out / "validation_grid.csv", grid)
            write_csv(out / "validation_by_seed.csv", [
                dict(scenario=job["scenario"], seed=job["seed"], **r)
                for job in val for r in job["validation"]])
            print("FROZEN validation strengths", selected, flush=True)
            tests = jobs(pool, "test", out, game, spec, cfg, selected)
        archive = report(out, profile, spec, cfg, tests, selected)
        print("COMPLETE", archive, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", choices=("smoke", "formal"), default="formal")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", type=Path)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    run((args.output_dir or ROOT / "results" / args.profile).resolve(), args.profile, args.workers)
