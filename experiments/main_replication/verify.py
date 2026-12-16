"""Independent checks; does not launch formal jobs or consume formal seeds."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core import service, storage
from core.cross_validation import cross_scores
from core.inner_solver import design, group_risk, make_bank, query
from core.readout import readout_gradients
from core.weighting import allocate, reference_details

from .diagnostic import audit_gradient, switch_rows
from .report import holm, sign_p
from .run import fit


def main():
    root = Path(__file__).resolve().parent
    game = storage.read_json(root.parents[1] / "game.json")
    spec = storage.read_json(root / "protocol.json")
    cells = spec["scenarios"]
    zero = np.zeros((game["players"], 2))
    train = make_bank(game, cells[0], 64, 45900, 1)
    times, order, ties, shuffle = design(game, 64, 45900, 1)
    q, gradient, _ = query(zero, train, times, game, 4, True)
    score = cross_scores(q, gradient, order)
    ref = reference_details(q, game)[0]
    weights = allocate("reuse_group", q, ref, score, ties, shuffle)
    np.testing.assert_allclose(weights[[2, 5], 2], [1.2307692, 0.2135924], atol=1e-6)
    for arm in ("reuse_group", "shuffled", "reference"):
        w = allocate(arm, q, ref, score, ties, shuffle)
        np.testing.assert_allclose(np.sort(w, axis=1), np.sort(ref, axis=1))
    left = order[:32]
    changed = gradient.copy()
    changed[left] += 1.0
    np.testing.assert_array_equal(score[left], cross_scores(q, changed, order)[left])
    rng = np.random.default_rng(191)
    for cell in cells:
        task = make_bank(game, cell, 9, 70811, 4)
        x = rng.normal(0, 0.25, (9, 2, 5))
        proc, cache = service.process(x, task, game, cache_readout=True)
        _, group = readout_gradients(task, game, proc, cache)
        for i, s in np.ndindex(5, 2):
            dx = np.zeros_like(x)
            dx[:, s, i] = 1e-5
            pts = []
            for y in (x + dx, x - dx):
                _, _, value, cond, _ = service.process(y, task, game)
                pts.append(service.best_gaps(value, cond, game).mean(axis=1))
            np.testing.assert_allclose(group[:, i, s], (pts[0] - pts[1]) / 2e-5, atol=3e-8)
        if cell["family"] == "ring":
            # Absorbing ring: unilateral gap = sum_s (|field| - m_i * field).
            m = np.tanh(x / np.sqrt(2.0))
            spin = 2 * task["a"] - 1
            uniform_field = (task["reward"] * spin[None, None, :, :]).mean(axis=2)
            field = (
                uniform_field
                + cell["interaction"] * np.roll(m, 1, axis=2)
                + (cell["interaction"] + cell["asymmetry"]) * np.roll(m, -1, axis=2)
            )
            np.testing.assert_allclose(
                service.best_gaps(proc[2], proc[3], game),
                (abs(field) - m * field).sum(axis=1),
                atol=1e-10,
            )
        phi = rng.normal(0, 0.10, (5, 2))
        gradient = audit_gradient(phi, task, game, 4, spec["finite_difference"])
        unit = rng.normal(size=phi.shape)
        unit /= np.linalg.norm(unit)
        h = spec["finite_difference"]
        slope = (
            group_risk(phi + h * unit, task, game, 4) - group_risk(phi - h * unit, task, game, 4)
        ) / (2 * h)
        np.testing.assert_allclose(np.sum(gradient * unit), slope, atol=2e-6)
    w = np.array([[1.5, 0.5], [0.5, 1.5], [1.0, 1.0], [1.8, 0.2]])
    elig = np.array([[True, False]] * 4)
    gap = np.array([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
    row = switch_rows(w, elig, gap, 1e-10, 2, w)[0]
    assert (row["eligible"], row["highest"], row["lowest"], row["both"]) == (3, 1, 1, 1)
    assert sign_p(5, 0) == 0.0625 and sign_p(0, 0) == 1.0
    rows = [dict(sign_p=0.02), dict(sign_p=0.01), dict(sign_p=0.9)]
    holm(rows)
    np.testing.assert_allclose([r["holm_sign_p"] for r in rows], [0.04, 0.03, 0.9])
    cfg = spec["profiles"]["smoke"]
    with TemporaryDirectory() as td:
        folder = Path(td)
        small = make_bank(game, cells[0], cfg["train"], 70000, 1)
        args = (cells[0], 70000, small, game, spec, cfg, "verify")
        a = fit(folder / "full.json", *args)
        fit(folder / "resume.json", *args, stop=1)
        b = fit(folder / "resume.json", *args)
        for k in a["anchors"]:
            for arm in spec["arms"]:
                np.testing.assert_array_equal(a["anchors"][k][arm], b["anchors"][k][arm])
    print(
        "PASS historical example, matched controls, fold isolation, six endpoint gradients, ring closed form, full-risk differences, switch eligibility, sign/Holm and checkpoint resume."
    )


if __name__ == "__main__":
    main()
