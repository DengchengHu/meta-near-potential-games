"""Independent finite differences, exact-potential identities, gate bounds, restart."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.contribution_matrix import matrices, walk
from core.inner_solver import design, evaluate, gaps_at, group_risk, make_bank, query
from core.storage import read_json

from .mechanism import direction
from .potential import decision, prepare, risk
from .run import ROOT, train


def check():
    game = read_json(ROOT.parents[1] / "game.json")
    spec = read_json(ROOT / "protocol.json")
    cfg = spec["smoke"]
    h = 2e-5
    rng = np.random.default_rng(981)
    for cell in spec["scenarios"]:
        seed = 87590
        bank = make_bank(game, cell, 12, seed, 1)
        phi = rng.normal(0, 0.28, (game["players"], 2))
        draws = design(game, len(bank["mask"]), seed, 3)
        target = spec["target"]
        full, ret, _, _ = matrices(phi, bank, game, target)
        fo = matrices(phi, bank, game, target, True)[0]
        q, end, _ = query(phi, bank, draws[0], game, target, True)
        np.testing.assert_allclose(fo.mean(axis=1), end, atol=1e-10)
        d = rng.normal(size=phi.shape)

        def risks(x):
            seq = [p for _, p in walk(x, bank, game, target)]
            return np.mean([gaps_at(p, game) for p in seq], axis=0), np.mean(
                [p[2] for p in seq], axis=0
            )

        plus = risks(phi + h * d)
        minus = risks(phi - h * d)
        for j, m in enumerate((full, ret)):
            np.testing.assert_allclose(
                np.einsum("bjis,is->bj", m, d), (plus[j] - minus[j]) / (2 * h), rtol=2e-5, atol=2e-8
            )
        gd = direction("gap_descent", phi, bank, draws, game, spec)
        np.testing.assert_allclose(gd, -full.mean(axis=(0, 1)))
        assert group_risk(phi + 1e-4 * gd, bank, game, target) < group_risk(phi, bank, game, target)
        proxy_bank = prepare(bank)
        # Independent stage check: flipping player's action leaves r_i-psi unchanged.
        residual = bank["reward"] - bank["potential"][..., None]
        for i in range(len(phi)):
            flip = np.arange(len(bank["a"])) ^ (1 << (len(phi) - 1 - i))
            np.testing.assert_allclose(residual[:, :, :, i], residual[:, :, flip, i], atol=1e-12)
        base = risk(phi, bank, proxy_bank, game, target, True)
        np.testing.assert_allclose(
            base["actual"], evaluate(phi, bank, [target], game)[target]["mean"]
        )
        for _ in range(5):
            alt = risk(phi + rng.normal(0, 0.3, phi.shape), bank, proxy_bank, game, target, True)
            margin, bound, accept = decision(base, alt)
            assert abs((base["actual"] - alt["actual"]) - margin) <= bound + 1e-9
            if accept:
                assert base["actual"] > alt["actual"]
            if cell["family"] == "ring":
                assert alt["radius"] < 1e-10 and abs(alt["actual"] - alt["proxy"]) < 1e-10
        if cell["family"] == "queue":
            assert base["radius"] > 1e-8
        with TemporaryDirectory() as temp:
            p = Path(temp)
            clean = train(p / "clean", cell, seed, game, spec, cfg)
            train(p / "restart", cell, seed, game, spec, cfg, until=1)
            resumed = train(p / "restart", cell, seed, game, spec, cfg)
            for arm in clean["phi"]:
                np.testing.assert_array_equal(clean["phi"][arm], resumed["phi"][arm])
            assert clean["gates"] == resumed["gates"]
    print(
        "PASS full-chain differences, endpoint derivatives, direct descent, potential bounds, restart"
    )


if __name__ == "__main__":
    check()
