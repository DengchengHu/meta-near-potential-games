"""Fast regression checks for rank assignment, scale, score signs and a shared-start update."""

from pathlib import Path

import numpy as np

from core.inner_solver import design, make_bank
from core.storage import read_json
from core.weighting import reference_details

from .allocation import direct, query_scores, ranked
from .diagnostics import match_spread, rms
from .generators import linear_levels, weights


def main():
    root = Path(__file__).resolve().parents[2]
    game, spec = [read_json(root / name) for name in ("game.json", "protocol.json")]
    for cell in spec["scenarios"]:
        bank = make_bank(game, cell, 8, 831, 1)
        draws = design(game, 8, 831, 1)
        q, s = query_scores(np.zeros((5, 2)), bank, draws, game, spec)

        def w(arm, strength, scores=s):
            return weights(arm, strength, q, scores, draws, game, spec)

        ref = reference_details(q, game)[0]
        np.testing.assert_allclose(w("geo_rank", 1), ranked(q, ref, s, draws))
        np.testing.assert_allclose(w("geo_raw", 1), ref)
        np.testing.assert_allclose(w("direct", 1), direct(s, spec["rho_legacy"], 0.1, 3))
        ladder = w("rank", 0.75)
        expected = np.tile([0.25, 0.625, 1, 1.375, 1.75], (8, 1))
        np.testing.assert_allclose(np.sort(ladder, axis=1), expected)
        np.testing.assert_allclose(np.sort(w("rank_shuffle", 0.75), axis=1), expected)
        np.testing.assert_allclose(w("rank", 0), 1)
        for method, grid in spec["grids"].items():
            for a in grid:
                v = w(method, a)
                assert np.isfinite(v).all() and v.min() >= -1e-12
                np.testing.assert_allclose(v.mean(axis=1), 1, atol=1e-12)
                assert np.all(
                    np.diff(np.take_along_axis(v, np.argsort(s, axis=1), axis=1), axis=1) >= -1e-10
                )
                m1, m2 = match_spread(ladder, v)
                np.testing.assert_allclose(rms(m1), rms(m2), atol=1e-12)
        np.testing.assert_allclose(
            w("direct_norm", 1, 7 * s + 0.3), w("direct_norm", 1), atol=1e-10
        )
        np.testing.assert_allclose(w("direct_norm", 1, np.full_like(s, 0.1)), 1)
        np.testing.assert_allclose(w("direct_positive", 1, -abs(s)), 1)
    np.testing.assert_allclose(linear_levels(1, 0.75), 1)
    print("PASS: five games, historical controls, score order, normalized scores, matched spreads")


if __name__ == "__main__":
    main()
