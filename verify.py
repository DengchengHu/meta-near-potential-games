"""Check each study and compare explicit cross-player matrices with the training scores."""

import numpy as np

from core.contribution_matrix import cross_contributions, matrices
from core.cross_validation import cross_scores, fold_pairs
from core.inner_solver import design, make_bank, query
from core.storage import read_json
from core.weighting import allocate, reference_details
from experiments.derivative_audit.verify import check as check_derivatives
from experiments.main_replication.verify import main as check_replication
from experiments.weight_generation.verify import main as check_weights
from run import ROOT


def check_matrices():
    game = read_json(ROOT / "game.json")
    spec = read_json(ROOT / "experiments/main_replication/protocol.json")
    for cell in spec["scenarios"]:
        batch = 9
        bank = make_bank(game, cell, batch, 73201, 1)
        times, order, ties, shuffle = design(game, batch, 73201, 1)
        phi = np.zeros((game["players"], 2))
        q, gradient, _ = query(phi, bank, times, game, spec["target"], True)
        dg = matrices(phi, bank, game, spec["target"], endpoint=True)[0]
        _, analytic, _ = query(phi, bank, times, game, spec["target"], True, per_player=True)
        np.testing.assert_allclose(analytic, dg, atol=1e-12)
        matrix = cross_contributions(q, dg, order)
        scores = cross_scores(q, gradient, order)
        np.testing.assert_allclose(matrix.mean(axis=2), scores, atol=1e-12)
        geom = reference_details(q, game)[0]

        def assign(values):
            return allocate("reuse_group", q, geom, values, ties, shuffle)

        np.testing.assert_array_equal(assign(scores), assign(matrix.mean(axis=2)))
        for target, source in fold_pairs(order, batch):
            modified = dg.copy()
            modified[target] += 1
            altered = cross_contributions(q, modified, order)
            np.testing.assert_array_equal(altered[target], matrix[target])
            assert not np.allclose(altered[source], matrix[source])
            # Independent check of the i,j convention using one off-diagonal entry.
            z = target[0]
            expected = -np.dot(q[z, 0], dg[source, 1, 0].mean(axis=0))
            np.testing.assert_allclose(matrix[z, 0, 1], expected, atol=1e-12)
    print("PASS: matrix orientation, opposite-fold isolation, row means and assignments")


if __name__ == "__main__":
    check_matrices()
    check_replication()
    check_weights()
    check_derivatives()
