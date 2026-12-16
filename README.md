# Contribution-based meta-learning in Markov games

[中文实验说明](README.zh-CN.md) · [Main experiment](experiments/main_replication/run.py) · [Contribution matrix](core/contribution_matrix.py) · [Two-fold scoring](core/cross_validation.py)

**Which player should receive a larger meta-update when the team has only four adaptation steps on a new task?** We estimate how each player's update would change the other players' incentives to deviate. The resulting scores assign a fixed sum of learning-rate multipliers across players.

## Three experiments

| Study | Research question | Formal output under `results/` |
|---|---|---|
| [`main_replication`](experiments/main_replication) | Does scoring the same geometric weight candidates by their contribution improve deployment? | `main_replication/formal/player_rate_analysis.zip` |
| [`weight_generation`](experiments/weight_generation) | How do equally spaced ranks compare with direct, normalized, and geometric weights? | `formal/rank_weight_formal_analysis.zip` |
| [`derivative_audit`](experiments/derivative_audit) | How closely do first-order endpoint scores track full differentiation through adaptation? | `derivative_audit/formal/gap_chain_potential_analysis.zip` |

The paper's main table uses **Reuse-group** in the first study. The second study uses a different seed range and evaluates a separate **Rank** rule. Each study trains separately within each scenario.

## Quick start

Run these commands from the repository root. The original weight-generation run used Python 3.8.5 and NumPy 1.24.4.

```bash
python -m pip install -r requirements.txt
python -B verify.py
python -u -B run.py --study main_replication --profile smoke --workers 2
python -u -B run.py --study weight_generation --profile smoke --workers 2
python -u -B run.py --study derivative_audit --profile smoke --workers 2
```

For a formal run, replace `smoke` with `formal`. Omitting `--study` selects the original weight-generation experiment. Repeat a command to resume it. Each study records the source files and runtime in its output directory. To start a run with changed sources, a different protocol, or a different runtime, pass a fresh `--output-dir`. Checkpoints created before this reorganization can be resumed with the original [b271823 revision](https://github.com/DengchengHu/meta-near-potential-games/tree/b271823).

## How the method works

### 1. Cross-player contribution matrix

The [inner solver](core/inner_solver.py) adapts each policy using entropy regularization. A training task $z$ provides player $i$'s own-return query direction $q_i^z$. Let $R_{T,j}$ denote player $j$'s expected original-reward Nash gap after adaptation, averaged over the target readout times. At differentiable points, the ideal contribution and its row mean are

$$
C_{ij}^{z,T}=-\left\langle \nabla_{\phi_i} R_{T,j}(\phi), q_i^z\right\rangle,
\qquad s_i^z=\frac{1}{N}\sum_{j=1}^N C_{ij}^{z,T}.
$$

A row identifies the player proposing the update. A column identifies the player whose gap is measured. Positive values predict a local reduction in that gap. The diagonal measures self-effects and the other entries quantify effects on teammates or opponents.

### 2. Two-fold trajectory reuse

Each round randomly splits **training tasks** into A and B. Directions from A use B's average endpoint gradient and vice versa. Both halves contribute to the same outer step. Validation seeds used for tuning and held-out test tasks are separate from these two folds.

```mermaid
flowchart LR
    A[Fold A trajectories] --> QA[Directions A]
    B[Fold B trajectories] --> GB[Mean gap gradient B]
    QA --> SA[Score A]
    GB --> SA
    B --> QB[Directions B]
    A --> GA[Mean gap gradient A]
    QB --> SB[Score B]
    GA --> SB
    SA --> W[Assign weights per task]
    SB --> W
    W --> U[Update initialization]
```

For the four-step target, the [readout](core/readout.py) averages gap derivatives at steps 3 and 4. The FO estimate omits the inner adaptation Jacobian. [Training](experiments/main_replication/run.py) evaluates the row means efficiently by differentiating the mean gap. [Diagnostics](experiments/main_replication/diagnostic.py) retain the individual gap derivatives and form the full two-fold matrix. These computations agree by linearity for the same endpoint approximation. The [derivative audit](experiments/derivative_audit/diagnostics.py) also computes a full-chain estimate with complex-step differentiation on the selected best-response branch.

### 3. Weight assignment

[Reuse-group](core/weighting.py) computes geometric-median candidate multipliers and gives the largest candidate to the player with the largest score. Shuffled and raw geometric controls use the same candidate-generation rule. The [Rank alternative](experiments/weight_generation/generators.py) generates equally spaced multipliers from ascending ranks $r_i$.

$$
w_i=1+\lambda\frac{2r_i-N-1}{N-1},\qquad 0\leq\lambda<1.
$$

The multipliers average to one in each task. Each player's outer update uses the task average of $w_i^z q_i^z$. At deployment the team starts from the learned initialization and uses the common inner adaptation rule.

## Inspect a real matrix

After the derivative smoke run, the following example reads the first diagnostic task at initialization in dynamic congestion. The table shows FO contributions and row means in units of $10^{-3}$. The last column illustrates the dimensionless Rank multipliers for these scores.

| Update | Gap 1 | Gap 2 | Gap 3 | Gap 4 | Gap 5 | Row mean | Rank weight at λ = 0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Player 1 | 10.019 | 1.968 | 0.571 | 1.943 | 0.755 | 3.051 | 1.375 |
| Player 2 | 2.589 | 22.242 | 0.477 | 2.639 | 0.669 | 5.723 | 1.750 |
| Player 3 | 1.623 | 2.793 | −1.345 | 1.677 | −0.245 | 0.900 | 0.625 |
| Player 4 | 2.036 | −2.562 | 3.707 | 1.280 | 4.443 | 1.781 | 1.000 |
| Player 5 | 3.054 | 3.246 | 0.805 | 3.106 | −6.346 | 0.773 | 0.250 |

Player 3's own gap is predicted to increase. Improvements for players 1, 2 and 4 outweigh that cost, yielding a positive mean. Player 2 has the highest row mean and receives the largest multiplier.

```python
import numpy as np

path = "results/derivative_audit/smoke/jobs/queue_dynamic/87100/matrix_000.npz"
with np.load(path) as data:
    for mode in ("fo", "full"):
        C = data[mode + "_cross_contribution"]  # task, updating player i, affected player j
        scores = data[mode + "_cross_score"]
        np.testing.assert_allclose(C.mean(axis=2), scores, atol=1e-12)
        print(mode, C[0] * 1000, scores[0] * 1000)
```

For the main study, inspect `jobs/<scenario>/<seed>/probe_XXX.npz` under the study output. It contains `fo_cross_contribution`, `score`, `fold_order`, and `weights_reuse_group` at shared Uniform FO checkpoints. The audit's older `*_gap_contribution` arrays store same-task effects in the order (task, affected player, updating player). Per-task NPZ files stay in the job folders. The ZIP files contain compact reports.

## Main experiment

Each game has five players, two states and two actions. Each of 32 paired seeds (63100–63131) uses 64 training tasks and 512 fresh test tasks. After 100 outer updates, $R_4$ averages the original-reward Nash gap over players, tasks and steps 3 and 4. Lower is better.

| Scenario | Uniform FO | Shuffled | Geometric | Reuse-group |
|---|---:|---:|---:|---:|
| Dynamic congestion | 0.14180 | 0.14174 | 0.15877 | **0.12633** |
| Exogenous congestion | 0.14228 | 0.14222 | 0.15814 | **0.12738** |
| Low-heterogeneity congestion | 0.08611 | 0.08603 | 0.09383 | **0.05094** |
| Coordination ring | 0.18632 | 0.18628 | **0.16482** | 0.16627 |
| Directed coordination ring | 0.14945 | 0.14914 | **0.13150** | 0.13216 |
| Anticoordination ring | **0.29055** | 0.29091 | 0.31126 | 0.29375 |

See [the main protocol](experiments/main_replication/protocol.json) and the generated `reports/primary.csv` for the paired contrasts and intervals. In dynamic congestion, the four-step advantage over Uniform FO was 0.01547. At twenty steps, Uniform FO achieved 0.10936 versus 0.11304 for Reuse-group.

## Separate weight-generation study

Six validation seeds select a single strength per method across the five scenarios. Each scenario is then trained separately for 100 outer rounds on 64 tasks per seed. Evaluation uses 32 fresh paired seeds and 512 held-out tasks per seed. The selected rank strength was 0.99.

| Scenario | Uniform FO | Rank | Relative reduction in mean gap |
|---|---:|---:|---:|
| Coordination ring | 0.17790 | 0.15950 | 10.34% |
| Anticoordination ring | 0.28488 | 0.28860 | −1.31% |
| Directed anticoordination ring | 0.24375 | 0.23411 | 3.96% |
| Exogenous congestion | 0.14196 | 0.12609 | 11.18% |
| Dynamic congestion | 0.14159 | 0.12503 | 11.70% |

The benefit depends on the scenario and adaptation budget. Uniform FO had a lower mean gap in the symmetric anticoordination ring at four steps and in all five scenarios at twenty steps. Positive-score normalization achieved the lowest four-step mean gap in the two congestion scenarios.

The formal run writes `results/formal/rank_weight_formal_analysis.zip`. See `analysis/paired_R4.csv` for paired differences (control minus rank), `analysis/adaptation_curves.svg` for the budget curves, and `analysis/weights_at_common_start.csv` for the weights computed from shared initializations. The four main controls across five scenarios use Bonferroni-adjusted paired bootstrap intervals.
