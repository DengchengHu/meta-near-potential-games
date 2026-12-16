# Contribution-based meta-learning rates for Markov games

[中文实验说明](README.zh-CN.md)

Which players should receive larger meta-updates if the team has only four adaptation steps on a new task? This repository compares ways to allocate a fixed sum of player-specific learning-rate multipliers in five-player Markov games.

## Method

Each training task provides a first-order update direction for each player. We split the training tasks into two folds. Directions from one fold are scored against the gradient of the mean Nash gap on the other fold, then the folds exchange roles. The score uses gradients at the adapted policies and omits the Jacobian of the inner adaptation trajectory.

Within each task, the rank rule assigns the largest multiplier to the highest-scoring player. For ascending rank $r_i$ from 1 to $N$ it uses

$$
w_i=1+\lambda\frac{2r_i-N-1}{N-1},\qquad 0\leq\lambda<1.
$$

The mean multiplier is one. The controls include uniform updates, shuffled ranks, projected scores, two score normalizations, and geometric-median weights with either distance-based or contribution-based assignment.

## Reproduce the experiment

The recorded formal run used Python 3.8.5 and NumPy 1.24.4. From the repository root, run the checks and a small end-to-end example.

```bash
python -m pip install -r requirements.txt
python -B verify.py
python -u -B run.py --profile smoke --workers 2
```

Run the full validation and test protocol with

```bash
python -u -B run.py --profile formal --workers 4
```

Rerun the same command to resume a stopped experiment. Checkpoints are saved every five rounds and at the specified evaluation rounds. Use a fresh `--output-dir` if the source, configuration, Python version, or NumPy version changes.

## Evaluation

Each task has two states, two actions per player, and one randomly assigned player with more variable private incentives. The primary outcome, $R_4$, averages the original-reward Nash gap over players, held-out tasks, and adaptation steps 3 and 4. Lower values indicate less incentive to deviate unilaterally. Inner adaptation uses entropy regularization.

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
