import numpy as np

from core.inner_solver import design, group_risk, move

from .allocation import query_scores
from .generators import weights


def rms(w):
    return np.sqrt(np.mean((w - 1) ** 2, axis=1, keepdims=True))


def match_spread(a, b):
    """Shrink towards one to match the two within-task RMS deviations, task by task."""
    sa, sb = rms(a), rms(b)
    common = np.minimum(sa, sb)

    def shrink(w, scale):
        return 1 + (w - 1) * np.divide(common, scale, out=np.zeros_like(scale), where=scale > 0)

    return shrink(a, sa), shrink(b, sb)


def audit(phi, k, seed, probe, hold, arms, game, spec):
    draws = design(game, len(probe["mask"]), seed, k, diagnostic=True)
    q, score = query_scores(phi, probe, draws, game, spec)
    weight_map = {
        label: weights(method, value, q, score, draws, game, spec)
        for label, (method, value) in arms.items()
    }
    baseline = group_risk(phi, hold, game, spec["target"])

    def step(w, length=None):
        new = move(phi, (q * w[:, :, None]).mean(axis=0), game, length)
        actual = np.linalg.norm(new - phi)
        return group_risk(new, hold, game, spec["target"]), float(actual)

    sets, pairs = [], []
    for label, w in weight_map.items():
        risk, actual = step(w)
        ordered = np.sort(w, axis=1)
        record = dict(
            k=k,
            arm=label,
            strength=arms[label][1],
            mean_task_rms=float(rms(w).mean()),
            baseline_R4=baseline,
            one_step_R4=risk,
            gain=baseline - risk,
            actual_length=actual,
            zero_weight_share=float((w < 1e-12).mean()),
        )
        for index, value in enumerate(ordered.mean(axis=0), 1):
            record["mean_order_stat_%d" % index] = float(value)
        sets.append(record)
        if label not in spec["primary_controls"]:
            continue
        a, b = match_spread(weight_map["rank"], w)
        if not np.allclose(rms(a), rms(b), atol=1e-12, rtol=0):
            raise ArithmeticError("Failed to match the within-task weight spreads")
        ra, la = step(a, spec["length"])
        rb, lb = step(b, spec["length"])
        pairs.append(
            dict(
                k=k,
                control=label,
                mean_common_rms=float(rms(a).mean()),
                rank_length=la,
                control_length=lb,
                length_ok=abs(la - spec["length"]) < 1e-9 and abs(lb - spec["length"]) < 1e-9,
                rank_R4=ra,
                control_R4=rb,
                gain=rb - ra,
            )
        )
    return sets, pairs
