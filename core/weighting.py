import numpy as np


def reference_details(g, cfg):
    wcfg = cfg["reference"]
    center = np.median(g, axis=1)
    for _ in range(wcfg["iterations"]):
        inv = 1 / np.maximum(np.linalg.norm(g - center[:, None], axis=2), 1e-7)
        center = (inv[:, :, None] * g).sum(axis=1) / inv.sum(axis=1)[:, None]
    distance = np.linalg.norm(g - center[:, None], axis=2)
    relative = distance / np.maximum(np.linalg.norm(center, axis=1), wcfg["norm_floor"])[:, None]
    raw = np.clip(1 / (relative**2 + wcfg["ridge"]), wcfg["raw_min"], wcfg["raw_max"])
    weights = raw / raw.mean(axis=1)[:, None]
    return weights, distance, relative


def stream(cfg, seed, tag, k):
    return np.random.default_rng(np.random.SeedSequence([cfg["master_seed"], seed, tag, k]))


def allocate(arm, q, geom, score, ties, shuffle):
    if arm == "uniform":
        return np.ones(q.shape[:2])
    if arm == "reference":
        return geom
    if arm == "shuffled":
        return np.take_along_axis(geom, shuffle, axis=1)
    if arm != "reuse_group":
        raise ValueError(arm)
    order = np.lexsort((ties, -score), axis=1)
    weights = np.empty_like(geom)
    np.put_along_axis(weights, order, np.sort(geom, axis=1)[:, ::-1], axis=1)
    return weights
