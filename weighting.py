import numpy as np


def reference_details(g, cfg):
    wcfg=cfg['reference']; center=np.median(g,axis=1)
    for _ in range(wcfg['iterations']):
        inv=1/np.maximum(np.linalg.norm(g-center[:,None],axis=2),1e-7)
        center=(inv[:,:,None]*g).sum(axis=1)/inv.sum(axis=1)[:,None]
    distance=np.linalg.norm(g-center[:,None],axis=2)
    relative=distance/np.maximum(
        np.linalg.norm(center,axis=1),wcfg['norm_floor'])[:,None]
    raw=np.clip(1/(relative**2+wcfg['ridge']),wcfg['raw_min'],wcfg['raw_max'])
    weights=raw/raw.mean(axis=1)[:,None]
    return weights,distance,relative


def stream(cfg, seed, tag, k):
    return np.random.default_rng(np.random.SeedSequence([cfg['master_seed'], seed, tag, k]))


def by_norm(raw, norms, rng):
    # Random secondary key breaks exact norm ties without favoring player labels.
    order = np.lexsort((rng.random(norms.shape), norms), axis=1)
    result = np.empty_like(raw)
    np.put_along_axis(result, order, np.sort(raw, axis=1)[:, ::-1], axis=1)
    return result
