"""Statistics: AUROC (rank based), Spearman, pair-level bootstrap confidence intervals."""
import numpy as np
from scipy.stats import rankdata, spearmanr
from . import config as C
from .geometry import pose_auc


def auroc(score, label):
    """Probability that a random positive (label 1) has a higher score than a random negative; ties count 1/2.
    Equals the Mann-Whitney U statistic / (n_pos n_neg)."""
    score, label = np.asarray(score, np.float64), np.asarray(label).astype(bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    npos, nneg = label.sum(), (~label).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan, np.nan
    r = spearmanr(x[ok], y[ok])
    return float(r.correlation), float(r.pvalue)


def bootstrap(df, stat, n=C.N_BOOT, seed=0, cluster="pair_id"):
    """Point estimate and 95% percentile CI of stat(df), resampling whole pairs (all their seeds/conditions) with
    replacement. stat: function DataFrame -> float."""
    est = stat(df)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = np.array(list(groups))
    rng = np.random.default_rng(seed)
    vals = []
    import pandas as pd
    for _ in range(n):
        pick = rng.choice(keys, len(keys), replace=True)
        vals.append(stat(pd.concat([groups[k] for k in pick], ignore_index=True)))
    vals = np.asarray(vals, np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return est, np.nan, np.nan
    return est, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def auc_at(th):
    return lambda d: pose_auc(d["max_err"].to_numpy(), [th])[th]
