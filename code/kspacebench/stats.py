"""Paired comparison statistics for arms evaluated on identical test samples."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong_paired(y, s1, s2):
    """Paired DeLong test (Sun & Xu 2014 fast algorithm). Returns (auc1, auc2, delta, se, p)."""
    y = np.asarray(y).astype(bool); S = np.vstack([s1, s2]).astype(float)
    pos, neg = S[:, y], S[:, ~y]; m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    d = auc[0] - auc[1]; se = np.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12))
    return float(auc[0]), float(auc[1]), float(d), float(se), float(2 * norm.sf(abs(d) / se))


def bootstrap_delta_auc(df1: pd.DataFrame, df2: pd.DataFrame, n_boot=2000, seed=0):
    """Subject-level cluster bootstrap of AUROC(df1) - AUROC(df2). Frames need index, subject, label, logit."""
    a = df1.sort_values("index").reset_index(drop=True); b = df2.sort_values("index").reset_index(drop=True)
    assert (a["index"].values == b["index"].values).all() and (a["label"].values == b["label"].values).all()
    y, s1, s2 = a["label"].values, a["logit"].values, b["logit"].values
    subs = a["subject"].values; uniq = np.unique(subs); groups = {u: np.flatnonzero(subs == u) for u in uniq}
    rng = np.random.default_rng(seed); deltas = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx]))
    deltas = np.array(deltas)
    point = roc_auc_score(y, s1) - roc_auc_score(y, s2)
    return {"delta": float(point), "ci_lo": float(np.percentile(deltas, 2.5)), "ci_hi": float(np.percentile(deltas, 97.5)),
            "p_boot": float(min(1, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))}


def benjamini_hochberg(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)
