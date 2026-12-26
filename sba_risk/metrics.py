"""Scores for a rare outcome, with intervals that respect that loans approved together share economic conditions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def capture_at(y: np.ndarray, p: np.ndarray, share: float = 0.1) -> float:
    """Share of all charge-offs found in the riskiest `share` of loans."""
    k = max(1, round(share * len(y)))
    return float(y[np.argsort(-p, kind="stable")[:k]].sum() / max(1, y.sum()))


def scores(y, p, base_rate: float) -> dict:
    """`base_rate` is the training charge-off rate: the constant forecast that the Brier skill is measured against."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    brier = float(np.mean((p - y) ** 2))
    return {
        "loans": len(y),
        "charged_off": int(y.sum()),
        "rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "top_decile_capture": capture_at(y, p),
        "brier": brier,
        "brier_skill": 1 - brier / float(np.mean((base_rate - y) ** 2)),
        "mean_predicted": float(p.mean()),
        "predicted_to_actual": float(p.mean() / y.mean()),
    }


def paired_bootstrap(y, a, b, blocks, metric=average_precision_score, draws: int = 500, seed: int = 0) -> dict:
    """95% interval for metric(b) - metric(a), resampling whole blocks (approval weeks or months), not single loans."""
    y, a, b = (np.asarray(v, float) for v in (y, a, b))
    rows = [np.flatnonzero(np.asarray(blocks) == k) for k in np.unique(blocks)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        diffs.append(metric(y[i], b[i]) - metric(y[i], a[i]))
    low, high = np.quantile(diffs, [0.025, 0.975])
    return {"diff": float(metric(y, b) - metric(y, a)), "low": float(low), "high": float(high), "blocks": len(rows)}
