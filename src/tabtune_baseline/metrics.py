"""OOT metrics: Gini, KS, per-month Gini, bootstrap intervals and paired deltas vs the GBM."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def gini(y: np.ndarray, score: np.ndarray) -> float:
    return 2 * float(roc_auc_score(y, score)) - 1


def ks(y: np.ndarray, score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def monthly_gini(y: np.ndarray, score: np.ndarray, months: np.ndarray) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for month in sorted(set(months)):
        mask = months == month
        out[str(month)] = gini(y[mask], score[mask]) if len(set(y[mask])) == 2 else None
    return out


def compute_metrics(y: np.ndarray, months: np.ndarray, scores: dict[str, np.ndarray],
                    baseline: str | None, n_boot: int, seed: int) -> dict[str, dict[str, Any]]:
    """Metrics for every scored model on the same OOT rows (bootstrap resamples are shared)."""
    y = np.asarray(y).astype(int)
    out: dict[str, dict[str, Any]] = {
        name: {"ks": ks(y, s), "monthly_gini": monthly_gini(y, s, months)} for name, s in scores.items()}
    if n_boot > 0 and scores:
        rng = np.random.default_rng(seed)
        boots: dict[str, list[float]] = {name: [] for name in scores}
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            if y[idx].min() == y[idx].max():
                continue
            for name, s in scores.items():
                boots[name].append(gini(y[idx], s[idx]))
        for name, values in boots.items():
            lo, hi = np.percentile(values, [2.5, 97.5])
            out[name]["gini_ci"] = [float(lo), float(hi)]
        if baseline in scores:
            # Paired: the same resamples are used for model and baseline.
            for name in scores:
                if name == baseline:
                    continue
                delta = np.array(boots[name]) - np.array(boots[baseline])
                lo, hi = np.percentile(delta, [2.5, 97.5])
                out[name]["delta_vs_baseline"] = {
                    "mean": float(gini(y, scores[name]) - gini(y, scores[baseline])),
                    "ci": [float(lo), float(hi)], "significant": bool(lo > 0 or hi < 0)}
    return out


def month_labels(months: pd.Series) -> np.ndarray:
    return months.astype(str).to_numpy()
