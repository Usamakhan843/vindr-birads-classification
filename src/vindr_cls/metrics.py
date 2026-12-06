"""Metrics, threshold rules, calibration and the patient-level bootstrap.

Everything that is *chosen* (threshold, calibration) is fitted on validation scores and then
applied unchanged to the test scores.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------- calibration
def platt_fit(logit: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit p = sigmoid(a * logit + b) on validation scores (two numbers).

    `a` corrects over- or under-confidence (it is 1 / temperature). `b` corrects the shift
    caused by showing 25 % positives in training when the real share is about 9 %.
    """
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logit.reshape(-1, 1), y.astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt_apply(logit: np.ndarray, a: float, b: float) -> np.ndarray:
    return sigmoid(a * logit + b)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability_points(y: np.ndarray, p: np.ndarray, bins: int = 10):
    """(mean predicted, observed share, count) for every non-empty bin."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [(float(p[which == b].mean()), float(y[which == b].mean()), int((which == b).sum()))
            for b in range(bins) if (which == b).any()]


# ---------------------------------------------------------------- thresholds
def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float = 0.90) -> float:
    """Highest threshold that still catches at least `target` of the positives (predict positive if p >= t)."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos)))
    return float(pos[k - 1])


def threshold_youden(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold that maximises sensitivity + specificity - 1."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def confusion(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """Counts and the rates derived from them, for 'positive if p >= t'."""
    pred = p >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    sens, prec = div(tp, tp + fn), div(tp, tp + fp)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": sens, "specificity": div(tn, tn + fp), "precision": prec,
            "npv": div(tn, tn + fn), "f1": div(2 * tp, 2 * tp + fp + fn)}


def ranking(y: np.ndarray, p: np.ndarray) -> dict:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


# ---------------------------------------------------------------- bootstrap
def patient_bootstrap(patient_ids: np.ndarray, n_boot: int, seed: int):
    """Yield image indices of bootstrap samples drawn by PATIENT, because the images of one
    patient are not independent."""
    rng = np.random.default_rng(seed)
    order = np.argsort(patient_ids, kind="stable")
    _, starts, counts = np.unique(patient_ids[order], return_index=True, return_counts=True)
    groups = [order[s:s + c] for s, c in zip(starts, counts)]
    n = len(groups)
    for _ in range(n_boot):
        yield np.concatenate([groups[i] for i in rng.integers(0, n, n)])


def percentile_ci(values, level: float = 0.95) -> tuple[float, float]:
    v = np.asarray([x for x in values if not np.isnan(x)])
    lo, hi = np.percentile(v, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)
