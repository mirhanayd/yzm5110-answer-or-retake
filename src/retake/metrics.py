"""Metrics: forced-choice accuracy, cost with retakes, risk-coverage, calibration, bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def forced(y, ans) -> dict:
    y, ans = np.asarray(y, int), np.asarray(ans, int)
    tp = int(((ans == 1) & (y == 1)).sum())
    fp = int(((ans == 1) & (y == 0)).sum())
    fn = int(((ans == 0) & (y == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "n": int(len(y)),
        "acc": float((ans == y).mean()),
        "f1": float(2 * prec * rec / max(prec + rec, 1e-12)),
        "yes_rate": float(ans.mean()),
        "false_yes_rate": float(fp / max((y == 0).sum(), 1)),
        "false_no_rate": float(fn / max((y == 1).sum(), 1)),
    }


def realized_cost(y, ans, retake, false_yes: float, false_no: float, retake_cost: float) -> np.ndarray:
    y, ans, retake = np.asarray(y, int), np.asarray(ans, int), np.asarray(retake, bool)
    err = false_yes * ((ans == 1) & (y == 0)) + false_no * ((ans == 0) & (y == 1))
    return np.where(retake, retake_cost, err)


def with_retakes(y, ans, retake, false_yes, false_no, retake_cost) -> dict:
    y, ans, retake = np.asarray(y, int), np.asarray(ans, int), np.asarray(retake, bool)
    cost = realized_cost(y, ans, retake, false_yes, false_no, retake_cost)
    answered = ~retake
    wrong = (ans != y) & answered
    return {
        "cost": float(cost.mean()),
        "retake_rate": float(retake.mean()),
        "answered_error_rate": float(wrong.sum() / max(answered.sum(), 1)),
        "false_yes_per_q": float(((ans == 1) & (y == 0) & answered).mean()),
        "false_no_per_q": float(((ans == 0) & (y == 1) & answered).mean()),
    }


def aurc(y, ans, exp_cost, false_yes, false_no) -> float:
    """Area under the risk-coverage curve. Questions are answered in order of increasing
    expected cost; risk at coverage k/n is the mean realized error cost of the first k."""
    y, ans = np.asarray(y, int), np.asarray(ans, int)
    order = np.argsort(np.asarray(exp_cost, float), kind="stable")
    err = false_yes * ((ans == 1) & (y == 0)) + false_no * ((ans == 0) & (y == 1))
    err = err[order].astype(float)
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(risk.mean())


def risk_coverage(y, ans, exp_cost, false_yes, false_no, points: int = 50):
    y, ans = np.asarray(y, int), np.asarray(ans, int)
    order = np.argsort(np.asarray(exp_cost, float), kind="stable")
    err = (false_yes * ((ans == 1) & (y == 0)) + false_no * ((ans == 0) & (y == 1)))[order].astype(float)
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    idx = np.unique(np.linspace(0, len(err) - 1, points).astype(int))
    return [(float((i + 1) / len(err)), float(risk[i])) for i in idx]


def calibration(y, p, bins: int = 15) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    out = {
        "ece": float(ece),
        "brier": float(((p - y) ** 2).mean()),
        "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
    }
    out["auroc"] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else None
    return out


def group_bootstrap_mean_diff(values: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Mean of `values` (e.g. cost of method A minus cost of method B per question) with a
    95% interval from resampling whole groups (images) with replacement."""
    values = np.asarray(values, float)
    uniq, inv = np.unique(groups, return_inverse=True)
    G = len(uniq)
    sums = np.bincount(inv, weights=values, minlength=G)
    counts = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(G, np.full(G, 1.0 / G), size=n)
    boot = (draws @ sums) / (draws @ counts)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi),
            "p_two_sided": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))}


def mcnemar_exact(correct_a, correct_b) -> dict:
    from scipy.stats import binomtest

    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only": n01, "b_only": n10, "p": float(p)}
