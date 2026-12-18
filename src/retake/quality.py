"""Image-quality estimator: one logistic regression per VizWiz-QualityIssues label on CLIP features.

Questions in the training split must not see quality scores from a model trained on their
own images, or the decision layer would learn from scores that are better than at test
time. So the estimator returns out-of-fold scores for its training images and scores from
a model fit on all training images for everything else.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold

from .vizwiz import QUALITY_LABELS, quality_targets


class QualityModel:
    def __init__(self, C: float = 1.0):
        self.C = C
        self.models: dict[str, object] = {}

    def fit(self, X: np.ndarray, Y: dict[str, np.ndarray]) -> "QualityModel":
        for lab, y in Y.items():
            if y.min() == y.max():
                self.models[lab] = float(y.mean())  # constant: label never (or always) on
            else:
                self.models[lab] = LogisticRegression(C=self.C, max_iter=3000).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for lab, m in self.models.items():
            out[lab] = np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
        return out


def _targets(files, quality, threshold):
    T = [quality_targets(quality[f], threshold) for f in files]
    return {lab: np.array([t[lab] for t in T], dtype=int) for lab in QUALITY_LABELS}


def _choose_C(X, Y, grid, folds, seed):
    best, best_loss = grid[0], np.inf
    kf = KFold(folds, shuffle=True, random_state=seed)
    for C in grid:
        losses = []
        for tr, va in kf.split(X):
            m = QualityModel(C).fit(X[tr], {k: v[tr] for k, v in Y.items()})
            P = m.predict(X[va])
            for lab in Y:
                if Y[lab][va].min() != Y[lab][va].max():
                    losses.append(log_loss(Y[lab][va], np.clip(P[lab], 1e-6, 1 - 1e-6)))
        loss = float(np.mean(losses)) if losses else np.inf
        if loss < best_loss:
            best, best_loss = C, loss
    return best


def fit_quality(emb: dict, quality: dict, train_files: list[str], predict_files: list[str], threshold: int = 2,
                folds: int = 5, seed: int = 0, C_grid=(0.1, 0.3, 1.0, 3.0)):
    """Returns (scores per file, report, final model). Training files get out-of-fold scores."""
    train_files = [f for f in train_files if f in emb and f in quality]
    X = np.stack([emb[f] for f in train_files])
    Y = _targets(train_files, quality, threshold)
    C = _choose_C(X, Y, list(C_grid), min(folds, 3), seed)
    oof = {lab: np.zeros(len(train_files)) for lab in QUALITY_LABELS}
    for tr, va in KFold(folds, shuffle=True, random_state=seed).split(X):
        P = QualityModel(C).fit(X[tr], {k: v[tr] for k, v in Y.items()}).predict(X[va])
        for lab in QUALITY_LABELS:
            oof[lab][va] = P[lab]
    final = QualityModel(C).fit(X, Y)
    scores = {f: {lab: float(oof[lab][i]) for lab in QUALITY_LABELS} for i, f in enumerate(train_files)}
    rest = [f for f in predict_files if f in emb and f not in scores]
    if rest:
        P = final.predict(np.stack([emb[f] for f in rest]))
        for i, f in enumerate(rest):
            scores[f] = {lab: float(P[lab][i]) for lab in QUALITY_LABELS}
    report = {"C": C, "n_train": len(train_files), "threshold": threshold, "oof_auroc": {}, "prevalence": {}}
    for lab in QUALITY_LABELS:
        y = Y[lab]
        report["prevalence"][lab] = round(float(y.mean()), 4)
        report["oof_auroc"][lab] = round(float(roc_auc_score(y, oof[lab])), 4) if y.min() != y.max() else None
    return scores, report, final


def score_embeddings(model: QualityModel, E: np.ndarray) -> list[dict]:
    P = model.predict(E)
    return [{lab: float(P[lab][i]) for lab in QUALITY_LABELS} for i in range(len(E))]
