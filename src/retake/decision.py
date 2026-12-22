"""Decision layer.

Each variant is a logistic regression that turns features of one question into the
probability that the object is in the photo. The action is then the one with the lowest
expected cost (Chow's rule with asymmetric costs):

    answer yes  costs  c_fy * (1 - p)
    answer no   costs  c_fn * p
    retake      costs  c_r

so the system asks for a new photo exactly when the cheaper answer is still expected to
cost more than a retake. The main variant ("ours") adds the image-quality scores and their
products with the model's yes/no margin, which lets the margin count for less on a blurry or
dark photo; the probability then moves toward 0.5 and the rule asks for a retake.

"ours_damped" is the constrained form of that idea, added after the robustness run showed that
the free products can turn a confident "no" on a covered lens into a "yes". There the photo
quality can only shrink the margin toward zero:

    logit p = b0 + b_category + a * m * exp(-sum_k g_k * q_k),   a >= 0, g_k >= 0

so no quality score can flip the sign of the margin or add evidence of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .vizwiz import QUALITY_LABELS

QUALITY_COLS = [f"q_{lab}" for lab in QUALITY_LABELS]
DAMP_COLS = [f"q_{lab}" for lab in QUALITY_LABELS if lab != "NON"]  # flaws only: "no flaw" cannot damp
INTERACTION_COLS = [f"x_{lab}" for lab in QUALITY_LABELS]
CONTRAST_COLS = ["m_blank_diff", "m_vcd500", "m_vcd999", "a_guided"]

BLOCKS = {
    "m_clean": ["m_clean"],
    "m_blank": ["m_blank"],
    "m_vcd500": ["m_vcd500"],
    "m_blank_diff": ["m_blank_diff"],
    "clip": ["clip"],
    "quality": QUALITY_COLS,
    "qxm": INTERACTION_COLS,
    "contrast": CONTRAST_COLS,
    "damp": DAMP_COLS,
}

# name -> blocks. "cat" adds one indicator per object category (a per-target offset).
VARIANTS = {
    "cal_margin": ["m_clean"],
    "cal_margin_cat": ["m_clean", "cat"],
    "ours": ["m_clean", "cat", "quality", "qxm"],
    "ours_damped": ["m_clean", "cat", "damp"],
    "ours_no_interaction": ["m_clean", "cat", "quality"],
    "ours_no_cat": ["m_clean", "quality", "qxm"],
    "ours_plus_contrast": ["m_clean", "cat", "quality", "qxm", "contrast"],
    "contrast_no_quality": ["m_clean", "cat", "contrast"],
    "vcd_cal": ["m_vcd500"],
    "blank_contrast_cal": ["m_blank_diff"],
    "text_only": ["m_blank", "cat"],
    "image_only": ["clip", "cat"],
}
MAIN = "ours"
DAMPED = "ours_damped"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


@dataclass
class Fitted:
    name: str
    blocks: list
    cols: list
    mean: np.ndarray
    std: np.ndarray
    cats: list
    C: float
    model: object = field(repr=False)

    def matrix(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.cols:
            X = df[self.cols].to_numpy(dtype=float)
            X = np.nan_to_num((X - self.mean) / self.std)
            parts.append(X)
        if "cat" in self.blocks:
            cat = df["category_id"].to_numpy()
            onehot = np.zeros((len(df), len(self.cats)))
            pos = {c: i for i, c in enumerate(self.cats)}
            for r, c in enumerate(cat):
                if c in pos:
                    onehot[r, pos[c]] = 1.0
            parts.append(onehot)
        return np.concatenate(parts, axis=1)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.matrix(df))[:, 1]


@dataclass
class DampedFitted:
    """logit p = b0 + b_category + a * (m / std) * exp(-q . g) with a >= 0 and g >= 0."""
    name: str
    blocks: list
    std: float
    cats: list
    C: float
    a: float
    g: np.ndarray
    b: np.ndarray
    b0: float

    def damping(self, df: pd.DataFrame) -> np.ndarray:
        """Factor in (0, 1] the photo quality leaves of the margin."""
        q = np.nan_to_num(df[DAMP_COLS].to_numpy(dtype=float))
        return np.exp(-q @ self.g)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pos = {c: i for i, c in enumerate(self.cats)}
        off = np.array([self.b[pos[c]] if c in pos else 0.0 for c in df["category_id"].to_numpy()])
        m = np.nan_to_num(df["m_clean"].to_numpy(dtype=float)) / self.std
        return sigmoid(self.b0 + off + self.a * m * self.damping(df))


def _damped_loss(w, m, q, ci, y, n_cat, C):
    """Penalized log loss on scikit-learn's scale (0.5 |w|^2 + C * sum of losses, free intercept)."""
    k = q.shape[1]
    a, g, b, b0 = w[0], w[1:1 + k], w[1 + k:1 + k + n_cat], w[-1]
    d = np.exp(-q @ g)
    md = m * d
    z = b0 + b[ci] + a * md
    r = C * (sigmoid(z) - y)
    loss = C * np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * (a * a + g @ g + b @ b)
    grad = np.concatenate([[r @ md + a], -(q.T @ (r * a * md)) + g,
                           np.bincount(ci, weights=r, minlength=n_cat) + b, [r.sum()]])
    return loss, grad


def _fit_damped(m, q, ci, y, n_cat, C):
    k = q.shape[1]
    bounds = [(0, None)] * (1 + k) + [(None, None)] * (n_cat + 1)
    best = None
    for g0 in (0.0, 1.0):  # the loss is not convex in g: start undamped and damped, keep the better fit
        w0 = np.concatenate([[1.0], np.full(k, g0), np.zeros(n_cat + 1)])
        res = minimize(_damped_loss, w0, args=(m, q, ci, y, n_cat, C), jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 2000, "maxfun": 4000})
        if best is None or res.fun < best.fun:
            best = res
    return best.x


def fit_damped(name: str, blocks: list, train: pd.DataFrame, C_grid=(0.01, 0.1, 1.0), folds: int = 5) -> DampedFitted:
    """C is chosen by the same photo-grouped cross-validation as for the other variants."""
    m = np.nan_to_num(train["m_clean"].to_numpy(dtype=float))
    std = float(m.std() + 1e-6)
    m = m / std
    q = np.nan_to_num(train[DAMP_COLS].to_numpy(dtype=float))
    cats = sorted(train["category_id"].unique().tolist())
    pos = {c: i for i, c in enumerate(cats)}
    ci = np.array([pos[c] for c in train["category_id"]])
    y = train["label"].to_numpy(dtype=float)
    groups = train["image_id"].to_numpy()
    k, best_C, best = q.shape[1], C_grid[0], np.inf
    n_folds = max(2, min(folds, len(np.unique(groups))))
    for C in C_grid:
        losses = []
        for tr, va in GroupKFold(n_folds).split(m, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            w = _fit_damped(m[tr], q[tr], ci[tr], y[tr], len(cats), C)
            z = w[-1] + w[1 + k:-1][ci[va]] + w[0] * m[va] * np.exp(-q[va] @ w[1:1 + k])
            losses.append(log_loss(y[va], np.clip(sigmoid(z), 1e-6, 1 - 1e-6), labels=[0, 1]))
        loss = float(np.mean(losses)) if losses else np.inf
        if loss < best:
            best_C, best = C, loss
    w = _fit_damped(m, q, ci, y, len(cats), best_C)
    return DampedFitted(name, blocks, std, cats, best_C, float(w[0]), w[1:1 + k].copy(), w[1 + k:-1].copy(),
                        float(w[-1]))


def available(blocks: list, df: pd.DataFrame) -> bool:
    for b in blocks:
        if b == "cat":
            continue
        for c in BLOCKS[b]:
            if c not in df.columns or df[c].isna().all():
                return False
    return True


def fit_variant(name: str, blocks: list, train: pd.DataFrame, C_grid=(0.01, 0.1, 1.0), folds: int = 5,
                seed: int = 0) -> Fitted | DampedFitted:
    if "damp" in blocks:
        return fit_damped(name, blocks, train, C_grid, folds)
    cols = [c for b in blocks if b != "cat" for c in BLOCKS[b]]
    X = train[cols].to_numpy(dtype=float) if cols else np.zeros((len(train), 0))
    mean = np.nanmean(X, axis=0) if cols else np.zeros(0)
    std = np.nanstd(X, axis=0) + 1e-6 if cols else np.ones(0)
    cats = sorted(train["category_id"].unique().tolist()) if "cat" in blocks else []
    proto = Fitted(name, blocks, cols, mean, std, cats, 1.0, None)
    Xall = proto.matrix(train)
    y = train["label"].to_numpy(dtype=int)
    groups = train["image_id"].to_numpy()
    best_C, best = C_grid[0], np.inf
    n_folds = max(2, min(folds, len(np.unique(groups))))
    for C in C_grid:
        losses = []
        for tr, va in GroupKFold(n_folds).split(Xall, y, groups):
            if len(np.unique(y[tr])) < 2:
                continue
            m = LogisticRegression(C=C, max_iter=5000).fit(Xall[tr], y[tr])
            losses.append(log_loss(y[va], np.clip(m.predict_proba(Xall[va])[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1]))
        loss = float(np.mean(losses)) if losses else np.inf
        if loss < best:
            best_C, best = C, loss
    model = LogisticRegression(C=best_C, max_iter=5000).fit(Xall, y)
    return Fitted(name, blocks, cols, mean, std, cats, best_C, model)


def chow(p, false_yes: float, false_no: float, retake_cost: float):
    """Returns (answer in {0, 1}, retake flag) with the lowest expected cost."""
    p = np.asarray(p, dtype=float)
    cost_yes = false_yes * (1.0 - p)
    cost_no = false_no * p
    ans = (cost_yes <= cost_no).astype(int)
    retake = retake_cost < np.minimum(cost_yes, cost_no)
    return ans, retake


def expected_answer_cost(p, false_yes: float, false_no: float):
    p = np.asarray(p, dtype=float)
    return np.minimum(false_yes * (1.0 - p), false_no * p)


def fixed_decisions(ans_col: pd.Series):
    """Answers of a decoding rule ('yes' / 'no' / 'abstain') as (answer, retake flag).
    An abstention is treated as a request for a new photo."""
    a = ans_col.to_numpy()
    return (a == "yes").astype(int), a == "abstain"


def quality_gate(p, qual: np.ndarray, tau: float, false_yes: float, false_no: float, retake_cost: float):
    """Hand-made baseline: retake whenever some flaw score exceeds tau, else Chow's rule on p."""
    ans, retake = chow(p, false_yes, false_no, retake_cost)
    return ans, retake | (qual >= tau)


def retake_reason(row: pd.Series) -> str:
    from .vizwiz import FLAW_NAMES

    flaws = {lab: row.get(f"q_{lab}", 0.0) for lab in QUALITY_LABELS if lab not in ("NON", "OTH")}
    lab = max(flaws, key=flaws.get)
    return FLAW_NAMES[lab] if flaws[lab] >= 0.5 else "the object is hard to make out"
