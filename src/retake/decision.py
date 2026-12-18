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
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .vizwiz import QUALITY_LABELS

QUALITY_COLS = [f"q_{lab}" for lab in QUALITY_LABELS]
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
}

# name -> blocks. "cat" adds one indicator per object category (a per-target offset).
VARIANTS = {
    "cal_margin": ["m_clean"],
    "cal_margin_cat": ["m_clean", "cat"],
    "ours": ["m_clean", "cat", "quality", "qxm"],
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


def available(blocks: list, df: pd.DataFrame) -> bool:
    for b in blocks:
        if b == "cat":
            continue
        for c in BLOCKS[b]:
            if c not in df.columns or df[c].isna().all():
                return False
    return True


def fit_variant(name: str, blocks: list, train: pd.DataFrame, C_grid=(0.01, 0.1, 1.0), folds: int = 5,
                seed: int = 0) -> Fitted:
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
