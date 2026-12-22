"""Per-question table and the evaluation of every method on one image split."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .decision import (DAMP_COLS, DAMPED, MAIN, VARIANTS, available, chow, expected_answer_cost, fit_variant,
                       fixed_decisions, quality_gate, sigmoid)
from .vizwiz import FLAWS, QUALITY_LABELS, dominant_flaw

FIXED_RULES = ["regular", "vcd500", "vcd999", "blankvcd", "guided_direct", "ipvcd500", "gvcd500"]
ABSTAINING = {"guided_direct", "ipvcd500", "gvcd500"}
GATE_FLAWS = [f"q_{lab}" for lab in QUALITY_LABELS if lab not in ("NON", "OTH")]
PROBE_SHORT = {"p_blur": "blur", "p_crop": "crop", "p_bright": "bright", "p_noise": "noise"}


def build_table(questions: list[dict], records: dict, quality_ann: dict) -> pd.DataFrame:
    rows = []
    for q in questions:
        r = records.get(q["qid"])
        if r is None:
            continue
        P, D = r["passes"], r["dec"]

        def marg(p):
            return P[p][0] - P[p][1] if p in P else np.nan

        row = {k: q.get(k) for k in ("qid", "image_id", "file", "category_id", "category", "label", "neg_type",
                                     "area", "max_area", "n_inst")}
        row["emb_key"] = q.get("img_key", q["file"])
        row["base_qid"] = q.get("base_qid", q["qid"])
        row["style"] = q.get("style", "standard")
        row["corruption"] = q.get("corruption", "clean")
        for k, v in (q.get("extra") or {}).items():
            row[f"meta_{k}"] = v
        row["m_clean"] = marg("clean")
        row["m_blank"] = marg("blank")
        row["m_guided"] = marg("guided")
        row["a_guided"] = (P["guided"][2] - max(P["guided"][0], P["guided"][1])) if "guided" in P else np.nan
        for pname, short in PROBE_SHORT.items():
            row[f"d_{short}"] = marg(pname) - row["m_clean"] if pname in P else np.nan
        row["m_blank_diff"] = row["m_clean"] - row["m_blank"]
        for rule, d in D.items():
            row[f"ans_{rule}"] = d["ans"]
            row[f"m_{rule}"] = d["m"]
            row[f"a_{rule}"] = d["a"]
        qa = quality_ann.get(q["file"])
        row["dominant_flaw"] = dominant_flaw(qa)
        if qa:
            for f in FLAWS:
                row[f"v_{f}"] = qa["flaws"].get(f, 0)
            row["v_UNREC"] = qa.get("unrecognizable", 0)
        rows.append(row)
    df = pd.DataFrame(rows)
    dcols = [c for c in ("d_blur", "d_crop", "d_bright", "d_noise") if c in df and df[c].notna().any()]
    df["instability"] = df[dcols].abs().mean(axis=1) if dcols else np.nan
    return df


def add_quality(df: pd.DataFrame, scores: dict) -> pd.DataFrame:
    for lab in QUALITY_LABELS:
        df[f"q_{lab}"] = [scores.get(k, {}).get(lab, np.nan) for k in df["emb_key"]]
        df[f"x_{lab}"] = df["m_clean"] * df[f"q_{lab}"]
    return df


def add_clip(df: pd.DataFrame, img_emb: dict, txt_emb: dict) -> pd.DataFrame:
    df["clip"] = [float(np.dot(img_emb[k], txt_emb[int(c)])) if k in img_emb and int(c) in txt_emb else np.nan
                  for k, c in zip(df["emb_key"], df["category_id"])]
    return df


def at_retake_rate(y, ans, exp_cost, rate, fy, fn, cr):
    """Retake the `rate` share of questions with the highest expected answer cost."""
    n = len(y)
    k = int(round(rate * n))
    retake = np.zeros(n, bool)
    if k:
        retake[np.argsort(-np.asarray(exp_cost, float), kind="stable")[:k]] = True
    return M.with_retakes(y, ans, retake, fy, fn, cr)


def pope_style(test: pd.DataFrame, answers: dict, seed: int = 0) -> dict:
    """Accuracy, F1 and yes-rate on balanced POPE-style subsets: the negatives of one sampling
    strategy plus as many positives, drawn from the same images first."""
    out = {}
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero((test["neg_type"] == "pos").to_numpy())
    img = test["image_id"].to_numpy()
    for t in ("random", "popular", "adversarial"):
        neg_idx = np.flatnonzero((test["neg_type"] == t).to_numpy())
        if not len(neg_idx):
            continue
        same = pos_idx[np.isin(img[pos_idx], img[neg_idx])]
        other = np.setdiff1d(pos_idx, same)
        take = rng.permutation(same)[: len(neg_idx)]
        if len(take) < len(neg_idx):
            take = np.concatenate([take, rng.permutation(other)[: len(neg_idx) - len(take)]])
        m = np.zeros(len(test), bool)
        m[neg_idx] = True
        m[take] = True
        out[t] = {name: M.forced(test["label"].to_numpy()[m], a[m]) for name, a in answers.items()}
    return out


def evaluate_split(df: pd.DataFrame, cfg: dict, seed: int, variants: dict = VARIANTS):
    """Fit every decision variant on the train split and evaluate everything on test.
    Returns (summary dict, test predictions, fitted variants)."""
    df = df.copy()
    grid = list(cfg["retake_costs"])
    main_cr = float(cfg["main_retake_cost"])
    train, dev = df[df["split"] == "train"], df[df["split"] == "dev"]
    fitted = {}
    for name, blocks in variants.items():
        if not available(blocks, df):
            print(f"  skip {name}: missing features")
            continue
        fitted[name] = fit_variant(name, blocks, train, cfg["decision"]["C_grid"], cfg["decision"]["cv_folds"], seed)
        df[f"p_{name}"] = fitted[name].predict(df)
    df["p_raw"] = sigmoid(df["m_clean"])  # LLaVA's own yes-versus-no probability, not calibrated
    prob_methods = ["raw"] + list(fitted)
    test = df[df["split"] == "test"].copy()
    dev = df[df["split"] == "dev"].copy()
    y = test["label"].to_numpy(int)
    groups = test["image_id"].to_numpy()
    fixed = [r for r in FIXED_RULES if f"ans_{r}" in test and test[f"ans_{r}"].notna().all()]

    summary = {"seed": seed, "n": {s: int((df["split"] == s).sum()) for s in ("train", "dev", "test")},
               "n_test_images": int(test["image_id"].nunique()),
               "chosen_C": {k: f.C for k, f in fitted.items()}, "calibration": {}, "scenarios": {}}
    for name in prob_methods:
        summary["calibration"][name] = M.calibration(y, test[f"p_{name}"])

    answers_forced = {r: fixed_decisions(test[f"ans_{r}"])[0] for r in fixed if r not in ABSTAINING}
    for name in ("cal_margin_cat", DAMPED, MAIN):
        if f"p_{name}" in test:
            answers_forced[name] = (test[f"p_{name}"].to_numpy() >= 0.5).astype(int)
    summary["pope_style"] = pope_style(test, answers_forced)

    for scen, c in cfg["costs"].items():
        fy, fn = float(c["false_yes"]), float(c["false_no"])
        S = {"prob": {}, "fixed": {}, "gate": {}, "matched": {}, "by_flaw": {}, "paired": {}}
        main_costs = {}
        for name in prob_methods:
            p = test[f"p_{name}"].to_numpy()
            ans, _ = chow(p, fy, fn, np.inf)
            ec = expected_answer_cost(p, fy, fn)
            curve = []
            for cr in grid:
                a, rt = chow(p, fy, fn, cr)
                curve.append({"retake_cost": cr, **M.with_retakes(y, a, rt, fy, fn, cr)})
            S["prob"][name] = {"forced": M.forced(y, ans), "aurc": M.aurc(y, ans, ec, fy, fn), "curve": curve,
                               "risk_coverage": M.risk_coverage(y, ans, ec, fy, fn)}
            a, rt = chow(p, fy, fn, main_cr)
            main_costs[name] = M.realized_cost(y, a, rt, fy, fn, main_cr)
        for rule in fixed:
            a, rt = fixed_decisions(test[f"ans_{rule}"])
            entry = {"curve": [{"retake_cost": cr, **M.with_retakes(y, a, rt, fy, fn, cr)} for cr in grid]}
            if rule not in ABSTAINING:
                entry["forced"] = M.forced(y, a)
            S["fixed"][rule] = entry
            main_costs[rule] = M.realized_cost(y, a, rt, fy, fn, main_cr)
        # matched retake rate: ours forced to retake exactly as often as each abstaining rule
        if f"p_{MAIN}" in test:
            p = test[f"p_{MAIN}"].to_numpy()
            ans, _ = chow(p, fy, fn, np.inf)
            ec = expected_answer_cost(p, fy, fn)
            for rule in fixed:
                if rule in ABSTAINING:
                    rate = float(fixed_decisions(test[f"ans_{rule}"])[1].mean())
                    S["matched"][rule] = {"retake_rate": rate,
                                          "rule": M.with_retakes(y, *fixed_decisions(test[f"ans_{rule}"]), fy, fn, main_cr),
                                          MAIN: at_retake_rate(y, ans, ec, rate, fy, fn, main_cr)}
        # hand-made quality gate on top of the calibrated margin, threshold tuned on dev
        if "p_cal_margin_cat" in test and all(c_ in test for c_ in GATE_FLAWS) and len(dev):
            qd, qt = dev[GATE_FLAWS].max(axis=1).to_numpy(), test[GATE_FLAWS].max(axis=1).to_numpy()
            yd, pd_ = dev["label"].to_numpy(int), dev["p_cal_margin_cat"].to_numpy()
            taus = np.round(np.linspace(0.2, 0.95, 16), 3)
            dev_cost = [M.realized_cost(yd, *quality_gate(pd_, qd, t, fy, fn, main_cr), fy, fn, main_cr).mean()
                        for t in taus]
            tau = float(taus[int(np.argmin(dev_cost))])
            pt = test["p_cal_margin_cat"].to_numpy()
            S["gate"] = {"tau": tau, "curve": [{"retake_cost": cr, **M.with_retakes(
                y, *quality_gate(pt, qt, tau, fy, fn, cr), fy, fn, cr)} for cr in grid]}
            main_costs["quality_gate"] = M.realized_cost(y, *quality_gate(pt, qt, tau, fy, fn, main_cr), fy, fn,
                                                         main_cr)
        # by dominant flaw, at the main retake cost
        flaws = test["dominant_flaw"].fillna("unknown").to_numpy()
        for name, cost in main_costs.items():
            S["by_flaw"][name] = {fl: {"n": int((flaws == fl).sum()), "cost": float(cost[flaws == fl].mean())}
                                  for fl in sorted(set(flaws))}
        # paired bootstrap: ours (and its damped form) minus each other method (negative = ours cheaper)
        for ref, key in ((MAIN, "paired"), (DAMPED, "paired_damped")):
            if ref in main_costs:
                S[key] = {name: M.group_bootstrap_mean_diff(main_costs[ref] - cost, groups, cfg["bootstrap"]["n"],
                                                            cfg["bootstrap"]["seed"])
                          for name, cost in main_costs.items() if name != ref}
        summary["scenarios"][scen] = S

    # forced-choice McNemar tests against the main variant
    if f"p_{MAIN}" in test:
        ours_correct = (test[f"p_{MAIN}"].to_numpy() >= 0.5).astype(int) == y
        summary["mcnemar"] = {name: M.mcnemar_exact(ours_correct, a == y) for name, a in answers_forced.items()
                              if name != MAIN}
    if f"p_{DAMPED}" in test:
        damped_correct = answers_forced[DAMPED] == y
        summary["mcnemar_damped"] = {name: M.mcnemar_exact(damped_correct, a == y) for name, a in answers_forced.items()
                                     if name != DAMPED}
        f = fitted[DAMPED]
        summary["damped_params"] = {"a": f.a, "b0": f.b0, "g": dict(zip(DAMP_COLS, np.round(f.g, 4).tolist())),
                                    "median_factor_test": float(np.median(f.damping(test)))}

    keep = ["qid", "image_id", "file", "category_id", "category", "label", "neg_type", "area", "max_area",
            "dominant_flaw", "m_clean", "instability"] + [c for c in test.columns if c.startswith(("p_", "ans_", "q_"))]
    preds = test[[c for c in keep if c in test.columns]].copy()
    for scen, c in cfg["costs"].items():
        if f"p_{MAIN}" in test:
            a, rt = chow(test[f"p_{MAIN}"], c["false_yes"], c["false_no"], main_cr)
            preds[f"ours_{scen}"] = np.where(rt, "retake", np.where(a == 1, "yes", "no"))
    return summary, preds, fitted
