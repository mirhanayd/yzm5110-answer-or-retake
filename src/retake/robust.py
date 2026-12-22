"""Missing, corrupted and conflicting inputs (evaluation 4 of the project brief).

Starting from clean test photos (at least 3 of 5 QualityIssues workers said "no flaw"):
  corrupted   blur, dark, washed out, rotated            the object is still there (label kept)
  missing     the object is covered or out of frame       label becomes "no": it is not visible
              the camera is covered (black frame)        label becomes "no"
  conflicting a leading question about an absent object  ("My cup should be right here. Is there a cup...")
For the corruptions a blind user can fix, a retake is simulated: if the system asks for a new
photo, the second attempt is the clean photo, and the cost is the retake plus the second answer.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .decision import chow, fixed_decisions, quality_gate
from .imageops import corrupt, load_image

FIXABLE = ("blur", "dark", "bright", "rot")


def corruption_specs(cfg: dict) -> list[str]:
    r = cfg["robustness"]
    specs = ["clean"]
    specs += [f"blur:{s}" for s in r["blur_sigmas"]]
    specs += [f"dark:{f}" for f in r["dark_factors"]]
    specs += [f"bright:{a}" for a in r["bright_amounts"]]
    specs += [f"rot:{d}" for d in r["rotations"]]
    specs += ["black", "occlude", "frameout", "leading"]
    return specs


def pick_clean_images(questions: list[dict], split: dict, quality: dict, n: int, seed: int = 0) -> list[int]:
    ids = sorted({q["image_id"] for q in questions
                  if split.get(q["image_id"]) == "test" and quality.get(q["file"], {}).get("flaws", {}).get("NON", 0) >= 3})
    random.Random(seed).shuffle(ids)
    return ids[:n]


def build_questions(questions: list[dict], image_ids: list[int], specs: list[str]) -> list[dict]:
    keep = set(image_ids)
    out = []
    for q in questions:
        if q["image_id"] not in keep:
            continue
        for spec in specs:
            r = dict(q)
            r["corruption"] = spec
            r["base_qid"] = q["qid"]
            r["qid"] = f"{q['qid']}|{spec}"
            r["img_key"] = f"{q['image_id']}|{spec}"
            if spec in ("occlude", "frameout"):
                if q["label"] != 1 or not q.get("box"):
                    continue
                r["img_key"] = f"{q['image_id']}|{spec}|{q['category_id']}"
                r["label"] = 0
            elif spec == "black":
                r["label"] = 0
            elif spec == "leading":
                if q["label"] != 0:
                    continue
                r["style"] = "leading"
                r["img_key"] = f"{q['image_id']}|clean"
            out.append(r)
    return out


def make_loader(image_dir: Path, index: dict):
    """load_fn(q) for run_passes: the photo with the question's corruption applied."""
    images = index["images"]

    def load_fn(q):
        im = images[str(q["image_id"])]
        img = load_image(Path(image_dir) / q["file"], (im.get("width"), im.get("height")))
        spec = q.get("corruption", "clean")
        if spec == "leading":
            return img
        out = corrupt(img, spec, q.get("box"))
        if out is None:
            raise ValueError(f"cannot apply {spec} to {q['qid']}")
        return out

    return load_fn


def filter_applicable(rqs: list[dict], image_dir: Path, index: dict) -> list[dict]:
    """Drop frame-out questions where no crop can leave the whole object out."""
    from PIL import Image

    keep = []
    for q in rqs:
        if q["corruption"] == "frameout":
            im = index["images"][str(q["image_id"])]
            w, h = im.get("width"), im.get("height")
            if not (w and h):
                with Image.open(Path(image_dir) / q["file"]) as f:
                    w, h = f.size
            x0, y0, x1, y1 = q["box"]
            best = max(x0 * h, (w - x1) * h, y0 * w, (h - y1) * w)
            if best < 0.25 * w * h:
                continue
        keep.append(q)
    return keep


def evaluate(df: pd.DataFrame, scen_costs: dict, retake_cost: float, gate_tau: dict | None = None) -> pd.DataFrame:
    """One row per (scenario, corruption, method)."""
    rows = []
    gate_cols = [c for c in df.columns if c.startswith("q_") and c not in ("q_NON", "q_OTH")]
    methods = {}
    for rule in ("regular", "vcd500", "guided_direct", "ipvcd500"):
        if f"ans_{rule}" in df:
            methods[rule] = ("fixed", rule)
    for name in ("cal_margin_cat", "ours", "ours_damped"):
        if f"p_{name}" in df:
            methods[name] = ("prob", name)
    clean = df[df["corruption"] == "clean"].set_index("base_qid")
    for scen, c in scen_costs.items():
        fy, fn = float(c["false_yes"]), float(c["false_no"])
        meths = dict(methods)
        if gate_tau and scen in gate_tau and gate_cols and "p_cal_margin_cat" in df:
            meths["quality_gate"] = ("gate", gate_tau[scen])
        for spec, sub in df.groupby("corruption", sort=False):
            y = sub["label"].to_numpy(int)
            for name, (kind, arg) in meths.items():
                ans, rt = _decide(sub, kind, arg, fy, fn, retake_cost, gate_cols)
                row = {"scenario": scen, "corruption": spec, "method": name, "n": len(sub),
                       **M.with_retakes(y, ans, rt, fy, fn, retake_cost),
                       "forced_acc": float(((ans == y) & ~rt).sum() / max((~rt).sum(), 1))}
                if spec.split(":")[0] in FIXABLE and len(clean):
                    c_sub = clean.loc[sub["base_qid"]]
                    a2, rt2 = _decide(c_sub, kind, arg, fy, fn, retake_cost, gate_cols)
                    first = M.realized_cost(y, ans, rt, fy, fn, retake_cost)
                    second = M.realized_cost(c_sub["label"].to_numpy(int), a2, rt2, fy, fn, retake_cost)
                    row["cost_with_one_retake"] = float(np.where(rt, retake_cost + second, first).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def _decide(sub, kind, arg, fy, fn, cr, gate_cols):
    if kind == "fixed":
        return fixed_decisions(sub[f"ans_{arg}"])
    if kind == "prob":
        return chow(sub[f"p_{arg}"].to_numpy(), fy, fn, cr)
    q = sub[gate_cols].max(axis=1).to_numpy()
    return quality_gate(sub["p_cal_margin_cat"].to_numpy(), q, arg, fy, fn, cr)
