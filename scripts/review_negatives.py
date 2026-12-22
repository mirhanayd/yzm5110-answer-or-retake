#!/usr/bin/env python
"""Manual check of negative labels: an HTML sheet of sampled 'no' questions and a CSV to fill.

Open results/tables/negatives_review.html (or the numbered contact sheets
negatives_sheet_*.jpg, 20 photos each, in CSV row order), and in negatives_review.csv write 1
in `object_visible` when the asked object can in fact be seen in the photo, 0 when it cannot.
`second_check` holds a second check (0, 1 or unsure) made without the first column. Then run
with --score to write the wrong-label shares and their effect on the costs to negatives_review.md."""
import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from _setup import parse
from PIL import Image, ImageDraw, ImageFont

from retake.decision import chow
from retake.imageops import load_image
from retake.questions import load_jsonl


ROOT = Path(__file__).resolve().parent.parent


def extra(ap):
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--score", action="store_true")


def main():
    args, cfg, paths = parse(__doc__, extra)
    csv = paths.tables / "negatives_review.csv"
    if args.score:
        score(ROOT / "results/tables/negatives_review.csv", cfg)
        return
    qs = pd.DataFrame([q for q in load_jsonl(paths.questions) if q["label"] == 0])
    s = pd.concat([g.sample(min(len(g), args.n // 3), random_state=0) for _, g in qs.groupby("neg_type")])
    s[["qid", "file", "category", "neg_type"]].assign(object_visible="", second_check="").to_csv(csv, index=False)
    html = ["<html><meta charset='utf-8'><body style='font-family:sans-serif'><div style='display:flex;flex-wrap:wrap'>"]
    for _, r in s.iterrows():
        img = load_image(paths.images / r["file"])
        img.thumbnail((360, 360))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        html.append(f"<div style='width:380px;margin:6px'><img src='{src}'><br>Is there a <b>{r['category']}</b>? "
                    f"({r['neg_type']})<br><small>{r['qid']}</small></div>")
    (paths.tables / "negatives_review.html").write_text("\n".join(html + ["</div></body></html>"]))
    contact_sheets(s, paths)
    print(f"{len(s)} negatives -> {csv}, negatives_review.html and negatives_sheet_*.jpg")


def score(csv, cfg):
    """Wrong-label share of both checks, regular decoding on the checked questions, and the cost
    of the main methods with and without adversarial negatives (mean over the split seeds)."""
    d = pd.read_csv(csv, dtype=str)
    d = d[d["object_visible"].notna()]
    rows = []
    for t, g in [*d.groupby("neg_type"), ("all", d)]:
        rows.append({"neg_type": t, "checked": len(g), "visible, first check": (g["object_visible"] == "1").sum(),
                     "visible, second check": (g["second_check"] == "1").sum(),
                     "unsure, second check": (g["second_check"] == "unsure").sum()})
    share = pd.DataFrame(rows)
    share["share, second check"] = (share["visible, second check"] / share["checked"]).round(3)
    agree = (d["object_visible"] == d["second_check"]).sum()

    with gzip.open(ROOT / "results/passes/passes_main.jsonl.gz", "rt") as f:
        dec = {r["qid"]: r["dec"] for r in map(json.loads, f)}
    label = {"0": "not visible", "1": "visible", "unsure": "unsure"}
    yes = pd.DataFrame([{"second check": label[r.second_check], "questions": 1,
                         "yes, regular": dec[r.qid]["regular"]["ans"] == "yes",
                         "yes, VCD (T=500)": dec[r.qid]["vcd500"]["ans"] == "yes"} for r in d.itertuples()])
    yes = yes.groupby("second check").sum().astype(int).reset_index()

    preds = [pd.read_csv(ROOT / f"results/eval/test_predictions_seed{s}.csv.gz") for s in cfg["splits"]["seeds"]]
    cost = []
    for sc, (fy, fn) in {"find": (1, 0.5), "hazard": (0.5, 1), "equal": (1, 1)}.items():
        for name, keep in (("all questions", lambda t: t), ("no adversarial negatives",
                                                            lambda t: t[t["neg_type"] != "adversarial"])):
            row = {"scenario": sc, "test questions": name}
            for m in ("ans_regular", "ans_vcd500", "p_cal_margin_cat", "p_ours", "p_ours_damped"):
                row[m] = np.mean([question_cost(keep(t), m, fy, fn, 0.2) for t in preds]).round(4)
            cost.append(row)
    text = ["### Check of sampled 'no' labels (object visible = the label is wrong)", share.to_markdown(index=False),
            f"The two checks agree on {agree} of {len(d)} questions. The second check was made without the "
            "answers of the first. Both are in negatives_review.csv.",
            "### 'Yes' answers on the checked questions", yes.to_markdown(index=False),
            "### Cost per question with and without adversarial negatives (retake cost 0.2, mean of the split seeds)",
            pd.DataFrame(cost).to_markdown(index=False)]
    csv.with_suffix(".md").write_text("\n\n".join(text) + "\n")
    print("\n\n".join(text))


def question_cost(t, col, false_yes, false_no, retake_cost):
    y = t["label"].to_numpy()
    if col.startswith("p_"):
        ans, retake = chow(t[col], false_yes, false_no, retake_cost)
    else:
        ans, retake = (t[col] == "yes").to_numpy().astype(int), np.zeros(len(t), bool)
    return np.where(retake, retake_cost, np.where((ans == 1) & (y == 0), false_yes,
                                                  np.where((ans == 0) & (y == 1), false_no, 0))).mean()


def contact_sheets(s: pd.DataFrame, paths, per_sheet: int = 20, cols: int = 5, tile: int = 360):
    """Numbered JPEG grids of the sampled questions; tile k is row k of the CSV (from 0)."""
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    rows = list(s.itertuples())
    for start in range(0, len(rows), per_sheet):
        part = rows[start:start + per_sheet]
        nrow = (len(part) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, nrow * (tile + 30)), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for j, r in enumerate(part):
            img = load_image(paths.images / r.file)
            img.thumbnail((tile - 8, tile - 8))
            x, y = (j % cols) * tile, (j // cols) * (tile + 30)
            sheet.paste(img, (x + 4, y + 30))
            draw.text((x + 4, y + 3), f"{start + j}. {r.category}", fill=(0, 0, 0), font=font)
        sheet.save(paths.tables / f"negatives_sheet_{start // per_sheet:02d}.jpg", quality=85)


if __name__ == "__main__":
    main()
