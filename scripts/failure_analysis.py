#!/usr/bin/env python
"""Evaluation 6: where the system still fails, and an HTML gallery to pick report and demo examples."""
import base64
import io
import json

import numpy as np
import pandas as pd
from _setup import parse

from retake.decision import chow
from retake.imageops import load_image


def thumb(path, box=None, size=220):
    img = load_image(path)
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    args, cfg, paths = parse(__doc__)
    seed = cfg["splits"]["seeds"][0]
    df = pd.read_csv(paths.eval / f"test_predictions_seed{seed}.csv.gz")
    fy, fn = cfg["costs"]["find"]["false_yes"], cfg["costs"]["find"]["false_no"]
    cr = cfg["main_retake_cost"]
    ans, rt = chow(df["p_ours"], fy, fn, cr)
    df["ours_ans"], df["ours_retake"] = ans, rt
    df["ours_wrong"] = (~rt) & (ans != df["label"])
    df["regular_wrong"] = (df["ans_regular"] == "yes").astype(int) != df["label"]

    def block(g):
        return pd.Series({"n": len(g), "regular_error": g["regular_wrong"].mean(),
                          "ours_retake": g["ours_retake"].mean(),
                          "ours_error_when_answering": g.loc[~g["ours_retake"], "ours_wrong"].mean()})

    out = {}
    out["by_category"] = (df.groupby("category").apply(block, include_groups=False)
                          .query("n >= 15").sort_values("ours_error_when_answering", ascending=False))
    pos = df[df["label"] == 1].copy()
    pos["object_area"] = pd.cut(pos["max_area"], [0, 0.01, 0.05, 0.2, 1.0001],
                                labels=["<1%", "1-5%", "5-20%", ">20%"], include_lowest=True)
    out["by_object_area_positives"] = pos.groupby("object_area", observed=True).apply(block, include_groups=False)
    out["by_negative_type"] = df.groupby("neg_type").apply(block, include_groups=False)
    out["by_flaw"] = df.groupby("dominant_flaw").apply(block, include_groups=False)
    for c in [c for c in df.columns if c.startswith("meta_")]:
        out[f"by_{c}"] = df.groupby(c).apply(block, include_groups=False)
    for name, t in out.items():
        t = t.round(3)
        t.to_csv(paths.tables / f"failure_{name}.csv")
        (paths.tables / f"failure_{name}.md").write_text(f"### Failure analysis: {name}\n\n" + t.to_markdown() + "\n")
        print(f"\n{name}\n{t.head(12).to_string()}")

    # confident mistakes and demo candidates
    df["conf"] = np.abs(df["p_ours"] - 0.5)
    wrong = df[df["ours_wrong"]].sort_values("conf", ascending=False).head(24)
    retakes = df[df["ours_retake"] & (df["dominant_flaw"] != "NON")].sample(min(12, int(df["ours_retake"].sum())),
                                                                              random_state=0)
    right = df[(~df["ours_retake"]) & (~df["ours_wrong"]) & (df["dominant_flaw"] == "NON") & (df["label"] == 1)]
    right = right.sort_values("conf", ascending=False).head(12)
    demo = {"typical": right.head(3)[["qid", "file", "category"]].to_dict("records"),
            "retake": retakes.head(3)[["qid", "file", "category", "dominant_flaw"]].to_dict("records"),
            "failure": wrong.head(3)[["qid", "file", "category", "label"]].to_dict("records")}
    (paths.tables / "demo_examples.json").write_text(json.dumps(demo, indent=1))

    html = ["<html><meta charset='utf-8'><body style='font-family:sans-serif'>",
            "<p>Photos: VizWiz (CC BY 4.0). Decisions of 'ours', scenario 'find', retake cost "
            f"{cr}.</p>"]
    for title, sub in (("Confident mistakes", wrong), ("Retakes on flawed photos", retakes),
                       ("Typical correct answers", right)):
        html.append(f"<h2>{title}</h2><div style='display:flex;flex-wrap:wrap'>")
        for _, r in sub.iterrows():
            p = paths.images / r["file"]
            if not p.exists():
                continue
            dec = "retake" if r["ours_retake"] else ("yes" if r["ours_ans"] == 1 else "no")
            html.append(f"<div style='width:240px;margin:6px'><img src='{thumb(p)}'><br>"
                        f"<b>{r['category']}</b> label={'yes' if r['label'] else 'no'} ours={dec} "
                        f"p={r['p_ours']:.2f}<br>flaw={r['dominant_flaw']}<br><small>{r['qid']}</small></div>")
        html.append("</div>")
    (paths.tables / "failure_gallery.html").write_text("\n".join(html + ["</body></html>"]))
    print("\ngallery ->", paths.tables / "failure_gallery.html")


if __name__ == "__main__":
    main()
