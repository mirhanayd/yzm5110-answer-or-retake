#!/usr/bin/env python
"""Manual check of negative labels: an HTML sheet of sampled 'no' questions and a CSV to fill.

Open results/tables/negatives_review.html, and in negatives_review.csv write 1 in
`object_visible` when the asked object can in fact be seen in the photo. Then run with
--score to get the share of wrong negative labels per sampling strategy."""
import base64
import io

import pandas as pd
from _setup import parse

from retake.imageops import load_image
from retake.questions import load_jsonl


def extra(ap):
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--score", action="store_true")


def main():
    args, cfg, paths = parse(__doc__, extra)
    csv = paths.tables / "negatives_review.csv"
    if args.score:
        d = pd.read_csv(csv)
        d = d[d["object_visible"].notna()]
        print(d.groupby("neg_type")["object_visible"].agg(["count", "mean"]).round(3))
        print("overall wrong-negative share:", round(d["object_visible"].mean(), 3), "of", len(d))
        return
    qs = pd.DataFrame([q for q in load_jsonl(paths.questions) if q["label"] == 0])
    s = pd.concat([g.sample(min(len(g), args.n // 3), random_state=0) for _, g in qs.groupby("neg_type")])
    s[["qid", "file", "category", "neg_type"]].assign(object_visible="").to_csv(csv, index=False)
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
    print(f"{len(s)} negatives -> {csv} and negatives_review.html")


if __name__ == "__main__":
    main()
