#!/usr/bin/env python
"""Spread of the noise-based decoders (VCD, IP-VCD, guided VCD) over noise seeds, test split."""
import json

import pandas as pd
from _setup import parse

from retake import metrics as M
from retake.decision import fixed_decisions
from retake.passes import load_records
from retake.questions import load_jsonl


def main():
    args, cfg, paths = parse(__doc__)
    seed = cfg["splits"]["seeds"][0]
    split = json.loads((paths.data / "splits.json").read_text())[str(seed)]
    qs = {q["qid"]: q for q in load_jsonl(paths.questions) if split[str(q["image_id"])] == "test"}
    recs = load_records(paths.passes_file("main"))
    recs_s = load_records(paths.passes_file("seeds"))
    fy, fn, cr = cfg["costs"]["find"]["false_yes"], cfg["costs"]["find"]["false_no"], cfg["main_retake_cost"]
    rows = []
    s0 = cfg["vcd"]["noise_seed"]
    for rule in ("vcd500", "ipvcd500", "gvcd500"):
        for s in [s0] + list(cfg["vcd"]["repeat_seeds"]):
            name, src = (rule, recs) if s == s0 else (f"{rule}_s{s}", recs_s)
            ids = [q for q in qs if q in src and name in src[q]["dec"]]
            if not ids:
                continue
            y = pd.Series([qs[q]["label"] for q in ids])
            a, rt = fixed_decisions(pd.Series([src[q]["dec"][name]["ans"] for q in ids]))
            rows.append({"rule": rule, "noise_seed": s, "n": len(ids), **M.forced(y, a),
                         **M.with_retakes(y, a, rt, fy, fn, cr)})
    df = pd.DataFrame(rows)
    df.to_csv(paths.tables / "noise_seeds.csv", index=False)
    spread = df.groupby("rule")[["acc", "f1", "yes_rate", "cost", "retake_rate"]].agg(["mean", "std"]).round(4)
    (paths.tables / "noise_seeds.md").write_text("### Noise seeds (test split)\n\n" + spread.to_markdown() + "\n")
    print(spread.to_string())


if __name__ == "__main__":
    main()
