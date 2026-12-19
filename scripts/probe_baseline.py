#!/usr/bin/env python
"""Perturbation-probe baseline in the style of HalluPrism (Prakash et al., 2026), test split.

The answer is LLaVA's own (regular decoding); the confidence is the negative instability, the
mean absolute change of the yes-minus-no margin under blur, center crop, darkening, pixel
noise and a black frame. A direct scalarization of this kind is what HalluPrism found to rank
abstentions poorly; it is compared here with ours on the risk-coverage curve (AURC)."""
import numpy as np
import pandas as pd
from _setup import parse

from retake import metrics as M
from retake.decision import chow, expected_answer_cost
from retake.passes import load_records

PROBES = ("p_blur", "p_crop", "p_bright", "p_noise", "blank")


def main():
    args, cfg, paths = parse(__doc__)
    seed = cfg["splits"]["seeds"][0]
    pred = pd.read_csv(paths.eval / f"test_predictions_seed{seed}.csv.gz")
    recs = load_records(paths.passes_file("probes"))
    main_recs = load_records(paths.passes_file("main"))  # clean and black-image passes

    def margin(st):
        return st[0] - st[1]

    inst = []
    for qid in pred["qid"]:
        r, r0 = recs.get(qid), main_recs.get(qid)
        if r is None or r0 is None:
            inst.append(np.nan)
            continue
        passes = {**r0["passes"], **r["passes"]}
        m0 = margin(passes["clean"])
        inst.append(float(np.mean([abs(margin(passes[p]) - m0) for p in PROBES if p in passes])))
    pred["probe_instability"] = inst
    d = pred.dropna(subset=["probe_instability"])
    y = d["label"].to_numpy(int)
    rows = []
    for scen, c in cfg["costs"].items():
        fy, fn = c["false_yes"], c["false_no"]
        reg = (d["ans_regular"] == "yes").astype(int).to_numpy()
        ours_ans, _ = chow(d["p_ours"], fy, fn, np.inf)
        rows.append({"scenario": scen, "n": len(d),
                     "aurc_regular_ranked_by_probe_instability": M.aurc(y, reg, d["probe_instability"], fy, fn),
                     "aurc_regular_ranked_by_margin": M.aurc(y, reg, -d["m_clean"].abs(), fy, fn),
                     "aurc_ours": M.aurc(y, ours_ans, expected_answer_cost(d["p_ours"], fy, fn), fy, fn)})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(paths.tables / "probe_baseline.csv", index=False)
    (paths.tables / "probe_baseline.md").write_text("### Perturbation probes (test split)\n\n" + out.to_markdown(index=False) + "\n")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
