#!/usr/bin/env python
"""Fit the quality estimator and the decision variants per split seed and evaluate on test.
CPU only. Writes results/eval/summary_seed*.json, test_predictions_seed*.csv.gz,
models_seed<first>.pkl and summary_all.json (mean and spread over seeds)."""
import json
import pickle

import numpy as np
from _setup import parse

from retake.clipfeat import load_embeddings
from retake.evaluation import add_clip, add_quality, build_table, evaluate_split
from retake.passes import load_records
from retake.quality import fit_quality
from retake.questions import load_jsonl
from retake.vizwiz import load_quality


def extra(ap):
    ap.add_argument("--tag", default="main")


def main():
    args, cfg, paths = parse(__doc__, extra)
    questions = load_jsonl(paths.questions)
    quality = load_quality(paths.quality_dir)
    records = load_records(paths.passes_file(args.tag))
    splits = json.loads((paths.data / "splits.json").read_text())
    extra_files = json.loads((paths.data / "extra_quality_files.json").read_text())
    emb = load_embeddings(paths.clip / "images.npz")
    tz = np.load(paths.clip / "text.npz")
    txt = dict(zip(tz["ids"].tolist(), tz["emb"]))
    df = build_table(questions, records, quality)
    df = add_clip(df, emb, txt)
    print(f"{len(df)} of {len(questions)} questions have passes")

    seeds = cfg["splits"]["seeds"]
    all_summaries = []
    for s in seeds:
        split = {int(k): v for k, v in splits[str(s)].items()}
        fs_files = sorted(set(df["file"]))
        file_split = dict(zip(df["file"], df["image_id"].map(split)))
        non_test = [f for f in fs_files if file_split[f] != "test"] + extra_files
        scores, qreport, qmodel = fit_quality(emb, quality, non_test, fs_files, cfg["quality"]["vote_threshold"],
                                              cfg["quality"]["folds"], seed=s)
        d = df.copy()
        d["split"] = d["image_id"].map(split)
        d = add_quality(d, scores)
        print(f"seed {s}: quality estimator C={qreport['C']}, OOF AUROC {qreport['oof_auroc']}")
        summary, preds, fitted = evaluate_split(d, cfg, s)
        summary["quality_estimator"] = qreport
        (paths.eval / f"summary_seed{s}.json").write_text(json.dumps(summary, indent=1))
        preds.to_csv(paths.eval / f"test_predictions_seed{s}.csv.gz", index=False)
        all_summaries.append(summary)
        if s == seeds[0]:
            taus = {sc: S.get("gate", {}).get("tau") for sc, S in summary["scenarios"].items()}
            with open(paths.eval / f"models_seed{s}.pkl", "wb") as f:
                pickle.dump({"fitted": fitted, "quality_model": qmodel, "gate_tau": taus, "text_emb": txt,
                             "categories": sorted(set(zip(df["category_id"], df["category"])))}, f)
        main_cr = cfg["main_retake_cost"]
        k = cfg["retake_costs"].index(main_cr) if main_cr in cfg["retake_costs"] else 0
        for scen, S in summary["scenarios"].items():
            line = []
            for name in ("raw", "cal_margin", "cal_margin_cat", "ours"):
                if name in S["prob"]:
                    line.append(f"{name}={S['prob'][name]['curve'][k]['cost']:.4f}")
            for name in ("regular", "vcd500", "ipvcd500"):
                if name in S["fixed"]:
                    line.append(f"{name}={S['fixed'][name]['curve'][k]['cost']:.4f}")
            print(f"  {scen} cost at retake cost {main_cr}: " + ", ".join(line))

    (paths.eval / "summary_all.json").write_text(json.dumps(aggregate(all_summaries, cfg), indent=1))
    print("wrote", paths.eval)


def aggregate(summaries, cfg):
    """Mean and standard deviation over split seeds of the headline numbers."""
    main_cr = cfg["main_retake_cost"]
    k = cfg["retake_costs"].index(main_cr) if main_cr in cfg["retake_costs"] else 0
    out = {"seeds": [s["seed"] for s in summaries], "retake_cost": main_cr, "scenarios": {}}
    for scen in summaries[0]["scenarios"]:
        rows = {}
        for kind in ("prob", "fixed"):
            for name in summaries[0]["scenarios"][scen][kind]:
                vals = {}
                for s in summaries:
                    e = s["scenarios"][scen][kind].get(name)
                    if not e:
                        continue
                    c = e["curve"][k]
                    for m in ("cost", "retake_rate", "answered_error_rate"):
                        vals.setdefault(m, []).append(c[m])
                    if "forced" in e:
                        vals.setdefault("forced_acc", []).append(e["forced"]["acc"])
                    if "aurc" in e:
                        vals.setdefault("aurc", []).append(e["aurc"])
                rows[name] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
                              for m, v in vals.items()}
        out["scenarios"][scen] = rows
    return out


if __name__ == "__main__":
    main()
