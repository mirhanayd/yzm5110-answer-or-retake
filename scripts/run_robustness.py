#!/usr/bin/env python
"""Evaluation 4: corrupted, missing and conflicting inputs on clean test photos. Needs a GPU
and the models saved by scripts/evaluate.py.

  python scripts/run_robustness.py --rescore    # CPU: apply the saved decision variants again to
                                                # results/robustness/robust_predictions.csv.gz"""
import json
import pickle

import numpy as np
import pandas as pd
from _setup import parse

from retake import robust
from retake.clipfeat import image_embeddings, load_clip
from retake.decision import available
from retake.evaluation import add_quality, build_table
from retake.llava import load_lm
from retake.passes import load_records, run_passes
from retake.quality import score_embeddings
from retake.questions import load_jsonl
from retake.vizwiz import load_quality


def score(df, saved, cfg, paths):
    for name, fv in saved["fitted"].items():
        if available(fv.blocks, df):
            df[f"p_{name}"] = fv.predict(df)
    res = robust.evaluate(df, cfg["costs"], float(cfg["main_retake_cost"]), saved.get("gate_tau"))
    res.to_csv(paths.robust / "robustness.csv", index=False)
    df.to_csv(paths.robust / "robust_predictions.csv.gz", index=False)
    show = res[res["scenario"] == "find"].pivot_table(index="corruption", columns="method", values="cost")
    print(show.round(3).to_string())


def main():
    args, cfg, paths = parse(__doc__, lambda ap: ap.add_argument("--rescore", action="store_true"))
    seed = cfg["splits"]["seeds"][0]
    with open(paths.eval / f"models_seed{seed}.pkl", "rb") as f:
        saved = pickle.load(f)
    if args.rescore:
        score(pd.read_csv(paths.robust / "robust_predictions.csv.gz"), saved, cfg, paths)
        return
    questions = load_jsonl(paths.questions)
    index = json.loads(paths.index.read_text())
    quality = load_quality(paths.quality_dir)
    split = {int(k): v for k, v in json.loads((paths.data / "splits.json").read_text())[str(seed)].items()}
    ids = robust.pick_clean_images(questions, split, quality, cfg["robustness"]["n_images"], seed)
    rqs = robust.build_questions(questions, ids, robust.corruption_specs(cfg))
    rqs = robust.filter_applicable(rqs, paths.images, index)
    print(f"{len(ids)} clean test photos, {len(rqs)} robustness questions")
    load_fn = robust.make_loader(paths.images, index)

    out = paths.robust / "passes_robust.jsonl"
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    run_passes(lm, rqs, cfg, out, list(cfg["robustness"]["passes"]), load_fn)
    del lm
    import torch

    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # quality scores of the corrupted photos, from the estimator fit on non-test images
    emb_path = paths.robust / "clip_robust.npz"
    keys = sorted({q["img_key"] for q in rqs})
    have = {}
    if emb_path.exists():
        z = np.load(emb_path, allow_pickle=False)
        have = dict(zip(z["keys"].tolist(), z["emb"]))
    todo = [k for k in keys if k not in have]
    if todo:
        clip = load_clip(cfg["clip_id"], dtype=cfg["dtype"])
        first = {}
        for q in rqs:
            first.setdefault(q["img_key"], q)
        for i in range(0, len(todo), 256):
            part = todo[i:i + 256]
            E = image_embeddings(clip, [load_fn(first[k]) for k in part])
            have.update(zip(part, E))
            ks = np.array(sorted(have))
            np.savez(emb_path, keys=ks, emb=np.stack([have[k] for k in ks]))
    scores = dict(zip(keys, score_embeddings(saved["quality_model"], np.stack([have[k] for k in keys]))))

    df = build_table(rqs, load_records(out), quality)
    df = add_quality(df, scores)
    score(df, saved, cfg, paths)


if __name__ == "__main__":
    main()
