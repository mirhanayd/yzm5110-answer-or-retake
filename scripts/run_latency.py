#!/usr/bin/env python
"""Evaluation 5: per-decision latency (batch size 1) and peak GPU memory of every method.

Each method is timed end to end for one question: image loading and preprocessing, every
forward pass it needs, and (for ours) the CLIP embedding and the two small classifiers."""
import json
import pickle
import time

import numpy as np
import torch
from _setup import parse

from retake import contrast
from retake.clipfeat import image_embeddings, load_clip
from retake.decision import chow
from retake.imageops import load_image, probe_variant, stable_seed
from retake.llava import build_prompt, load_lm, next_token_logprobs, pixel_values
from retake.noise import add_diffusion_noise
from retake.questions import load_jsonl, question_text


def main():
    args, cfg, paths = parse(__doc__)
    seed = cfg["splits"]["seeds"][0]
    with open(paths.eval / f"models_seed{seed}.pkl", "rb") as f:
        saved = pickle.load(f)
    split = {int(k): v for k, v in json.loads((paths.data / "splits.json").read_text())[str(seed)].items()}
    index = json.loads(paths.index.read_text())
    qs = [q for q in load_jsonl(paths.questions) if split[q["image_id"]] == "test"]
    rng = np.random.default_rng(0)
    qs = [qs[i] for i in rng.choice(len(qs), size=min(len(qs), cfg["latency"]["n_questions"]), replace=False)]
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    clip = load_clip(cfg["clip_id"], dtype=cfg["dtype"])
    P, mode = cfg["prompts"], cfg["image_mode"]
    alpha, beta = cfg["vcd"]["alpha"], cfg["vcd"]["beta"]
    ours = saved["fitted"]["ours"]
    qmodel = saved["quality_model"]

    def img_of(q):
        im = index["images"][str(q["image_id"])]
        return load_image(paths.images / q["file"], (im.get("width"), im.get("height")))

    def lp(q, kind, px):
        return next_token_logprobs(lm, [build_prompt(question_text(q["category"], P, kind))], px)

    def m_regular(q):
        lp(q, "base", pixel_values([img_of(q)], lm, mode)).argmax(-1).item()

    def m_guided(q):
        lp(q, "guided", pixel_values([img_of(q)], lm, mode)).argmax(-1).item()

    def m_vcd(q):
        px = pixel_values([img_of(q)], lm, mode)
        nx = add_diffusion_noise(px, 500, torch.Generator().manual_seed(stable_seed("vcd", 1, q["image_id"], 500)))
        contrast.vcd(lp(q, "base", px), lp(q, "base", nx), alpha, beta).argmax(-1).item()

    def m_ipvcd(q):
        px = pixel_values([img_of(q)], lm, mode)
        nx = add_diffusion_noise(px, 500, torch.Generator().manual_seed(stable_seed("vcd", 1, q["image_id"], 500)))
        contrast.ip_vcd(lp(q, "guided", px), lp(q, "base", px), lp(q, "base", nx), alpha, beta).argmax(-1).item()

    def m_probes(q):
        img = img_of(q)
        for var in ("orig", "black", "blur", "crop", "bright", "pixnoise"):
            lp(q, "base", pixel_values([probe_variant(img, var, cfg, q["image_id"])], lm, mode)).argmax(-1).item()

    def m_ours(q):
        import pandas as pd

        img = img_of(q)
        l = lp(q, "base", pixel_values([img], lm, mode))
        m = (torch.logsumexp(l[0, lm.sets.yes], 0) - torch.logsumexp(l[0, lm.sets.no], 0)).item()
        qs_ = qmodel.predict(image_embeddings(clip, [img]))
        row = {"m_clean": m, "category_id": q["category_id"]}
        for lab, v in qs_.items():
            row[f"q_{lab}"] = float(v[0])
            row[f"x_{lab}"] = m * float(v[0])
        p = ours.predict(pd.DataFrame([row]))
        chow(p, 1.0, 0.5, cfg["main_retake_cost"])

    methods = {"regular (1 pass)": m_regular, "guided prompt (1 pass)": m_guided, "VCD (2 passes)": m_vcd,
               "IP-VCD (3 passes)": m_ipvcd, "perturbation probes (6 passes)": m_probes,
               "ours (1 pass + CLIP + 2 small classifiers)": m_ours}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    results = {}
    for name, fn in methods.items():
        for q in qs[: cfg["latency"]["warmup"]]:
            fn(q)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        times = []
        for q in qs:
            sync()
            t = time.perf_counter()
            fn(q)
            sync()
            times.append(1000 * (time.perf_counter() - t))
        t = np.array(times)
        results[name] = {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)),
                         "mean_ms": float(t.mean()), "n": len(t),
                         "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
                         if torch.cuda.is_available() else None}
        print(f"{name:45s} p50 {results[name]['p50_ms']:7.1f} ms  p95 {results[name]['p95_ms']:7.1f} ms")
    results["_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    (paths.latency / "latency.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
