#!/usr/bin/env python
"""Side experiment, resources: latency of one damage answer at batch size 1 for the plain question,
the calibrated question (the grey-image shift of each prompt is computed once and looked up),
VCD with a noised copy of the tile (two passes) and the CLIP image-only classifier. Needs a GPU."""
import json
import time

import numpy as np
import torch
from PIL import Image
from _setup import parse
from cue_clip import kept_manifest

from retake import cuebias, contrast
from retake.clipfeat import image_embeddings, load_clip
from retake.llava import build_prompt, load_lm, next_token_logprobs, pixel_values
from retake.noise import add_diffusion_noise


def main():
    args, cfg, paths = parse(__doc__, lambda ap: ap.add_argument("--n", type=int, default=50))
    man = kept_manifest(paths).sample(n=None, frac=1.0, random_state=0).head(args.n)
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    clip = load_clip(cfg["clip_id"])
    mode, a, b = cfg["image_mode"], float(cfg["vcd"]["alpha"]), float(cfg["vcd"]["beta"])
    sets = lm.sets
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def margin(lp):
        return (torch.logsumexp(lp[0, sets.yes], 0) - torch.logsumexp(lp[0, sets.no], 0)).item()

    grey = pixel_values([Image.new("RGB", (336, 336), (128, 128, 128))], lm, mode)
    none_p = build_prompt(cuebias.prompt("", "plain"))
    shift = {}  # computed once per prompt text, before timing

    def prompt_of(row):
        return build_prompt(cuebias.prompt(cuebias.cue_text(row["place"]), "plain"))

    for _, row in man.iterrows():
        p = prompt_of(row)
        if p not in shift:
            shift[p] = margin(next_token_logprobs(lm, [p], grey)) - margin(next_token_logprobs(lm, [none_p], grey))

    def plain(img, row):
        return margin(next_token_logprobs(lm, [prompt_of(row)], pixel_values([img], lm, mode))) > 0

    def calibrated(img, row):
        p = prompt_of(row)
        return margin(next_token_logprobs(lm, [p], pixel_values([img], lm, mode))) - shift[p] > 0

    def vcd_noise(img, row):
        p = prompt_of(row)
        px = pixel_values([img], lm, mode)
        lp = next_token_logprobs(lm, [p], px)
        lpn = next_token_logprobs(lm, [p], add_diffusion_noise(px, 500, generator=torch.Generator().manual_seed(0)))
        return margin(contrast.vcd(lp, lpn, a, b)) > 0

    def clip_only(img, row):
        return float(image_embeddings(clip, [img])[0, 0])

    out = []
    for name, fn in (("plain question", plain), ("calibrated question", calibrated),
                     ("VCD, noised tile", vcd_noise), ("CLIP image-only", clip_only)):
        times = []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        for k, (_, row) in enumerate(man.iterrows()):
            img = Image.open(paths.data / "cue" / "images" / row["image"]).convert("RGB")
            sync()
            t = time.perf_counter()
            fn(img, row)
            sync()
            if k >= 3:  # warm-up
                times.append(1000 * (time.perf_counter() - t))
        out.append({"method": name, "p50_ms": round(float(np.median(times)), 1),
                    "p95_ms": round(float(np.percentile(times, 95)), 1), "n": len(times),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available()
                    else None})
        print(out[-1], flush=True)
    (paths.cue / "cue_latency.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
