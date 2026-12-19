#!/usr/bin/env python
"""Check on the GPU that scoring with the prompt-prefix cache gives the same answers as scoring
the full prompt, and time both. Uses the first questions of the main question file.

  python scripts/check_prefix_cache.py --n 64
"""
import json
import time

import torch
from _setup import parse

from retake.imageops import load_image
from retake.llava import (build_prompt, cached_next_token_logprobs, image_prefix_cache, load_lm,
                          next_token_logprobs, pixel_values, prompt_parts)
from retake.passes import image_chunks
from retake.questions import load_jsonl, question_text


def extra(ap):
    ap.add_argument("--n", type=int, default=64)


def margin(lp, sets):
    return torch.logsumexp(lp[:, sets.yes], 1) - torch.logsumexp(lp[:, sets.no], 1)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    args, cfg, paths = parse(__doc__, extra)
    qs = load_jsonl(paths.questions)[: args.n]
    index = json.loads(paths.index.read_text())["images"]
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    bs, mode = int(cfg["batch_size"]), cfg["image_mode"]
    pil = {}
    for q in qs:
        k = str(q["image_id"])
        if k not in pil:
            im = index[k]
            pil[k] = load_image(paths.images / q["file"], (im.get("width"), im.get("height")))
    texts = {q["qid"]: question_text(q["category"], cfg["prompts"], "base", q.get("style", "standard")) for q in qs}

    sync()
    t = time.time()
    full = {}
    for i in range(0, len(qs), bs):
        part = qs[i:i + bs]
        px = pixel_values([pil[str(q["image_id"])] for q in part], lm, mode)
        lp = next_token_logprobs(lm, [build_prompt(texts[q["qid"]]) for q in part], px)
        full.update(zip([q["qid"] for q in part], margin(lp, lm.sets).tolist()))
    sync()
    t_full = time.time() - t

    t = time.time()
    cached = {}
    for chunk in image_chunks(qs, bs):
        keys = list(dict.fromkeys(str(q["image_id"]) for q in chunk))
        rows = [keys.index(str(q["image_id"])) for q in chunk]
        kv = image_prefix_cache(lm, pixel_values([pil[k] for k in keys], lm, mode))
        sufs = [prompt_parts(texts[q["qid"]], lm)[1] for q in chunk]
        for i in range(0, len(chunk), bs):
            lp = cached_next_token_logprobs(lm, kv, rows[i:i + bs], sufs[i:i + bs])
            cached.update(zip([q["qid"] for q in chunk[i:i + bs]], margin(lp, lm.sets).tolist()))
    sync()
    t_cached = time.time() - t

    d = torch.tensor([abs(full[k] - cached[k]) for k in full])
    agree = sum((full[k] > 0) == (cached[k] > 0) for k in full)
    out = {"n_questions": len(qs), "n_images": len(pil), "max_abs_margin_diff": round(d.max().item(), 4),
           "mean_abs_margin_diff": round(d.mean().item(), 5), "same_answer": f"{agree}/{len(full)}",
           "seconds_full_prompt": round(t_full, 2), "seconds_cached": round(t_cached, 2),
           "speedup": round(t_full / max(t_cached, 1e-9), 2),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    print(json.dumps(out, indent=1))
    (paths.work / "prefix_cache_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
