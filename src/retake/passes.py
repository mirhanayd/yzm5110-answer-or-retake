"""Run every forward pass a question needs and store compact per-question records.

A record keeps, for each pass, [lse yes, lse no, lse abstain, max log-prob, argmax id]
(log-sum-exp over the answer token sets) and, for each decoding rule, the decided answer
and its yes-minus-no margin. Contrastive rules need full-vocabulary scores, so they are
computed here, while all passes of a batch are in memory. Runs append to a JSONL file and
skip questions already written, so an interrupted Colab session resumes where it stopped.
"""
from __future__ import annotations

import json
import platform
import re
import time
from pathlib import Path

import torch

from . import contrast
from .imageops import probe_variant, stable_seed
from .llava import LM, cached_next_token_logprobs, image_prefix_cache, pixel_values, prompt_parts
from .noise import add_diffusion_noise
from .questions import question_text

# pass name -> (prompt kind, image variant)
BASE_PASSES = {
    "clean": ("base", "orig"),
    "guided": ("guided", "orig"),
    "blank": ("base", "black"),
    "grey": ("base", "grey"),
    "p_blur": ("base", "blur"),
    "p_crop": ("base", "crop"),
    "p_bright": ("base", "bright"),
    "p_noise": ("base", "pixnoise"),
}
_NOISE_RE = re.compile(r"^(g?)n(\d+)(?:_s(\d+))?$")  # n500, gn500, n500_s2, gn500_s3


def pass_spec(name: str, default_seed: int) -> tuple[str, str, int | None, int | None]:
    """(prompt kind, image variant, noise step, noise seed) for a pass name."""
    if name in BASE_PASSES:
        kind, var = BASE_PASSES[name]
        return kind, var, None, None
    m = _NOISE_RE.match(name)
    if not m:
        raise ValueError(f"unknown pass {name}")
    kind = "guided" if m.group(1) else "base"
    step = int(m.group(2))
    seed = int(m.group(3)) if m.group(3) else default_seed
    return kind, f"noise{step}_s{seed}", step, seed


def derived_rules(passes: list[str]) -> list[tuple[str, str, tuple[str, ...], bool]]:
    """(rule name, rule type, input passes, abstention allowed) for every rule the passes support."""
    have = set(passes)
    rules = []
    if "clean" in have:
        rules.append(("regular", "argmax", ("clean",), False))
    if "guided" in have:
        rules.append(("guided_direct", "argmax", ("guided",), True))
    if {"clean", "blank"} <= have:
        rules.append(("blankvcd", "vcd", ("clean", "blank"), False))
    for p in passes:
        m = _NOISE_RE.match(p)
        if not m or m.group(1):
            continue
        suffix = p[1:]  # "500" or "500_s2"
        if "clean" in have:
            rules.append((f"vcd{suffix}", "vcd", ("clean", p), False))
        if {"clean", "guided"} <= have:
            rules.append((f"ipvcd{suffix}", "ipvcd", ("guided", "clean", p), True))
        if "guided" in have and f"g{p}" in have:
            rules.append((f"gvcd{suffix}", "gvcd", ("guided", f"g{p}"), True))
    return rules


def _apply_rule(rtype: str, inputs: list[torch.Tensor], alpha: float, beta: float) -> torch.Tensor:
    if rtype == "argmax":
        return inputs[0]
    if rtype == "vcd":
        return contrast.vcd(inputs[0], inputs[1], alpha, beta)
    if rtype == "gvcd":
        return contrast.guided_vcd(inputs[0], inputs[1], alpha, beta)
    if rtype == "ipvcd":
        return contrast.ip_vcd(inputs[0], inputs[1], inputs[2], alpha, beta)
    raise ValueError(rtype)


def done_qids(path: Path) -> set[str]:
    path = Path(path)
    if not path.exists():
        return set()
    out = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.add(json.loads(line)["qid"])
            except json.JSONDecodeError:
                pass  # a line cut off by a crash; the question will be redone
    return out


def _variant_pixels(ent: dict, var: str, step, seed, key: str, lm: LM, cfg: dict) -> torch.Tensor:
    """Pixel values of one image variant, computed once per image and kept in `ent`."""
    if var not in ent:
        mode = cfg["image_mode"]
        if step is not None:
            if "orig_px" not in ent:
                ent["orig_px"] = pixel_values([ent["pil"]], lm, mode)
            gen = torch.Generator().manual_seed(stable_seed("vcd", seed, key, step))
            ent[var] = add_diffusion_noise(ent["orig_px"], step, generator=gen)
        else:
            img = probe_variant(ent["pil"], var, cfg, key)
            px = pixel_values([img], lm, mode)
            ent[var] = px
            if var == "orig":
                ent["orig_px"] = px
    return ent[var]


def image_chunks(questions: list[dict], per_chunk: int) -> list[list[dict]]:
    """Questions grouped by image (img_key, default image_id), packed into chunks of whole images
    with at least `per_chunk` questions each (the last chunk may be smaller)."""
    groups: dict[str, list[dict]] = {}
    for q in questions:
        groups.setdefault(str(q.get("img_key", q["image_id"])), []).append(q)
    chunks, cur = [], []
    for qs in groups.values():
        cur.extend(qs)
        if len(cur) >= per_chunk:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def run_passes(lm: LM, questions: list[dict], cfg: dict, out_path: Path, passes: list[str], load_fn,
               batch_size: int | None = None, log_every: int = 200) -> dict:
    """Score `questions` with every pass in `passes`.

    load_fn(q) returns the PIL image of a question (already corrupted for robustness runs);
    q["img_key"] (default: image_id) names that image for caching and for the noise seed, so
    every question about the same image sees the same noisy copy. The prompt prefix up to the
    image tokens is run once per image variant (passes that share an image variant, such as
    clean and guided, share it too); then each question's own tokens are scored in batches of
    `batch_size`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vcfg = cfg["vcd"]
    alpha, beta = float(vcfg["alpha"]), float(vcfg["beta"])
    default_seed = int(vcfg["noise_seed"])
    specs = {p: pass_spec(p, default_seed) for p in passes}
    by_var: dict[str, list[str]] = {}
    for p, (kind, var, step, seed) in specs.items():
        by_var.setdefault(var, []).append(p)
    rules = derived_rules(passes)
    bs = int(batch_size or cfg["batch_size"])
    mode = cfg["image_mode"]

    skip = done_qids(out_path)
    todo = [q for q in questions if q["qid"] not in skip]
    print(f"{len(skip)} done, {len(todo)} to go -> {out_path.name}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0, n_done, next_log = time.time(), 0, log_every
    suffix_cache: dict[tuple[str, str, str], list[int]] = {}

    def suffix(q: dict, kind: str) -> list[int]:
        k = (q["category"], kind, q.get("style", "standard"))
        if k not in suffix_cache:
            suffix_cache[k] = prompt_parts(question_text(q["category"], cfg["prompts"], kind, k[2]), lm)[1]
        return suffix_cache[k]

    with open(out_path, "a") as fout:
        for chunk in image_chunks(todo, bs):
            keys = []
            for q in chunk:
                key = str(q.get("img_key", q["image_id"]))
                if key not in keys:
                    keys.append(key)
            row_of = {k: i for i, k in enumerate(keys)}
            rows = [row_of[str(q.get("img_key", q["image_id"]))] for q in chunk]
            ents = {}
            for q in chunk:
                key = str(q.get("img_key", q["image_id"]))
                if key not in ents:
                    ents[key] = {"pil": load_fn(q)}
            lps: dict[str, torch.Tensor] = {}
            for var, plist in by_var.items():
                _, _, step, seed = specs[plist[0]]
                pix = torch.cat([_variant_pixels(ents[k], var, step, seed, k, lm, cfg) for k in keys], dim=0)
                kv = image_prefix_cache(lm, pix)
                for p in plist:
                    sufs = [suffix(q, specs[p][0]) for q in chunk]
                    parts = [cached_next_token_logprobs(lm, kv, rows[i:i + bs], sufs[i:i + bs])
                             for i in range(0, len(chunk), bs)]
                    lps[p] = torch.cat(parts, dim=0)
                del kv
            stats = {p: contrast.pass_stats(lp, lm.sets) for p, lp in lps.items()}
            decs = {}
            for name, rtype, inputs, allow in rules:
                s = _apply_rule(rtype, [lps[i] for i in inputs], alpha, beta)
                decs[name] = contrast.summarize(s, lm.sets, allow)
            for i, q in enumerate(chunk):
                rec = {"qid": q["qid"], "passes": {p: stats[p][i] for p in passes},
                       "dec": {name: decs[name][i] for name in decs}}
                fout.write(json.dumps(rec) + "\n")
            fout.flush()
            n_done += len(chunk)
            if n_done >= next_log or n_done >= len(todo):
                next_log = n_done + log_every
                el = time.time() - t0
                print(f"  {n_done}/{len(todo)}  {el / 60:.1f} min  {n_done / max(el, 1e-9):.2f} q/s", flush=True)

    meta = {
        "passes": passes, "rules": [r[0] for r in rules], "n_new": n_done, "seconds": round(time.time() - t0, 1),
        "batch_size": bs, "prefix_cache": True, "image_mode": mode, "alpha": alpha, "beta": beta,
        "noise_seed": default_seed,
        "token_sets": lm.sets.as_dict(), "device": str(lm.device), "dtype": str(lm.dtype),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }
    meta_path = out_path.with_suffix(".meta.json")
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {"sessions": []}
    old.setdefault("sessions", []).append(meta)
    meta_path.write_text(json.dumps(old, indent=1))
    return meta


def load_records(path: Path) -> dict[str, dict]:
    recs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                recs[r["qid"]] = r
    return recs
