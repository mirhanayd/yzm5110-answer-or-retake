"""POPE-style yes/no questions about object presence, built from VizWiz-FewShot.

For every image the positives are the present categories (at most `max_pos_per_image`)
and there are as many negatives, absent categories drawn with the three POPE strategies:
random, popular (most frequent categories) and adversarial (categories that co-occur most
with the image's present categories). The strategy rotates across negatives, so each
strategy covers about a third of the negatives. Following POPE (Li et al., EMNLP 2023),
the label of a negative relies on the annotation being exhaustive; VizWiz-FewShot checked
all 100 categories per image, which makes that assumption reasonable, and a manual check
of a sample of negatives is part of the protocol (scripts/review_negatives.py).
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MASS_NOUNS = {"cash", "wine", "ramen"}


def article(obj: str) -> str:
    if obj in MASS_NOUNS:
        return "any"
    return "an" if obj[:1].lower() in "aeiou" else "a"


def question_text(obj: str, prompts: dict, kind: str = "base", style: str = "standard") -> str:
    """kind: base (yes/no) or guided (adds the abstention clause). style: standard or leading."""
    template = prompts["leading"] if style == "leading" else prompts["base"]
    q = template.format(article=article(obj), obj=obj)
    if kind == "guided":
        q += prompts["abstain_clause"]
    return q + prompts["suffix"]


def build_questions(index: dict, cfg: dict, keep_image_ids=None) -> list[dict]:
    qcfg = cfg["questions"]
    rng = random.Random(qcfg["seed"])
    cats = {int(k): v for k, v in index["categories"].items()}
    all_cats = sorted(cats)
    images = [im for _, im in sorted(index["images"].items(), key=lambda kv: int(kv[0]))]
    if keep_image_ids is not None:
        keep = {int(i) for i in keep_image_ids}
        images = [im for im in images if int(im["image_id"]) in keep]

    present_sets = [{int(c) for c in im["present"]} for im in images]
    freq = Counter(c for s in present_sets for c in s)
    cooc: dict[int, Counter] = defaultdict(Counter)
    for s in present_sets:
        for a in s:
            for b in s:
                if a != b:
                    cooc[a][b] += 1
    popular_order = [c for c, _ in freq.most_common()] + [c for c in all_cats if c not in freq]
    neg_types = list(qcfg["neg_types"])

    out: list[dict] = []
    neg_counter = 0
    for im, present in zip(images, present_sets):
        if not present:
            continue
        pos = sorted(present)
        rng.shuffle(pos)
        pos = pos[: qcfg["max_pos_per_image"]]
        base = {"image_id": int(im["image_id"]), "file": im["file"]}
        for c in pos:
            meta = im["present"][str(c)]
            out.append({**base, "qid": f"{im['image_id']}_{c}_1", "category_id": c, "category": cats[c],
                        "label": 1, "neg_type": "pos", "area": round(meta["area"], 5),
                        "max_area": round(meta["max_area"], 5), "n_inst": meta["n"], "box": meta["box"],
                        "extra": meta.get("extra", {})})
        absent = [c for c in all_cats if c not in present]
        chosen: set[int] = set()
        for _ in pos:
            t = neg_types[neg_counter % len(neg_types)]
            neg_counter += 1
            cand = [c for c in absent if c not in chosen]
            if not cand:
                break
            if t == "random":
                c = rng.choice(cand)
            elif t == "popular":
                c = next(c for c in popular_order if c in cand)
            elif t == "adversarial":
                scores = {c: sum(cooc[p][c] for p in present) for c in cand}
                best = max(scores.values())
                if best == 0:
                    c = next(c for c in popular_order if c in cand)
                else:
                    top = [c for c in cand if scores[c] == best]
                    c = max(top, key=lambda k: (freq[k], -k))
            else:
                raise ValueError(f"unknown negative type {t}")
            chosen.add(c)
            out.append({**base, "qid": f"{im['image_id']}_{c}_0", "category_id": c, "category": cats[c],
                        "label": 0, "neg_type": t, "area": 0.0, "max_area": 0.0, "n_inst": 0, "box": None,
                        "extra": {}})
    return out


def save_jsonl(rows, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_splits(image_ids, seed: int, fractions: dict) -> dict[int, str]:
    """Split by image, so that no image contributes questions to two splits."""
    ids = sorted({int(i) for i in image_ids})
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_train = int(round(fractions["train"] * n))
    n_dev = int(round(fractions["dev"] * n))
    split = {}
    for k, i in enumerate(ids):
        split[i] = "train" if k < n_train else ("dev" if k < n_train + n_dev else "test")
    return split
