#!/usr/bin/env python
"""CLIP embeddings of every photo (FewShot + extra quality images) and of the category names."""
import json

import numpy as np
from _setup import parse

from retake.clipfeat import embed_files, load_clip, text_embeddings
from retake.questions import load_jsonl


def main():
    args, cfg, paths = parse(__doc__)
    questions = load_jsonl(paths.questions)
    index = json.loads(paths.index.read_text())
    extra = json.loads((paths.data / "extra_quality_files.json").read_text())
    sizes = {im["file"]: (im.get("width"), im.get("height")) for im in index["images"].values()}
    files = sorted({q["file"] for q in questions}) + extra
    clip = load_clip(cfg["clip_id"], dtype=cfg["dtype"])
    embed_files(clip, files, paths.images, paths.clip / "images.npz", sizes)
    cats = sorted((int(k), v) for k, v in index["categories"].items())
    T = text_embeddings(clip, [v for _, v in cats])
    np.savez(paths.clip / "text.npz", ids=np.array([k for k, _ in cats]), emb=T)
    print(f"text embeddings for {len(cats)} categories")


if __name__ == "__main__":
    main()
