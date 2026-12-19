#!/usr/bin/env python
"""Side experiment, image-only baseline: CLIP ViT-L/14-336 embeddings of every kept tile, clean and
with each corruption. cue_analyze.py fits a damage classifier on them with one disaster held out
at a time, so the image-only answer never sees a place name. Needs a GPU for speed."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from _setup import parse

from retake import cuebias
from retake.clipfeat import image_embeddings, load_clip


def kept_manifest(paths) -> pd.DataFrame:
    man = pd.read_csv(paths.data / "cue" / "manifest.csv")
    if "keep" in man:
        man = man[man["keep"] == 1]
    excl_file = Path(__file__).resolve().parent.parent / "configs" / "cue_exclude.txt"
    if excl_file.exists():
        excl = {ln.split("#")[0].strip() for ln in excl_file.read_text().splitlines()} - {""}
        man = man[~man["image"].isin(excl)]
    return man.reset_index(drop=True)


def main():
    args, cfg, paths = parse(__doc__)
    man = kept_manifest(paths)
    clip = load_clip(cfg["clip_id"])
    keys, embs = [], []
    for k in range(0, len(man), 16):
        imgs = [Image.open(paths.data / "cue" / "images" / f).convert("RGB") for f in man["image"][k:k + 16]]
        for corruption in ("clean",) + cuebias.CORRUPTIONS:
            ims = imgs if corruption == "clean" else [cuebias.corrupt_tile(im, corruption) for im in imgs]
            embs.append(image_embeddings(clip, ims))
            keys += [f"{f}|{corruption}" for f in man["image"][k:k + 16]]
    out = paths.cue / "cue_clip.npz"
    np.savez_compressed(out, keys=np.array(keys), emb=np.concatenate(embs))
    print(f"{len(keys)} embeddings -> {out}")


if __name__ == "__main__":
    main()
