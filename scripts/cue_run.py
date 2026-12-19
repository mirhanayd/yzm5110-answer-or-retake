#!/usr/bin/env python
"""Side experiment, step 2: score every image under every cue and instruction. Needs a GPU.

Tiles with keep = 0 in the manifest, or listed in configs/cue_exclude.txt (one image file name
per line, with the reason after a #), are left out."""
from pathlib import Path

import pandas as pd
from _setup import parse

from retake import cuebias
from retake.llava import load_lm


def main():
    args, cfg, paths = parse(__doc__, lambda ap: ap.add_argument(
        "--corruptions", nargs="*", default=list(cuebias.CORRUPTIONS), help="none to skip the changed tiles"))
    man = pd.read_csv(paths.data / "cue" / "manifest.csv")
    if "keep" in man:
        man = man[man["keep"] == 1]
    excl_file = Path(__file__).resolve().parent.parent / "configs" / "cue_exclude.txt"
    if excl_file.exists():
        excl = {ln.split("#")[0].strip() for ln in excl_file.read_text().splitlines()} - {""}
        print(f"leaving out {len(excl & set(man['image']))} tiles listed in {excl_file.name}")
        man = man[~man["image"].isin(excl)]
    man = man.reset_index(drop=True)
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    df = cuebias.run(lm, man, paths.data / "cue" / "images", paths.cue / "cue_records.csv", cfg, cfg["batch_size"],
                       corruptions=[c for c in args.corruptions if c != "none"])
    print(f"{len(df)} records -> {paths.cue / 'cue_records.csv'}")


if __name__ == "__main__":
    main()
