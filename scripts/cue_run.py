#!/usr/bin/env python
"""Side experiment, step 2: score every image under every cue and instruction. Needs a GPU."""
import pandas as pd
from _setup import parse

from retake import cuebias
from retake.llava import load_lm


def main():
    args, cfg, paths = parse(__doc__)
    man = pd.read_csv(paths.data / "cue" / "manifest.csv")
    if "keep" in man:
        man = man[man["keep"] == 1].reset_index(drop=True)
    lm = load_lm(cfg["model_id"], cfg["dtype"])
    df = cuebias.run(lm, man, paths.data / "cue" / "images", paths.cue / "cue_records.csv", cfg, cfg["batch_size"])
    print(f"{len(df)} records -> {paths.cue / 'cue_records.csv'}")


if __name__ == "__main__":
    main()
