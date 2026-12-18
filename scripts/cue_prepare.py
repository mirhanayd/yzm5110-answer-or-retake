#!/usr/bin/env python
"""Side experiment, step 1: intact and damaged satellite tiles with their place names.
Reads only the needed files from the BRIGHT and xBD mirrors on Hugging Face (no GPU)."""
import pandas as pd
from _setup import parse

from retake import cuebias


def extra(ap):
    ap.add_argument("--per-event", type=int, default=6)
    ap.add_argument("--xbd-events", nargs="*", default=None)
    ap.add_argument("--bright-events", nargs="*", default=None)


def main():
    args, cfg, paths = parse(__doc__, extra)
    out = paths.data / "cue"
    rows = cuebias.prepare_bright(out / "images", args.per_event, args.bright_events)
    rows += cuebias.prepare_xbd(out / "images", args.per_event, args.xbd_events)
    df = pd.DataFrame(rows)
    df.to_csv(out / "manifest.csv", index=False)
    print(df.groupby(["source", "event", "kind"]).size().to_string())
    print(f"{len(df)} images -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
