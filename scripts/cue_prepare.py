#!/usr/bin/env python
"""Side experiment, step 1: intact and damaged satellite tiles with their place names.
Reads only the needed files from the BRIGHT and xBD mirrors on Hugging Face (no GPU).

Writes data/cue/manifest.csv and data/cue/contact_sheet.html. The first run (Section 7 of the
report, version of 19 December) used 6 tiles per event and four xBD events (--per-event 6
--xbd-per-event 6 --xbd-events palu-tsunami santa-rosa-wildfire hurricane-michael hurricane-harvey
--xbd-splits train --min-buildings 20 --min-damaged 8); the defaults are the extended run. Look at the sheet: a tile
where clouds hide the buildings, where most of the tile has no image data, or a 'damaged'
tile with no visible damage, gets keep = 0 in the manifest or a line in
configs/cue_exclude.txt before running scripts/cue_run.py."""
import base64
import io

import pandas as pd
from PIL import Image
from _setup import parse

from retake import cuebias


def extra(ap):
    ap.add_argument("--per-event", type=int, default=10, help="BRIGHT tiles per event (per town in Turkey)")
    ap.add_argument("--xbd-per-event", type=int, default=12, help="xBD tile pairs per event")
    ap.add_argument("--xbd-events", nargs="*", default=None, help="default: all ten xBD events")
    ap.add_argument("--xbd-splits", nargs="*", default=["train", "test"])
    ap.add_argument("--min-buildings", type=int, default=10)
    ap.add_argument("--min-damaged", type=int, default=3)
    ap.add_argument("--bright-events", nargs="*", default=None)
    ap.add_argument("--from-manifest", default=None,
                    help="fetch only the tiles of this manifest (e.g. results/cue/manifest.csv), no label scan")


def main():
    args, cfg, paths = parse(__doc__, extra)
    out = paths.data / "cue"
    if args.from_manifest:
        df = pd.read_csv(args.from_manifest)
        cuebias.download_from_manifest(df, out / "images")
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "manifest.csv", index=False)
        print(f"{len(df)} tiles from {args.from_manifest} -> {out / 'images'}")
        return
    rows = cuebias.prepare_bright(out / "images", args.per_event, args.bright_events)
    rows += cuebias.prepare_xbd(out / "images", args.xbd_per_event, args.xbd_events or list(cuebias.XBD_EVENTS),
                                args.xbd_splits, args.min_buildings, args.min_damaged)
    df = pd.DataFrame(rows)
    df["keep"] = 1
    df.to_csv(out / "manifest.csv", index=False)
    html = ["<html><meta charset='utf-8'><body style='font-family:sans-serif'><div style='display:flex;flex-wrap:wrap'>"]
    for _, r in df.iterrows():
        img = Image.open(out / "images" / r["image"]).convert("RGB")
        img.thumbnail((320, 320))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        html.append(f"<div style='width:330px;margin:6px'><img src='{src}'><br><b>{r['kind']}</b> {r['place']}<br>"
                    f"<small>{r['image']}</small></div>")
    (out / "contact_sheet.html").write_text("\n".join(html + ["</div></body></html>"]))
    print(df.groupby(["source", "event", "kind"]).size().to_string())
    print(f"{len(df)} images -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
