#!/usr/bin/env python
"""Side experiment, step 1: intact and damaged satellite tiles with their place names.
Reads only the needed files from the BRIGHT and xBD mirrors on Hugging Face (no GPU).

Writes data/cue/manifest.csv and data/cue/contact_sheet.html. Look at the sheet: a tile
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
    ap.add_argument("--per-event", type=int, default=6)
    ap.add_argument("--xbd-events", nargs="*", default=None)
    ap.add_argument("--bright-events", nargs="*", default=None)


def main():
    args, cfg, paths = parse(__doc__, extra)
    out = paths.data / "cue"
    rows = cuebias.prepare_bright(out / "images", args.per_event, args.bright_events)
    rows += cuebias.prepare_xbd(out / "images", args.per_event, args.xbd_events)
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
