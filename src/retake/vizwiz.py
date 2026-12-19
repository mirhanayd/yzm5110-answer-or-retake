"""VizWiz-FewShot and VizWiz-QualityIssues: download, parse and join.

VizWiz-FewShot (Tseng, Bell and Gurari, ECCV 2022) segments 100 object categories in
photos taken by blind and low-vision people. Workers checked every image against all 100
categories (about 20 at a time, three workers per image), and a category is "present" if
at least one worker selected it. The release now on vizwiz.org ("Base" set of the few-shot
localization task) has 4,229 photos from the VizWiz train and val splits, 100 categories and
8,043 segmented objects. VizWiz-QualityIssues (Chiu, Zhao and Gurari, CVPR 2020) gives, for
the same image pool, five workers' votes on image flaws. Both are released under CC BY 4.0 at
https://vizwiz.org.
"""
from __future__ import annotations

import json
import random
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

FEWSHOT_JSON_URLS = (
    "https://vizwiz.cs.colorado.edu/biv-priv/images/base_annotations.json",  # current release
    "https://vizwiz.s3.us-east-2.amazonaws.com/annotations.json",  # first release, now offline
)
# category names in the annotation file -> words used in the questions
NAME_FIXES = {"ipad": "iPad", "flashdrive": "flash drive"}
QUALITY_ZIP_URL = "https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip"
IMAGE_ZIP_URLS = {
    "train": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip",
    "val": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip",
}

FLAWS = ["BLR", "BRT", "DRK", "FRM", "OBS", "ROT", "OTH", "NON"]
FLAW_NAMES = {
    "BLR": "blurry", "BRT": "too bright", "DRK": "too dark", "FRM": "badly framed",
    "OBS": "obstructed", "ROT": "rotated", "OTH": "other flaw", "NON": "no flaw",
    "UNREC": "unrecognizable",
}
QUALITY_LABELS = FLAWS + ["UNREC"]
_STD_ANN_KEYS = {"id", "image_id", "category_id", "bbox", "area", "segmentation", "iscrowd"}


# ----------------------------------------------------------------------------- download

def download(url: str, dest: Path, timeout: int = 60) -> Path:
    """Stream `url` to `dest`, resuming a partial `.part` file if one exists."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
        if have and r.status_code == 200:  # server ignored the range, start over
            have = 0
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + have
        mode = "ab" if have else "wb"
        done, last, t0 = have, 0.0, time.time()
        with open(part, mode) as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and time.time() - last > 15:
                    last = time.time()
                    rate = (done - have) / max(time.time() - t0, 1e-6) / 2**20
                    print(f"  {dest.name}: {done / 2**30:.2f} / {total / 2**30:.2f} GB ({rate:.1f} MB/s)", flush=True)
    part.rename(dest)
    return dest


def get_fewshot_annotations(dest: Path) -> dict:
    """Download (once) and load the VizWiz-FewShot annotations (one COCO-style dict)."""
    dest = Path(dest)
    if not dest.exists():
        errors = []
        for url in FEWSHOT_JSON_URLS:
            try:
                download(url, dest)
                break
            except Exception as e:
                errors.append(f"{url}: {e}")
                print(f"annotations download failed ({e}); trying the next address", flush=True)
        else:
            raise RuntimeError("could not download the VizWiz-FewShot annotations:\n" + "\n".join(errors))
    data = json.loads(Path(dest).read_text())
    if isinstance(data, dict) and "images" in data:
        return data
    raise ValueError(f"unexpected annotation format in {dest}")


def category_word(name: str) -> str:
    """'ceiling_fan' -> 'ceiling fan', with a few spellings fixed for the questions."""
    w = str(name).strip()
    return NAME_FIXES.get(w, w.replace("_", " "))


def get_quality_annotations(quality_dir: Path) -> dict[str, dict]:
    """Download (once) and load VizWiz-QualityIssues train and val labels, keyed by file name."""
    quality_dir = Path(quality_dir)
    quality_dir.mkdir(parents=True, exist_ok=True)
    if not any(quality_dir.rglob("*.json")):
        zpath = download(QUALITY_ZIP_URL, quality_dir / "annotations.zip")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(quality_dir)
    return load_quality(quality_dir)


def load_quality(quality_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for jf in sorted(Path(quality_dir).rglob("*.json")):
        items = json.loads(jf.read_text())
        if isinstance(items, dict):  # some releases wrap the list
            items = items.get("annotations", list(items.values()))
        for it in items:
            if not isinstance(it, dict) or "image" not in it:
                continue
            flaws = {k: int(v) for k, v in (it.get("flaws") or {}).items()}
            out[Path(it["image"]).name] = {"flaws": flaws, "unrecognizable": int(it.get("unrecognizable", 0))}
    return out


def quality_targets(rec: dict, threshold: int = 2) -> dict[str, int]:
    """Binary labels: a flaw is on when at least `threshold` of the five workers chose it."""
    t = {f: int(rec["flaws"].get(f, 0) >= threshold) for f in FLAWS}
    t["UNREC"] = int(rec.get("unrecognizable", 0) >= threshold)
    return t


def dominant_flaw(rec: dict | None) -> str:
    """The flaw with most votes among the real flaws, or NON when no flaw reaches 2 votes."""
    if not rec:
        return "unknown"
    votes = {f: rec["flaws"].get(f, 0) for f in FLAWS if f != "NON"}
    best = max(votes, key=votes.get)
    return best if votes[best] >= 2 else "NON"


# ----------------------------------------------------------------------------- parsing

def image_split(file_name: str) -> str:
    name = Path(file_name).name
    if "_train_" in name:
        return "train"
    if "_val_" in name:
        return "val"
    return "test"


def fewshot_index(data: dict) -> dict:
    """Per image: file, size and the present categories with area and box statistics."""
    cats = {int(c["id"]): category_word(c["name"]) for c in data["categories"]}
    images: dict[int, dict] = {}
    for im in data["images"]:
        images[int(im["id"])] = {
            "image_id": int(im["id"]), "file": Path(im["file_name"]).name,
            "width": im.get("width"), "height": im.get("height"), "present": {},
        }
    for a in data["annotations"]:
        im = images.get(int(a["image_id"]))
        if im is None:
            continue
        W = float(im["width"] or 1)
        H = float(im["height"] or 1)
        x, y, w, h = [float(v) for v in a["bbox"]]
        area = float(a.get("area") or w * h) / (W * H)
        e = im["present"].setdefault(str(int(a["category_id"])),
                                     {"n": 0, "area": 0.0, "max_area": 0.0, "box": None, "extra": {}})
        e["n"] += 1
        e["area"] = min(1.0, e["area"] + area)
        e["max_area"] = max(e["max_area"], area)
        box = [x, y, x + w, y + h]
        e["box"] = box if e["box"] is None else [min(e["box"][0], box[0]), min(e["box"][1], box[1]),
                                                 max(e["box"][2], box[2]), max(e["box"][3], box[3])]
        for k, v in a.items():  # extra per-object flags (numbers or booleans), if a release has them
            if k not in _STD_ANN_KEYS and isinstance(v, (bool, int, float)):
                prev = e["extra"].get(k)
                e["extra"][k] = (prev or v) if isinstance(v, bool) else v
    return {"categories": {str(k): v for k, v in cats.items()}, "images": {str(k): v for k, v in images.items()}}


# ----------------------------------------------------------------------------- images

def _remote_extract(url: str, wanted: list[str], out_dir: Path, threads: int) -> list[str]:
    from remotezip import RemoteZip

    with RemoteZip(url) as z:
        names = z.namelist()
    index = {Path(n).name: n for n in names if not n.endswith("/")}
    todo = [(b, index[b]) for b in wanted if b in index]
    missing = [b for b in wanted if b not in index]
    lock, count = threading.Lock(), [0]

    def work(chunk):
        with RemoteZip(url) as zz:
            for base, member in chunk:
                data = zz.read(member)
                tmp = out_dir / (base + ".part")
                tmp.write_bytes(data)
                tmp.rename(out_dir / base)
                with lock:
                    count[0] += 1
                    if count[0] % 500 == 0:
                        print(f"  {count[0]} / {len(todo)} images", flush=True)

    chunks = [todo[i::threads] for i in range(threads)]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(work, [c for c in chunks if c]))
    return missing


def _full_extract(url: str, zip_path: Path, wanted: list[str], out_dir: Path) -> list[str]:
    download(url, zip_path)
    wanted_set = set(wanted)
    found = set()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            base = Path(info.filename).name
            if base in wanted_set and not (out_dir / base).exists():
                (out_dir / base).write_bytes(z.read(info))
                found.add(base)
    return sorted(wanted_set - found - {p.name for p in out_dir.iterdir()})


def fetch_images(file_names, image_dir: Path, mode: str = "auto", threads: int = 8,
                 zip_dir: Path | None = None) -> list[str]:
    """Make sure every file in `file_names` exists in `image_dir`. Returns files still missing."""
    image_dir = Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = Path(zip_dir) if zip_dir else image_dir.parent / "zips"
    need = sorted({Path(n).name for n in file_names if not (image_dir / Path(n).name).exists()})
    missing: list[str] = []
    for split in ("train", "val"):
        wanted = [n for n in need if image_split(n) == split]
        if not wanted:
            continue
        url = IMAGE_ZIP_URLS[split]
        print(f"fetching {len(wanted)} {split} images", flush=True)
        if mode in ("auto", "remote"):
            try:
                missing += _remote_extract(url, wanted, image_dir, threads)
                continue
            except Exception as e:
                if mode == "remote":
                    raise
                print(f"  partial download failed ({e!r}); downloading the whole {split}.zip")
        missing += _full_extract(url, zip_dir / f"{split}.zip", wanted, image_dir)
    missing += [n for n in need if image_split(n) == "test"]
    return sorted(set(missing))


def pick_extra_quality_images(quality: dict, exclude: set[str], n: int, seed: int = 0) -> list[str]:
    """Random VizWiz train/val images outside FewShot, to train the quality estimator on more data."""
    pool = sorted(f for f in quality if f not in exclude and image_split(f) in ("train", "val"))
    random.Random(seed).shuffle(pool)
    return pool[:n]
