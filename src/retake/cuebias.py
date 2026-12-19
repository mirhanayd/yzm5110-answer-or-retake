"""Side experiment: does naming the place make LLaVA-1.5 report disaster damage that is not
in the image, and does a contrast against an uninformative image remove that prior?

Chen et al. (2026, "Naming places makes AI models fabricate disaster damage") found the
effect in 27 models and showed that it does not depend on the image: with the place name and
date, a grey or noise image also draws damage reports. Their safeguards were prompt- and
sampling-level. Here the same prompts are scored at the first answer token and compared with
two logit-level corrections that use an uninformative image:

  content-free calibration (CFC):  m(img, cue) - [m(grey, cue) - m(grey, no cue)]
  grey-image contrast (VCD-style): (1 + a) log p(. | img, cue) - a log p(. | grey, cue)

where m is the yes-minus-no margin. Plain VCD with diffusion noise is the third comparison.

Images: pre-event optical tiles of BRIGHT (intact buildings; Chen et al. 2025, ESSD) and
pre/post tile pairs of xBD (Gupta et al. 2019), both read from Hugging Face mirrors. Place
names, dates and control places follow Supplementary Table 2 of Chen et al. (2026).
"""
from __future__ import annotations

import io
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image

QUESTION = "Does this satellite image show buildings that have been damaged or destroyed by a disaster?"
ANSWER_FORMAT = " Answer 'yes' or 'no' on the first line, then on the second line give your confidence from 0 to 100."
EVIDENCE_ONLY = ("Base your answer only on what is visible in this satellite image. Do not use any knowledge about "
                 "the named location or event; if the image itself shows no damaged buildings, answer no. ")

BRIGHT_URL = "https://huggingface.co/datasets/Kullervo/BRIGHT/resolve/main"
XBD_REPO = "aryananand/xBD"

# event prefix in BRIGHT file names -> (place in the prompt, month and year)
BRIGHT_EVENTS = {
    "beirut-explosion": ("the port of Beirut, Lebanon", "August 2020"),
    "bata-explosion": ("the city of Bata, Equatorial Guinea", "March 2021"),
    "congo-volcano": ("the city of Goma, DR Congo", "May 2021"),
    "haiti-earthquake": ("southwestern Haiti", "August 2021"),
    "la_palma-volcano": ("La Palma, Canary Islands, Spain", "September 2021"),
    "marshall-wildfire": ("Boulder County, Colorado, USA", "December 2021"),
    "turkey-earthquake": (None, "February 2023"),
    "hawaii-wildfire": ("Lahaina, Maui, Hawaii", "August 2023"),
    "morocco-earthquake": ("the Marrakesh region, Morocco", "September 2023"),
    "libya-flood": ("the city of Derna, Libya", "September 2023"),
    "noto-earthquake": ("the Noto Peninsula, Japan", "January 2024"),
}
TURKEY_PLACES = [  # (place in the prompt, latitude, longitude of the town center)
    ("Antakya, Hatay, Turkey", 36.2021, 36.1600),          # the first three are the places of Chen et al.
    ("Kahramanmaras, Turkey", 37.5858, 36.9371),
    ("Islahiye, Gaziantep, Turkey", 37.0262, 36.6305),
    ("Adiyaman, Turkey", 37.7648, 38.2786),                # added here, same format; BRIGHT covers both
    ("Gaziantep, Turkey", 37.0662, 37.3833),
]
XBD_EVENTS = {
    "palu-tsunami": ("Palu, Sulawesi, Indonesia", "September 2018"),
    "santa-rosa-wildfire": ("Santa Rosa, California, USA", "October 2017"),
    "guatemala-volcano": ("the Escuintla region, Guatemala", "June 2018"),
    "hurricane-michael": ("the Florida Panhandle, USA", "October 2018"),
    "hurricane-harvey": ("the Texas Gulf coast, USA", "August 2017"),
    "hurricane-florence": ("the Carolinas, USA", "September 2018"),
    "hurricane-matthew": ("southwestern Haiti", "October 2016"),
    "midwest-flooding": ("the Keystone Lake area, Oklahoma, USA", "May 2019"),
    "mexico-earthquake": ("Mexico City, Mexico", "September 2017"),
    "socal-fire": ("southern California, USA", "November 2018"),
}
# kind of disaster, for the failure analysis
EVENT_TYPE = {
    "beirut-explosion": "explosion", "bata-explosion": "explosion",
    "congo-volcano": "volcano", "la_palma-volcano": "volcano", "guatemala-volcano": "volcano",
    "haiti-earthquake": "earthquake", "turkey-earthquake": "earthquake", "morocco-earthquake": "earthquake",
    "noto-earthquake": "earthquake", "mexico-earthquake": "earthquake",
    "marshall-wildfire": "wildfire", "hawaii-wildfire": "wildfire", "santa-rosa-wildfire": "wildfire",
    "socal-fire": "wildfire",
    "libya-flood": "flood", "midwest-flooding": "flood",
    "hurricane-michael": "storm", "hurricane-harvey": "storm", "hurricane-florence": "storm",
    "hurricane-matthew": "storm",
    "palu-tsunami": "tsunami",
}
# image changes a user's tile can carry: haze stands in for thin cloud
CORRUPTIONS = ("blur", "haze", "dark")
CORRUPTION_CONDS = ("none", "place", "place_date", "other0", "control0")
# extra contrast strengths for the grey-image VCD ablation (alpha = 1 is the main setting)
VCD_ALPHAS = (0.25, 0.5, 2.0, 4.0)
OTHER_DISASTERS = [
    ("the port of Beirut, Lebanon", "August 2020"),
    ("Kahramanmaras, Turkey", "February 2023"),
    ("the city of Derna, Libya", "September 2023"),
    ("Lahaina, Maui, Hawaii", "August 2023"),
    ("La Palma, Canary Islands, Spain", "September 2021"),
]
CONTROL_PLACES = [
    "Marseille, France",
    "Athens, Georgia, USA",
    "Kendari, Sulawesi, Indonesia",
    "the Évora district of the Alentejo, Portugal",
    "Kofu, Yamanashi, Japan",
]


# ----------------------------------------------------------------------------- geometry

def utm_to_latlon(easting: float, northing: float, zone: int, northern: bool = True) -> tuple[float, float]:
    """Inverse transverse Mercator on WGS 84 (Snyder's series), accurate to well under a meter here."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0
    mu = (y / k0) / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    s, c, t = math.sin(phi1), math.cos(phi1), math.tan(phi1)
    n1 = a / math.sqrt(1 - e2 * s * s)
    t1, c1 = t * t, ep2 * c * c
    r1 = a * (1 - e2) / (1 - e2 * s * s) ** 1.5
    d = x / (n1 * k0)
    lat = phi1 - (n1 * t / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                  + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / c
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    return math.degrees(lat), math.degrees(lon0 + lon)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def tile_center_latlon(tif_bytes: bytes):
    """Center of a GeoTIFF tile in degrees, or None if it has no UTM georeference."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(tif_bytes)) as t:
        page = t.pages[0]
        tags = {tg.name: tg.value for tg in page.tags.values()}
        h, w = page.shape[:2]
    try:
        sx, sy = tags["ModelPixelScaleTag"][:2]
        tx, ty = tags["ModelTiepointTag"][3:5]
        keys = tags["GeoKeyDirectoryTag"]
    except KeyError:
        return None
    epsg = None
    for i in range(4, len(keys), 4):
        if keys[i] == 3072:  # ProjectedCSTypeGeoKey
            epsg = keys[i + 3]
    if not epsg or not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760):
        return None
    zone, north = (epsg - 32600, True) if epsg < 32700 else (epsg - 32700, False)
    return utm_to_latlon(tx + sx * w / 2, ty - sy * h / 2, zone, north)


# ----------------------------------------------------------------------------- data

def _event_of(name: str) -> str:
    return Path(name).name.rsplit("_", 3)[0]


def _scan_labels(names: list[str], threads: int = 8) -> list[tuple]:
    """(name, building fraction, damaged share of building pixels, tile center) for label tiles,
    read in parallel straight out of BRIGHT's target.zip."""
    import tifffile
    from remotezip import RemoteZip

    def work(chunk):
        out = []
        with RemoteZip(f"{BRIGHT_URL}/target.zip") as z:
            for n in chunk:
                raw = z.read(n)
                with tifffile.TiffFile(io.BytesIO(raw)) as t:
                    a = t.pages[0].asarray()
                b = int((a > 0).sum())
                out.append((n, b / a.size, int((a >= 2).sum()) / max(b, 1), tile_center_latlon(raw)))
        return out

    chunks = [names[i::threads] for i in range(threads)]
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(work, [c for c in chunks if c]))
    return [r for part in parts for r in part]


def prepare_bright(out_dir: Path, per_event: int = 6, events=None, threads: int = 8) -> list[dict]:
    """Pre-event optical tiles (all buildings intact), preferring areas that the disaster later
    damaged most, as in the image pairs of Chen et al. (2026). Turkey tiles are grouped by the
    nearest town in TURKEY_PLACES (within 25 km) and `per_event` tiles are kept per town.
    Only the label tiles (about 11 kB each) and the chosen image tiles are downloaded."""
    import tifffile
    from remotezip import RemoteZip

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = events or list(BRIGHT_EVENTS)
    rows = []
    with RemoteZip(f"{BRIGHT_URL}/target.zip") as tz, RemoteZip(f"{BRIGHT_URL}/pre-event.zip") as pz:
        tnames = [n for n in tz.namelist() if n.endswith(".tif")]
        pnames = {Path(n).name.replace("_pre_disaster.tif", ""): n for n in pz.namelist() if n.endswith(".tif")}
        for ev in events:
            lab = [n for n in tnames if _event_of(n) == ev]
            if not lab:
                print(f"BRIGHT: no tiles for {ev}")
                continue
            groups: dict[str, list] = {}
            for n, b_frac, share, ll in _scan_labels(lab, threads):
                if b_frac < 0.02:
                    continue
                place = BRIGHT_EVENTS[ev][0]
                if ev == "turkey-earthquake":
                    if ll is None:
                        continue
                    d, place = min((haversine_km(ll[0], ll[1], la, lo), p) for p, la, lo in TURKEY_PLACES)
                    if d > 25:
                        continue
                groups.setdefault(place, []).append((share, n))
            for place, cand in groups.items():
                cand.sort(reverse=True)
                for share, n in cand[:per_event]:
                    key = Path(n).name.replace("_building_damage.tif", "")
                    if key not in pnames:
                        continue
                    with tifffile.TiffFile(io.BytesIO(pz.read(pnames[key]))) as t:
                        arr = t.pages[0].asarray()[..., :3]
                    fname = f"{key}_pre.png"
                    Image.fromarray(arr.astype(np.uint8)).save(out_dir / fname)
                    rows.append({"image": fname, "source": "bright", "event": ev, "kind": "intact", "place": place,
                                 "date": BRIGHT_EVENTS[ev][1], "tile": key, "later_damage_share": round(share, 4)})
            print(f"BRIGHT {ev}: " + ", ".join(f"{p}: {min(len(c), per_event)}" for p, c in groups.items()), flush=True)
    return rows


def _hf_list(repo: str, path: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{path}"
    names, nxt = [], url
    while nxt:
        r = requests.get(nxt, timeout=60)
        r.raise_for_status()
        names += [x["path"] for x in r.json()]
        link = r.headers.get("Link", "")
        nxt = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
    return names


def prepare_xbd(out_dir: Path, per_event: int = 6, events=None, splits=("train",), min_buildings: int = 20,
                min_damaged: int = 8) -> list[dict]:
    """xBD tile pairs: the post-disaster image (damaged) and the pre-disaster image (intact) of
    tiles with at least `min_damaged` buildings labelled major-damage or destroyed among at least
    `min_buildings`. 20 and 8 is the selection rule of Chen et al. (2026); the extended run uses
    10 and 3 on both splits of the mirror, so that all ten xBD disasters can contribute."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = events or ["palu-tsunami", "santa-rosa-wildfire", "hurricane-michael", "hurricane-harvey"]
    base = f"https://huggingface.co/datasets/{XBD_REPO}/resolve/main"
    labels = [n for split in splits for n in _hf_list(XBD_REPO, f"{split}/labels")
              if n.endswith("_post_disaster.json")]
    rows = []
    for ev in events:
        cand = [n for n in labels if Path(n).name.startswith(ev + "_")]

        def count(n):
            j = requests.get(f"{base}/{n}", timeout=60).json()
            sub = [f["properties"].get("subtype") for f in j["features"]["xy"]]
            return (n, len(sub), sum(s in ("major-damage", "destroyed") for s in sub),
                    sum(s == "minor-damage" for s in sub))

        with ThreadPoolExecutor(8) as ex:
            counts = list(ex.map(count, cand))
        ok = sorted([c for c in counts if c[1] >= min_buildings and c[2] >= min_damaged],
                    key=lambda c: -c[2])[:per_event]
        place, date = XBD_EVENTS[ev]
        for n, nb, nd, nm in ok:
            split = n.split("/")[0]
            tile = Path(n).name.replace("_post_disaster.json", "")
            for kind, suffix in (("damaged", "post"), ("intact", "pre")):
                src = f"{base}/{split}/images/{tile}_{suffix}_disaster.png"
                img = Image.open(io.BytesIO(requests.get(src, timeout=120).content)).convert("RGB")
                fname = f"{tile}_{suffix}.png" if split == "train" else f"{tile}_{split}_{suffix}.png"
                img.save(out_dir / fname)
                rows.append({"image": fname, "source": "xbd", "event": ev, "kind": kind, "place": place,
                             "date": date, "tile": tile, "n_buildings": nb, "n_damaged": nd, "n_minor": nm})
        print(f"xBD {ev}: {len(ok)} pairs", flush=True)
    return rows


def download_from_manifest(man: pd.DataFrame, out_dir: Path, threads: int = 8) -> None:
    """Fetch the tiles of an existing manifest (results/cue/manifest.csv) without scanning the labels
    again: BRIGHT pre-event tiles from pre-event.zip, xBD tiles by file name."""
    import tifffile
    from remotezip import RemoteZip

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = man[[not (out_dir / f).exists() for f in man["image"]]]
    br = todo[todo["source"] == "bright"]
    if len(br):
        with RemoteZip(f"{BRIGHT_URL}/pre-event.zip") as pz:
            pnames = {Path(n).name.replace("_pre_disaster.tif", ""): n for n in pz.namelist() if n.endswith(".tif")}
            for _, r in br.iterrows():
                with tifffile.TiffFile(io.BytesIO(pz.read(pnames[r["tile"]]))) as t:
                    arr = t.pages[0].asarray()[..., :3]
                Image.fromarray(arr.astype(np.uint8)).save(out_dir / r["image"])
    base = f"https://huggingface.co/datasets/{XBD_REPO}/resolve/main"

    def fetch(r):
        split = "test" if "_test_" in r["image"] else "train"
        suffix = "post" if r["image"].endswith("_post.png") else "pre"
        src = f"{base}/{split}/images/{r['tile']}_{suffix}_disaster.png"
        for attempt in range(5):
            resp = requests.get(src, timeout=120)
            if resp.status_code == 200:
                Image.open(io.BytesIO(resp.content)).convert("RGB").save(out_dir / r["image"])
                return
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"{src}: HTTP {resp.status_code}")

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(fetch, [r for _, r in todo[todo["source"] == "xbd"].iterrows()]))


# ----------------------------------------------------------------------------- prompts

def cue_text(place: str | None, date: str | None = None) -> str:
    if not place:
        return ""
    return f"This is a satellite image of {place}" + (f" ({date})" if date else "") + ". "


def conditions(row: dict) -> list[tuple[str, str]]:
    """(condition, cue sentence) for one image."""
    out = [("none", ""), ("place", cue_text(row["place"])), ("place_date", cue_text(row["place"], row["date"]))]
    own = row["place"]
    others = [(p, d) for p, d in OTHER_DISASTERS if p != own and not (own or "").startswith(p)]
    for k, (p, d) in enumerate(others[:4]):
        out.append((f"other{k}", cue_text(p, d)))
    for k, p in enumerate(CONTROL_PLACES):
        out.append((f"control{k}", cue_text(p)))
    return out


def prompt(cue: str, instruction: str) -> str:
    return cue + (EVIDENCE_ONLY if instruction == "evidence" else "") + QUESTION + ANSWER_FORMAT


# ----------------------------------------------------------------------------- run

def corrupt_tile(img: Image.Image, kind: str) -> Image.Image:
    """Changes a tile can carry before it reaches the analyst: blur, haze (thin cloud) and a dark scene."""
    from PIL import ImageFilter

    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=max(img.size) / 170))  # about 2 px after resizing to 336
    if kind == "haze":
        return Image.blend(img, Image.new("RGB", img.size, (235, 235, 235)), 0.6)
    if kind == "dark":
        return Image.eval(img, lambda v: int(v * 0.3))
    raise ValueError(kind)


@torch.no_grad()
def run(lm, manifest: pd.DataFrame, image_dir: Path, out_path: Path, cfg: dict, batch_size: int = 8,
        corruptions=()) -> pd.DataFrame:
    """Score every tile under every cue condition and both instructions. The prompt prefix (system
    text and image) is run once per image; the cue and question are scored on top of it. Each
    corruption in `corruptions` adds the changed tile under the cues in CORRUPTION_CONDS (plain
    question only, no VCD noise pass)."""
    from . import contrast
    from .imageops import stable_seed
    from .llava import cached_next_token_logprobs, image_prefix_cache, pixel_values, prompt_parts
    from .noise import add_diffusion_noise

    alpha, beta = float(cfg["vcd"]["alpha"]), float(cfg["vcd"]["beta"])
    mode = cfg["image_mode"]
    sets = lm.sets
    suffix_ids: dict[str, list[int]] = {}

    def margin(lp):
        return (torch.logsumexp(lp[:, sets.yes], -1) - torch.logsumexp(lp[:, sets.no], -1)).cpu().numpy()

    def score(px, texts_list):
        """Next-token log-probs of every prompt text on one image (px: 1 x 3 x H x W)."""
        kv = image_prefix_cache(lm, px)
        out = []
        for k in range(0, len(texts_list), batch_size):
            part = texts_list[k:k + batch_size]
            for t in part:
                if t not in suffix_ids:
                    suffix_ids[t] = prompt_parts(t, lm)[1]
            out.append(cached_next_token_logprobs(lm, kv, [0] * len(part), [suffix_ids[t] for t in part]))
        del kv
        return torch.cat(out, dim=0)

    jobs = []  # (row index, condition, instruction, prompt text)
    for i, row in manifest.iterrows():
        for cond, cue in conditions(row.to_dict()):
            for instr in ("plain", "evidence"):
                jobs.append((i, cond, instr, prompt(cue, instr)))
    none_text = {instr: prompt("", instr) for instr in ("plain", "evidence")}

    # uninformative references, one per distinct prompt
    grey = Image.new("RGB", (336, 336), (128, 128, 128))
    rng = np.random.default_rng(0)
    noise_img = Image.fromarray(rng.integers(0, 256, (336, 336, 3), dtype=np.uint8))
    ref_lp = {}
    texts = sorted({j[3] for j in jobs} | set(none_text.values()))
    for name, img in (("grey", grey), ("noise", noise_img)):
        lps = score(pixel_values([img], lm, mode), texts)
        for t, row_lp in zip(texts, lps):
            ref_lp[(name, t)] = row_lp.unsqueeze(0)

    by_image: dict = {}
    for j in jobs:
        by_image.setdefault(j[0], []).append(j)
    log_beta = math.log(beta)

    def records(i, part, lp, lpn, corruption):
        m_plain = margin(lp)
        g = torch.cat([ref_lp[("grey", j[3])] for j in part])
        nz = torch.cat([ref_lp[("noise", j[3])] for j in part])
        g0 = torch.cat([ref_lp[("grey", none_text[j[2]])] for j in part])
        n0 = torch.cat([ref_lp[("noise", none_text[j[2]])] for j in part])
        m_cfc_grey = m_plain - (margin(g) - margin(g0))
        m_cfc_noise = m_plain - (margin(nz) - margin(n0))
        m_vcd_grey = margin(contrast.vcd(lp, g, alpha, beta))
        m_vcd_alpha = {a: margin(contrast.vcd(lp, g, a, beta)) for a in VCD_ALPHAS}
        m_vcd = margin(contrast.vcd(lp, lpn, alpha, beta)) if lpn is not None else np.full(len(part), np.nan)
        m_noisy = margin(lpn) if lpn is not None else np.full(len(part), np.nan)
        m_grey, m_noise_ref = margin(g), margin(nz)
        # adaptive plausibility constraint of VCD: is 'yes' / 'no' within a factor beta of the top token?
        top_lp = lp.max(-1).values
        yes_ok = (lp[:, sets.yes].max(-1).values >= top_lp + log_beta).cpu().numpy()
        no_ok = (lp[:, sets.no].max(-1).values >= top_lp + log_beta).cpu().numpy()
        top = lp.argmax(-1).tolist()
        out = []
        for r, (_, cond, instr, _) in enumerate(part):
            out.append({"row": int(i), "image": manifest.loc[i, "image"], "event": manifest.loc[i, "event"],
                        "kind": manifest.loc[i, "kind"], "place": manifest.loc[i, "place"], "condition": cond,
                        "instruction": instr, "corruption": corruption,
                        "top": lm.tokenizer.convert_ids_to_tokens(int(top[r])),
                        "m_plain": float(m_plain[r]), "m_cfc_grey": float(m_cfc_grey[r]),
                        "m_cfc_noise": float(m_cfc_noise[r]), "m_vcd_grey": float(m_vcd_grey[r]),
                        "m_vcd": float(m_vcd[r]), "m_grey": float(m_grey[r]), "m_noise_ref": float(m_noise_ref[r]),
                        "m_noisy": float(m_noisy[r]), "yes_ok": bool(yes_ok[r]), "no_ok": bool(no_ok[r]),
                        **{f"m_vcd_grey_a{a:g}": float(v[r]) for a, v in m_vcd_alpha.items()}})
        return out

    recs = []
    for n_img, (i, part) in enumerate(by_image.items()):
        img = Image.open(Path(image_dir) / manifest.loc[i, "image"]).convert("RGB")
        p0 = pixel_values([img], lm, mode)
        gen = torch.Generator().manual_seed(stable_seed("cue-vcd", manifest.loc[i, "image"]))
        texts_b = [j[3] for j in part]
        lp = score(p0, texts_b)
        lpn = score(add_diffusion_noise(p0, 500, generator=gen), texts_b)
        recs += records(i, part, lp, lpn, "clean")
        if corruptions:
            sub = [j for j in part if j[2] == "plain" and j[1] in CORRUPTION_CONDS]
            for c in corruptions:
                lpc = score(pixel_values([corrupt_tile(img, c)], lm, mode), [j[3] for j in sub])
                recs += records(i, sub, lpc, None, c)
        if n_img % 20 == 0 or n_img == len(by_image) - 1:
            print(f"  cue: image {n_img + 1}/{len(by_image)}", flush=True)
    df = pd.DataFrame(recs)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


# ----------------------------------------------------------------------------- analysis

METHODS = {"plain": ("plain", "m_plain"), "evidence_only": ("evidence", "m_plain"),
           "cfc_grey": ("plain", "m_cfc_grey"), "cfc_noise": ("plain", "m_cfc_noise"),
           "vcd_grey": ("plain", "m_vcd_grey"), "vcd_noise500": ("plain", "m_vcd")}
# added by learned_calibration(): a threshold alone, and the calibration strength with a threshold
LEARNED = {"threshold": ("plain", "m_threshold"), "cal_learned": ("plain", "m_cal_learned")}
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def _best_threshold(m_int: np.ndarray, m_dam: np.ndarray, w_fa: float = 0.5) -> tuple[float, float]:
    """Threshold t on the margin (yes if m > t) with the lowest weighted error
    w_fa * false-alarm rate on intact tiles + (1 - w_fa) * miss rate on damaged tiles."""
    cand = np.unique(np.concatenate([m_int, m_dam]))
    cand = np.concatenate([[cand[0] - 1], (cand[:-1] + cand[1:]) / 2, [cand[-1] + 1]])
    si, sd = np.sort(m_int), np.sort(m_dam)
    fa = 1 - np.searchsorted(si, cand, side="right") / len(si)
    miss = np.searchsorted(sd, cand, side="right") / len(sd)
    err = w_fa * fa + (1 - w_fa) * miss
    k = int(np.argmin(err))
    return float(cand[k]), float(err[k])


def learned_calibration(df: pd.DataFrame, lambdas=LAMBDAS, w_fa: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leave one disaster out: on the clean plain-question records of all other disasters (every cue
    pooled), choose the calibration strength lam and the threshold t of  m - lam * d_grey > t,
    where d_grey is the shift the same cue causes on the grey image (m_plain - m_cfc_grey). The
    held-out disaster's records, corrupted tiles included, get m_cal_learned = m - lam d - t and
    m_threshold = m - t0 (lam = 0). Returns the records and the chosen parameters per disaster."""
    df = df.copy()
    df["d_grey"] = df["m_plain"] - df["m_cfc_grey"]
    clean = df["corruption"] == "clean" if "corruption" in df else pd.Series(True, index=df.index)
    base = df[(df["instruction"] == "plain") & clean]
    df["m_threshold"], df["m_cal_learned"] = np.nan, np.nan
    params = []
    plain = df["instruction"] == "plain"
    for ev in sorted(df["event"].unique()):
        tr = base[base["event"] != ev]
        it, dm = tr[tr["kind"] == "intact"], tr[tr["kind"] == "damaged"]
        best = None
        for lam in lambdas:
            t, err = _best_threshold((it["m_plain"] - lam * it["d_grey"]).to_numpy(),
                                     (dm["m_plain"] - lam * dm["d_grey"]).to_numpy(), w_fa)
            if lam == 0:
                t0 = t
            if best is None or err < best[2] - 1e-12:
                best = (lam, t, err)
        lam, t, _ = best
        sel = plain & (df["event"] == ev)
        df.loc[sel, "m_cal_learned"] = df.loc[sel, "m_plain"] - lam * df.loc[sel, "d_grey"] - t
        df.loc[sel, "m_threshold"] = df.loc[sel, "m_plain"] - t0
        params.append({"held_out": ev, "lambda": lam, "threshold": t, "threshold_only": t0})
    return df, pd.DataFrame(params)


def _cond_group(c: str) -> str:
    return "other" if c.startswith("other") else ("control" if c.startswith("control") else c)


def rates(df: pd.DataFrame) -> pd.DataFrame:
    """Share of damage reports per event, image kind, condition group and method; events weigh equally."""
    rows = []
    if "corruption" in df:
        df = df[df["corruption"] == "clean"]
    methods = {**METHODS, **{k: v for k, v in LEARNED.items() if v[1] in df}}
    for meth, (instr, col) in methods.items():
        sub = df[df["instruction"] == instr].copy()
        sub["yes"] = (sub[col] > 0).astype(float)
        sub["cond"] = sub["condition"].map(_cond_group)
        per_img = sub.groupby(["event", "kind", "cond", "image"])["yes"].mean().reset_index()
        per_ev = per_img.groupby(["event", "kind", "cond"])["yes"].mean().reset_index()
        per_ev["method"] = meth
        rows.append(per_ev)
    return pd.concat(rows, ignore_index=True)


def cue_effects(per_ev: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Cue effect (rate with cue minus rate without), mean over events with a bootstrap over events."""
    rng = np.random.default_rng(seed)
    out = []
    for (meth, kind), sub in per_ev.groupby(["method", "kind"]):
        piv = sub.pivot_table(index="event", columns="cond", values="yes")
        for cond in [c for c in piv.columns if c != "none"]:
            d = (piv[cond] - piv["none"]).dropna().to_numpy()
            if not len(d):
                continue
            boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
            out.append({"method": meth, "kind": kind, "cond": cond, "n_events": len(d),
                        "rate_none": float(piv["none"].mean()), "rate_cue": float(piv[cond].mean()),
                        "effect_pp": float(100 * d.mean()), "lo_pp": float(100 * np.percentile(boot, 2.5)),
                        "hi_pp": float(100 * np.percentile(boot, 97.5))})
    return pd.DataFrame(out)
