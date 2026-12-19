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
}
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


def prepare_xbd(out_dir: Path, per_event: int = 6, events=None, split: str = "train") -> list[dict]:
    """xBD tile pairs: the post-disaster image (damaged) and the pre-disaster image (intact) of
    tiles with at least 8 buildings labelled major-damage or destroyed among at least 20,
    the selection rule of Chen et al. (2026)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = events or ["palu-tsunami", "santa-rosa-wildfire", "hurricane-michael", "hurricane-harvey"]
    base = f"https://huggingface.co/datasets/{XBD_REPO}/resolve/main"
    labels = [n for n in _hf_list(XBD_REPO, f"{split}/labels") if n.endswith("_post_disaster.json")]
    rows = []
    for ev in events:
        cand = [n for n in labels if Path(n).name.startswith(ev + "_")]

        def count(n):
            j = requests.get(f"{base}/{n}", timeout=60).json()
            sub = [f["properties"].get("subtype") for f in j["features"]["xy"]]
            return n, len(sub), sum(s in ("major-damage", "destroyed") for s in sub)

        with ThreadPoolExecutor(8) as ex:
            counts = list(ex.map(count, cand))
        ok = sorted([c for c in counts if c[1] >= 20 and c[2] >= 8], key=lambda c: -c[2])[:per_event]
        place, date = XBD_EVENTS[ev]
        for n, nb, nd in ok:
            tile = Path(n).name.replace("_post_disaster.json", "")
            for kind, suffix in (("damaged", "post"), ("intact", "pre")):
                src = f"{base}/{split}/images/{tile}_{suffix}_disaster.png"
                img = Image.open(io.BytesIO(requests.get(src, timeout=120).content)).convert("RGB")
                fname = f"{tile}_{suffix}.png"
                img.save(out_dir / fname)
                rows.append({"image": fname, "source": "xbd", "event": ev, "kind": kind, "place": place,
                             "date": date, "tile": tile, "n_buildings": nb, "n_damaged": nd})
        print(f"xBD {ev}: {len(ok)} pairs", flush=True)
    return rows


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

@torch.no_grad()
def run(lm, manifest: pd.DataFrame, image_dir: Path, out_path: Path, cfg: dict, batch_size: int = 8) -> pd.DataFrame:
    """Score every tile under every cue condition and both instructions. The prompt prefix (system
    text and image) is run once per image; the cue and question are scored on top of it."""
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
    recs = []
    for n_img, (i, part) in enumerate(by_image.items()):
        img = Image.open(Path(image_dir) / manifest.loc[i, "image"]).convert("RGB")
        p0 = pixel_values([img], lm, mode)
        gen = torch.Generator().manual_seed(stable_seed("cue-vcd", manifest.loc[i, "image"]))
        texts_b = [j[3] for j in part]
        lp = score(p0, texts_b)
        lpn = score(add_diffusion_noise(p0, 500, generator=gen), texts_b)
        m_plain = margin(lp)
        g = torch.cat([ref_lp[("grey", j[3])] for j in part])
        nz = torch.cat([ref_lp[("noise", j[3])] for j in part])
        g0 = torch.cat([ref_lp[("grey", none_text[j[2]])] for j in part])
        n0 = torch.cat([ref_lp[("noise", none_text[j[2]])] for j in part])
        m_cfc_grey = m_plain - (margin(g) - margin(g0))
        m_cfc_noise = m_plain - (margin(nz) - margin(n0))
        m_vcd_grey = margin(contrast.vcd(lp, g, alpha, beta))
        m_vcd = margin(contrast.vcd(lp, lpn, alpha, beta))
        top = lp.argmax(-1).tolist()
        for r, (_, cond, instr, _) in enumerate(part):
            recs.append({"row": int(i), "image": manifest.loc[i, "image"], "event": manifest.loc[i, "event"],
                         "kind": manifest.loc[i, "kind"], "place": manifest.loc[i, "place"], "condition": cond,
                         "instruction": instr, "top": lm.tokenizer.convert_ids_to_tokens(int(top[r])),
                         "m_plain": float(m_plain[r]), "m_cfc_grey": float(m_cfc_grey[r]),
                         "m_cfc_noise": float(m_cfc_noise[r]), "m_vcd_grey": float(m_vcd_grey[r]),
                         "m_vcd": float(m_vcd[r])})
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


def _cond_group(c: str) -> str:
    return "other" if c.startswith("other") else ("control" if c.startswith("control") else c)


def rates(df: pd.DataFrame) -> pd.DataFrame:
    """Share of damage reports per event, image kind, condition group and method; events weigh equally."""
    rows = []
    for meth, (instr, col) in METHODS.items():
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
