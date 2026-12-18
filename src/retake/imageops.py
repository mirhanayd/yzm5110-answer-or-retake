"""Image loading, LLaVA padding, perturbation probes and test-time corruptions."""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def stable_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def load_image(path, expected_size=None) -> Image.Image:
    """Open as RGB. Apply the EXIF rotation unless the raw size already matches the
    annotation size (the FewShot boxes refer to the image as the annotators saw it)."""
    img = Image.open(path)
    if expected_size and all(expected_size):
        exp = (int(expected_size[0]), int(expected_size[1]))
        if img.size != exp:
            t = ImageOps.exif_transpose(img)
            if t.size == exp:
                img = t
    else:
        img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def pad_to_square(img: Image.Image, fill=(122, 116, 104)) -> Image.Image:
    """LLaVA-1.5's expand2square: pad the short side with the CLIP mean color."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    out = Image.new("RGB", (side, side), tuple(int(v) for v in fill))
    out.paste(img, ((side - w) // 2, (side - h) // 2))
    return out


# ----------------------------------------------------------------------------- probes

def blank(img: Image.Image, value: int = 0) -> Image.Image:
    return Image.new("RGB", img.size, (value, value, value))


def blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def brightness(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(float(factor))


def overexpose(img: Image.Image, amount: float) -> Image.Image:
    """Wash the photo out toward white: x -> 1 - (1 - x)(1 - amount)."""
    a = np.asarray(img).astype(np.float32) / 255.0
    out = 1.0 - (1.0 - a) * (1.0 - float(amount))
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8))


def center_crop(img: Image.Image, frac: float) -> Image.Image:
    w, h = img.size
    cw, ch = max(1, int(w * frac)), max(1, int(h * frac))
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def pixel_noise(img: Image.Image, sigma: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    a = np.asarray(img).astype(np.float32)
    a = a + rng.normal(0.0, float(sigma), size=a.shape).astype(np.float32)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def rotate(img: Image.Image, degrees: int) -> Image.Image:
    return img.rotate(degrees, expand=True)


# ----------------------------------------------------------------------------- box edits

def occlude(img: Image.Image, box, value: int = 128, margin: float = 0.05) -> Image.Image:
    """Cover the box (plus a small margin) with a flat grey patch."""
    w, h = img.size
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
    x1, y1 = min(w, int(np.ceil(x1 + mx))), min(h, int(np.ceil(y1 + my)))
    out = img.copy()
    out.paste(Image.new("RGB", (max(1, x1 - x0), max(1, y1 - y0)), (value,) * 3), (x0, y0))
    return out


def frame_out(img: Image.Image, box, min_frac: float = 0.25):
    """Largest axis-aligned crop that leaves out the whole box, as when the object is out of frame.
    Returns None if no such crop keeps at least `min_frac` of the image area."""
    w, h = img.size
    x0, y0, x1, y1 = [float(v) for v in box]
    cands = [
        (0, 0, int(np.floor(x0)), h),           # left strip
        (int(np.ceil(x1)), 0, w, h),            # right strip
        (0, 0, w, int(np.floor(y0))),           # top strip
        (0, int(np.ceil(y1)), w, h),            # bottom strip
    ]
    cands = [c for c in cands if c[2] - c[0] > 0 and c[3] - c[1] > 0]
    if not cands:
        return None
    best = max(cands, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
    if (best[2] - best[0]) * (best[3] - best[1]) < min_frac * w * h:
        return None
    return img.crop(best)


# ----------------------------------------------------------------------------- registry

def probe_variant(img: Image.Image, name: str, cfg: dict, seed_key) -> Image.Image:
    p = cfg["probes"]
    if name == "orig":
        return img
    if name == "black":
        return blank(img, 0)
    if name == "grey":
        return blank(img, 128)
    if name == "blur":
        return blur(img, p["blur_sigma"])
    if name == "crop":
        return center_crop(img, p["crop_frac"])
    if name == "bright":
        return brightness(img, p["brightness"])
    if name == "pixnoise":
        return pixel_noise(img, p["noise_sigma"], stable_seed("pixnoise", seed_key))
    raise ValueError(f"unknown image variant {name}")


def corrupt(img: Image.Image, spec: str, box=None):
    """Test-time corruption by spec string, e.g. 'blur:8', 'dark:0.1', 'bright:0.85', 'rot:90',
    'occlude', 'frameout', 'black'. Returns None when the corruption cannot be applied."""
    kind, _, arg = spec.partition(":")
    if kind == "clean":
        return img
    if kind == "blur":
        return blur(img, float(arg) * max(img.size) / 500.0)  # sigma given per 500 px of the long side
    if kind == "dark":
        return brightness(img, float(arg))
    if kind == "bright":
        return overexpose(img, float(arg))
    if kind == "rot":
        return rotate(img, int(arg))
    if kind == "black":
        return blank(img, 0)
    if kind == "occlude":
        return None if box is None else occlude(img, box)
    if kind == "frameout":
        return None if box is None else frame_out(img, box)
    raise ValueError(f"unknown corruption {spec}")
