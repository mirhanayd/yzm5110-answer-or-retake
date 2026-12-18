"""CLIP embeddings: input of the image-quality estimator and of the image-only baseline.

CLIP ViT-L/14-336 is the same architecture as LLaVA-1.5's vision encoder. Images are padded
to a square first, as for LLaVA, so that framing flaws stay visible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .imageops import load_image, pad_to_square

TEMPLATES = (
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a close-up photo of a {}.",
    "a photo of the {}, taken with a phone.",
)
CLIP_MEAN_RGB = (122, 116, 104)


def load_clip(clip_id: str = "openai/clip-vit-large-patch14-336", device=None, dtype: str = "float16"):
    from transformers import CLIPModel, CLIPProcessor

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tdtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    if dev.type == "cpu":
        tdtype = torch.float32
    model = CLIPModel.from_pretrained(clip_id, torch_dtype=tdtype).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(clip_id)
    return model, proc, dev, tdtype


def _normalize(x: torch.Tensor) -> np.ndarray:
    x = x.float()
    return (x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)).cpu().numpy().astype(np.float32)


@torch.no_grad()
def image_embeddings(clip, images: list[Image.Image], batch: int = 32, pad: bool = True) -> np.ndarray:
    model, proc, dev, dtype = clip
    out = []
    for i in range(0, len(images), batch):
        ims = images[i:i + batch]
        if pad:
            ims = [pad_to_square(im, CLIP_MEAN_RGB) for im in ims]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev, dtype)
        out.append(_normalize(model.get_image_features(pixel_values=px)))
    return np.concatenate(out, axis=0) if out else np.zeros((0, model.config.projection_dim), np.float32)


@torch.no_grad()
def text_embeddings(clip, names: list[str], templates=TEMPLATES) -> np.ndarray:
    model, proc, dev, _ = clip
    embs = []
    for name in names:
        tok = proc(text=[t.format(name) for t in templates], return_tensors="pt", padding=True).to(dev)
        e = model.get_text_features(**tok).float()
        e = e / e.norm(dim=-1, keepdim=True)
        e = e.mean(dim=0, keepdim=True)
        embs.append(_normalize(e))
    return np.concatenate(embs, axis=0)


def embed_files(clip, files: list[str], image_dir: Path, out_path: Path, sizes: dict | None = None,
                batch: int = 32) -> dict[str, np.ndarray]:
    """Embed image files, reusing embeddings already saved in `out_path` (.npz)."""
    out_path = Path(out_path)
    have: dict[str, np.ndarray] = {}
    if out_path.exists():
        z = np.load(out_path, allow_pickle=False)
        have = dict(zip(z["files"].tolist(), z["emb"]))
    todo = [f for f in files if f not in have and (Path(image_dir) / f).exists()]
    print(f"CLIP: {len(have)} cached, {len(todo)} to embed", flush=True)
    for i in range(0, len(todo), 512):
        part = todo[i:i + 512]
        ims = [load_image(Path(image_dir) / f, (sizes or {}).get(f)) for f in part]
        emb = image_embeddings(clip, ims, batch=batch)
        have.update(zip(part, emb))
        files_arr = np.array(sorted(have))
        np.savez(out_path, files=files_arr, emb=np.stack([have[f] for f in files_arr]))
        print(f"  {min(i + 512, len(todo))}/{len(todo)}", flush=True)
    return have


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return dict(zip(z["files"].tolist(), z["emb"]))
