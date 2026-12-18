"""Shared fixtures: a tiny random LLaVA with the real LLaVA-1.5 tokenizer, and synthetic VizWiz data."""
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from retake.config import load_config

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json")


def _tokenizer_dir(tmp_root: Path):
    local = os.environ.get("LLAVA_TOKENIZER_DIR")
    if local and Path(local, "tokenizer.json").exists():
        return Path(local)
    try:
        from huggingface_hub import hf_hub_download

        for f in TOKENIZER_FILES:
            hf_hub_download("llava-hf/llava-1.5-7b-hf", f, local_dir=tmp_root)
        return tmp_root
    except Exception:
        return None


@pytest.fixture(scope="session")
def tiny_lm(tmp_path_factory):
    from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig, LlamaConfig, LlavaConfig,
                              LlavaForConditionalGeneration)

    from retake.llava import LM

    tdir = _tokenizer_dir(tmp_path_factory.mktemp("tok"))
    if tdir is None:
        pytest.skip("LLaVA-1.5 tokenizer not available (set LLAVA_TOKENIZER_DIR or allow Hugging Face)")
    tok = AutoTokenizer.from_pretrained(str(tdir), use_fast=True)
    pp = json.loads(Path(tdir, "preprocessor_config.json").read_text())
    proc = CLIPImageProcessor(**{k: v for k, v in pp.items() if k not in ("image_processor_type", "processor_class")})
    vc = CLIPVisionConfig(image_size=336, patch_size=14, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, projection_dim=32)
    tc = LlamaConfig(vocab_size=32064, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                     num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048, pad_token_id=32001)
    cfg = LlavaConfig(vision_config=vc, text_config=tc, image_token_index=32000, vision_feature_layer=-2,
                      vision_feature_select_strategy="default", projector_hidden_act="gelu", pad_token_id=32001)
    torch.manual_seed(0)
    model = LlavaForConditionalGeneration(cfg).eval()
    return LM.from_parts(model, tok, proc, device="cpu", dtype=torch.float32)


@pytest.fixture()
def cfg(tmp_path):
    c = load_config("configs/default.yaml", [f"data_dir={tmp_path / 'data'}", f"work_dir={tmp_path / 'results'}",
                                             "batch_size=3", "bootstrap.n=50", "decision.cv_folds=2",
                                             "quality.folds=2"])
    return c


CATS = ["bottle", "cup", "apple", "keyboard", "monitor", "cash", "remote", "book"]


def synthetic_fewshot(n_images: int = 30, seed: int = 0) -> dict:
    rng = random.Random(seed)
    images, anns = [], []
    aid = 0
    for i in range(n_images):
        split = "train" if i % 4 else "val"
        w, h = 96 + 8 * (i % 3), 72
        images.append({"id": i + 1, "file_name": f"VizWiz_{split}_{i:08d}.jpg", "width": w, "height": h})
        for c in rng.sample(range(1, len(CATS) + 1), rng.randint(1, 3)):
            for _ in range(rng.randint(1, 2)):
                x, y = rng.randint(0, w // 2), rng.randint(0, h // 2)
                bw, bh = rng.randint(4, w // 3), rng.randint(4, h // 3)
                aid += 1
                anns.append({"id": aid, "image_id": i + 1, "category_id": c, "bbox": [x, y, bw, bh],
                             "area": bw * bh * 0.8, "iscrowd": 0, "text": rng.random() < 0.3})
    cats = [{"id": k + 1, "name": n, "fold": k % 4} for k, n in enumerate(CATS)]
    return {"images": images, "annotations": anns, "categories": cats}


def write_images(ann: dict, image_dir: Path, seed: int = 0):
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for im in ann["images"]:
        a = rng.integers(0, 256, (im["height"], im["width"], 3), dtype=np.uint8)
        Image.fromarray(a).save(image_dir / im["file_name"])


def synthetic_quality(files, seed: int = 0) -> dict:
    rng = random.Random(seed)
    out = {}
    for f in files:
        flaws = {k: rng.randint(0, 5) for k in ("BLR", "BRT", "DRK", "FRM", "OBS", "ROT", "OTH")}
        flaws["NON"] = rng.randint(0, 5)
        out[f] = {"flaws": flaws, "unrecognizable": rng.randint(0, 2)}
    return out
