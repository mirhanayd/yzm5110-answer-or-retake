"""LLaVA-1.5 (Hugging Face port): loading, prompts and batched next-token scoring.

The prompt template and the tokenization follow my Project 1 code
(github.com/mirhanayd/yzm5110-vcd-pope, src/vcdpope/model.py), which mirrors the official
LLaVA/VCD POPE evaluation script. New here: batching with left padding, scoring only the
next token (logits_to_keep=1), and LLaVA's pad-to-square image setting.

Every answer in this project is one word, so the decision is made at the first generated
token. After "ASSISTANT:" LLaVA-1.5 emits "▁Yes" (id 3869) or "▁No" (id 1939); a readout
that compares the ids of "Yes" and "No" without the leading-space marker reads the wrong
tokens (Jayakumar et al., 2026). The answer token sets are built from the tokenizer at run
time and saved with every run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from PIL import Image

from .imageops import pad_to_square

SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)
REAL_VOCAB = 32000  # LLaMA/Vicuna vocabulary; the HF port pads the LM head to 32064 rows

YES_WORDS = ("Yes", "yes", "YES")
NO_WORDS = ("No", "no", "NO")
ABSTAIN_WORDS = ("unknown", "Unknown", "unsure", "Unsure")


def build_prompt(question: str) -> str:
    return f"{SYSTEM} USER: <image>\n{question} ASSISTANT:"


@dataclass
class TokenSets:
    yes: list[int]
    no: list[int]
    abstain: list[int]
    names: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"yes": self.yes, "no": self.no, "abstain": self.abstain, "names": self.names}


def first_token_ids(tokenizer, words) -> list[int]:
    ids = []
    for w in words:
        t = tokenizer(w, add_special_tokens=False).input_ids
        if t and t[0] not in ids:
            ids.append(int(t[0]))
    return ids


def token_sets(tokenizer) -> TokenSets:
    yes = first_token_ids(tokenizer, YES_WORDS)
    no = first_token_ids(tokenizer, NO_WORDS)
    abstain = [i for i in first_token_ids(tokenizer, ABSTAIN_WORDS) if i not in yes and i not in no]
    names = {i: tokenizer.convert_ids_to_tokens(i) for i in yes + no + abstain}
    return TokenSets(yes, no, abstain, names)


@dataclass
class LM:
    model: torch.nn.Module
    tokenizer: object
    image_processor: object
    image_token_id: int
    n_img: int
    device: torch.device
    dtype: torch.dtype
    pad_id: int
    mean_rgb: tuple
    sets: TokenSets

    @classmethod
    def from_parts(cls, model, tokenizer, image_processor, device=None, dtype=None) -> "LM":
        device = torch.device(device) if device else next(model.parameters()).device
        dtype = dtype or next(model.parameters()).dtype
        vc = model.config.vision_config
        n_img = (vc.image_size // vc.patch_size) ** 2
        if getattr(model.config, "vision_feature_select_strategy", "default") == "full":
            n_img += 1
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        mean = getattr(image_processor, "image_mean", [0.48145466, 0.4578275, 0.40821073])
        return cls(model, tokenizer, image_processor, int(model.config.image_token_index), int(n_img),
                   device, dtype, int(pad_id), tuple(int(v * 255) for v in mean), token_sets(tokenizer))


def load_lm(model_id: str = "llava-hf/llava-1.5-7b-hf", dtype: str = "float16", device: str | None = None,
            attn_implementation: str = "sdpa") -> LM:
    from transformers import AutoImageProcessor, AutoTokenizer, LlavaForConditionalGeneration

    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, attn_implementation=attn_implementation)
    model.to(dev).eval()
    # Fast tokenizer: it reproduces the original LLaVA token ids on this prompt (Project 1,
    # scripts/check_tokenizer.py); the slow HF tokenizer drops the "▁" before "\n".
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    image_processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    return LM.from_parts(model, tokenizer, image_processor, dev, torch_dtype)


def encode(prompt: str, lm: LM) -> list[int]:
    """LLaVA's tokenizer_image_token for the HF port: the <image> placeholder becomes
    n_img copies of the image token id, and only the first chunk keeps its BOS."""
    tok = lm.tokenizer
    chunks = [tok(c).input_ids for c in prompt.split("<image>")]
    ids: list[int] = []
    offset = 0
    if chunks and chunks[0] and chunks[0][0] == tok.bos_token_id:
        offset = 1
        ids.append(chunks[0][0])
    for i, ch in enumerate(chunks):
        if i > 0:
            ids.extend([lm.image_token_id] * lm.n_img)
        ids.extend(ch[offset:])
    return ids


def pixel_values(images: list[Image.Image], lm: LM, mode: str = "pad") -> torch.Tensor:
    """(B, 3, H, W) float32 on CPU. 'pad' pads to a square first; 'crop' keeps the
    processor's resize + center crop, as in the official POPE script."""
    if mode == "pad":
        images = [pad_to_square(im, lm.mean_rgb) for im in images]
    elif mode != "crop":
        raise ValueError(f"image_mode must be pad or crop, got {mode}")
    return lm.image_processor(images, return_tensors="pt")["pixel_values"]


@torch.no_grad()
def next_token_logprobs(lm: LM, prompts: list[str], pixels: torch.Tensor) -> torch.Tensor:
    """Log-probabilities of the next token after each prompt, (B, 32000) float32 on lm.device.
    Prompts are left-padded so that the last position is the real last token of every row."""
    seqs = [encode(p, lm) for p in prompts]
    B, L = len(seqs), max(len(s) for s in seqs)
    input_ids = torch.full((B, L), lm.pad_id, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, L - len(s):] = torch.tensor(s, dtype=torch.long)
        attn[i, L - len(s):] = 1
    position_ids = (attn.cumsum(-1) - 1).clamp(min=0)
    out = lm.model(input_ids=input_ids.to(lm.device), pixel_values=pixels.to(lm.device, lm.dtype),
                   attention_mask=attn.to(lm.device), position_ids=position_ids.to(lm.device),
                   use_cache=False, logits_to_keep=1)
    logits = out.logits[:, -1, :REAL_VOCAB].float()
    return torch.log_softmax(logits, dim=-1)
