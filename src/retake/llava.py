"""LLaVA-1.5 (Hugging Face port): loading, prompts and batched next-token scoring.

The prompt template and the tokenization follow my Project 1 code
(github.com/mirhanayd/yzm5110-vcd-pope, src/vcdpope/model.py), which mirrors the official
LLaVA/VCD POPE evaluation script. New here: batching with left padding, scoring only the
next token (logits_to_keep=1), LLaVA's pad-to-square image setting, and a prompt-prefix
cache. Every prompt starts with the same system text, "USER: " and the 576 image tokens, and
only the question after the image differs. The prefix is run once per image and its keys and
values are reused for every question about that image (cached_next_token_logprobs); the
result is the same as running the whole prompt (tests/test_pipeline.py).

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


def prompt_parts(question: str, lm: LM) -> tuple[list[int], list[int]]:
    """Token ids of a prompt, split after its last image token: (shared prefix, question part)."""
    ids = encode(build_prompt(question), lm)
    last = max(i for i, t in enumerate(ids) if t == lm.image_token_id)
    return ids[: last + 1], ids[last + 1:]


@torch.no_grad()
def image_prefix_cache(lm: LM, pixels: torch.Tensor) -> tuple:
    """Run the shared prompt prefix (system text, "USER: " and the image tokens) once per image.
    Returns the key/value cache as a tuple of (keys, values) per layer, batch = images."""
    prefix, _ = prompt_parts("x", lm)
    input_ids = torch.tensor([prefix] * pixels.shape[0], dtype=torch.long, device=lm.device)
    out = lm.model(input_ids=input_ids, pixel_values=pixels.to(lm.device, lm.dtype),
                   attention_mask=torch.ones_like(input_ids), use_cache=True, logits_to_keep=1)
    pkv = out.past_key_values
    return tuple(pkv.to_legacy_cache()) if hasattr(pkv, "to_legacy_cache") else tuple(pkv)


@torch.no_grad()
def cached_next_token_logprobs(lm: LM, cache: tuple, rows, suffixes: list[list[int]]) -> torch.Tensor:
    """Next-token log-probabilities, (B, 32000) float32, for prompts whose prefix is already in
    `cache`. rows[i] is the image (cache row) of prompt i and suffixes[i] its token ids after the
    image tokens. Suffixes are right-padded and each row is read at its own last real token."""
    from transformers import DynamicCache

    B = len(suffixes)
    Lp = cache[0][0].shape[2]
    Ls = max(len(t) for t in suffixes)
    input_ids = torch.full((B, Ls), lm.pad_id, dtype=torch.long)
    smask = torch.zeros((B, Ls), dtype=torch.long)
    for i, t in enumerate(suffixes):
        input_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        smask[i, : len(t)] = 1
    attn = torch.cat([torch.ones((B, Lp), dtype=torch.long), smask], dim=1)
    idx = torch.as_tensor(list(rows), dtype=torch.long, device=cache[0][0].device)
    past = DynamicCache.from_legacy_cache(tuple((k.index_select(0, idx), v.index_select(0, idx)) for k, v in cache))
    position_ids = torch.arange(Lp, Lp + Ls, dtype=torch.long).unsqueeze(0).expand(B, -1)
    out = lm.model(input_ids=input_ids.to(lm.device), attention_mask=attn.to(lm.device),
                   position_ids=position_ids.to(lm.device), past_key_values=past, use_cache=True)
    last = (smask.sum(dim=1) - 1).to(out.logits.device)
    logits = out.logits[torch.arange(B, device=out.logits.device), last, :REAL_VOCAB].float()
    return torch.log_softmax(logits, dim=-1)
