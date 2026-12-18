"""First-token contrastive decoding rules, applied to full-vocabulary log-probabilities.

Notation of Zhang et al. (2026, "Lost in Contrast"), all at the first answer token:
  c = log p(. | image, base prompt)          the clean pass
  r = log p(. | reference image, base prompt) noisy image (VCD) or black image
  g = log p(. | image, guided prompt)         base prompt + abstention clause
  h = log p(. | reference image, guided prompt)

  VCD (Leng et al., 2024):  s = (1 + a) c - a r,   candidates {v : c(v) >= max c + log b}
  guided VCD:               s = (1 + a) g - a h,   candidates from g
  IP-VCD (Zhang et al.):    s = g + a (c - r),     candidates from g

Log-probabilities differ from logits by a per-row constant, so the argmax is the same.
"""
from __future__ import annotations

import math

import torch

NEG = -1e4
CLIP = 30.0


def apc_mask(lp: torch.Tensor, beta: float) -> torch.Tensor:
    """Adaptive plausibility constraint: tokens within a factor beta of the most likely one."""
    return lp >= lp.max(dim=-1, keepdim=True).values + math.log(beta)


def vcd(c: torch.Tensor, r: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    s = (1 + alpha) * c - alpha * r
    return s.masked_fill(~apc_mask(c, beta), NEG)


def guided_vcd(g: torch.Tensor, h: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    s = (1 + alpha) * g - alpha * h
    return s.masked_fill(~apc_mask(g, beta), NEG)


def ip_vcd(g: torch.Tensor, c: torch.Tensor, r: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    s = g + alpha * (c - r)
    return s.masked_fill(~apc_mask(g, beta), NEG)


def _lse(s: torch.Tensor, ids: list[int]) -> torch.Tensor:
    if not ids:
        return torch.full(s.shape[:-1], NEG, device=s.device)
    return torch.logsumexp(s[..., ids], dim=-1)


def summarize(s: torch.Tensor, sets, allow_abstain: bool) -> list[dict]:
    """Per row: the decided answer and the yes-minus-no margin of the score.

    ans: 'yes' / 'no' from the argmax token's set; 'abstain' if the argmax is an abstention
    token, or any other token when abstention is allowed; otherwise (base prompt) any other
    token counts as 'no', the POPE convention."""
    top = s.argmax(dim=-1)
    ly, ln, la = _lse(s, sets.yes), _lse(s, sets.no), _lse(s, sets.abstain)
    margin = (ly - ln).clamp(-CLIP, CLIP)
    abst = (la - torch.maximum(ly, ln)).clamp(-CLIP, CLIP)
    yes, no, ab = set(sets.yes), set(sets.no), set(sets.abstain)
    rows = []
    for i, t in enumerate(top.tolist()):
        if t in yes:
            ans = "yes"
        elif t in no:
            ans = "no"
        elif t in ab or allow_abstain:
            ans = "abstain"
        else:
            ans = "no"
        rows.append({"ans": ans, "m": round(float(margin[i]), 4), "a": round(float(abst[i]), 4), "top": int(t)})
    return rows


def pass_stats(lp: torch.Tensor, sets) -> list[list[float]]:
    """Compact record of one pass: [lse yes, lse no, lse abstain, max log-prob, argmax id]."""
    ly, ln, la = _lse(lp, sets.yes), _lse(lp, sets.no), _lse(lp, sets.abstain)
    mx, top = lp.max(dim=-1)
    return [[round(float(ly[i]), 4), round(float(ln[i]), 4), round(float(la[i]), 4), round(float(mx[i]), 4),
             int(top[i])] for i in range(lp.shape[0])]
