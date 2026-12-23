from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys

_COMMON = str(Path(__file__).resolve().parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from ftz_rule import ftz

import torch
DTYPE = torch.float16
TINY = torch.finfo(DTYPE).tiny


@dataclass
class ExpPostSoftmax:
    probs: torch.Tensor
    exp: torch.Tensor
    zeros_before_ftz: torch.Tensor
    stage1_flushed: torch.Tensor
    stage1_removed_exp: torch.Tensor
    zeros_after_division: torch.Tensor
    stage2_flushed: torch.Tensor
    stage2_removed_mass: torch.Tensor
    exp_sum: torch.Tensor
    sum_overflow: torch.Tensor

def exp_and_post_ftz_softmax(logits: torch.Tensor, *, temperature: float = 1.0,
                             apply_ftz: bool = True) -> ExpPostSoftmax:
    if logits.ndim != 2 or logits.shape[-1] == 0:
        raise ValueError("logits의 shape은 [batch, vocab]이어야 합니다.")
    if temperature <= 0:
        raise ValueError("temperature는 양수여야 합니다.")

    z = logits.float() / temperature
    shifted = (z - z.amax(dim=-1, keepdim=True)).to(DTYPE)
    exp = torch.exp(shifted)
    zeros_before_ftz = (exp == 0).sum(-1)

    exp_kept = ftz(exp) if apply_ftz else exp
    stage1_mask = (exp > 0) & (exp_kept == 0)

    exp_sum = exp_kept.sum(dim=-1, keepdim=True, dtype=torch.float32).to(DTYPE)
    sum_overflow = torch.isinf(exp_sum).squeeze(-1)

    probs = (exp_kept.float() / exp_sum.float()).to(DTYPE)
    zeros_after_division = ((exp_kept > 0) & (probs == 0)).sum(-1)

    probs_kept = ftz(probs) if apply_ftz else probs
    stage2_mask = (probs > 0) & (probs_kept == 0)

    return ExpPostSoftmax(
        probs=probs_kept,
        exp=exp,
        zeros_before_ftz=zeros_before_ftz,
        stage1_flushed=stage1_mask.sum(-1),
        stage1_removed_exp=exp.double().masked_fill(~stage1_mask, 0).sum(-1),
        zeros_after_division=zeros_after_division,
        stage2_flushed=stage2_mask.sum(-1),
        stage2_removed_mass=probs.double().masked_fill(~stage2_mask, 0).sum(-1),
        exp_sum=exp_sum.squeeze(-1).double(),
        sum_overflow=sum_overflow,)
