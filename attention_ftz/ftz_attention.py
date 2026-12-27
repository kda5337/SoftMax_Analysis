from __future__ import annotations

from collections import namedtuple
from functools import partial
from pathlib import Path
import sys

import torch
from transformers import AttentionInterface
from transformers.models.llama.modeling_llama import repeat_kv

_COMMON = str(Path(__file__).resolve().parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from ftz_rule import subnormal_mask

SOFTMAX_DTYPE = torch.float16

# --conditions 이름 → (결과 라벨, 등록 이름, 1차(e) FTZ, 2차(p) FTZ, 단계, 설명)
Condition = namedtuple("Condition", "label name ftz_exp ftz_prob stages meaning")
CONDITIONS = {
    "noftz":    Condition("attn_noftz",    "fp16_attn",          False, False, "none",
                          "attention softmax FP16, FTZ 끔"),
    "ftz":      Condition("attn_ftz",      "fp16_attn_ftz",      True,  True,  "both",
                          "attention softmax FP16, e·p 두 번 FTZ"),
    "ftz_exp":  Condition("attn_ftz_exp",  "fp16_attn_ftz_exp",  True,  False, "exp",
                          "attention softmax FP16, 1차(e)만 FTZ. sub_prob는 0이 되지 않고 남은 subnormal p 수"),
    "ftz_prob": Condition("attn_ftz_prob", "fp16_attn_ftz_prob", False, True,  "prob",
                          "attention softmax FP16, 2차(p)만 FTZ. sub_exp는 세기만 하고 0으로 바꾸지 않은 수"),
}
DEFAULT_CONDITIONS = ("noftz", "ftz")
NAME_NOFTZ, NAME_FTZ = CONDITIONS["noftz"].name, CONDITIONS["ftz"].name
LABEL_NOFTZ, LABEL_FTZ = CONDITIONS["noftz"].label, CONDITIONS["ftz"].label
ATTN_CHUNK = 256


class AttnStats:
    def __init__(self) -> None:
        self.counts: dict = {}

    def reset(self) -> None:
        self.counts = {}

    def add(self, label: str, layer: int, sub_exp: torch.Tensor, sub_prob: torch.Tensor) -> None:
        slot = self.counts.setdefault(label, {}).setdefault(
            layer, {"sub_exp": torch.zeros((), dtype=torch.int64, device=sub_exp.device),
                    "sub_prob": torch.zeros((), dtype=torch.int64, device=sub_exp.device)})
        slot["sub_exp"] += sub_exp.sum()
        slot["sub_prob"] += sub_prob.sum()

    def as_dict(self) -> dict:
        return {label: {str(layer): {k: int(v.item()) for k, v in c.items()}
                        for layer, c in sorted(layers.items())}
                for label, layers in self.counts.items()}


STATS = AttnStats()


def configure(*, attn_chunk: int) -> None:
    global ATTN_CHUNK
    if attn_chunk < 1:
        raise ValueError("attn_chunk는 양수여야 합니다.")
    ATTN_CHUNK = attn_chunk


def fp16_softmax(s: torch.Tensor, ftz_exp: bool, ftz_prob: bool):
    m = s.amax(dim=-1, keepdim=True)
    e = torch.exp((s - m).to(SOFTMAX_DTYPE))
    sub_exp = subnormal_mask(e)
    if ftz_exp:
        e = e.masked_fill(sub_exp, 0.0)
    total = e.sum(dim=-1, keepdim=True, dtype=torch.float32).to(SOFTMAX_DTYPE)
    p = (e.float() / total.float()).to(SOFTMAX_DTYPE)
    sub_prob = subnormal_mask(p)
    if ftz_prob:
        p = p.masked_fill(sub_prob, 0.0)
    return p, sub_exp, sub_prob


def fp16_ftz_attention(module, query, key, value, attention_mask, scaling, dropout=0.0,
                       *, ftz_exp: bool, ftz_prob: bool, label: str, **kwargs):
    if key.shape[2] != query.shape[2]:
        raise RuntimeError("KV cache 사용(query와 key 길이가 다름)은 지원하지 않습니다. use_cache=False로 실행하세요.")
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    length = query.shape[2]
    out = torch.empty_like(query)
    cols = torch.arange(length, device=query.device)
    sub_exp_total, sub_prob_total = [], []

    for begin in range(0, length, ATTN_CHUNK):
        end = min(begin + ATTN_CHUNK, length)
        q = query[:, :, begin:end]
        kk, vv = k[:, :, :end], v[:, :, :end]
        s = torch.matmul(q, kk.transpose(2, 3)).float() * scaling
        if attention_mask is not None:
            s = s + attention_mask[:, :, begin:end, :end].float()
        rows = cols[begin:end]
        s = s.masked_fill(cols[:end][None, :] > rows[:, None], float("-inf"))
        p, sub_exp, sub_prob = fp16_softmax(s, ftz_exp, ftz_prob)
        del s
        sub_exp_total.append(sub_exp.sum())
        sub_prob_total.append(sub_prob.sum())
        del sub_exp, sub_prob
        out[:, :, begin:end] = torch.matmul(p.to(vv.dtype), vv)
        del p

    STATS.add(label, module.layer_idx, torch.stack(sub_exp_total), torch.stack(sub_prob_total))
    return out.transpose(1, 2).contiguous(), None


for _c in CONDITIONS.values():
    AttentionInterface.register(_c.name, partial(fp16_ftz_attention, ftz_exp=_c.ftz_exp,
                                                 ftz_prob=_c.ftz_prob, label=_c.label))
