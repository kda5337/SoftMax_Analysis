from __future__ import annotations

from collections import namedtuple
from functools import partial
from pathlib import Path
import sys

import torch
from transformers import AttentionInterface
from transformers.models.llama.modeling_llama import repeat_kv

_COMMON = str(Path(__file__).resolve().parent.parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from ftz_rule import subnormal_mask

SOFTMAX_DTYPE = torch.float16
X_BINS = 0x3C00 + 1
X_SUB_END = 0x0400
P0_LOG_MIN, P0_LOG_MAX, P0_BINS = -8.0, 0.0, 160
POS_BUCKET, POS_BINS = 1024, 32

Condition = namedtuple("Condition", "label name ftz_prob renorm stages meaning")
CONDITIONS = {
    "noftz":       Condition("attn_noftz",       "fp16_attn_p0_noftz",   False, False, "none",
                             "attention softmax FP16, FTZ 끔. P0는 2차 FTZ를 켰다면 잃었을 양"),
    "ftz_prob":    Condition("attn_ftz_prob",    "fp16_attn_p0_prob",    True,  False, "prob",
                             "attention softmax FP16, 2차(p) FTZ만. 줄의 합 = 1 - P0"),
    "ftz_prob_rn": Condition("attn_ftz_prob_rn", "fp16_attn_p0_prob_rn", True,  True,  "prob_rn",
                             "attention softmax FP16, 2차(p) FTZ 후 1/(1-P0)로 재정규화. 줄의 합 = 1"),
}
DEFAULT_CONDITIONS = ("noftz", "ftz_prob", "ftz_prob_rn")
NAME_NOFTZ, LABEL_NOFTZ = CONDITIONS["noftz"].name, CONDITIONS["noftz"].label
ATTN_CHUNK = 256


class AttnStats:
    def __init__(self) -> None:
        self.counts: dict = {}
        self.keep_rows = False
        self.rows: dict = {}

    def reset(self) -> None:
        self.counts, self.rows = {}, {}

    def add(self, label: str, layer: int, vals: dict) -> None:
        slot = self.counts.setdefault(label, {}).setdefault(layer, {})
        for key, v in vals.items():
            if key not in slot:
                slot[key] = v.clone()
            elif key.endswith("_max"):
                slot[key] = torch.maximum(slot[key], v)
            else:
                slot[key] += v

    def take_rows(self) -> dict:
        rows, self.rows = self.rows, {}
        return rows

    def as_dict(self) -> dict:
        def conv(v):
            return v.item() if v.dim() == 0 else v.tolist()
        return {label: {str(layer): {k: conv(v) for k, v in c.items()}
                        for layer, c in sorted(layers.items())}
                for label, layers in self.counts.items()}


STATS = AttnStats()


def configure(*, attn_chunk: int) -> None:
    global ATTN_CHUNK
    if attn_chunk < 1:
        raise ValueError("attn_chunk는 양수여야 합니다.")
    ATTN_CHUNK = attn_chunk


def fp16_softmax(s: torch.Tensor, ftz_prob: bool, renorm: bool):
    m = s.amax(dim=-1, keepdim=True)
    e = torch.exp((s - m).to(SOFTMAX_DTYPE))
    sub_exp = subnormal_mask(e)
    total = e.sum(dim=-1, keepdim=True, dtype=torch.float32).to(SOFTMAX_DTYPE)
    x = (e.float() / total.float()).to(SOFTMAX_DTYPE)
    del e
    sub_prob = subnormal_mask(x)
    p0 = x.masked_fill(~sub_prob, 0.0).sum(dim=-1, dtype=torch.float32)
    p = x
    if ftz_prob:
        p = x.masked_fill(sub_prob, 0.0)
        if renorm:
            scale = 1.0 / (1.0 - p0).clamp_min(2.0 ** -14)
            p = (p.float() * scale.unsqueeze(-1)).to(SOFTMAX_DTYPE)
    return p, x, sub_exp, sub_prob, p0


def chunk_stats(x, sub_exp, sub_prob, p0, rows) -> dict:
    dev = x.device
    heads = p0.shape[1]
    bits = x.view(torch.int16).flatten().to(torch.int32)
    x_pmf = torch.bincount(bits, minlength=X_BINS)
    del bits
    c = rows.numel()
    x_pmf[0] -= heads * (c * (c - 1) // 2)
    bucket = (rows // POS_BUCKET).clamp_max(POS_BINS - 1)
    pos_sum = torch.zeros(POS_BINS, dtype=torch.float64, device=dev).index_add_(
        0, bucket, p0[0].sum(0, dtype=torch.float64))
    pos_cnt = torch.zeros(POS_BINS, dtype=torch.int64, device=dev).index_add_(
        0, bucket, torch.full_like(bucket, heads))
    p0d = p0.double()
    return {
        "sub_exp": sub_exp.sum(), "sub_prob": sub_prob.sum(),
        "x_pmf": x_pmf,
        "p0_rows": torch.tensor(p0.numel(), dtype=torch.int64, device=dev),
        "p0_sum": p0d.sum(), "p0_sumsq": (p0d * p0d).sum(),
        "p0_max": p0.max(), "p0_zero": (p0 == 0).sum(),
        "p0_hist": torch.histc(torch.log10(p0.clamp_min(1e-30)), bins=P0_BINS,
                               min=P0_LOG_MIN, max=P0_LOG_MAX).long(),
        "p0_pos_sum": pos_sum, "p0_pos_cnt": pos_cnt,
    }


def fp16_ftz_attention(module, query, key, value, attention_mask, scaling, dropout=0.0,
                       *, ftz_prob: bool, renorm: bool, label: str, **kwargs):
    if key.shape[2] != query.shape[2]:
        raise RuntimeError("KV cache 사용(query와 key 길이가 다름)은 지원하지 않습니다. use_cache=False로 실행하세요.")
    if query.shape[0] != 1:
        raise RuntimeError("배치 크기 1만 지원합니다.")
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    heads, length = query.shape[1], query.shape[2]
    out = torch.empty_like(query)
    cols = torch.arange(length, device=query.device)
    row_p0 = (torch.empty(heads, length, dtype=torch.float32, device=query.device)
              if STATS.keep_rows else None)

    for begin in range(0, length, ATTN_CHUNK):
        end = min(begin + ATTN_CHUNK, length)
        q = query[:, :, begin:end]
        kk, vv = k[:, :, :end], v[:, :, :end]

        s = torch.matmul(q, kk.transpose(2, 3)).float() * scaling
        if attention_mask is not None:
            s = s + attention_mask[:, :, begin:end, :end].float()
        rows = cols[begin:end]
        s = s.masked_fill(cols[:end][None, :] > rows[:, None], float("-inf"))
        p, x, sub_exp, sub_prob, p0 = fp16_softmax(s, ftz_prob, renorm)
        del s
        STATS.add(label, module.layer_idx, chunk_stats(x, sub_exp, sub_prob, p0, rows))
        if row_p0 is not None:
            row_p0[:, begin:end] = p0[0]
        del x, sub_exp, sub_prob, p0
        out[:, :, begin:end] = torch.matmul(p.to(vv.dtype), vv)
        del p

    if row_p0 is not None:
        STATS.rows[module.layer_idx] = row_p0
    return out.transpose(1, 2).contiguous(), None


for _c in CONDITIONS.values():
    AttentionInterface.register(_c.name, partial(fp16_ftz_attention, ftz_prob=_c.ftz_prob,
                                                 renorm=_c.renorm, label=_c.label))
