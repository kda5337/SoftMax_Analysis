# ============================================================================
# ftz_attention.py : attention softmax에만 FTZ를 넣는 attention 함수 + transformers 등록
# ----------------------------------------------------------------------------
# 왜 필요한가
#   기본 attention(sdpa)은 QKᵀ → causal → softmax → ×V를 C++/CUDA 커널 하나로 계산해서
#   softmax 중간에 끼어들 수 없다. 그래서 같은 계산을 직접 하는 함수를 만들고,
#   transformers에 새 이름으로 등록해 모델이 sdpa 대신 이 함수를 쓰게 한다.
#
# 등록하는 이름 (모든 조건이 같은 함수·같은 계산 순서를 쓰고, FTZ 두 줄의 켜짐만 다르다)
#   "fp16_attn"          : attn_noftz    — attention softmax를 FP16으로, FTZ 없음
#   "fp16_attn_ftz"      : attn_ftz      — 1차(e)·2차(p) FTZ 둘 다 (both)
#   "fp16_attn_ftz_exp"  : attn_ftz_exp  — 1차(e) FTZ만
#   "fp16_attn_ftz_prob" : attn_ftz_prob — 2차(p) FTZ만
#   "sdpa"는 건드리지 않는다 → logit_ftz 실험에는 영향 없음.
#
# attention softmax 6단계 (logit_ftz/e_i_and_p_i.py와 같은 정의, 축만 '키 방향')
#   1. s − max(s)                FP32 → FP16 반올림
#   2. e = exp(·)                FP16
#   3. [ftz_exp 켜짐] 1차 FTZ: 0 < e < 2^-14 → 0
#   4. S = Σe                    내부 FP32 → FP16
#   5. p = e / S                 FP32로 나눈 뒤 FP16
#   6. [ftz_prob 켜짐] 2차 FTZ: 0 < p < 2^-14 → 0
#   판정 규칙은 상위 폴더 ftz_rule.py (logit_ftz와 같은 함수).
#
# 마스크
#   등록한 이름은 transformers의 마스크 생성 목록에 없어서 attention_mask=None이 넘어온다
#   (masking_utils.py의 _preprocess_mask_arguments). 그래서 causal 처리를 여기서 직접 한다.
#   32K×32K 마스크 표를 만들지 않고, query 조각마다 필요한 부분만 만든다.
#
# 메모리
#   query를 chunk줄(기본 256)씩 나눠 계산한다. 각 query 줄의 softmax는 다른 줄과 무관하므로
#   나눠도 결과는 같다. causal이라 조각의 마지막 줄까지의 키만 있으면 된다.
#   N=32K, chunk=256 마지막 조각: FP32 점수 24헤드×256×32,768×4바이트 ≈ 0.8GB.
#
# 통계 (STATS)
#   조건·층마다 subnormal이 된 개수를 GPU 텐서로 누적한다 (.item()을 부르지 않아 동기화 없음).
#     sub_exp  : 2단계 e 중 0 < e < 2^-14 인 수  (1차 FTZ 전에 셈. 1차가 켜진 조건에서는 0이 된 수)
#     sub_prob : 5단계 p 중 0 < p < 2^-14 인 수  (2차 FTZ 전에 셈. 2차가 켜진 조건에서는 0이 된 수)
#   FTZ가 꺼진 단계에서도 같은 기준으로 세므로 "그 FTZ를 켰다면 지워졌을 수"를 볼 수 있다.
#   causal로 원래 −∞였던 자리는 exp가 정확히 0이라 세지 않는다.
# ============================================================================
from __future__ import annotations

from collections import namedtuple
from functools import partial
from pathlib import Path
import sys

import torch
from transformers import AttentionInterface
from transformers.models.llama.modeling_llama import repeat_kv

# 상위 폴더(for_study)의 공통 파일(ftz_rule.py)을 import할 수 있게 경로에 추가
_COMMON = str(Path(__file__).resolve().parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from ftz_rule import subnormal_mask  # noqa: E402

SOFTMAX_DTYPE = torch.float16                     # attention softmax 정밀도 (FTZ 기준 tiny = 2^-14)

# 조건 표: --conditions에 쓰는 이름 → (결과 라벨, 등록 이름, 1차 FTZ, 2차 FTZ, 단계, 설명)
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
DEFAULT_CONDITIONS = ("noftz", "ftz")             # --conditions 기본값 = 지금까지의 실험
NAME_NOFTZ, NAME_FTZ = CONDITIONS["noftz"].name, CONDITIONS["ftz"].name      # 기존 이름 유지
LABEL_NOFTZ, LABEL_FTZ = CONDITIONS["noftz"].label, CONDITIONS["ftz"].label  # (다른 파일 호환)
ATTN_CHUNK = 256                                  # query를 나누는 줄 수 (configure()로 바꿈)


# ----------------------------------------------------------------------------
# AttnStats : 조건·층별 subnormal 개수 누적
# ----------------------------------------------------------------------------
class AttnStats:
    def __init__(self) -> None:
        self.counts: dict = {}   # {조건: {층: {"sub_exp": 텐서, "sub_prob": 텐서}}}

    def reset(self) -> None:
        self.counts = {}

    def add(self, label: str, layer: int, sub_exp: torch.Tensor, sub_prob: torch.Tensor) -> None:
        slot = self.counts.setdefault(label, {}).setdefault(
            layer, {"sub_exp": torch.zeros((), dtype=torch.int64, device=sub_exp.device),
                    "sub_prob": torch.zeros((), dtype=torch.int64, device=sub_exp.device)})
        slot["sub_exp"] += sub_exp.sum()
        slot["sub_prob"] += sub_prob.sum()

    # {조건: {층 번호(문자열): {"sub_exp": 정수, "sub_prob": 정수}}} (여기서 한 번만 동기화)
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


# ----------------------------------------------------------------------------
# fp16_softmax : attention 점수 s [..., 키 수] → FP16 확률 (6단계)
#   s는 FP32이며 causal 자리는 −inf. ftz_exp=1차 FTZ, ftz_prob=2차 FTZ 켜기
#   반환: (확률 FP16, sub_exp 마스크, sub_prob 마스크)
# ----------------------------------------------------------------------------
def fp16_softmax(s: torch.Tensor, ftz_exp: bool, ftz_prob: bool):
    m = s.amax(dim=-1, keepdim=True)                     # 자기 자신(대각선)은 항상 유효 → 유한
    e = torch.exp((s - m).to(SOFTMAX_DTYPE))             # 1~2단계 (−inf → 0)
    sub_exp = subnormal_mask(e)
    if ftz_exp:
        e = e.masked_fill(sub_exp, 0.0)                  # 3단계: 1차 FTZ
    total = e.sum(dim=-1, keepdim=True, dtype=torch.float32).to(SOFTMAX_DTYPE)   # 4단계 (≥ 1)
    p = (e.float() / total.float()).to(SOFTMAX_DTYPE)    # 5단계
    sub_prob = subnormal_mask(p)
    if ftz_prob:
        p = p.masked_fill(sub_prob, 0.0)                 # 6단계: 2차 FTZ
    return p, sub_exp, sub_prob


# ----------------------------------------------------------------------------
# fp16_ftz_attention : transformers가 층마다 부르는 attention 함수
#   입력 (modeling_llama.py LlamaAttention.forward가 넘김)
#     query [1, 24, L, 128] (RoPE 적용 후), key/value [1, 8, L, 128] (GQA), attention_mask=None
#   반환: (출력 [1, L, 24, 128], None)  ← sdpa와 같은 모양
# ----------------------------------------------------------------------------
def fp16_ftz_attention(module, query, key, value, attention_mask, scaling, dropout=0.0,
                       *, ftz_exp: bool, ftz_prob: bool, label: str, **kwargs):
    if key.shape[2] != query.shape[2]:
        raise RuntimeError("KV cache 사용(query와 key 길이가 다름)은 지원하지 않습니다. use_cache=False로 실행하세요.")
    k = repeat_kv(key, module.num_key_value_groups)      # 8헤드 → 24헤드
    v = repeat_kv(value, module.num_key_value_groups)
    length = query.shape[2]
    out = torch.empty_like(query)
    cols = torch.arange(length, device=query.device)
    sub_exp_total, sub_prob_total = [], []

    for begin in range(0, length, ATTN_CHUNK):
        end = min(begin + ATTN_CHUNK, length)
        q = query[:, :, begin:end]                       # [1, 24, C, 128]
        kk, vv = k[:, :, :end], v[:, :, :end]            # causal: 조각 마지막 줄까지의 키만 필요
        
        # 점수: FP16 행렬곱(GPU 내부 누적 FP32) → FP32 → scale
        s = torch.matmul(q, kk.transpose(2, 3)).float() * scaling   # [1, 24, C, end]
        if attention_mask is not None:                   # 등록 이름에서는 None. 혹시 4D 마스크가 오면 더함
            s = s + attention_mask[:, :, begin:end, :end].float()
        rows = cols[begin:end]
        s = s.masked_fill(cols[:end][None, :] > rows[:, None], float("-inf"))   # 자기보다 뒤의 키 → −inf
        p, sub_exp, sub_prob = fp16_softmax(s, ftz_exp, ftz_prob)
        del s
        sub_exp_total.append(sub_exp.sum())
        sub_prob_total.append(sub_prob.sum())
        del sub_exp, sub_prob
        out[:, :, begin:end] = torch.matmul(p.to(vv.dtype), vv)    # 확률 × value
        del p

    STATS.add(label, module.layer_idx, torch.stack(sub_exp_total), torch.stack(sub_prob_total))
    return out.transpose(1, 2).contiguous(), None


# CONDITIONS의 모든 이름 등록 (이 파일을 import할 때 한 번). 같은 함수에서 ftz_exp·ftz_prob만 다르다.
for _c in CONDITIONS.values():
    AttentionInterface.register(_c.name, partial(fp16_ftz_attention, ftz_exp=_c.ftz_exp,
                                                 ftz_prob=_c.ftz_prob, label=_c.label))
