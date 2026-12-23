"""R(e^{z_i})와 p_i에 FTZ를 두 번 적용하는 FP16 softmax.

계산 순서 (R(.) = FP16 반올림, FTZ 기준 = FP16 finfo.tiny = 2^-14 ≈ 6.1035e-5):
    1. z_i = logit_i / T, z_i - m          FP32 (m = max_j z_j)                         [D1, D2]
    2. e_i = R(exp(R(z_i - m)))             지수의 입력과 출력을 FP16으로 반올림           [D2]
    3. 1차 FTZ: 0 < e_i < 2^-14 -> 0        지수 단계                                     [D4]
    4. S = R(sum_j e_j)                     내부 FP32로 더한 뒤 FP16으로 반올림            [D3]
    5. p_i = R(e_i / S)                     FP32로 나눈 뒤 FP16으로 반올림                [D5]
    6. 2차 FTZ: 0 < p_i < 2^-14 -> 0        확률 단계                                     [D4]
    재정규화(남은 확률을 다시 1로 맞추기)는 이 함수가 하지 않습니다. 호출하는 쪽에서 합니다.

FTZ 끔(비교 기준)도 같은 함수에서 apply_ftz=False로 계산해야, 두 조건의 차이가 FTZ에서만 생깁니다.
두 FTZ의 판정 규칙은 상위 폴더 ftz_rule.py의 ftz 함수를 그대로 씁니다 (attention_ftz와 공통).
이것은 소프트웨어로 흉내 낸 FTZ이며, 모델 내부 계산에는 적용하지 않습니다.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys

# 상위 폴더(for_study)의 공통 파일(ftz_rule.py)을 import할 수 있게 경로에 추가
_COMMON = str(Path(__file__).resolve().parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from ftz_rule import ftz

import torch
DTYPE = torch.float16
TINY = torch.finfo(DTYPE).tiny  # 2^-14


@dataclass
class ExpPostSoftmax:
    """결과 확률과 단계별 통계. 통계 텐서는 모두 [M] (행마다 하나)."""
    probs: torch.Tensor            # [M, V] FP16. 2차 FTZ까지 적용, 재정규화 전
    exp: torch.Tensor              # [M, V] FP16. 1차 FTZ 전의 e_i (분포 집계용)
    zeros_before_ftz: torch.Tensor     # e_i가 반올림만으로 이미 0인 후보 수
    stage1_flushed: torch.Tensor       # 1차 FTZ로 0이 된 후보 수
    stage1_removed_exp: torch.Tensor   # 1차 FTZ로 지운 e_i의 합 (FP64)
    zeros_after_division: torch.Tensor # e_i > 0인데 나누기 반올림으로 p_i가 0이 된 후보 수 (FTZ 아님)
    stage2_flushed: torch.Tensor       # 2차 FTZ로 추가로 0이 된 후보 수
    stage2_removed_mass: torch.Tensor  # 2차 FTZ로 지운 p_i의 합 (FP64)
    exp_sum: torch.Tensor              # FP16으로 반올림된 합 S (FP64로 보관)
    sum_overflow: torch.Tensor         # S가 FP16 최대값을 넘어 무한대가 됐는지

def exp_and_post_ftz_softmax(logits: torch.Tensor, *, temperature: float = 1.0,
                             apply_ftz: bool = True) -> ExpPostSoftmax:
    """logits [M, V] -> 위 1~6단계의 FP16 확률과 통계. apply_ftz=False면 3·6단계를 건너뜁니다."""
    if logits.ndim != 2 or logits.shape[-1] == 0:
        raise ValueError("logits의 shape은 [batch, vocab]이어야 합니다.")
    if temperature <= 0:
        raise ValueError("temperature는 양수여야 합니다.")

    # 1~2. FP32로 온도와 최댓값을 처리한 뒤 FP16으로 반올림해 지수 계산
    z = logits.float() / temperature
    shifted = (z - z.amax(dim=-1, keepdim=True)).to(DTYPE)
    exp = torch.exp(shifted)
    zeros_before_ftz = (exp == 0).sum(-1)

    # 3. 1차 FTZ (지수 단계)
    exp_kept = ftz(exp) if apply_ftz else exp
    stage1_mask = (exp > 0) & (exp_kept == 0)

    # 4. 합: 내부 FP32, 결과 FP16
    exp_sum = exp_kept.sum(dim=-1, keepdim=True, dtype=torch.float32).to(DTYPE)
    sum_overflow = torch.isinf(exp_sum).squeeze(-1)

    # 5. 나누기: FP32로 나눈 뒤 FP16으로 반올림
    probs = (exp_kept.float() / exp_sum.float()).to(DTYPE)
    zeros_after_division = ((exp_kept > 0) & (probs == 0)).sum(-1)

    # 6. 2차 FTZ (확률 단계)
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
