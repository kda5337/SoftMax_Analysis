"""FTZ 판정 규칙 (logit_ftz와 attention_ftz가 함께 쓰는 공통 규칙).

0 < x < finfo(x.dtype).tiny 인 원소만 0으로 바꿉니다. FP16이면 tiny = 2^-14 ≈ 6.1035e-5.
두 실험이 같은 규칙을 써야 결과를 비교할 수 있으므로, 규칙은 이 파일 한 곳에만 둡니다.
(예전에는 logit_ftz/post_softmax_ftz.py 안에 있었습니다.)
"""

from __future__ import annotations

import torch


def subnormal_mask(x: torch.Tensor) -> torch.Tensor:
    """FTZ 대상 위치: 0 < x < finfo(x.dtype).tiny 이면 True. (판정 규칙의 유일한 정의)"""
    return (x > 0) & (x < torch.finfo(x.dtype).tiny)


def ftz_unchecked(x: torch.Tensor) -> torch.Tensor:
    """ftz()와 같은 판정이지만 NaN/Inf/음수 검사를 하지 않는 빠른 버전.

    attention처럼 층마다·조각마다 수십만 번 부르는 곳용입니다. ftz()의 검사는
    .all()/.any() 때문에 매번 GPU 동기화가 일어나 매우 느려집니다.
    """
    return x.masked_fill(subnormal_mask(x), 0.0)


def ftz(probabilities: torch.Tensor) -> torch.Tensor:
    """0 < p < finfo(p.dtype).tiny인 원소만 0으로 치환합니다.

    입력을 변경하지 않으며 재정규화하지 않습니다. tiny 자체는 정상수라
    보존합니다. 하드웨어/softmax에서 이미 0이 된 값은 복원할 수 없습니다.
    """
    if not probabilities.is_floating_point():
        raise TypeError("확률은 부동소수점 텐서여야 합니다.")
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("확률에 음수, NaN 또는 Inf가 있습니다.")

    return probabilities.masked_fill(subnormal_mask(probabilities), 0.0)
