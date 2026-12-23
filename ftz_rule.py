from __future__ import annotations

import torch


def subnormal_mask(x: torch.Tensor) -> torch.Tensor:
    return (x > 0) & (x < torch.finfo(x.dtype).tiny)


def ftz_unchecked(x: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(subnormal_mask(x), 0.0)


def ftz(probabilities: torch.Tensor) -> torch.Tensor:
    if not probabilities.is_floating_point():
        raise TypeError("확률은 부동소수점 텐서여야 합니다.")
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("확률에 음수, NaN 또는 Inf가 있습니다.")

    return probabilities.masked_fill(subnormal_mask(probabilities), 0.0)
