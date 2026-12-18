# ============================================================================
# eval_scoring.py : 채점 계산
# ----------------------------------------------------------------------------
# 핵심 아이디어
#   같은 logits(모델 원점수)에서 확률을 두 번 만든다.
#     - no_ftz       : 단계별 FP16 softmax, FTZ 없음 (기준)
#     - exp_post_ftz : 같은 계산 + e_i와 p_i에 FTZ 두 번 (2^-14보다 작은 양수 → 0)
#   두 확률에서 "실제 다음 토큰(정답)"의 확률로 점수를 매겨 비교한다.
#
# 점수
#   NLL = -log p(정답)        : 정답 확률이 낮을수록 크다. p=0이면 무한대(inf).
#   PPL = exp(NLL 평균)        : 낮을수록 좋다. inf가 하나라도 있으면 PPL도 inf.
#
# 함수
#   score_rows()       : logits 여러 행 → 조건별 NLL + 정답별 보조 기록 + 히스토그램
#   summarize()        : 모든 정답의 NLL → 규모 N별 PPL과 FTZ 통계 표
#   nucleus_columns()  : (옵션) top-p 후보 수와 정답 포함 여부
#   histogram_layout() / probability_bins() : 값 크기를 2의 거듭제곱 구간으로 세기
# ============================================================================
from __future__ import annotations
from e_i_and_p_i import exp_and_post_ftz_softmax

import math
import torch

BASE, FTZ = "no_ftz", "exp_post_ftz"   # 두 조건의 이름. 결과 파일의 열·키 이름에 쓰인다
PROB_DTYPE = "float16"                 # 확률 계산 정밀도. FTZ 기준값 tiny도 여기서 정해진다


# ----------------------------------------------------------------------------
# histogram_layout : FP16 값의 크기 구간표를 만든다.
#   구간 b는 2^-b ≤ 값 < 2^-(b-1). 구간 0은 값 = 1 (softmax 최댓값 위치).
#   FP16: tiny = 2^-14 (가장 작은 정규 수), 가장 작은 비정규 수 = 2^-24
#     → 구간은 0~24, 총 25개. 구간 15 이상(= 2^-14 미만)이 FTZ로 0이 되는 영역.
# ----------------------------------------------------------------------------
def histogram_layout(dtype_name: str) -> dict:
    info = torch.finfo(getattr(torch, dtype_name))
    smallest = info.tiny * info.eps                         # 가장 작은 비정규 수 (FP16: 2^-24)
    last_bin = round(-math.log2(smallest))                  # 24
    first_subnormal_bin = round(-math.log2(info.tiny)) + 1  # 15
    return {"bins": last_bin + 1, "first_subnormal_bin": first_subnormal_bin,
            "tiny": info.tiny, "smallest_subnormal": smallest}


# 각 값이 몇 번 구간인지 계산한다. 0인 값은 -1 (구간 없음).
#   torch.frexp: 값 = 가수 × 2^지수 (가수는 0.5 이상 1 미만) → 구간 = 1 - 지수
def probability_bins(probs, bins: int):
    _, exponent = torch.frexp(probs.double())
    index = (1 - exponent.long()).clamp(0, bins - 1)
    return torch.where(probs > 0, index, torch.full_like(index, -1))


# ----------------------------------------------------------------------------
# nucleus_columns : (옵션 --nucleus-top-p) 문장 생성에서 쓰는 top-p 샘플링을 흉내 낸다.
#   확률을 큰 순서로 더해 top_p(예: 0.9)에 닿을 때까지의 후보만 남긴다.
#   반환
#     size   : 남는 후보 수
#     inside : 정답이 그 후보 안에 들어가는지 (생성 때 정답이 뽑힐 수 있는지)
# ----------------------------------------------------------------------------
def nucleus_columns(logits, idx, temperature, top_p, apply_ftz):
    p = exp_and_post_ftz_softmax(logits, temperature=temperature, apply_ftz=apply_ftz).probs.double()
    mass = p.sum(-1, keepdim=True)
    p = torch.where(mass > 0, p / mass, p)                       # FTZ 뒤 합이 1이 되도록 재정규화
    sorted_p = p.sort(dim=-1, descending=True, stable=True).values
    cumulative = sorted_p.cumsum(dim=-1)
    size = ((cumulative < top_p).sum(-1) + 1).clamp(max=p.shape[-1])   # top_p에 처음 닿는 후보까지 포함
    size = torch.where(mass.squeeze(-1) > 0, size, torch.zeros_like(size))
    target_p = p.gather(-1, idx).squeeze(-1)
    ahead = (p > target_p.unsqueeze(-1)).sum(-1)                 # 정답보다 확률이 큰 후보 수
    inside = (ahead < size) & (target_p > 0)
    return size, inside


# ----------------------------------------------------------------------------
# score_rows : 채점의 핵심. logits [M, V] 와 정답 [M] 을 받아 계산한다.
#   M = 이번 chunk의 정답 수, V = 어휘 수(약 12.8만)
#   반환
#     nll       : {"no_ftz": [M], "exp_post_ftz": [M]}  정답의 NLL
#     cols      : 정답별 보조 기록 (tokens.parquet의 열이 된다)
#     hist      : 1차 FTZ 전 e_i 크기 구간별 개수
#     hist_rows : 정답별 히스토그램 (옵션)
# ----------------------------------------------------------------------------
def score_rows(logits, targets, args, layouts):
    idx = targets.unsqueeze(-1)                   # gather용 [M, 1]
    scores = logits.float() / args.temperature    # 순위 계산용 점수 (FP32)

    # ① 같은 logits로 확률을 두 번 만든다 (e_i_and_p_i.py)
    off = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=False)
    on = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=True)

    # ② 정답의 NLL
    #   FTZ로 일부 확률이 0이 되면 합이 1보다 작아진다 → 남은 합(mass)으로 나눠 재정규화.
    #   계산은 FP64. 정답 확률이 0이면 log 0이 되므로 NLL = inf로 기록한다.
    nll = {}
    for label, result in ((BASE, off), (FTZ, on)):
        p = result.probs
        mass = p.double().sum(-1)
        target_p = p.gather(-1, idx).squeeze(-1).double()
        nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                                 torch.full_like(target_p, math.inf))

    # ③ 정답이 FTZ로 지워졌는지, 몇 차에서 지워졌는지
    target_exp = on.exp.gather(-1, idx).squeeze(-1)
    target_stage1 = (target_exp > 0) & (target_exp < torch.finfo(on.exp.dtype).tiny)   # e_i가 기준 미만 → 1차에서 0
    target_final_zero = (off.probs.gather(-1, idx).squeeze(-1) > 0) & (on.probs.gather(-1, idx).squeeze(-1) == 0)
    removed = (off.probs > 0) & (on.probs == 0)   # FTZ 때문에 0이 된 후보 위치
    p64 = off.probs.double()

    # ④ 정답별 보조 기록 (모두 길이 M)
    cols = {
        "rank_target": (scores > scores.gather(-1, idx)).sum(-1) + 1,                 # 정답 순위 (1 = 모델의 1등 예측)
        "target_z_minus_m": (scores.gather(-1, idx).squeeze(-1) - scores.amax(-1)).double(),  # 정답 점수 - 최고 점수 (≤ 0)
        "p_target_no_ftz": off.probs.gather(-1, idx).squeeze(-1).double(),           # FTZ 끔에서 정답 확률
        "entropy_no_ftz": -(p64 * p64.clamp_min(1e-300).log()).sum(-1),              # 예측의 불확실성 (nat)
        "zeros_before_ftz": on.zeros_before_ftz,          # FTZ 전에 이미 반올림으로 0인 e_i 수
        "stage1_flushed_count": on.stage1_flushed,        # 1차 FTZ(e_i)로 0이 된 후보 수
        "stage1_removed_exp_sum": on.stage1_removed_exp,  # 1차에서 지워진 e_i의 합
        "stage2_flushed_count": on.stage2_flushed,        # 2차 FTZ(p_i)로 0이 된 후보 수
        "stage2_removed_mass": on.stage2_removed_mass,    # 2차에서 지워진 확률의 합
        "zeros_after_division": on.zeros_after_division,  # 나누기 반올림으로 0이 된 후보 수
        "removed_mass_total": p64.masked_fill(~removed, 0).sum(-1),   # FTZ로 잃은 확률 총합 (끔 기준)
        "target_flushed": target_final_zero,              # 정답 확률이 FTZ로 0이 되었는가
        "target_flushed_stage": torch.where(target_final_zero,
                                            torch.where(target_stage1, 1, 2), 0),   # 0 = 안 지워짐, 1 = 1차, 2 = 2차
        "sum_overflow": on.sum_overflow | off.sum_overflow,}   # 합 S가 FP16 최댓값을 넘어 inf가 됐는가
    del p64, removed   # [M, V] 크기의 큰 텐서는 바로 해제

    # ⑤ 1차 FTZ 전 e_i의 크기 분포 (그림 fig02용)
    bins = layouts[PROB_DTYPE]["bins"]
    index = probability_bins(on.exp, bins)
    valid = index >= 0
    hist = {PROB_DTYPE: torch.bincount(index[valid], minlength=bins)}
    hist_rows = {}
    if args.per_token_histogram:
        # 정답별 히스토그램. 마지막 칸(bins번)은 0인 값의 개수
        rows = torch.zeros(index.shape[0], bins + 1, dtype=torch.int64, device=index.device)
        rows.scatter_add_(1, torch.where(valid, index, torch.full_like(index, bins)),
                          torch.ones_like(index))
        hist_rows[PROB_DTYPE] = rows
    del off, on, index, valid

    # ⑥ (옵션) top-p 후보 분석을 FTZ 끔/켬 각각에 대해
    if args.nucleus_top_p is not None:
        for suffix, apply_ftz in ((BASE, False), (FTZ, True)):
            size, inside = nucleus_columns(logits, idx, args.nucleus_temperature,
                                           args.nucleus_top_p, apply_ftz)
            cols[f"nucleus_size_{suffix}"] = size
            cols[f"target_in_nucleus_{suffix}"] = inside
    return nll, cols, hist, hist_rows


# ----------------------------------------------------------------------------
# summarize : 규모 N마다 결과 표 한 줄을 만든다 (summary.json의 results).
#   - 위치 ≤ N인 정답만 골라 계산한다 (창은 가장 큰 N으로 한 번만 돌렸기 때문).
#   - PPL = exp(NLL 합 / N). NLL에 inf가 있으면 PPL은 None(= 무한대)으로 저장.
#   - ftz 항목: 정답 1개당 평균 몇 개가 지워졌는지, 확률을 얼마나 잃었는지,
#     정답 자체가 0이 된 경우가 몇 번인지(1차/2차 구분).
# ----------------------------------------------------------------------------
def summarize(nll, cols, positions, counts):
    table = []
    for n in counts:
        sel = positions <= n
        row = {"eval_tokens": n, "scored": int(sel.sum())}
        for label, values in nll.items():
            part = values[sel]
            total = part.sum().item()
            finite = math.isfinite(total)
            row[f"ppl[{label}]"] = math.exp(total / n) if finite else None
            row[f"nll_sum[{label}]"] = total if finite else None
            row[f"infinite_nll_tokens[{label}]"] = int((~torch.isfinite(part)).sum())
        diff = nll[FTZ][sel] - nll[BASE][sel]   # FTZ로 NLL이 얼마나 변했는지 (정답별)
        finite = torch.isfinite(diff)
        removed = cols["removed_mass_total"][sel]
        stage = cols["target_flushed_stage"][sel]

        def mean(key):
            return cols[key][sel].double().mean().item()

        row["ftz"] = {
            "mean_zeros_before_ftz_per_token": mean("zeros_before_ftz"),
            "mean_stage1_flushed_per_token": mean("stage1_flushed_count"),
            "mean_stage1_removed_exp_sum": mean("stage1_removed_exp_sum"),
            "mean_stage2_flushed_per_token": mean("stage2_flushed_count"),
            "mean_stage2_removed_mass": mean("stage2_removed_mass"),
            "mean_zeros_after_division_per_token": mean("zeros_after_division"),
            "mean_removed_mass_total": removed.mean().item(),
            "max_removed_mass_total": removed.max().item(),
            "target_flushed_tokens": int(cols["target_flushed"][sel].sum()),
            "target_flushed_stage1": int((stage == 1).sum()),
            "target_flushed_stage2": int((stage == 2).sum()),
            "sum_overflow_tokens": int(cols["sum_overflow"][sel].sum()),
            "max_abs_nll_change_finite": diff[finite].abs().max().item() if finite.any() else None,}
        table.append(row)
    return table
