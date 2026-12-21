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
#   구간 PPL = exp(구간 NLL 합 / 구간의 실제 정답 수)
#
# 함수
#   score_rows()       : logits 여러 행 → 조건별 NLL + 정답별 보조 기록 + 히스토그램
#   summarize()        : 모든 정답의 NLL → 구간별 PPL 목록 + 구간 PPL 통계 + 전체 PPL
#   segment_stats()    : 정답 묶음 하나(구간 또는 전체)의 PPL과 FTZ 통계
#   aggregate() / describe() : 구간 PPL들의 평균·표준편차·최소·최대·무게 평균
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
# segment_stats : sel(True인 정답들)로 고른 묶음 하나의 결과 한 줄.
#   구간 하나에도, 전체(모든 정답)에도 같은 함수를 쓴다.
#   - PPL = exp(NLL 합 / 실제 정답 수 count).
#     ※ 분모를 N이 아니라 count로 쓰는 이유: 마지막 남는 구간은 정답이 N-1개보다 적다.
#       N으로 나누면 없는 정답을 NLL 0(확률 1)으로 채운 셈이 되어 PPL이 터무니없이 작아진다.
#   - NLL에 inf가 있으면 PPL은 None(= 무한대)으로 저장.
#   - ppl_finite: 두 조건 모두 NLL이 유한한 정답만으로 계산한 PPL.
#     FTZ로 정답이 0이 된 정답이 구간에 하나만 있어도 FTZ PPL이 inf가 되므로,
#     그런 정답을 빼고도 비교할 수 있게 따로 계산한다.
#   - ftz 항목: 정답 1개당 평균 몇 개가 지워졌는지, 확률을 얼마나 잃었는지,
#     정답 자체가 0이 된 경우가 몇 번인지(1차/2차 구분).
# ----------------------------------------------------------------------------
def segment_stats(nll, cols, sel):
    count = int(sel.sum())                                            # 이 묶음의 실제 정답 수
    both = torch.isfinite(nll[BASE]) & torch.isfinite(nll[FTZ])       # 두 조건 모두 유한한 정답
    row = {"scored": count, "finite_shared_tokens": int((sel & both).sum())}
    for label, values in nll.items():
        part = values[sel]
        total = part.sum().item()
        finite = math.isfinite(total)
        row[f"ppl[{label}]"] = math.exp(total / count) if finite else None
        row[f"nll_sum[{label}]"] = total if finite else None
        row[f"infinite_nll_tokens[{label}]"] = int((~torch.isfinite(part)).sum())
        shared = values[sel & both]
        row[f"ppl_finite[{label}]"] = math.exp(shared.mean().item()) if shared.numel() else None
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
    return row


# ----------------------------------------------------------------------------
# describe : (값, 정답 수) 목록을 요약한다.
#   std           : 표본 표준편차 (n-1로 나눔). 값이 1개뿐이면 None
#   weighted_mean : 정답 수 무게 평균 = Σ(정답 수 × 값) / Σ(정답 수)
#                   정답이 적은 마지막 구간(예: N=2K에서 307개)의 영향을 줄여서 본다.
#                   단순 평균(mean)과 많이 다르면 작은 구간이 평균을 흔들고 있다는 뜻.
# ----------------------------------------------------------------------------
def describe(pairs):
    if not pairs:
        return None
    v = torch.tensor([p for p, _ in pairs], dtype=torch.float64)
    w = torch.tensor([c for _, c in pairs], dtype=torch.float64)
    return {"count": len(pairs), "mean": v.mean().item(),
            "std": v.std().item() if len(pairs) > 1 else None,
            "min": v.min().item(), "max": v.max().item(),
            "weighted_mean": ((v * w).sum() / w.sum()).item(),}


# ----------------------------------------------------------------------------
# aggregate : 구간 크기 N 하나의 구간 결과 목록을 요약한다.
#   - full_segments: 꽉 찬 구간 수. 구간 첫 토큰은 채점하지 않으므로 꽉 찬 구간의 정답은 N-1개.
#   - ppl / ppl_finite 각각, FTZ 끔/켬 각각의 구간 PPL 통계
#     (PPL이 None(무한대)인 구간은 평균에서 빼고 *_none_segments에 개수만 기록)
#   - *_diff: 같은 구간끼리 짝지은 차이 (FTZ 켬 - 끔)의 통계.
#     두 평균을 그냥 빼면 구간마다의 난이도 차이가 섞이므로, 구간마다 먼저 빼고 요약한다.
# ----------------------------------------------------------------------------
def aggregate(segments, n):
    agg = {"segments": len(segments),
           "full_segments": sum(s["scored"] == n - 1 for s in segments),
           "last_segment_scored": segments[-1]["scored"],}
    for kind in ("ppl", "ppl_finite"):
        for label in (BASE, FTZ):
            vals = [(s[f"{kind}[{label}]"], s["scored"]) for s in segments
                    if s[f"{kind}[{label}]"] is not None]
            agg[f"{kind}[{label}]"] = describe(vals)
            agg[f"{kind}_none_segments[{label}]"] = len(segments) - len(vals)
        diffs = [(s[f"{kind}[{FTZ}]"] - s[f"{kind}[{BASE}]"], s["scored"]) for s in segments
                 if s[f"{kind}[{FTZ}]"] is not None and s[f"{kind}[{BASE}]"] is not None]
        agg[f"{kind}_diff"] = describe(diffs)
    return agg


# ----------------------------------------------------------------------------
# summarize : 결과 표를 만든다 (summary.json의 results).
#   segment_ids: 각 정답의 구간 번호. 창을 만들 때 붙인 번호를 그대로 받아 쓴다
#                (구간 경계를 창 만들 때와 집계할 때 두 번 따로 계산하지 않기 위해).
#   반환
#     overall : 이번 실행(N 하나)의 모든 정답으로 계산한 결과 한 줄
#     by_size : [{segment_size: N, segments: 구간별 결과 목록, aggregate: 구간 PPL 통계}]
#               (실행 1번에 N은 하나뿐이지만, 여러 N을 모아 그리는 그림 코드와 같은 모양을 쓰려고 목록으로 둔다)
# ----------------------------------------------------------------------------
def summarize(nll, cols, positions, segment_ids, n):
    overall = segment_stats(nll, cols, torch.ones_like(positions, dtype=torch.bool))
    segments = []
    for b in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == b
        segments.append({"segment": b,
                         "first_position": int(positions[sel].min()),
                         "last_position": int(positions[sel].max()),
                         **segment_stats(nll, cols, sel)})
    by_size = [{"segment_size": n, "segments": segments, "aggregate": aggregate(segments, n)}]
    return {"overall": overall, "by_size": by_size}
