# ============================================================================
# eval_scoring.py : 채점 계산 (PPL만)
# ----------------------------------------------------------------------------
# 핵심 아이디어
#   같은 logits(모델 원점수)에서 정답 확률을 세 가지 방법으로 구해 PPL을 비교한다.
#     - ref_fp32     : FP32 log_softmax. log 상태로 계산해 확률이 0이 되지 않는다 → 정확한 PPL
#     - no_ftz       : 단계별 FP16 softmax, FTZ 없음. FP16 반올림만 들어간 값
#     - exp_post_ftz : 같은 FP16 계산 + e_i와 p_i에 FTZ 두 번 (2^-14보다 작은 양수 → 0)
#   비교: no_ftz → exp_post_ftz = FTZ의 영향 (COMPARE = 비교에 쓰는 두 조건)
#         ref_fp32는 계산·저장만 하고 그림과 화면 비교에서는 뺀다 (LABELS = 저장하는 세 조건)
#
# 점수
#   NLL = -ln p(정답)          : 정답 확률이 낮을수록 크다. p=0이면 무한대(inf).
#   PPL = exp(NLL 합 / 정답 수) : 낮을수록 좋다. inf가 하나라도 있으면 PPL도 inf.
#   zero_targets              : p=0이 된 정답 수 (PPL이 inf가 된 이유)
#   ppl_finite                : 비교 두 조건(no_ftz, exp_post_ftz) 모두 p>0인 정답만으로 계산한 PPL
#                               → inf 없이 조건들을 "같은 정답들"로 비교하는 값
#                               (ref_fp32는 항상 유한하므로 넣든 빼든 정답 집합은 같다)
#
# 함수
#   score_rows()  : logits 여러 행 → 조건별 정답 NLL
#   ppl_stats()   : 정답 묶음 하나(구간 또는 전체)의 PPL, zero_targets, ppl_finite
#   aggregate() / describe() : 구간 PPL들의 평균·표준편차·최소·최대·무게 평균
#   summarize()   : 모든 정답의 NLL → 전체 + 구간별 + 구간 통계
# ============================================================================
from __future__ import annotations
from e_i_and_p_i import exp_and_post_ftz_softmax

import math
import torch

REF, BASE, FTZ = "ref_fp32", "no_ftz", "exp_post_ftz"   # 세 조건의 이름. 결과 파일의 열·키 이름에 쓰인다
LABELS = (REF, BASE, FTZ)    # 계산·저장하는 조건 (결과 파일에는 세 조건 모두 들어간다)
COMPARE = (BASE, FTZ)        # 그림·화면에서 서로 비교하는 조건 (ref_fp32 제외)
PROB_DTYPE = "float16"   # FP16 softmax 정밀도. FTZ 기준값 tiny(2^-14)도 여기서 정해진다


# ----------------------------------------------------------------------------
# score_rows : logits [행 수, 어휘 수 V]와 정답 토큰 [행 수] → 조건별 NLL [행 수]
#
#   ref_fp32 : NLL = logsumexp(z) - z_정답   (z = logit / T, FP32)
#              = -ln( e^(z_정답) / Σ e^(z_i) ) 를 log 상태로 계산한 것.
#              확률을 직접 만들지 않으므로 아무리 작은 확률도 0이 되지 않는다.
#   no_ftz / exp_post_ftz :
#              e_i_and_p_i.exp_and_post_ftz_softmax로 FP16 확률 p를 만든 뒤
#              NLL = -ln( p_정답 / Σp )   (Σp로 다시 정규화, FP64)
#              p_정답이 0이면(FP16 반올림 또는 FTZ) NLL = inf.
# ----------------------------------------------------------------------------
def score_rows(logits, targets, temperature):
    idx = targets.unsqueeze(-1)   # gather용 [행 수, 1]
    z = logits.float() / temperature
    nll = {REF: (torch.logsumexp(z, dim=-1) - z.gather(-1, idx).squeeze(-1)).double()}
    del z   # FP32 사본(행 256개 × V)을 바로 해제
    for label, apply_ftz in ((BASE, False), (FTZ, True)):
        p = exp_and_post_ftz_softmax(logits, temperature=temperature, apply_ftz=apply_ftz).probs
        mass = p.double().sum(-1)                           # 남은 확률 합 (FTZ로 줄어들 수 있음)
        target_p = p.gather(-1, idx).squeeze(-1).double()   # 정답 확률
        nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                                 torch.full_like(target_p, math.inf))
    return nll


# ----------------------------------------------------------------------------
# ppl_stats : sel(True인 정답들)로 고른 묶음 하나의 PPL 한 줄.
#   구간 하나에도, 전체(모든 정답)에도 같은 함수를 쓴다.
#   - ppl[조건]          = exp(NLL 합 / 정답 수). 합이 inf이면 None(= 무한대)으로 저장
#   - zero_targets[조건] = NLL이 inf인 정답 수 (= 정답 확률이 0), zero_rate = 그 비율
#   - finite_tokens      = 비교 두 조건(COMPARE) 모두 NLL이 유한한 정답 수
#   - ppl_finite[조건]   = 그 finite_tokens개만으로 계산한 PPL (모든 조건이 같은 정답 집합을 씀)
#   ※ 분모를 N이 아니라 실제 정답 수로 쓰는 이유: 마지막 남는 구간은 정답이 적다.
# ----------------------------------------------------------------------------
def ppl_stats(nll, sel):
    count = int(sel.sum())
    finite = sel.clone()
    for label in COMPARE:
        finite &= torch.isfinite(nll[label])   # 비교 두 조건 모두 유한한 정답만 남김
    row = {"scored": count, "finite_tokens": int(finite.sum())}
    for label in LABELS:
        part = nll[label][sel]
        total = part.sum().item()
        zeros = int((~torch.isfinite(part)).sum())
        shared = nll[label][finite]
        row[f"ppl[{label}]"] = math.exp(total / count) if math.isfinite(total) else None
        row[f"zero_targets[{label}]"] = zeros
        row[f"zero_rate[{label}]"] = zeros / count
        row[f"ppl_finite[{label}]"] = math.exp(shared.mean().item()) if shared.numel() else None
    return row


# ----------------------------------------------------------------------------
# describe : (값, 정답 수) 목록을 요약한다.
#   std           : 표본 표준편차 (n-1로 나눔). 값이 1개뿐이면 None
#   weighted_mean : 정답 수 무게 평균 = Σ(정답 수 × 값) / Σ(정답 수)
#                   정답이 적은 마지막 구간의 영향을 줄여서 본다.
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
# aggregate : 구간 크기 N 하나의 구간 PPL 목록을 요약한다.
#   - full_segments: 꽉 찬 구간 수 (구간 마지막 정답 위치가 (구간 번호+1)·N-1인 구간)
#   - ppl / ppl_finite 각각, 세 조건 각각의 구간 PPL 통계
#   - *_inf_segments: PPL이 inf(None)라 통계에서 뺀 구간 수
#   ※ 구간 PPL의 평균은 전체 PPL과 다르다 (구간마다 exp를 먼저 하므로 보통 조금 크다).
#     대표값은 overall의 ppl을 쓴다.
# ----------------------------------------------------------------------------
def aggregate(segments, n):
    agg = {"segments": len(segments),
           "full_segments": sum(s["last_position"] == (s["segment"] + 1) * n - 1 for s in segments),
           "last_segment_scored": segments[-1]["scored"],}
    for kind in ("ppl", "ppl_finite"):
        for label in LABELS:
            vals = [(s[f"{kind}[{label}]"], s["scored"]) for s in segments
                    if s[f"{kind}[{label}]"] is not None]
            agg[f"{kind}[{label}]"] = describe(vals)
            agg[f"{kind}_inf_segments[{label}]"] = len(segments) - len(vals)
    return agg


# ----------------------------------------------------------------------------
# summarize : 모든 정답의 NLL을 정리한다.
#   positions   : 정답의 문서 안 위치
#   segment_ids : 각 정답이 속한 구간 번호 (data.py의 구간 번호)
#   반환 {"segment_size": N, "overall": 전체 한 줄, "segments": 구간별 줄 목록, "aggregate": 구간 통계}
# ----------------------------------------------------------------------------
def summarize(nll, positions, segment_ids, n):
    overall = ppl_stats(nll, torch.ones_like(positions, dtype=torch.bool))
    segments = []
    for b in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == b   # b번 구간의 정답들
        segments.append({"segment": b,
                         "first_position": int(positions[sel].min()),
                         "last_position": int(positions[sel].max()),
                         **ppl_stats(nll, sel)})
    return {"segment_size": n, "overall": overall, "segments": segments,
            "aggregate": aggregate(segments, n)}
