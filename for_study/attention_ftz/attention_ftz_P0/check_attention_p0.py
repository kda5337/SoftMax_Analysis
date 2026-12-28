# ============================================================================
# check_attention_p0.py : 본 실험 전에 ftz_attention_p0.py가 올바른지 확인
#   실행 (프로젝트 폴더에서):
#     uv run attention_ftz/attention_ftz_P0/check_attention_p0.py                 # 1부만: 가짜 텐서 (CPU 가능, 몇 초)
#     uv run attention_ftz/attention_ftz_P0/check_attention_p0.py --model-check   # 1부 + 2부: 실제 모델
# ----------------------------------------------------------------------------
# 1부 (모델 없이)
#   ① noftz·prob 모드 출력이 기존 attention_ftz/ftz_attention.py의 fp16_attn·fp16_attn_ftz_prob와 비트 단위로 같다
#   ② 재정규화: prob 모드 줄 합 ≈ (FTZ 전 합) − P0, prob_rn 모드 줄 합 ≈ 1 (FP16 반올림 수준)
#   ③ 통계가 서로 맞는다: X 개수 합 = 헤드×L(L+1)/2 (causal 제외), X 분포의 subnormal 수 = sub_prob,
#      Σ(subnormal X) = ΣP0, 줄 수 = 헤드×L, 줄별 P0(rows) 합 = ΣP0
#   ④ query 조각 크기를 바꿔도 출력·통계가 같다
# 2부 (--model-check)
#   같은 짧은 입력에서 기존 이름과 새 이름의 logits가 같은지 (noftz, prob), prob_rn은 얼마나 다른지
# ============================================================================
# [공부용 설명] 왜 이 검사들인가
#   ① 새 함수가 기존 계산을 바꾸지 않았다는 증거. 같으면 기존 결과(ftz_each/ftz_p)와 PPL이 같아야 한다.
#   ② P0의 정의(지워진 X의 합)와 재정규화가 의도대로 동작하는지. FP16 반올림 때문에
#      FTZ가 없어도 줄 합은 1에서 약 1e-3 이내로 벗어난다 → prob_rn도 그 수준이면 통과.
#   ③ 서로 다른 방식으로 센 값이 일치하는지 (분포에서 센 subnormal 수 = 마스크로 센 수 등).
#      처음 버전은 여기서 X 개수가 맞지 않아 causal 자리 빼는 버그를 찾았다.
#   ④ 조각 크기는 메모리 절약용일 뿐 결과에 영향이 없어야 한다.
#   for_study 폴더에서: uv run attention_ftz/attention_ftz_P0/check_attention_p0.py
#   (OLD = for_study/attention_ftz 의 주석판 ftz_attention.py와 비교한다. 코드는 루트 것과 같다)
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent                  # attention_ftz/attention_ftz_P0
OLD = HERE.parent                                       # attention_ftz (기존 ftz_attention.py)
COMMON = HERE.parent.parent                             # 프로젝트 폴더
for p in (COMMON, OLD):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch

import ftz_attention as old                             # 기존 함수 (비교 기준)
import ftz_attention_p0 as new
from ftz_attention_p0 import CONDITIONS, STATS, X_SUB_END, fp16_ftz_attention, fp16_softmax


class FakeAttentionModule:
    """fp16_ftz_attention이 module에서 쓰는 속성만 가진 가짜 층."""
    def __init__(self, groups: int, layer_idx: int = 0):
        self.num_key_value_groups = groups
        self.layer_idx = layer_idx


def run_new(module, q, k, v, cond, chunk):
    new.configure(attn_chunk=chunk)
    c = CONDITIONS[cond]
    out, _ = fp16_ftz_attention(module, q, k, v, None, q.shape[-1] ** -0.5,
                                ftz_prob=c.ftz_prob, renorm=c.renorm, label=f"{c.label}@{chunk}")
    return out


def run_old(module, q, k, v, ftz_prob, chunk):
    old.configure(attn_chunk=chunk)
    out, _ = old.fp16_ftz_attention(module, q, k, v, None, q.shape[-1] ** -0.5,
                                    ftz_exp=False, ftz_prob=ftz_prob, label="old")
    return out


# [공부용] 표준편차 6인 점수 → softmax가 뾰족해져 2^-14보다 작은 확률이 많이 생긴다 (검사용 인위적 분포).
def causal_scores(heads, length, device):
    s = torch.randn(1, heads, length, length, device=device) * 6      # 뾰족한 분포 → subnormal 확률이 생김
    cols = torch.arange(length, device=device)
    return s.masked_fill(cols[None, :] > cols[:, None], float("-inf"))


def unit_check(device: str) -> bool:
    print("=== 1부: 가짜 텐서 (모델 없이) ===")
    torch.manual_seed(0)
    heads, kv_heads, length, dim = 6, 2, 300, 64          # 300 = 조각 크기의 배수가 아닌 길이
    module = FakeAttentionModule(heads // kv_heads)
    q = (torch.randn(1, heads, length, dim, device=device) * 3).half()
    k = torch.randn(1, kv_heads, length, dim, device=device).half()
    v = torch.randn(1, kv_heads, length, dim, device=device).half()
    ok = True

    def report(name, good, text):
        nonlocal ok
        ok &= bool(good)
        print(f"{name} {text} → {'통과' if good else '실패'}")

    # ① 기존 함수와 비트 단위로 같은가
    STATS.reset()
    STATS.keep_rows = True
    out_n = run_new(module, q, k, v, "noftz", 128)
    rows_n = STATS.take_rows()
    out_p = run_new(module, q, k, v, "ftz_prob", 128)
    STATS.take_rows()
    out_r = run_new(module, q, k, v, "ftz_prob_rn", 128)
    STATS.take_rows()
    STATS.keep_rows = False
    same_n = torch.equal(out_n, run_old(module, q, k, v, False, 128))
    same_p = torch.equal(out_p, run_old(module, q, k, v, True, 128))
    ch_r = (out_r.float() - out_p.float()).abs().max().item()
    report("①", same_n and same_p and ch_r > 0,
           f"noftz = 기존 fp16_attn: {same_n}, prob = 기존 fp16_attn_ftz_prob: {same_p}, "
           f"prob_rn ↔ prob 출력 최대 차이 {ch_r:.2e}")

    # ② 재정규화: 줄 합
    s = causal_scores(heads, length, device)
    p_n, x, _, sub_prob, p0 = fp16_softmax(s, ftz_prob=False, renorm=False)
    p_p, *_ = fp16_softmax(s, ftz_prob=True, renorm=False)
    p_r, *_ = fp16_softmax(s, ftz_prob=True, renorm=True)
    sum_x = x.float().sum(-1)
    err_p = (p_p.float().sum(-1) - (sum_x - p0)).abs().max().item()     # FTZ 후 합 = FTZ 전 합 − P0
    err_n = (sum_x - 1).abs().max().item()                              # FTZ 없이도 생기는 FP16 반올림 오차
    err_r = (p_r.float().sum(-1) - 1).abs().max().item()
    report("②", sub_prob.any() and err_p < 1e-5 and err_r <= err_n + 1e-3,
           f"줄당 subnormal 평균 {sub_prob.sum(-1).float().mean():.1f}개, P0 최대 {p0.max():.2e} | "
           f"prob 합 − (1−P0) 최대 {err_p:.1e} | 합−1 최대: noftz {err_n:.1e}, prob_rn {err_r:.1e}")

    # ③ 통계 일관성 (noftz, chunk 128)
    st = STATS.as_dict()
    c = st[f"{CONDITIONS['noftz'].label}@128"]["0"]
    values = torch.arange(len(c["x_pmf"]), dtype=torch.int16).view(torch.float16).double()
    pmf = torch.tensor(c["x_pmf"], dtype=torch.float64)
    sub_cnt = int(pmf[1:X_SUB_END].sum())
    sub_mass = (pmf[1:X_SUB_END] * values[1:X_SUB_END]).sum().item()
    rows_sum = rows_n[0].double().sum().item()
    valid = heads * length * (length + 1) // 2                        # causal 자리 제외한 유효 가중치 수
    good = (int(pmf.sum()) == valid and sub_cnt == c["sub_prob"]
            and math.isclose(sub_mass, c["p0_sum"], rel_tol=1e-6)
            and c["p0_rows"] == heads * length and rows_n[0].shape == (heads, length)
            and math.isclose(rows_sum, c["p0_sum"], rel_tol=1e-6)
            and sum(c["p0_pos_cnt"]) == heads * length)
    report("③", good,
           f"X 개수 {int(pmf.sum()):,} (기대 {valid:,}), subnormal {sub_cnt:,} = sub_prob {c['sub_prob']:,}, "
           f"Σsub X {sub_mass:.6e} vs ΣP0 {c['p0_sum']:.6e}, rows 합 {rows_sum:.6e}")

    # ④ 조각 크기를 바꿔도 같은가
    out_n64 = run_new(module, q, k, v, "noftz", 64)
    out_n1k = run_new(module, q, k, v, "noftz", 1024)
    st = STATS.as_dict()
    lab = CONDITIONS["noftz"].label
    c64, c1k = st[f"{lab}@64"]["0"], st[f"{lab}@1024"]["0"]
    # 행렬곱 크기가 달라 점수의 마지막 비트가 달라질 수 있으므로 기존 check_attention.py처럼 허용 오차로 비교
    diff_out = max((out_n64.float() - out_n.float()).abs().max().item(),
                   (out_n1k.float() - out_n.float()).abs().max().item())
    diff_sub = max(abs(c64["sub_prob"] - c["sub_prob"]), abs(c1k["sub_prob"] - c["sub_prob"]))
    good = (diff_out < 1e-3 and diff_sub <= max(1, c["sub_prob"] // 1000)
            and sum(c64["x_pmf"]) == sum(c["x_pmf"]) == sum(c1k["x_pmf"])
            and math.isclose(c64["p0_sum"], c["p0_sum"], rel_tol=1e-3)
            and math.isclose(c1k["p0_sum"], c["p0_sum"], rel_tol=1e-3))
    report("④", good, f"조각 64/128/1024: 출력 최대 차이 {diff_out:.2e}, sub_prob 차이 {diff_sub}, "
                      f"ΣP0 {c64['p0_sum']:.6e} / {c['p0_sum']:.6e} / {c1k['p0_sum']:.6e}")
    return ok


def model_check(args) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== 2부: 실제 모델 ({args.model}, {args.device}, {args.dtype}) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=args.dtype, device_map={"": args.device},
                                                 attn_implementation="sdpa")
    model.eval()
    text = ("The tower is 324 metres tall, about the same height as an 81-storey building, "
            "and the tallest structure in Paris. Its base is square, measuring 125 metres on each side. ") * 4
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[:, :args.tokens].to(args.device)
    targets = ids[0, 1:]
    names = [old.CONDITIONS["noftz"].name, old.CONDITIONS["ftz_prob"].name, *(c.name for c in CONDITIONS.values())]
    results = {}
    STATS.reset()
    with torch.inference_mode():
        for name in names:
            model.set_attn_implementation(name)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            nll = torch.logsumexp(logits, -1) - logits.gather(-1, targets[:, None]).squeeze(-1)
            results[name] = (logits, math.exp(nll.mean().item()))
            print(f"  {name:<22} FP32 PPL {results[name][1]:.6f}")
    for a, b in ((old.CONDITIONS["noftz"].name, CONDITIONS["noftz"].name),
                 (old.CONDITIONS["ftz_prob"].name, CONDITIONS["ftz_prob"].name)):
        same = torch.equal(results[a][0], results[b][0])
        print(f"  {a} ↔ {b}: logits {'완전히 같음 (통과)' if same else '다름 (실패)'}")
    d = (results[CONDITIONS["ftz_prob_rn"].name][0] - results[CONDITIONS["ftz_prob"].name][0]).abs().max().item()
    print(f"  logits 최대 차이 prob ↔ prob_rn: {d:.4f}   (재정규화의 영향)")
    for label, layers in STATS.as_dict().items():
        p0 = sum(c["p0_sum"] for c in layers.values()) / sum(c["p0_rows"] for c in layers.values())
        print(f"  {label:<17} {len(layers)}개 층 평균 P0 {p0:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ftz_attention_p0.py 검증")
    parser.add_argument("--model-check", action="store_true", help="2부(실제 모델 비교)도 실행")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--tokens", type=int, default=128, help="2부 입력 토큰 수")
    args = parser.parse_args()
    ok = unit_check(args.device)
    print("1부 결과:", "모두 통과" if ok else "실패 있음")
    if args.model_check:
        model_check(args)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
