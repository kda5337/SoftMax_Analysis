# ============================================================================
# check_attention.py : 본 실험 전에 ftz_attention.py가 올바른지 확인
#   실행 (for_study 폴더에서):
#     uv run attention_ftz/check_attention.py                 # 1부만: 가짜 텐서, 모델 없이 (CPU 가능, 몇 초)
#     uv run attention_ftz/check_attention.py --model-check   # 1부 + 2부: 실제 모델로 짧은 입력 비교
# ----------------------------------------------------------------------------
# 1부 (모델 없이)
#   ① 조건 A 함수 출력 ≈ PyTorch scaled_dot_product_attention(causal, FP32 기준)  → causal·GQA·scale 구현 확인
#   ② query 조각 크기(attn_chunk)를 바꿔도 출력이 같다                         → 조각 처리 확인
#   ③ 조건 B에서 FTZ로 0이 된 값이 실제로 생기고, 그 수가 조건 A의 subnormal 수와 맞다
#   ④ 1차만·2차만 조건: FTZ 전 개수가 A와 맞고(층 하나라 정확히 같음), 출력이 A와 달라진다
# 2부 (--model-check, 모델 다운로드·로딩 필요)
#   같은 짧은 입력에 대해 sdpa와 등록된 모든 조건의 logits와 FP32 PPL을 비교한다.
#   sdpa ↔ fp16_attn 차이는 FP16 반올림 수준이어야 하고, fp16_attn ↔ 각 FTZ 조건 차이가 FTZ의 영향이다.
# ============================================================================
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

COMMON = Path(__file__).resolve().parent.parent
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import torch
import torch.nn.functional as F

import ftz_attention
from ftz_attention import CONDITIONS, LABEL_FTZ, LABEL_NOFTZ, NAME_NOFTZ, STATS, fp16_ftz_attention


class FakeAttentionModule:
    """fp16_ftz_attention이 module에서 쓰는 속성만 가진 가짜 층."""
    def __init__(self, groups: int, layer_idx: int = 0):
        self.num_key_value_groups = groups
        self.layer_idx = layer_idx


def run(module, q, k, v, *, ftz_exp, ftz_prob, label, chunk):
    ftz_attention.configure(attn_chunk=chunk)
    out, _ = fp16_ftz_attention(module, q, k, v, None, q.shape[-1] ** -0.5,
                                ftz_exp=ftz_exp, ftz_prob=ftz_prob, label=label)
    return out


def unit_check(device: str) -> bool:
    print("=== 1부: 가짜 텐서 (모델 없이) ===")
    torch.manual_seed(0)
    heads, kv_heads, length, dim = 6, 2, 300, 64          # 300 = 조각 크기의 배수가 아닌 길이
    module = FakeAttentionModule(heads // kv_heads)
    # 분포가 뾰족해지도록 q를 키운다 → softmax에 아주 작은 확률이 생겨 FTZ가 실제로 일어남
    q = (torch.randn(1, heads, length, dim, device=device) * 3).half()
    k = torch.randn(1, kv_heads, length, dim, device=device).half()
    v = torch.randn(1, kv_heads, length, dim, device=device).half()
    ok = True

    # ① 기준: FP32 SDPA (causal). GQA는 key/value를 헤드 수만큼 반복해서 맞춘다.
    k_rep = k.float().repeat_interleave(heads // kv_heads, dim=1)
    v_rep = v.float().repeat_interleave(heads // kv_heads, dim=1)
    ref = F.scaled_dot_product_attention(q.float(), k_rep, v_rep, is_causal=True).transpose(1, 2)
    STATS.reset()
    out_a = run(module, q, k, v, ftz_exp=False, ftz_prob=False, label=LABEL_NOFTZ, chunk=128)
    diff = (out_a.float() - ref).abs().max().item()
    good = diff < 2e-2
    ok &= good
    print(f"① 조건 A vs FP32 SDPA: 최대 차이 {diff:.2e} (FP16 반올림 수준이면 통과) → {'통과' if good else '실패'}")

    # ② 조각 크기를 바꿔도 같은가
    out_a64 = run(module, q, k, v, ftz_exp=False, ftz_prob=False, label="chunk_check", chunk=64)
    out_a1k = run(module, q, k, v, ftz_exp=False, ftz_prob=False, label="chunk_check", chunk=1024)
    diff_chunk = max((out_a64.float() - out_a.float()).abs().max().item(),
                     (out_a1k.float() - out_a.float()).abs().max().item())
    good = diff_chunk < 1e-3
    ok &= good
    print(f"② 조각 64/128/1024 사이 최대 차이 {diff_chunk:.2e} → {'통과' if good else '실패'}")

    # ③ FTZ가 실제로 일어나는가
    out_b = run(module, q, k, v, ftz_exp=True, ftz_prob=True, label=LABEL_FTZ, chunk=128)
    stats = STATS.as_dict()
    a, b = stats[LABEL_NOFTZ]["0"], stats[LABEL_FTZ]["0"]
    changed = (out_b.float() - out_a.float()).abs().max().item()
    # 1차 FTZ 대상(e의 subnormal)은 FTZ 전에 세므로 A와 B가 같아야 한다
    good = b["sub_exp"] > 0 and b["sub_prob"] > 0 and a["sub_exp"] == b["sub_exp"]
    ok &= good
    print(f"③ subnormal 수  A: e {a['sub_exp']:,} / p {a['sub_prob']:,}   "
          f"B(FTZ로 0이 됨): e {b['sub_exp']:,} / p {b['sub_prob']:,}   출력 최대 변화 {changed:.2e} "
          f"→ {'통과' if good else '실패'}")

    # ④ 1차만·2차만 조건 (층 하나짜리 가짜 텐서라 FTZ 전 개수가 A와 정확히 같아야 한다)
    lab_e, lab_p = CONDITIONS["ftz_exp"].label, CONDITIONS["ftz_prob"].label
    out_e = run(module, q, k, v, ftz_exp=True, ftz_prob=False, label=lab_e, chunk=128)
    out_p = run(module, q, k, v, ftz_exp=False, ftz_prob=True, label=lab_p, chunk=128)
    stats = STATS.as_dict()
    e1, p1 = stats[lab_e]["0"], stats[lab_p]["0"]
    ch_e = (out_e.float() - out_a.float()).abs().max().item()
    ch_p = (out_p.float() - out_a.float()).abs().max().item()
    good = (e1["sub_exp"] == a["sub_exp"]                                          # 1차만: FTZ 전 e 개수 = A
            and p1["sub_exp"] == a["sub_exp"] and p1["sub_prob"] == a["sub_prob"]  # 2차만: e 그대로 → p도 A와 같음
            and ch_e > 0 and ch_p > 0)                                             # 둘 다 출력이 실제로 바뀜
    ok &= good
    print(f"④ 1차만: e {e1['sub_exp']:,}(0이 됨) / p {e1['sub_prob']:,}(남음)  출력 변화 {ch_e:.2e}   "
          f"2차만: e {p1['sub_exp']:,}(셈만) / p {p1['sub_prob']:,}(0이 됨)  출력 변화 {ch_p:.2e} "
          f"→ {'통과' if good else '실패'}")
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
    results = {}
    STATS.reset()
    with torch.inference_mode():
        for name in ("sdpa", *(c.name for c in CONDITIONS.values())):
            model.set_attn_implementation(name)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            nll = torch.logsumexp(logits, -1) - logits.gather(-1, targets[:, None]).squeeze(-1)
            results[name] = (logits, math.exp(nll.mean().item()))
            print(f"  {name:<14} 실제 attention={model.config._attn_implementation:<14} FP32 PPL {results[name][1]:.6f}")
    d1 = (results[NAME_NOFTZ][0] - results["sdpa"][0]).abs().max().item()
    print(f"  logits 최대 차이  sdpa ↔ {NAME_NOFTZ}: {d1:.4f}   (구현 차이 + FP16 반올림, 작아야 함)")
    for c in CONDITIONS.values():
        if c.name == NAME_NOFTZ:
            continue
        d = (results[c.name][0] - results[NAME_NOFTZ][0]).abs().max().item()
        print(f"  logits 최대 차이  {NAME_NOFTZ} ↔ {c.name}: {d:.4f}   (attention FTZ의 영향)")
    for label, layers in STATS.as_dict().items():
        sub_e = sum(c["sub_exp"] for c in layers.values())
        sub_p = sum(c["sub_prob"] for c in layers.values())
        print(f"  {label:<11} {len(layers)}개 층 합계 subnormal  e {sub_e:,}  p {sub_p:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ftz_attention.py 검증")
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
