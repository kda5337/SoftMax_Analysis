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
    heads, kv_heads, length, dim = 6, 2, 300, 64
    module = FakeAttentionModule(heads // kv_heads)
    q = (torch.randn(1, heads, length, dim, device=device) * 3).half()
    k = torch.randn(1, kv_heads, length, dim, device=device).half()
    v = torch.randn(1, kv_heads, length, dim, device=device).half()
    ok = True

    k_rep = k.float().repeat_interleave(heads // kv_heads, dim=1)
    v_rep = v.float().repeat_interleave(heads // kv_heads, dim=1)
    ref = F.scaled_dot_product_attention(q.float(), k_rep, v_rep, is_causal=True).transpose(1, 2)
    STATS.reset()
    out_a = run(module, q, k, v, ftz_exp=False, ftz_prob=False, label=LABEL_NOFTZ, chunk=128)
    diff = (out_a.float() - ref).abs().max().item()
    good = diff < 2e-2
    ok &= good
    print(f"① 조건 A vs FP32 SDPA: 최대 차이 {diff:.2e} (FP16 반올림 수준이면 통과) → {'통과' if good else '실패'}")

    out_a64 = run(module, q, k, v, ftz_exp=False, ftz_prob=False, label="chunk_check", chunk=64)
    out_a1k = run(module, q, k, v, ftz_exp=False, ftz_prob=False, label="chunk_check", chunk=1024)
    diff_chunk = max((out_a64.float() - out_a.float()).abs().max().item(),
                     (out_a1k.float() - out_a.float()).abs().max().item())
    good = diff_chunk < 1e-3
    ok &= good
    print(f"② 조각 64/128/1024 사이 최대 차이 {diff_chunk:.2e} → {'통과' if good else '실패'}")

    out_b = run(module, q, k, v, ftz_exp=True, ftz_prob=True, label=LABEL_FTZ, chunk=128)
    stats = STATS.as_dict()
    a, b = stats[LABEL_NOFTZ]["0"], stats[LABEL_FTZ]["0"]
    changed = (out_b.float() - out_a.float()).abs().max().item()
    good = b["sub_exp"] > 0 and b["sub_prob"] > 0 and a["sub_exp"] == b["sub_exp"]
    ok &= good
    print(f"③ subnormal 수  A: e {a['sub_exp']:,} / p {a['sub_prob']:,}   "
          f"B(FTZ로 0이 됨): e {b['sub_exp']:,} / p {b['sub_prob']:,}   출력 최대 변화 {changed:.2e} "
          f"→ {'통과' if good else '실패'}")

    # ④ 1차만·2차만 (층 하나라 FTZ 전 개수가 A와 정확히 같아야 함)
    lab_e, lab_p = CONDITIONS["ftz_exp"].label, CONDITIONS["ftz_prob"].label
    out_e = run(module, q, k, v, ftz_exp=True, ftz_prob=False, label=lab_e, chunk=128)
    out_p = run(module, q, k, v, ftz_exp=False, ftz_prob=True, label=lab_p, chunk=128)
    stats = STATS.as_dict()
    e1, p1 = stats[lab_e]["0"], stats[lab_p]["0"]
    ch_e = (out_e.float() - out_a.float()).abs().max().item()
    ch_p = (out_p.float() - out_a.float()).abs().max().item()
    good = (e1["sub_exp"] == a["sub_exp"]
            and p1["sub_exp"] == a["sub_exp"] and p1["sub_prob"] == a["sub_prob"]
            and ch_e > 0 and ch_p > 0)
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
