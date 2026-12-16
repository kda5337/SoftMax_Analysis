"""logits / temperature -> softmax -> subnormal FTZ -> top-p -> 샘플링.

실행: uv run post_softmax_ftz.py --prompt "Once upon a time"
비교 기준: uv run post_softmax_ftz.py --no-ftz
확률 자료형 기본값은 FP16입니다(FTZ 범위: 0 < p < 2^-14 ≈ 6.1035e-5).
다른 형식 비교: uv run post_softmax_ftz.py --prob-dtype float32

모델/attention/전역 부동소수점 설정은 변경하지 않습니다. 학습 코드는 아닙니다.
단일 프롬프트, do_sample=True, temperature=0.6, top_p=0.9가 기본입니다.
FTZ 이후 남은 질량을 재정규화하여 top-p 후보를 결정합니다.
top-k, beam search, repetition penalty 등은 적용하지 않습니다.
"""

import argparse
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from device_utils import DEVICE_CHOICES, resolve_device

def post_softmax_ftz(probabilities: torch.Tensor) -> torch.Tensor:
    """0 < p < finfo(p.dtype).tiny인 원소만 0으로 치환합니다.

    입력을 변경하지 않으며 재정규화하지 않습니다. tiny 자체는 정상수라
    보존합니다. 하드웨어/softmax에서 이미 0이 된 값은 복원할 수 없습니다.
    """
    if not probabilities.is_floating_point():
        raise TypeError("확률은 부동소수점 텐서여야 합니다.")
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("확률에 음수, NaN 또는 Inf가 있습니다.")
    tiny = torch.finfo(probabilities.dtype).tiny
    subnormal = (probabilities > 0) & (probabilities < tiny)
    return probabilities.masked_fill(subnormal, 0.0)


def top_p_probabilities(weights, top_p=0.9):
    """FTZ 후 확률을 정규화하고 누적 top-p 후보만 남겨 다시 정규화합니다."""
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p는 0 초과 1 이하이어야 합니다.")
    if weights.ndim != 2 or weights.shape[-1] == 0:
        raise ValueError("확률의 shape은 [batch, vocab]이어야 합니다.")
    # 저정밀 재정규화에서의 반올림을 줄이고 FTZ가 만든 0을 보존합니다.
    probabilities = weights.to(torch.float64)
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("유효하지 않은 확률입니다.")
    mass = probabilities.sum(dim=-1, keepdim=True)
    if (mass <= 0).any():
        raise ValueError("FTZ 후 남은 확률 질량이 0입니다. 확률 dtype을 확인하세요.")
    probabilities = probabilities / mass
    if top_p < 1:
        sorted_probs, indices = probabilities.sort(dim=-1, descending=True, stable=True)
        # 누적 확률이 top-p에 도달하게 만드는 토큰까지 포함합니다.
        cumulative = sorted_probs.cumsum(dim=-1)
        remove = torch.zeros_like(sorted_probs, dtype=torch.bool)
        remove[:, 1:] = cumulative[:, :-1] >= top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probabilities = torch.zeros_like(probabilities).scatter(-1, indices, sorted_probs)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    return probabilities


def select_next_token(logits, *, probability_dtype=torch.float16,
                      temperature=0.6, top_p=0.9, apply_ftz=True, generator=None):
    """FTZ와 top-p 적용 후 확률 기반으로 토큰을 추출하고 FTZ 통계를 반환합니다."""
    if logits.ndim != 2 or logits.shape[-1] == 0:
        raise ValueError("logits의 shape은 [batch, vocab]이어야 합니다.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature는 유한한 양수여야 합니다.")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p는 0 초과 1 이하이어야 합니다.")
    if probability_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("지원하지 않는 확률 자료형입니다.")
    # 모델 가중치 dtype과 확률 dtype을 분리합니다. 기본 FP16(FTZ 기준 2^-14).
    work_dtype = torch.float64 if probability_dtype == torch.float64 else torch.float32
    scores = logits.to(work_dtype) / temperature
    probabilities = torch.softmax(scores, dim=-1, dtype=probability_dtype)
    weights = post_softmax_ftz(probabilities) if apply_ftz else probabilities
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("softmax 출력에 유효하지 않은 확률이 있습니다.")

    # FP16 임계값은 6.1035e-5: 균등한 큰 어휘 분포에서는 모두 제거될 수
    # 있습니다. 원본 분포로 조용히 복귀하지 않고 실험 실패를 알립니다.
    if (weights.amax(dim=-1) <= 0).any():
        raise ValueError("FTZ 후 남은 확률 질량이 0입니다. 확률 dtype을 확인하세요.")
    removed = (probabilities > 0) & (weights == 0)
    statistics = {
        "flushed_count": removed.sum(dim=-1),
        "removed_mass": probabilities.to(torch.float64).masked_fill(~removed, 0).sum(dim=-1),
    }
    sampling_probs = top_p_probabilities(weights, top_p)
    token = torch.multinomial(sampling_probs, num_samples=1, generator=generator)
    return token, statistics


@torch.inference_mode()
def generate_with_ftz(model, tokenizer, prompt, *, max_new_tokens=64,
                      probability_dtype=torch.float16, temperature=0.6,
                      top_p=0.9, apply_ftz=True, seed=42):
    """KV cache를 이용한 단일 프롬프트 생성. 새 토큰 ID와 단계별 통계 반환."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens는 0 이상이어야 합니다.")
    device = model.get_input_embeddings().weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids, attention_mask = inputs.input_ids, inputs.attention_mask
    if input_ids.shape[-1] == 0:
        raise ValueError("프롬프트에 토큰이 없습니다.")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    past_key_values = None
    generated, history = [], []
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                            past_key_values=past_key_values, use_cache=True,
                            return_dict=True)
            token, stats = select_next_token(
                outputs.logits[:, -1, :], probability_dtype=probability_dtype,
                temperature=temperature, top_p=top_p, apply_ftz=apply_ftz,
                generator=generator,
            )
            token_id = token.item()
            generated.append(token_id)
            history.append({key: value.item() for key, value in stats.items()})
            if token_id in eos_ids:
                break
            past_key_values = outputs.past_key_values
            if past_key_values is None:
                raise RuntimeError("모델에서 KV cache를 반환하지 않았습니다.")
            input_ids = token
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((1, 1))], dim=-1
            )
    finally:
        model.train(was_training)
    return generated, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu")
    parser.add_argument("--model-dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--prob-dtype", choices=["float16", "float32", "bfloat16", "float64"], default="float16",
                        help="softmax 확률 자료형. FTZ 기준은 이 자료형의 finfo.tiny (기본 float16: 2^-14)")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42, help="결과 비교용 난수 seed")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--no-ftz", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 0 or not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("토큰 수는 0 이상, temperature는 유한한 양수여야 합니다.")
    if not math.isfinite(args.top_p) or not 0 < args.top_p <= 1:
        parser.error("top-p는 0 초과 1 이하이어야 합니다.")
    # 직접 cuda를 지정했는데 GPU가 없으면 멈추고, auto는 GPU가 있으면 사용합니다.
    args.device = resolve_device(args.device, strict=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.model_dtype, device_map={"": args.device},
        low_cpu_mem_usage=True,
    )
    probability_dtype = getattr(torch, args.prob_dtype)
    print(f"입력 프롬프트: {args.prompt}")
    print(f"do_sample=True, temperature={args.temperature}, top_p={args.top_p}, seed={args.seed}")
    print(f"FTZ={not args.no_ftz}, probability_dtype={probability_dtype}, "
          f"tiny={torch.finfo(probability_dtype).tiny:.8e}")
    tokens, history = generate_with_ftz(
        model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
        probability_dtype=probability_dtype, temperature=args.temperature,
        top_p=args.top_p, apply_ftz=not args.no_ftz, seed=args.seed,
    )
    print("\n생성 결과:", tokenizer.decode(tokens, skip_special_tokens=True))
    for step, stats in enumerate(history, 1):
        print(f"step={step} flushed={stats['flushed_count']} "
              f"removed_mass={stats['removed_mass']:.8e}")


if __name__ == "__main__":
    main()
