import argparse
import math
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from device_utils import DEVICE_CHOICES, resolve_device

def ftz(probabilities: torch.Tensor) -> torch.Tensor:
    if not probabilities.is_floating_point():
        raise TypeError("확률은 부동소수점 텐서여야 합니다.")
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("확률에 음수, NaN 또는 Inf가 있습니다.")

    tiny = torch.finfo(probabilities.dtype).tiny
    subnormal = (probabilities > 0) & (probabilities < tiny)
    return probabilities.masked_fill(subnormal, 0.0)


def top_p_probabilities(weights, top_p=0.9):
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p는 0 초과 1 이하이어야 합니다.")
    if weights.ndim != 2 or weights.shape[-1] == 0:
        raise ValueError("확률의 shape은 [batch, vocab]이어야 합니다.")
    
    probabilities = weights.to(torch.float64)
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("유효하지 않은 확률입니다.")
    mass = probabilities.sum(dim=-1, keepdim=True)
    if (mass <= 0).any():
        raise ValueError("FTZ 후 남은 확률 질량이 0입니다. 확률 dtype을 확인하세요.")
    probabilities = probabilities / mass
    if top_p < 1:
        sorted_probs, indices = probabilities.sort(dim=-1, descending=True, stable=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        remove = torch.zeros_like(sorted_probs, dtype=torch.bool)
        remove[:, 1:] = cumulative[:, :-1] >= top_p
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probabilities = torch.zeros_like(probabilities).scatter(-1, indices, sorted_probs)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    return probabilities


def select_next_token(logits, *, probability_dtype=torch.float16,
                      temperature=0.6, top_p=0.9, apply_ftz=True, generator=None):
    if logits.ndim != 2 or logits.shape[-1] == 0:
        raise ValueError("logits의 shape은 [batch, vocab]이어야 합니다.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature는 유한한 양수여야 합니다.")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p는 0 초과 1 이하이어야 합니다.")
    if probability_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("지원하지 않는 확률 자료형입니다.")
    work_dtype = torch.float64 if probability_dtype == torch.float64 else torch.float32
    scores = logits.to(work_dtype) / temperature
    probabilities = torch.softmax(scores, dim=-1, dtype=probability_dtype)
    weights = ftz(probabilities) if apply_ftz else probabilities
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("softmax 출력에 유효하지 않은 확률이 있습니다.")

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
    args.device = resolve_device(args.device, strict=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.model_dtype, device_map={"": args.device},
        low_cpu_mem_usage=True,)
    
    probability_dtype = getattr(torch, args.prob_dtype)
    print(f"입력 프롬프트: {args.prompt}")
    print(f"do_sample=True, temperature={args.temperature}, top_p={args.top_p}, seed={args.seed}")
    print(f"FTZ={not args.no_ftz}, probability_dtype={probability_dtype}, "
          f"tiny={torch.finfo(probability_dtype).tiny:.8e}")
    tokens, history = generate_with_ftz(
        model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
        probability_dtype=probability_dtype, temperature=args.temperature,
        top_p=args.top_p, apply_ftz=not args.no_ftz, seed=args.seed,)
    
    print("\n생성 결과:", tokenizer.decode(tokens, skip_special_tokens=True))
    for step, stats in enumerate(history, 1):
        print(f"step={step} flushed={stats['flushed_count']} "
              f"removed_mass={stats['removed_mass']:.8e}")


if __name__ == "__main__":
    main()
