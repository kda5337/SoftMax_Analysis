"""Llama 3.2 3B의 실제 가중치를 로드하고 파라미터를 확인합니다.

준비: uv sync && uv run hf auth login (For_Anyone_New.md 참고)
실행: uv run inspect_llamma_parameters.py
예시: uv run inspect_llamma_parameters.py --filter layers.0 --values 8

Hugging Face에서 모델 접근 승인을 먼저 받아야 합니다.
최초 실행 시 수 GB의 가중치를 다운로드합니다. GPU가 탐지되면 GPU에, 없으면 CPU에
로딩합니다(CPU는 충분한 RAM 필요). --device로 직접 지정할 수 있습니다.
학습이나 LoRA 적용은 수행하지 않습니다.
"""

import argparse

from device_utils import DEVICE_CHOICES, resolve_device

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B",
                        help="Hugging Face 모델 ID 또는 로컬 모델 폴더")
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto",
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"],
                        default="auto", help="auto: 체크포인트의 자료형 사용")
    parser.add_argument("--filter", default="", help="이름에 이 문자열이 포함된 파라미터만 출력")
    parser.add_argument("--values", type=int, default=5,
                        help="각 파라미터에서 출력할 실제 값 개수 (0이면 생략)")
    args = parser.parse_args()
    if args.values < 0:
        parser.error("--values는 0 이상이어야 합니다.")
    return args


def show_parameters(model, name_filter="", value_count=5):
    """동일한 Parameter 객체가 공유되면 한 번만 집계합니다."""
    total = trainable = storage_bytes = matched = 0
    print("\n이름 | shape | dtype | device | requires_grad | 원소 수")
    print("-" * 110)
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        trainable += count if parameter.requires_grad else 0
        storage_bytes += count * parameter.element_size()
        if name_filter not in name:
            continue
        matched += 1
        print(f"{name} | {tuple(parameter.shape)} | {parameter.dtype} | "
              f"{parameter.device} | {parameter.requires_grad} | {count:,}")
        if value_count:
            # 전체 텐서를 복사하지 않고 앞부분만 CPU로 가져옵니다.
            values = parameter.detach().reshape(-1)[:value_count].float().cpu().tolist()
            print(f"  실제 값 (앞 {len(values)}개): {values}")

    print(f"\n출력된 파라미터 텐서 수: {matched:,}")
    print(f"전체 모델 파라미터 수: {total:,}")
    print(f"학습 가능한 파라미터 수: {trainable:,}")
    if total:
        print(f"학습 가능한 비율: {100 * trainable / total:.2f}%")
    print(f"파라미터 메모리: {storage_bytes / 1024**3:.2f} GiB")
    print("※ 메모리 집계에는 버퍼, 활성값, 그래디언트, 옵티마이저 상태가 포함되지 않습니다.")
    print("※ 집계는 필터와 무관하게 전체 모델 기준입니다.")
    print("※ requires_grad는 그래디언트 계산 여부이며, 실제 학습 수행 여부가 아닙니다.")


def main():
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM

    args.device = resolve_device(args.device, strict=True)

    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype})", flush=True)
    # hf auth login으로 저장한 인증 정보 또는 HF_TOKEN 환경변수를 자동 사용합니다.
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=args.dtype,
        device_map={"": args.device},
        low_cpu_mem_usage=True,
    )
    model.eval()  # eval()은 requires_grad를 False로 변경하지 않습니다.
    config = model.config
    print(f"\n모델 유형: {config.model_type}")
    print(f"레이어 수: {config.num_hidden_layers}")
    print(f"은닉 차원: {config.hidden_size}")
    print(f"어텐션 헤드 수: {config.num_attention_heads}")
    print(f"KV 헤드 수: {config.num_key_value_heads}")
    print(f"어휘 크기: {config.vocab_size:,}")
    show_parameters(model, args.filter, args.values)


if __name__ == "__main__":
    main()
