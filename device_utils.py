"""실행 장치(GPU/CPU)와 모델 자료형을 고르는 공통 도우미.

규칙
- "auto": CUDA GPU가 탐지되면 cuda, 아니면 cpu.
- 명령줄에서 직접 "cuda"를 지정했는데 GPU가 없으면 오류로 멈춥니다(의도와 다른 실행 방지).
- config.yaml 등 기본값으로 들어온 "cuda"는 선호로 보고, GPU가 없으면 경고 후 cpu로 전환합니다.
- cpu에서 float16 가중치는 매우 느리거나 일부 연산이 지원되지 않으므로, 기본값에서 온
  float16은 cpu 전환 시 float32로 바꿉니다. 명령줄에서 직접 지정한 값은 그대로 둡니다.
"""

from __future__ import annotations

DEVICE_CHOICES = ("auto", "cuda", "cpu")


def resolve_device(requested: str, *, strict: bool) -> str:
    import torch

    if requested not in DEVICE_CHOICES:
        raise SystemExit(f"알 수 없는 장치: {requested!r} (가능: {', '.join(DEVICE_CHOICES)})")
    has_gpu = torch.cuda.is_available()
    if requested == "auto":
        device = "cuda" if has_gpu else "cpu"
    elif requested == "cuda" and not has_gpu:
        if strict:
            raise SystemExit("CUDA GPU를 찾을 수 없습니다. --device auto 또는 --device cpu를 사용하거나 "
                             "CUDA용 PyTorch를 설치하세요.")
        print("[주의] 설정은 cuda이지만 GPU를 찾을 수 없어 cpu로 전환합니다.", flush=True)
        device = "cpu"
    else:
        device = requested
    describe_device(device)
    return device


def resolve_dtype(dtype: str, device: str, *, from_default: bool) -> str:
    if device == "cpu" and dtype == "float16":
        if from_default:
            print("[주의] cpu에서는 float16 가중치가 매우 느려 float32로 바꿉니다. "
                  "유지하려면 --dtype float16을 직접 지정하세요.", flush=True)
            return "float32"
        print("[주의] cpu에서 float16 가중치는 매우 느릴 수 있습니다.", flush=True)
    if device == "cuda" and dtype == "bfloat16":
        import torch

        if not torch.cuda.is_bf16_supported():
            print("[주의] 이 GPU는 bfloat16을 지원하지 않을 수 있습니다. float16을 고려하세요.", flush=True)
    return dtype


def describe_device(device: str) -> None:
    import torch

    if device == "cuda":
        index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        print(f"장치: GPU {index} {props.name} ({props.total_memory / 1024**3:.1f} GiB)", flush=True)
    else:
        reason = "" if torch.cuda.is_available() else " (CUDA GPU 미탐지)"
        print(f"장치: CPU{reason}", flush=True)
