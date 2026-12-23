from __future__ import annotations
from pathlib import Path
from eval_scoring import COMPARE, LABELS, PROB_DTYPE
import transformers

import hashlib
import json
import math
import platform
import subprocess
import sys
import torch
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = next((p for p in Path(__file__).resolve().parents if (p / "uv.lock").exists()), ROOT)
MEANING = {"ref_fp32": "FP32 log_softmax (정확한 PPL)",
           "no_ftz": "FP16 softmax, FTZ 끔",
           "exp_post_ftz": "FP16 softmax, e_i·p_i 두 번 FTZ"}


def fmt(x) -> str:
    return "inf" if x is None or not math.isfinite(x) else f"{x:.4f}"


def fmt_stats(d) -> str:
    if d is None:
        return "없음"
    std = "-" if d["std"] is None else f"{d['std']:.4f}"
    return f"평균 {d['mean']:.4f} ± {std} [{d['min']:.4f} ~ {d['max']:.4f}]"


def print_report(table) -> None:
    o, a = table["overall"], table["aggregate"]
    print(f"\nN={table['segment_size']:,}  정답 {o['scored']:,}개, 구간 {a['segments']}개  (PPL은 낮을수록 좋음)")
    print(f"  {'조건':<14} {'전체 PPL':>10}   {'확률 0인 정답':>16}   유한 정답만 PPL ({o['finite_tokens']:,}개)")
    for label in COMPARE:
        zeros = o[f"zero_targets[{label}]"]
        rate = o[f"zero_rate[{label}]"]
        zero_text = f"{zeros:,} ({rate:.2%})"
        print(f"  {label:<14} {fmt(o[f'ppl[{label}]']):>10}   {zero_text:>16}   {fmt(o[f'ppl_finite[{label}]'])}")
    print("구간 PPL (유한 정답만)")
    for label in COMPARE:
        print(f"  {label:<14} {fmt_stats(a[f'ppl_finite[{label}]'])}")


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_quiet(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None

def cudnn_version():
    try:
        return torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    except RuntimeError:
        return None

def collect_environment(args, model, started_at: str, seconds: float) -> dict:
    status = run_quiet(["git", "status", "--porcelain"])
    env = {
        "started_at": started_at,
        "seconds": seconds,
        "command": sys.argv,
        "git": {"commit": run_quiet(["git", "rev-parse", "HEAD"]),
                "uncommitted_changes": None if status is None else bool(status)},
        "lock_files": {"uv.lock_sha256": file_sha256(REPO / "uv.lock"),
                       "pyproject.toml_sha256": file_sha256(REPO / "pyproject.toml")},
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "torch_cuda": torch.version.cuda,
                     "cudnn": cudnn_version()},
        "device": args.device,
        "model_dtype": args.dtype,
        "cpu_threads": torch.get_num_threads(),
        "numerics": {
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "attn_implementation": getattr(model.config, "_attn_implementation", None),
            "sdpa_flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "sdpa_mem_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "sdpa_math_enabled": torch.backends.cuda.math_sdp_enabled(),
        },
        "gpu": None,
    }
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        env["gpu"] = {
            "name": props.name,
            "total_memory_gib": props.total_memory / 1024**3,
            "compute_capability": f"{props.major}.{props.minor}",
            "driver": run_quiet(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
            "peak_memory_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }
    return env


def save_token_table(path_base: Path, positions, segments, targets, nll, token_format: str) -> list[Path]:
    table = {"position": positions.numpy(), "segment": segments.numpy(), "target_id": targets.numpy()}
    for label in LABELS:
        table[f"nll_{label}"] = nll[label].numpy()
    frame = pd.DataFrame(table)
    written = []
    if token_format in ("parquet", "both"):
        written.append(path_base.with_suffix(".parquet"))
        frame.to_parquet(written[-1], index=False)
    if token_format in ("csv", "both"):
        written.append(path_base.with_suffix(".csv"))
        frame.to_csv(written[-1], index=False, encoding="utf-8")
    return written


def save_results(output_dir: Path, args, model, meta, ids, notes, table,
                 positions, segments, targets, nll, seconds, started_at) -> None:
    output_dir.mkdir(parents=True)

    summary = {
        "settings": {
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": list(LABELS), "condition_meaning": MEANING,
            "prob_dtype": PROB_DTYPE, "temperature": args.temperature,
            "segment_size": args.segment_size,
            "segment_mode": "independent, whole segment in one forward pass (no BOS, segment first token not scored)",
            "total_tokens": len(ids), "eval_tokens": int(positions.numel()),
            "segment_count": table["aggregate"]["segments"], "seed": args.seed,
        },
        "data": {k: meta[k] for k in ("dataset", "dataset_config", "split", "tokenizer", "token_ids_sha256")},
        "warnings": notes,
        "notes": ("PPL = exp(정답 NLL 합 / 정답 수), NLL = -ln p(정답). 전체 토큰을 segment_size(N)개씩 겹치지 않게 "
                  "자르고(마지막 남는 구간 포함) 구간 전체를 모델에 한 번에 넣어 채점합니다. BOS는 붙이지 않고 "
                  "구간의 첫 토큰은 채점하지 않습니다. ref_fp32는 FP32 log_softmax로 계산한 정확한 PPL이고, "
                  "no_ftz와 exp_post_ftz는 FP16 softmax로 계산하므로 정답 확률이 0이 될 수 있습니다. "
                  "ppl이 null이면 무한대(확률 0인 정답이 있음)이며 개수는 zero_targets에 있습니다. "
                  "ppl_finite는 no_ftz와 exp_post_ftz 모두 확률이 0이 아닌 정답(finite_tokens개)만으로 계산한 PPL입니다 "
                  "(ref_fp32는 항상 유한하므로 같은 정답 집합). "
                  "aggregate는 구간 PPL의 통계이며 std는 표본 표준편차(n-1), "
                  "*_inf_segments는 PPL이 무한대라 통계에서 뺀 구간 수입니다."),
        "results": table,
        "seconds": seconds,}
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)

    rows = [{"segment_size": table["segment_size"], **s} for s in table["segments"]]
    pd.DataFrame(rows).to_csv(output_dir / "segments.csv", index=False, encoding="utf-8")

    written = save_token_table(output_dir / "tokens", positions, segments, targets, nll, args.token_format)

    environment = collect_environment(args, model, started_at.isoformat(timespec="seconds"), seconds)
    with (output_dir / "environment.json").open("w", encoding="utf-8") as stream:
        json.dump(environment, stream, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"\n저장 폴더: {output_dir}")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(output_dir)} ({path.stat().st_size / 1024:.0f} KB)")
    if written:
        print(f"정답별 NLL: {len(positions):,}줄")
