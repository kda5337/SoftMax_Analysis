# ============================================================================
# eval_outputs.py : 결과 출력과 저장 (PPL만)
# ----------------------------------------------------------------------------
# 계산은 하지 않고, 이미 계산된 결과를 화면과 파일로 내보낸다.
#
# 저장되는 파일 (results/logit_ftz/N<구간 크기>/)
#   summary.json      : 설정 + 전체 PPL + 구간 PPL 통계 + 구간별 PPL (가장 중요한 결과)
#   segments.csv      : 구간 1개당 1줄. 세 조건의 PPL, 확률 0인 정답 수, 유한 정답만 PPL
#   tokens.parquet    : 정답 1개당 1줄. 위치, 구간 번호, 정답 토큰 ID, NLL 3개 (PPL을 다시 계산할 때 사용)
#   environment.json  : 재현용 실행 환경 (버전, GPU, 최대 GPU 메모리, git 상태 등)
#
# 세 조건
#   ref_fp32     : FP32 log_softmax로 계산한 정확한 PPL (항상 유한)
#   no_ftz       : FP16 softmax, FTZ 끔 (FP16 반올림으로 정답 확률이 0이 되면 inf)
#   exp_post_ftz : FP16 softmax + e_i·p_i 두 번 FTZ (정답 확률이 0이 되면 inf)
# ============================================================================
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

ROOT = Path(__file__).resolve().parent         # logit_ftz 폴더 (git 명령 실행 위치)
# 저장소 최상위 (uv.lock, pyproject.toml 위치): 위로 올라가며 uv.lock이 있는 첫 폴더.
#   for_study/logit_ftz/와 실행용 logit_ftz/ 어디에 있어도 같은 코드로 찾기 위해 고정 단계 대신 탐색한다.
REPO = next((p for p in Path(__file__).resolve().parents if (p / "uv.lock").exists()), ROOT)
# summary.json에 함께 적어 둘 조건 설명
MEANING = {"ref_fp32": "FP32 log_softmax (정확한 PPL)",
           "no_ftz": "FP16 softmax, FTZ 끔",
           "exp_post_ftz": "FP16 softmax, e_i·p_i 두 번 FTZ"}


# 숫자를 소수점 4자리 문자열로. None(무한대 표시)이나 inf는 "inf"로.
def fmt(x) -> str:
    return "inf" if x is None or not math.isfinite(x) else f"{x:.4f}"


# aggregate()가 만든 통계 하나를 한 줄 문자열로: 평균 ± 표준편차 [최소 ~ 최대]
def fmt_stats(d) -> str:
    if d is None:
        return "없음"
    std = "-" if d["std"] is None else f"{d['std']:.4f}"
    return f"평균 {d['mean']:.4f} ± {std} [{d['min']:.4f} ~ {d['max']:.4f}]"


# ----------------------------------------------------------------------------
# print_report : 채점이 끝나면 화면에 요약 출력 (비교 두 조건 COMPARE만. ref_fp32는 파일에만 저장)
#   1) 조건마다 한 줄: 전체 PPL, 확률 0인 정답 수(비율), 유한 정답만 PPL
#   2) 구간 PPL 통계 (유한 정답만): 평균 ± 표준편차 [최소 ~ 최대]
#   예)
#     N=2,048  정답 288,934개, 구간 142개  (PPL은 낮을수록 좋음)
#       조건             전체 PPL      확률 0인 정답   유한 정답만 PPL (284,366개)
#       no_ftz              inf        51 (0.02%)   6.7020
#       exp_post_ftz        inf     4,568 (1.58%)   6.5848
# ----------------------------------------------------------------------------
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


# 파일 내용의 sha256 (uv.lock 등이 바뀌었는지 기록용). 파일이 없으면 None.
def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 외부 명령(git, nvidia-smi)을 실행해 출력을 받는다. 실패해도 멈추지 않고 None.
def run_quiet(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None

# ----------------------------------------------------------------------------
# cudnn_version : environment.json에 적을 cuDNN 버전
#   서버에 PyTorch와 다른 버전의 cuDNN이 깔려 있으면(LD_LIBRARY_PATH 등)
#   버전을 묻는 순간 RuntimeError가 난다. 기록용 정보라 이때는 None(null)으로 적고 넘어간다.
#   채점(모델 실행, PPL 계산)에는 영향이 없다.
# ----------------------------------------------------------------------------
def cudnn_version():
    try:
        return torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    except RuntimeError:
        return None

# ----------------------------------------------------------------------------
# collect_environment : 같은 결과를 다시 얻는 데 필요한 실행 환경 기록
#   - 어떤 코드로 돌렸나: git commit, 커밋 안 된 변경 여부, 실행 명령
#   - 어떤 패키지로 돌렸나: uv.lock 해시, torch/transformers/CUDA 버전
#   - 어떤 계산 방식이었나: TF32 허용 여부, attention 구현 방식 등
#     (같은 모델이라도 이 설정에 따라 logits가 미세하게 달라질 수 있다)
#   - GPU 이름·메모리·최대 사용량 (peak_memory_allocated_gib: N=32K에서 메모리 확인용)
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# save_token_table : 정답별 NLL 표 (정답 1개 = 1줄)
#   열: position(문서 위치), segment(구간 번호), target_id(정답 토큰 ID),
#       nll_ref_fp32 / nll_no_ftz / nll_exp_post_ftz (inf = 정답 확률 0)
#   이 표만 있으면 원하는 정답 묶음의 PPL을 exp(NLL 평균)으로 다시 계산할 수 있다.
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# save_results : 모든 결과 파일 저장 (파일 목록은 맨 위 설명 참고)
#   JSON은 allow_nan=False → 무한대는 숫자 대신 null로 저장된다.
# ----------------------------------------------------------------------------
def save_results(output_dir: Path, args, model, meta, ids, notes, table,
                 positions, segments, targets, nll, seconds, started_at) -> None:
    output_dir.mkdir(parents=True)

    # 1) summary.json : 설정 + 사용한 데이터 + 결과 (overall, segments, aggregate)
    summary = {
        "settings": {
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": list(LABELS), "condition_meaning": MEANING,
            "prob_dtype": PROB_DTYPE, "temperature": args.temperature,
            "segment_size": args.segment_size,                                    # 이번 실행의 구간 크기 N
            "segment_mode": "independent, whole segment in one forward pass (no BOS, segment first token not scored)",
            "total_tokens": len(ids), "eval_tokens": int(positions.numel()),     # 전체 토큰 / 채점한 정답 수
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

    # 2) segments.csv : 구간별 PPL 표 (구간 1개 = 1줄)
    rows = [{"segment_size": table["segment_size"], **s} for s in table["segments"]]
    pd.DataFrame(rows).to_csv(output_dir / "segments.csv", index=False, encoding="utf-8")

    # 3) tokens.parquet : 정답별 NLL
    written = save_token_table(output_dir / "tokens", positions, segments, targets, nll, args.token_format)

    # 4) environment.json : 재현용 실행 환경
    environment = collect_environment(args, model, started_at.isoformat(timespec="seconds"), seconds)
    with (output_dir / "environment.json").open("w", encoding="utf-8") as stream:
        json.dump(environment, stream, ensure_ascii=False, indent=2, allow_nan=False)

    # 저장한 파일 목록과 크기 출력
    print(f"\n저장 폴더: {output_dir}")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(output_dir)} ({path.stat().st_size / 1024:.0f} KB)")
    if written:
        print(f"정답별 NLL: {len(positions):,}줄")
