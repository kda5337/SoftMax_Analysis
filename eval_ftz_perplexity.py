# 역할: data.py가 만든 시험지(prepared_data.json)를 Llama에 넣고,
# "FTZ 끔"과 "FTZ 켬"의 다음 토큰 예측 점수(perplexity)를 같은 조건에서 비교합니다.
# 실행: uv run eval_ftz_perplexity.py
# 빠른 확인: uv run eval_ftz_perplexity.py --eval-token-counts 2048
# 장치: GPU가 탐지되면 자동으로 GPU, 없으면 CPU(float16 기본값은 float32로 전환). device_utils.py 참고.
#
# 결과를 합치는 방식(요약):
#   1. 윈도마다 모델을 한 번만 실행해 logits를 얻습니다. 모든 조건이 같은 logits를 공유하므로
#      조건 간 차이는 오직 "확률을 만드는 방식"에서만 생깁니다.
#   2. 같은 logits에서 e_i_and_p_i.py의 FP16 단계별 softmax로 확률을 두 번 만듭니다.
#        no_ftz             : FTZ 끔 (비교 기준, 같은 함수에서 FTZ만 끔)
#        exp_post_ftz       : R(e^{z_i - m})에 1차 FTZ, R(e_i / S)에 2차 FTZ (기준 2^-14) 후
#                             남은 질량으로 재정규화
#   3. 각 조건에서 정답 토큰의 -log p(NLL)를 구해, 정답 위치(1..N)별로 더합니다.
#   4. 규모 N(2K~32K)마다 PPL = exp(NLL 합 / N)을 계산하고, 두 조건의 차이를 비교합니다.
#   정답 토큰의 확률이 FTZ로 0이 되면 NLL은 무한대이고 PPL도 무한대로 정직하게 보고합니다.
#
# 순서: 단계별 softmax(1차·2차 FTZ 포함) -> 남은 질량 재정규화.
# 채점에서는 top-p와 샘플링을 쓰지 않습니다(정답 확률이 인위적으로 0이 되기 때문).
# temperature 기본값은 1.0입니다(표준 perplexity). 모델 가중치는 변경하지 않습니다.
#
# 저장(실행마다 results/<실행시각>/ 폴더 하나, 기존 폴더는 덮어쓰지 않음):
#   summary.json             규모별 PPL과 FTZ 통계 (표준 JSON: 무한대는 null + 개수)
#   tokens.parquet           정답 하나당 한 줄의 원자료 (--token-format csv/both로 CSV도 가능)
#   windows.csv              창별 범위, 채점 수, 소요 시간
#   prob_histogram.json      1차 FTZ 전 e_i 크기(2의 거듭제곱 구간)별 후보 수 분포
#   environment.json         재현 정보 (git, uv.lock, GPU, CUDA, TF32, attention 방식 등)
#   cases/                   (--dump-cases N) FTZ로 정답이 0이 된 대표 사례 N개
#   prob_histogram_per_token.npz  (--per-token-histogram) 정답별 확률 크기 분포
"""FTZ 켬/끔 조건의 WikiText perplexity 비교 채점."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import heapq
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

from device_utils import DEVICE_CHOICES, resolve_device, resolve_dtype

ROOT = Path(__file__).resolve().parent
BASE, FTZ = "no_ftz", "exp_post_ftz"  # 채점 조건 이름 (FTZ 끔 / e_i·p_i 두 번 FTZ)
PROB_DTYPE = "float16"
CASE_CONTEXT_TOKENS = 64
CASE_TOP_CANDIDATES = 10


def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    import yaml

    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    known, _ = pre.parse_known_args()
    cfg = load_config(known.config)

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "prepared_data.json")
    parser.add_argument("--model", default=cfg.get("model", "meta-llama/Llama-3.2-3B"))
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=None,
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu (기본: config device, 없으면 auto)")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"],
                        default=None, help="모델 가중치 자료형 (기본: config dtype, 없으면 auto)")
    parser.add_argument("--eval-token-counts", type=int, nargs="+",
                        default=cfg.get("eval_token_counts", [2048, 4096, 8192, 16384, 32768]))
    parser.add_argument("--context-length", type=int, default=cfg.get("context_length", 2048))
    parser.add_argument("--stride", type=int, default=cfg.get("stride", 512))
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--chunk", type=int, default=256,
                        help="한 번에 확률을 계산할 위치 수 (메모리 절약)")
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="결과 폴더 (기본: results/<실행시각>). 이미 있으면 멈춤")
    parser.add_argument("--token-format", choices=["parquet", "csv", "both"], default="parquet",
                        help="정답별 기록 형식")
    parser.add_argument("--nucleus-top-p", type=float, default=None,
                        help="지정 시 top-p 후보 수와 정답 포함 여부를 FTZ 끔/켬으로 기록 (느림, 예: 0.9)")
    parser.add_argument("--nucleus-temperature", type=float, default=0.6,
                        help="top-p 후보 계산에 쓸 온도. 기본 0.6은 post_softmax_ftz.py 생성 기본값")
    parser.add_argument("--per-token-histogram", action="store_true",
                        help="정답별 확률 크기 분포도 저장 (prob_histogram_per_token.npz)")
    parser.add_argument("--dump-cases", type=int, default=0, metavar="N",
                        help="FTZ로 정답이 0이 된 사례 중 FTZ 전 정답 확률이 높은 N개의 상세 자료 저장")
    args = parser.parse_args()
    args.cfg = cfg
    for name in ("temperature", "nucleus_temperature"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name}는 유한한 양수여야 합니다.")
    if args.nucleus_top_p is not None and not 0 < args.nucleus_top_p <= 1:
        parser.error("--nucleus-top-p는 0 초과 1 이하이어야 합니다.")
    if args.chunk < 1 or args.dump_cases < 0 or any(n < 1 for n in args.eval_token_counts):
        parser.error("chunk와 평가 토큰 수는 양수, dump-cases는 0 이상이어야 합니다.")
    if cfg.get("batch_size", 1) != 1:
        parser.error("윈도 구조상 batch_size는 1만 지원합니다.")
    # 명령줄에서 직접 준 값과 config/기본값을 구분해 둡니다(device_utils 규칙에 사용).
    args.device_strict = args.device is not None
    args.dtype_from_default = args.dtype is None
    args.device = args.device or cfg.get("device", "auto")
    args.dtype = args.dtype or cfg.get("dtype", "auto")
    return args


def load_prepared(path: Path, args: argparse.Namespace) -> tuple[list[int], dict]:
    """시험지를 읽고 해시·설정이 일치하는지 확인합니다."""
    with path.open(encoding="utf-8") as stream:
        prepared = json.load(stream)
    meta, ids = prepared["metadata"], prepared["token_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if digest != meta["token_ids_sha256"]:
        raise SystemExit("prepared_data.json의 토큰 해시가 메타데이터와 다릅니다. 파일이 손상되었습니다.")
    cfg = args.cfg
    for key, meta_key in (("dataset", "dataset"), ("dataset_config", "dataset_config"), ("split", "split")):
        if key in cfg and cfg[key] != meta[meta_key]:
            raise SystemExit(f"config {key}={cfg[key]!r}와 시험지 {meta[meta_key]!r}가 다릅니다.")
    for key in ("context_length", "stride"):
        if key in meta and meta[key] != getattr(args, key):
            print(f"[주의] 시험지는 {key}={meta[key]}로 만들어졌지만 {getattr(args, key)}로 채점합니다.")
    if max(args.eval_token_counts) > len(ids) - 1:
        raise SystemExit(f"정답 {max(args.eval_token_counts)}개에는 토큰 {max(args.eval_token_counts) + 1}개가 "
                         f"필요하지만 시험지에는 {len(ids)}개뿐입니다.")
    return ids, meta


def config_warnings(args: argparse.Namespace) -> list[str]:
    import torch

    notes = []
    scope = args.cfg.get("ftz_scope")
    if scope not in (None, "exp_and_probabilities"):
        notes.append(f"config ftz_scope={scope!r}이지만 이 스크립트는 softmax 안의 R(e^(z_i-m))와 "
                     "확률 p_i에 FTZ를 적용합니다 (가중치는 바꾸지 않음).")
    threshold = args.cfg.get("ftz_threshold")
    tiny = torch.finfo(getattr(torch, PROB_DTYPE)).tiny
    if threshold is not None and not math.isclose(threshold, tiny, rel_tol=1e-9):
        notes.append(f"config ftz_threshold={threshold}이 실제 기준값 FP16 finfo.tiny={tiny}와 다릅니다.")
    return notes


def histogram_layout(dtype_name: str) -> dict:
    """확률 p를 2의 거듭제곱 구간으로 나누는 규칙.

    구간 b(>=1)는 2^-b <= p < 2^-(b-1), 구간 0은 p == 1. 0인 확률은 따로 셉니다.
    마지막 구간은 그 자료형의 가장 작은 비정규 수입니다.
    """
    import torch

    info = torch.finfo(getattr(torch, dtype_name))
    smallest = info.tiny * info.eps  # 가장 작은 양의 비정규 수
    last_bin = round(-math.log2(smallest))
    first_subnormal_bin = round(-math.log2(info.tiny)) + 1
    return {"bins": last_bin + 1, "first_subnormal_bin": first_subnormal_bin,
            "tiny": info.tiny, "smallest_subnormal": smallest}


def probability_bins(probs, bins: int):
    """확률 [M, V] -> 구간 번호 [M, V] (0인 확률은 -1). frexp로 비정규 수도 정확히 구분합니다."""
    import torch

    _, exponent = torch.frexp(probs.double())  # p = m * 2^e, 0.5 <= m < 1
    index = (1 - exponent.long()).clamp(0, bins - 1)
    return torch.where(probs > 0, index, torch.full_like(index, -1))


def nucleus_columns(logits, idx, temperature, top_p, apply_ftz):
    """post_softmax_ftz.top_p_probabilities와 같은 규칙으로 top-p 후보 수와 정답 포함 여부.

    확률은 e_i_and_p_i.py의 단계별 softmax(FTZ 끔 또는 e_i·p_i 두 번 FTZ)로 만듭니다.
    """
    import torch
    from e_i_and_p_i import exp_and_post_ftz_softmax

    p = exp_and_post_ftz_softmax(logits, temperature=temperature, apply_ftz=apply_ftz).probs.double()
    mass = p.sum(-1, keepdim=True)
    p = torch.where(mass > 0, p / mass, p)
    sorted_p = p.sort(dim=-1, descending=True, stable=True).values
    cumulative = sorted_p.cumsum(dim=-1)
    # 누적이 top_p에 도달하게 만드는 토큰까지 포함(생성 코드의 remove[:, 1:] = cum[:, :-1] >= top_p).
    size = ((cumulative < top_p).sum(-1) + 1).clamp(max=p.shape[-1])
    # 남은 질량이 0이면 생성 코드는 오류로 멈추므로 후보 수 0으로 기록합니다.
    size = torch.where(mass.squeeze(-1) > 0, size, torch.zeros_like(size))
    target_p = p.gather(-1, idx).squeeze(-1)
    ahead = (p > target_p.unsqueeze(-1)).sum(-1)
    inside = (ahead < size) & (target_p > 0)
    return size, inside


def score_rows(logits, targets, args, layouts):
    """logits [M, V], 정답 [M] -> 조건별 NLL, 정답별 기록 열, 확률 분포.

    두 조건 모두 e_i_and_p_i.py의 같은 단계별 FP16 softmax로 만들고, FTZ만 켜고 끕니다.
    재정규화와 NLL은 float64로 계산합니다.
    """
    import torch
    from e_i_and_p_i import exp_and_post_ftz_softmax

    idx = targets.unsqueeze(-1)
    scores = logits.float() / args.temperature
    off = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=False)
    on = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=True)

    nll = {}
    for label, result in ((BASE, off), (FTZ, on)):
        p = result.probs
        mass = p.double().sum(-1)
        target_p = p.gather(-1, idx).squeeze(-1).double()
        # 질량이 0이거나 정답이 0이면 -log(0) = inf (조용히 보정하지 않음)
        nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                                 torch.full_like(target_p, math.inf))

    target_exp = on.exp.gather(-1, idx).squeeze(-1)
    target_stage1 = (target_exp > 0) & (target_exp < torch.finfo(on.exp.dtype).tiny)
    target_final_zero = (off.probs.gather(-1, idx).squeeze(-1) > 0) & (on.probs.gather(-1, idx).squeeze(-1) == 0)
    removed = (off.probs > 0) & (on.probs == 0)
    p64 = off.probs.double()
    cols = {
        # 모델 원점수 기준 정답 순위. 1위 = 가장 높은 점수, 같은 점수는 앞 순위로 셉니다.
        "rank_target": (scores > scores.gather(-1, idx)).sum(-1) + 1,
        # 정답의 z_i - m (FP32). 1차 FTZ 경계는 -14 ln2 ≈ -9.704
        "target_z_minus_m": (scores.gather(-1, idx).squeeze(-1) - scores.amax(-1)).double(),
        "p_target_no_ftz": off.probs.gather(-1, idx).squeeze(-1).double(),
        # FTZ 끔 분포의 엔트로피(퍼짐 정도, nat). 0인 확률은 0 * log 0 = 0으로 셉니다.
        "entropy_no_ftz": -(p64 * p64.clamp_min(1e-300).log()).sum(-1),
        "zeros_before_ftz": on.zeros_before_ftz,
        "stage1_flushed_count": on.stage1_flushed,
        "stage1_removed_exp_sum": on.stage1_removed_exp,
        "stage2_flushed_count": on.stage2_flushed,
        "stage2_removed_mass": on.stage2_removed_mass,
        "zeros_after_division": on.zeros_after_division,
        # 최종적으로 0이 된 후보가 FTZ 끔 분포에서 차지하던 확률의 합
        "removed_mass_total": p64.masked_fill(~removed, 0).sum(-1),
        "target_flushed": target_final_zero,
        # 정답이 0이 된 단계: 0 = 안 됨, 1 = 1차(지수), 2 = 2차(확률) 또는 나누기 반올림
        "target_flushed_stage": torch.where(target_final_zero,
                                            torch.where(target_stage1, 1, 2), 0),
        "sum_overflow": on.sum_overflow | off.sum_overflow,
    }
    del p64, removed

    # 1차 FTZ 전 e_i의 크기 분포 (2^-14 미만 구간이 1차 FTZ 대상)
    bins = layouts[PROB_DTYPE]["bins"]
    index = probability_bins(on.exp, bins)
    valid = index >= 0
    hist = {PROB_DTYPE: torch.bincount(index[valid], minlength=bins)}
    hist_rows = {}
    if args.per_token_histogram:
        rows = torch.zeros(index.shape[0], bins + 1, dtype=torch.int64, device=index.device)
        # 마지막 열(bins)은 0인 값의 개수
        rows.scatter_add_(1, torch.where(valid, index, torch.full_like(index, bins)),
                          torch.ones_like(index))
        hist_rows[PROB_DTYPE] = rows
    del off, on, index, valid

    if args.nucleus_top_p is not None:
        for suffix, apply_ftz in ((BASE, False), (FTZ, True)):
            size, inside = nucleus_columns(logits, idx, args.nucleus_temperature,
                                           args.nucleus_top_p, apply_ftz)
            cols[f"nucleus_size_{suffix}"] = size
            cols[f"target_in_nucleus_{suffix}"] = inside
    return nll, cols, hist, hist_rows


def summarize(nll, cols, positions, counts):
    """정답 위치 <= N인 토큰만 모아 규모별 PPL과 FTZ 통계를 만듭니다. 무한대는 None으로 기록합니다."""
    import torch

    table = []
    for n in counts:
        sel = positions <= n
        row = {"eval_tokens": n, "scored": int(sel.sum())}
        for label, values in nll.items():
            part = values[sel]
            total = part.sum().item()
            finite = math.isfinite(total)
            row[f"ppl[{label}]"] = math.exp(total / n) if finite else None
            row[f"nll_sum[{label}]"] = total if finite else None
            row[f"infinite_nll_tokens[{label}]"] = int((~torch.isfinite(part)).sum())
        diff = nll[FTZ][sel] - nll[BASE][sel]
        finite = torch.isfinite(diff)
        removed = cols["removed_mass_total"][sel]
        stage = cols["target_flushed_stage"][sel]

        def mean(key):
            return cols[key][sel].double().mean().item()

        row["ftz"] = {
            "mean_zeros_before_ftz_per_token": mean("zeros_before_ftz"),
            "mean_stage1_flushed_per_token": mean("stage1_flushed_count"),
            "mean_stage1_removed_exp_sum": mean("stage1_removed_exp_sum"),
            "mean_stage2_flushed_per_token": mean("stage2_flushed_count"),
            "mean_stage2_removed_mass": mean("stage2_removed_mass"),
            "mean_zeros_after_division_per_token": mean("zeros_after_division"),
            "mean_removed_mass_total": removed.mean().item(),
            "max_removed_mass_total": removed.max().item(),
            "target_flushed_tokens": int(cols["target_flushed"][sel].sum()),
            "target_flushed_stage1": int((stage == 1).sum()),
            "target_flushed_stage2": int((stage == 2).sum()),
            "sum_overflow_tokens": int(cols["sum_overflow"][sel].sum()),
            "max_abs_nll_change_finite": diff[finite].abs().max().item() if finite.any() else None,
        }
        table.append(row)
    return table


def fmt(x) -> str:
    return "inf" if x is None or not math.isfinite(x) else f"{x:.6f}"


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


def collect_environment(args, model, started_at: str, seconds: float) -> dict:
    """논문 실험 조건 기술과 재현을 위한 정보."""
    import torch
    import transformers

    status = run_quiet(["git", "status", "--porcelain"])
    env = {
        "started_at": started_at,
        "seconds": seconds,
        "command": sys.argv,
        "git": {"commit": run_quiet(["git", "rev-parse", "HEAD"]),
                "uncommitted_changes": None if status is None else bool(status)},
        "lock_files": {"uv.lock_sha256": file_sha256(ROOT / "uv.lock"),
                       "pyproject.toml_sha256": file_sha256(ROOT / "pyproject.toml")},
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "torch_cuda": torch.version.cuda,
                     "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None},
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


def load_tokenizer(name: str):
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(name)
    except Exception as error:  # 글자 변환은 부가 정보이므로 실패해도 채점 결과는 저장합니다.
        print(f"[주의] 토크나이저 {name!r}를 불러오지 못해 단어 글자 열을 비웁니다: {error}")
        return None


def save_token_table(path_base: Path, positions, windows_of, context_len, targets, nll, cols,
                     tokenizer, token_format: str) -> list[Path]:
    """정답 하나당 한 줄의 표를 저장합니다. 아주 작은 확률도 잘리지 않게 float64로 저장합니다."""
    import pandas as pd

    table = {
        "position": positions.numpy(),
        "window": windows_of.numpy(),
        "context_len": context_len.numpy(),
        "target_id": targets.numpy(),
        "target_text": (tokenizer.batch_decode([[t] for t in targets.tolist()])
                        if tokenizer is not None else [None] * len(targets)),
    }
    for label, values in nll.items():
        table["nll_" + label.replace("+", "_")] = values.numpy()
    for key, values in cols.items():
        table[key] = values.numpy()
    frame = pd.DataFrame(table)
    written = []
    if token_format in ("parquet", "both"):
        written.append(path_base.with_suffix(".parquet"))
        frame.to_parquet(written[-1], index=False)
    if token_format in ("csv", "both"):
        written.append(path_base.with_suffix(".csv"))
        frame.to_csv(written[-1], index=False, encoding="utf-8")
    return written


def save_cases(folder: Path, cases: list, ids: list[int], tokenizer) -> None:
    """정답이 0이 된 사례: 문맥, 상위 후보, 원점수(logits) 전체."""
    import numpy as np

    folder.mkdir()
    cases = sorted(cases, key=lambda item: -item[0])
    decode = (lambda tokens: tokenizer.decode(tokens)) if tokenizer is not None else (lambda tokens: None)
    records = []
    for _, position, info, _ in cases:
        context = ids[max(0, position - CASE_CONTEXT_TOKENS):position]
        records.append({
            "position": position,
            "window": info["window"],
            "target_id": info["target_id"],
            "target_text": decode([info["target_id"]]),
            "context_text": decode(context),
            "context_token_ids": context,
            "rank_target": info["rank"],
            "target_z_minus_m": info["z_minus_m"],
            "target_flushed_stage": info["stage"],
            "p_target_no_ftz": info["p_no_ftz"],
            "top_candidates": [{"token_id": t, "text": decode([t]), "probability_no_ftz": p}
                               for t, p in zip(info["top_ids"], info["top_p"])],
        })
    with (folder / "cases.json").open("w", encoding="utf-8") as stream:
        json.dump({"selection": "e_i·p_i 두 번 FTZ로 정답 확률이 0이 된 위치 중 FTZ 끔 정답 확률이 높은 순",
                   "stage_meaning": "1 = 1차(지수 R(e^(z_i-m))) FTZ, 2 = 2차(확률 p_i) FTZ 또는 나누기 반올림",
                   "context_tokens": CASE_CONTEXT_TOKENS, "cases": records},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
    if cases:
        np.savez_compressed(folder / "logits.npz",
                            positions=np.array([c[1] for c in cases]),
                            logits=np.stack([c[3] for c in cases]))


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    from data import iter_eval_windows
    from e_i_and_p_i import exp_and_post_ftz_softmax

    started_at = datetime.now()
    args.device = resolve_device(args.device, strict=args.device_strict)
    args.dtype = resolve_dtype(args.dtype, args.device, from_default=args.dtype_from_default)
    torch.manual_seed(args.seed)
    ids, meta = load_prepared(args.data, args)
    counts = sorted(set(args.eval_token_counts))
    notes = config_warnings(args)
    for note in notes:
        print(f"[주의] {note}")
    output_dir = args.output_dir or ROOT / "results" / f"{started_at:%Y%m%d_%H%M%S}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device_map={"": args.device}, low_cpu_mem_usage=True)
    model.eval()
    if model.config.vocab_size <= max(ids):
        raise SystemExit("모델 어휘 크기가 시험지 토큰 ID보다 작습니다. 같은 토크나이저의 모델인지 확인하세요.")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    layouts = {PROB_DTYPE: histogram_layout(PROB_DTYPE)}
    windows = list(iter_eval_windows(ids, eval_tokens=counts[-1],
                                     context_length=args.context_length, stride=args.stride))
    nll_parts, col_parts, hist_row_parts = {}, {}, {}
    hist_total = {PROB_DTYPE: torch.zeros(layouts[PROB_DTYPE]["bins"], dtype=torch.int64)}
    position_parts, window_parts, context_parts, target_parts = [], [], [], []
    window_rows, cases = [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for number, window in enumerate(windows, 1):
            window_started = time.perf_counter()
            batch = window.as_tensors(args.device)
            scored = window.scored_tokens
            # 채점 위치는 항상 윈도 끝쪽에 연속으로 있으므로 필요한 logits만 계산합니다.
            # logits[i]는 토큰 i+1을 예측하므로 마지막 scored+1개 중 마지막 하나는 버립니다.
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           logits_to_keep=scored + 1).logits[0, :-1]
            targets = batch["input_ids"][0, -scored:]
            positions = batch["target_positions"][0, -scored:]
            if not batch["score_mask"][0, -scored:].all():
                raise RuntimeError("채점 마스크가 윈도 끝에 연속되어 있지 않습니다.")
            for begin in range(0, scored, args.chunk):
                part = slice(begin, begin + args.chunk)
                nll, cols, hist, hist_rows = score_rows(logits[part], targets[part], args, layouts)
                for k, v in nll.items():
                    nll_parts.setdefault(k, []).append(v.cpu())
                for k, v in cols.items():
                    col_parts.setdefault(k, []).append(v.cpu())
                for k, v in hist.items():
                    hist_total[k] += v.cpu()
                for k, v in hist_rows.items():
                    hist_row_parts.setdefault(k, []).append(v.cpu())
                if args.dump_cases:
                    for row in cols["target_flushed"].nonzero().flatten().tolist():
                        # FTZ 끔 정답 확률이 높을수록(=FTZ가 아니었다면 덜 놀라운 정답일수록) 우선
                        key = -nll[BASE][row].item()
                        if len(cases) == args.dump_cases and key <= cases[0][0]:
                            continue
                        row_logits = logits[part][row].float()
                        top = exp_and_post_ftz_softmax(row_logits.unsqueeze(0), temperature=args.temperature,
                                                       apply_ftz=False).probs[0].topk(CASE_TOP_CANDIDATES)
                        info = {"window": number - 1, "target_id": int(targets[part][row]),
                                "rank": int(cols["rank_target"][row]),
                                "z_minus_m": cols["target_z_minus_m"][row].item(),
                                "stage": int(cols["target_flushed_stage"][row]),
                                "p_no_ftz": cols["p_target_no_ftz"][row].item(),
                                "top_ids": top.indices.tolist(), "top_p": top.values.double().tolist()}
                        entry = (key, int(positions[part][row]), info, row_logits.cpu().numpy())
                        if len(cases) < args.dump_cases:
                            heapq.heappush(cases, entry)
                        else:
                            heapq.heapreplace(cases, entry)
            position_parts.append(positions.cpu())
            target_parts.append(targets.cpu())
            window_parts.append(torch.full((scored,), number - 1, dtype=torch.int64))
            context_parts.append((positions - window.start).cpu())
            if args.device == "cuda":
                torch.cuda.synchronize()
            window_rows.append({"window": number - 1, "start": window.start,
                                "end": window.start + len(window.input_ids),
                                "first_target": int(positions[0]), "last_target": int(positions[-1]),
                                "scored": scored, "seconds": time.perf_counter() - window_started})
            elapsed = time.perf_counter() - started
            print(f"윈도 {number}/{len(windows)} 채점 {scored}개 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    seconds = time.perf_counter() - started

    positions = torch.cat(position_parts)
    if positions.unique().numel() != positions.numel() or positions.numel() != counts[-1]:
        raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
    nll = {k: torch.cat(v) for k, v in nll_parts.items()}
    cols = {k: torch.cat(v) for k, v in col_parts.items()}
    table = summarize(nll, cols, positions, counts)

    labels = list(nll)
    print("\n규모별 perplexity (낮을수록 좋음)")
    print("N | " + " | ".join(labels))
    for row in table:
        print(f"{row['eval_tokens']} | " + " | ".join(fmt(row[f'ppl[{l}]']) for l in labels))
    print("\nFTZ 영향 (e_i·p_i 두 번 FTZ - FTZ 끔)")
    for row in table:
        f = row["ftz"]
        print(f"N={row['eval_tokens']}: PPL {fmt(row[f'ppl[{BASE}]'])} -> {fmt(row[f'ppl[{FTZ}]'])}, "
              f"토큰당 평균 1차 {f['mean_stage1_flushed_per_token']:.1f}개 + 2차 {f['mean_stage2_flushed_per_token']:.1f}개 "
              f"0으로, 평균 제거 질량 {f['mean_removed_mass_total']:.3e}, 정답이 0이 된 토큰 "
              f"{f['target_flushed_tokens']}개 (1차 {f['target_flushed_stage1']}, 2차 {f['target_flushed_stage2']})")
        if f["sum_overflow_tokens"]:
            print(f"[주의] 합 S가 FP16 범위를 넘어 무한대가 된 정답 {f['sum_overflow_tokens']}개 (확률이 모두 0)")

    # ---- 저장 ----
    output_dir.mkdir(parents=True)
    tokenizer = load_tokenizer(meta["tokenizer"])
    summary = {
        "settings": {
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": [BASE, FTZ], "prob_dtype": PROB_DTYPE, "temperature": args.temperature,
            "context_length": args.context_length, "stride": args.stride,
            "eval_token_counts": counts, "window_count": len(windows), "seed": args.seed,
            "nucleus_top_p": args.nucleus_top_p,
            "nucleus_temperature": args.nucleus_temperature if args.nucleus_top_p is not None else None,
            "ftz_rule": ("e_i_and_p_i.exp_and_post_ftz_softmax: z=logit/T, z-m in FP32 -> FP16; "
                         "e=R(exp(z-m)); stage1 FTZ 0<e<2^-14 -> 0; S=R(sum e, FP32 accumulate); "
                         "p=R(e/S, FP32 divide); stage2 FTZ 0<p<2^-14 -> 0; then renormalize in FP64. "
                         "no_ftz uses the same function without both FTZ stages."),
        },
        "data": {k: meta[k] for k in ("dataset", "dataset_config", "split", "tokenizer", "token_ids_sha256")},
        "warnings": notes,
        "notes": "ppl·nll_sum이 null이면 무한대(정답 확률 0)이며, 개수는 infinite_nll_tokens에 있습니다.",
        "results": table,
        "seconds": seconds,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)

    written = save_token_table(output_dir / "tokens", positions, torch.cat(window_parts),
                               torch.cat(context_parts), torch.cat(target_parts), nll, cols,
                               tokenizer, args.token_format)

    with (output_dir / "windows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(window_rows[0]))
        writer.writeheader()
        writer.writerows(window_rows)

    histogram = {
        "definition": "1차 FTZ 전 지수값 e_i = R(e^(z_i-m))의 분포. 구간 b(>=1)는 2^-b <= e < 2^-(b-1), "
                      "구간 0은 e == 1(최댓값). 0인 값은 zero_count. first_subnormal_bin 이상의 구간이 1차 FTZ로 0이 됩니다.",
        "temperature": args.temperature,
        "scored_tokens": int(positions.numel()),
        "vocab_size": int(model.config.vocab_size),
        "dtypes": {},
    }
    counts_ = hist_total[PROB_DTYPE]
    zero_count = int(cols["zeros_before_ftz"].sum())
    histogram["dtypes"][PROB_DTYPE] = {
        **layouts[PROB_DTYPE],
        "zero_count": zero_count,
        "total_candidates": int(counts_.sum()) + zero_count,
        "counts": counts_.tolist(),
    }
    with (output_dir / "prob_histogram.json").open("w", encoding="utf-8") as stream:
        json.dump(histogram, stream, ensure_ascii=False, indent=1, allow_nan=False)

    if args.per_token_histogram:
        import numpy as np

        np.savez_compressed(output_dir / "prob_histogram_per_token.npz", position=positions.numpy(),
                            **{name: torch.cat(v).numpy() for name, v in hist_row_parts.items()})
    if args.dump_cases:
        save_cases(output_dir / "cases", cases, ids, tokenizer)

    environment = collect_environment(args, model, started_at.isoformat(timespec="seconds"), seconds)
    with (output_dir / "environment.json").open("w", encoding="utf-8") as stream:
        json.dump(environment, stream, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"\n저장 폴더: {output_dir}")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(output_dir)} ({path.stat().st_size / 1024:.0f} KB)")
    if written:
        print(f"정답별 기록: {len(positions):,}줄 × {len(cols) + len(nll) + 5}열")


if __name__ == "__main__":
    main()
