# ============================================================================
# eval_outputs.py : 결과 출력과 저장
# ----------------------------------------------------------------------------
# 계산은 하지 않고, 이미 계산된 결과를 화면과 파일로 내보낸다.
#
# 저장되는 파일 (results/<실행시각>/, run_segments.sh로 돌리면 results/<stamp>/N<구간 크기>/)
#   summary.json            : 설정 + 전체 PPL + 구간별 PPL + 구간 PPL 통계 (가장 중요한 결과)
#   segments.csv            : 구간 1개당 1줄. 구간 PPL과 FTZ 통계 (분석할 때 가장 편한 표)
#   tokens.parquet / .csv   : 정답 1개당 1줄. NLL과 보조 기록 열
#   windows.csv             : 창 1개당 1줄. 구간 번호·범위·채점 수·시간
#   prob_histogram.json     : 1차 FTZ 전 e_i 크기 분포
#   prob_histogram_per_token.npz : (옵션) 정답별 분포
#   cases/                  : (옵션) 정답이 0이 된 사례의 문맥과 logits
#   environment.json        : 재현용 실행 환경 (버전, GPU, git 상태 등)
# ============================================================================
from __future__ import annotations
from pathlib import Path
from eval_scoring import BASE, FTZ, PROB_DTYPE
import transformers

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import torch
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
CASE_CONTEXT_TOKENS = 64   # 사례 저장 시 정답 앞 문맥을 몇 토큰까지 남길지


# 숫자를 소수점 6자리 문자열로. None(무한대 표시)이나 inf는 "inf"로.
def fmt(x) -> str:
    return "inf" if x is None or not math.isfinite(x) else f"{x:.6f}"


# aggregate()가 만든 통계 하나를 한 줄 문자열로: 평균 ± 표준편차 [최소 ~ 최대], 무게 평균
def fmt_stats(d) -> str:
    if d is None:
        return "없음"
    std = "-" if d["std"] is None else f"{d['std']:.4f}"
    return (f"평균 {d['mean']:.4f} ± {std} [{d['min']:.4f} ~ {d['max']:.4f}], "
            f"무게 평균 {d['weighted_mean']:.4f} (구간 {d['count']}개)")


# ----------------------------------------------------------------------------
# print_report : 채점이 끝나면 화면에 요약 출력
#   1) 이번 실행의 모든 정답으로 계산한 PPL (FTZ 끔/켬, 유한 정답만)
#   2) 전체 FTZ 영향: 정답 1개당 평균 몇 개가 0이 됐는지, 잃은 확률 평균,
#      정답 자체가 0이 된 수(1차/2차)
#   3) 구간 PPL 통계: 구간 수, FTZ 끔/켬 각각의 평균 ± 표준편차 [최소 ~ 최대],
#      무게 평균, 같은 구간끼리의 차이(FTZ - 끔)
# ----------------------------------------------------------------------------
def print_report(table, labels) -> None:
    o = table["overall"]
    print(f"\n전체 perplexity (정답 {o['scored']:,}개, 낮을수록 좋음)")
    print("  " + " | ".join(f"{l} {fmt(o[f'ppl[{l}]'])}" for l in labels))
    print(f"  유한 정답만 ({o['finite_shared_tokens']:,}개): "
          + " | ".join(f"{l} {fmt(o[f'ppl_finite[{l}]'])}" for l in labels))
    f = o["ftz"]
    print(f"\n전체 FTZ 영향 (e_i·p_i 두 번 FTZ - FTZ 끔): 토큰당 평균 1차 {f['mean_stage1_flushed_per_token']:.1f}개 "
          f"+ 2차 {f['mean_stage2_flushed_per_token']:.1f}개 0으로, 평균 제거 질량 {f['mean_removed_mass_total']:.3e}, "
          f"정답이 0이 된 토큰 {f['target_flushed_tokens']}개 "
          f"(1차 {f['target_flushed_stage1']}, 2차 {f['target_flushed_stage2']})")
    if f["sum_overflow_tokens"]:
        print(f"[주의] 합 S가 FP16 범위를 넘어 무한대가 된 정답 {f['sum_overflow_tokens']}개 (확률이 모두 0)")

    print("\n구간 크기 N별 구간 PPL 통계")
    for group in table["by_size"]:
        a = group["aggregate"]
        print(f"\nN={group['segment_size']:,}: 구간 {a['segments']}개 "
              f"(꽉 찬 구간 {a['full_segments']}개, 마지막 구간 {a['last_segment_scored']:,}개)")
        for kind, title in (("ppl", "PPL"), ("ppl_finite", "유한 정답만 PPL")):
            for l in labels:
                none = a[f"{kind}_none_segments[{l}]"]
                extra = f", 무한대 구간 {none}개" if none else ""
                print(f"  {title} {l}: {fmt_stats(a[f'{kind}[{l}]'])}{extra}")
            print(f"  {title} 차이(FTZ - 끔): {fmt_stats(a[f'{kind}_diff'])}")


# summary의 구간 결과를 표(segments.csv)로 펼친다. 구간 1개 = 1줄.
#   안쪽 ftz 딕셔너리는 "ftz_" 접두어를 붙인 열로 푼다.
def segment_rows(table) -> list[dict]:
    return [{"segment_size": g["segment_size"],
             **{k: v for k, v in s.items() if k != "ftz"},
             **{f"ftz_{k}": v for k, v in s["ftz"].items()}}
            for g in table["by_size"] for s in g["segments"]]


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
# collect_environment : 같은 결과를 다시 얻는 데 필요한 실행 환경 기록
#   - 어떤 코드로 돌렸나: git commit, 커밋 안 된 변경 여부, 실행 명령
#   - 어떤 패키지로 돌렸나: uv.lock 해시, torch/transformers/CUDA 버전
#   - 어떤 계산 방식이었나: TF32 허용 여부, attention 구현 방식 등
#     (같은 모델이라도 이 설정에 따라 logits가 미세하게 달라질 수 있다)
#   - GPU 이름·메모리·최대 사용량
# ----------------------------------------------------------------------------
def collect_environment(args, model, started_at: str, seconds: float) -> dict:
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


# 토큰 ID를 글자로 바꾸기 위한 토크나이저. 못 불러오면 글자 열만 비우고 계속 진행.
def load_tokenizer(name: str):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)

    except Exception as error:
        print(f"[주의] 토크나이저 {name!r}를 불러오지 못해 단어 글자 열을 비웁니다: {error}")
        return None


# ----------------------------------------------------------------------------
# save_token_table : 정답별 기록 표 (정답 1개 = 1줄)
#   열: position(문서 위치), segment(구간 번호), window(창 번호), context_len(앞에 본 토큰 수),
#       target_id / target_text(정답 토큰), nll_no_ftz / nll_exp_post_ftz,
#       그리고 score_rows의 cols 열 전부 (rank_target, target_flushed 등)
#   plot_results.py가 이 표로 대부분의 그림을 그린다.
# ----------------------------------------------------------------------------
def save_token_table(path_base: Path, positions, segments, windows_of, context_len, targets, nll, cols,
                     tokenizer, token_format: str) -> list[Path]:
    table = {
        "position": positions.numpy(),
        "segment": segments.numpy(),
        "window": windows_of.numpy(),
        "context_len": context_len.numpy(),
        "target_id": targets.numpy(),
        "target_text": (tokenizer.batch_decode([[t] for t in targets.tolist()])
                        if tokenizer is not None else [None] * len(targets)), }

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


# ----------------------------------------------------------------------------
# save_cases : (옵션 --dump-cases) FTZ로 정답이 0이 된 사례를 사람이 읽을 수 있게 저장
#   cases.json : 정답 앞 문맥 64토큰, 정답, 정답 순위, FTZ 끔 정답 확률,
#                모델이 예상한 상위 10개 후보와 그 확률
#   logits.npz : 그 위치의 원점수 전체 (다시 계산해 보고 싶을 때)
#   FTZ 끔 정답 확률이 높은 순서로 정렬 = "FTZ가 없었다면 꽤 가능했던 정답"부터.
#   문맥은 구간 시작에서 끊는다. 모델이 실제로 보지 않은 앞 구간 토큰은 넣지 않는다.
# ----------------------------------------------------------------------------
def save_cases(folder: Path, cases: list, ids: list[int], tokenizer, segment_size: int) -> None:
    folder.mkdir()
    cases = sorted(cases, key=lambda item: -item[0])
    decode = (lambda tokens: tokenizer.decode(tokens)) if tokenizer is not None else (lambda tokens: None)
    records = []
    for _, position, info, _ in cases:
        segment_start = position // segment_size * segment_size   # 이 정답이 속한 구간의 시작 위치
        context = ids[max(segment_start, position - CASE_CONTEXT_TOKENS):position]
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
                   "context_note": "context_text는 정답 앞 최대 context_tokens개이며, 구간 시작 이전 토큰은 넣지 않음",
                   "stage_meaning": "1 = 1차(지수 R(e^(z_i-m))) FTZ, 2 = 2차(확률 p_i) FTZ 또는 나누기 반올림",
                   "context_tokens": CASE_CONTEXT_TOKENS, "cases": records},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
    if cases:
        np.savez_compressed(folder / "logits.npz",
                            positions=np.array([c[1] for c in cases]),
                            logits=np.stack([c[3] for c in cases]))


# ----------------------------------------------------------------------------
# save_results : 모든 결과 파일 저장 (파일 목록은 맨 위 설명 참고)
#   JSON은 allow_nan=False → 무한대는 숫자 대신 null로 저장된다.
# ----------------------------------------------------------------------------
def save_results(output_dir: Path, args, model, meta, ids, notes, window_count,
                 layouts, table, parts, positions, segments, nll, cols, started_at) -> None:
    output_dir.mkdir(parents=True)
    tokenizer = load_tokenizer(meta["tokenizer"])

    # 1) summary.json : 설정 + 사용한 데이터 + 결과 (overall, by_size)
    summary = {
        "settings": {
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": [BASE, FTZ], "prob_dtype": PROB_DTYPE, "temperature": args.temperature,
            "context_length": args.context_length, "stride": args.stride,
            "segment_size": args.segment_size,                                    # 이번 실행의 구간 크기 N
            "segment_mode": "independent (no BOS, segment first token not scored)",
            "total_tokens": len(ids), "eval_tokens": int(positions.numel()),     # 전체 토큰 / 채점한 정답 수
            "window_count": window_count, "seed": args.seed,
            "nucleus_top_p": args.nucleus_top_p,
            "nucleus_temperature": args.nucleus_temperature if args.nucleus_top_p is not None else None,
            "ftz_rule": ("e_i_and_p_i.exp_and_post_ftz_softmax: z=logit/T, z-m in FP32 -> FP16; "
                         "e=R(exp(z-m)); stage1 FTZ 0<e<2^-14 -> 0; S=R(sum e, FP32 accumulate); "
                         "p=R(e/S, FP32 divide); stage2 FTZ 0<p<2^-14 -> 0; then renormalize in FP64. "
                         "no_ftz uses the same function without both FTZ stages."),
        },
        "data": {k: meta[k] for k in ("dataset", "dataset_config", "split", "tokenizer", "token_ids_sha256")},
        "warnings": notes,
        "notes": ("전체 토큰을 segment_size(N)개씩 겹치지 않게 자르고(마지막 남는 구간 포함) 구간마다 독립 "
                  "문서로 채점합니다. 창은 구간 안에서 첫 창 context_length, 이후 stride씩 밀며 구간 밖 토큰은 "
                  "보지 않습니다. BOS는 붙이지 않고 구간의 첫 토큰은 채점하지 않으므로 꽉 찬 구간의 정답 수는 "
                  "N-1입니다. 구간 PPL의 분모는 그 구간의 실제 정답 수입니다. "
                  "ppl·nll_sum이 null이면 무한대(정답 확률 0)이며, 개수는 infinite_nll_tokens에 있습니다. "
                  "ppl_finite는 두 조건 모두 NLL이 유한한 정답만으로 계산한 PPL입니다. "
                  "aggregate의 std는 표본 표준편차(n-1), weighted_mean은 구간 정답 수 무게 평균, "
                  "*_diff는 같은 구간의 (FTZ - 끔) 차이의 통계입니다."),
        "results": table,
        "seconds": parts.seconds,}
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)

    # 2) tokens.parquet : 정답별 기록 (창별 조각을 이어 붙여 넘긴다)
    written = save_token_table(output_dir / "tokens", positions, segments, torch.cat(parts.windows_of),
                               torch.cat(parts.context), torch.cat(parts.targets), nll, cols,
                               tokenizer, args.token_format)

    # 3) segments.csv : 구간별 결과 표 (구간 1개 = 1줄)
    pd.DataFrame(segment_rows(table)).to_csv(output_dir / "segments.csv", index=False, encoding="utf-8")

    # 4) windows.csv : 창별 요약 (구간 번호 포함)
    with (output_dir / "windows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(parts.window_rows[0]))
        writer.writeheader()
        writer.writerows(parts.window_rows)

    # 5) prob_histogram.json : 모든 정답 위치의 e_i 크기 분포를 합친 것
    #    counts[b] = 구간 b에 든 후보 수, zero_count = FTZ 전에 이미 0인 후보 수
    histogram = {
        "definition": "1차 FTZ 전 지수값 e_i = R(e^(z_i-m))의 분포. 구간 b(>=1)는 2^-b <= e < 2^-(b-1), "
                      "구간 0은 e == 1(최댓값). 0인 값은 zero_count. first_subnormal_bin 이상의 구간이 1차 FTZ로 0이 됩니다.",
        "temperature": args.temperature,
        "scored_tokens": int(positions.numel()),
        "vocab_size": int(model.config.vocab_size),
        "dtypes": {},}

    bin_counts = parts.hist_total[PROB_DTYPE]
    zero_count = int(cols["zeros_before_ftz"].sum())
    histogram["dtypes"][PROB_DTYPE] = {
        **layouts[PROB_DTYPE],
        "zero_count": zero_count,
        "total_candidates": int(bin_counts.sum()) + zero_count,   # = 정답 수 × 어휘 수
        "counts": bin_counts.tolist(),}

    with (output_dir / "prob_histogram.json").open("w", encoding="utf-8") as stream:
        json.dump(histogram, stream, ensure_ascii=False, indent=1, allow_nan=False)

    # 6) 옵션 파일들
    if args.per_token_histogram:
        import numpy as np

        np.savez_compressed(output_dir / "prob_histogram_per_token.npz", position=positions.numpy(),
                            **{name: torch.cat(v).numpy() for name, v in parts.hist_rows.items()})
    if args.dump_cases:
        save_cases(output_dir / "cases", parts.cases, ids, tokenizer, args.segment_size)

    # 7) environment.json : 실행 환경
    environment = collect_environment(args, model, started_at.isoformat(timespec="seconds"), parts.seconds)
    with (output_dir / "environment.json").open("w", encoding="utf-8") as stream:
        json.dump(environment, stream, ensure_ascii=False, indent=2, allow_nan=False)

    # 저장한 파일 목록과 크기 출력
    print(f"\n저장 폴더: {output_dir}")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(output_dir)} ({path.stat().st_size / 1024:.0f} KB)")
    if written:
        print(f"정답별 기록: {len(positions):,}줄 × {len(cols) + len(nll) + 6}열")
