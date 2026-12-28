# ============================================================================
# eval_attn_p0.py : 2차 FTZ 손실 P0 + 재정규화 실험의 실행 진입점
#   실행 (프로젝트 폴더에서):
#     uv run attention_ftz/attention_ftz_P0/eval_attn_p0.py --segment-size 2048
#   빠른 시간 측정:
#     uv run attention_ftz/attention_ftz_P0/eval_attn_p0.py --segment-size 2048 --max-segments 2
#   토큰별 P0 파일 없이 (용량 절약):
#     uv run attention_ftz/attention_ftz_P0/eval_attn_p0.py --segment-size 2048 --no-token-p0
# ----------------------------------------------------------------------------
# 무엇을 비교하나 (--conditions, 첫 번째는 noftz. 기본 noftz,ftz_prob,ftz_prob_rn)
#   noftz       (attn_noftz)       : FTZ 끔 (기준). P0 = 2차 FTZ를 켰다면 잃었을 양
#   ftz_prob    (attn_ftz_prob)    : 2차(p) FTZ만. 줄의 합 = 1 − P0
#   ftz_prob_rn (attn_ftz_prob_rn) : 2차 FTZ 후 × 1/(1−P0). 줄의 합 = 1
#   1차(e) FTZ는 모든 모드에서 끔. 계산 정의는 ftz_attention_p0.py.
#
# 채점은 attention_ftz/eval_attn_ftz.py와 같다 (logits에는 FTZ 없음, FP32 log_softmax).
#   noftz와 ftz_prob의 PPL은 기존 results/attention_ftz/ftz_each/ftz_p/N<크기>/ 결과와 같아야 한다.
#
# 결과: results/attention_ftz_P0/N<구간 크기>/
#   summary.json          설정, PPL, 층별 통계 (sub_prob, P0 통계, X 분포 요약)
#   segments.csv          구간별 PPL
#   tokens.parquet        정답 토큰별 NLL (position, segment, target_id, nll_<조건>)
#   p0_tokens_<조건>.npy  토큰·층·head별 P0, float32 [정답 토큰 수, 층 28, head 24]
#                         행 순서 = tokens.parquet. 값 = 그 정답 토큰을 예측한 위치(바로 앞 query)의 P0
#                         N=전체 기준 조건당 약 780MB → .gitignore (서버에만 보관)
#   x_pmf.npz             X의 정확한 분포: values[15361] = FP16 값, <조건>[층, 15361] = 개수
#                         (causal로 가려진 자리는 빠져 있다 → 합 = 유효 가중치 수)
#   environment.json      실행 환경
#   그림은 plot_p0.py (run_p0.sh가 자동 실행)
#
# 결과 폴더는 시작할 때 만든다 (p0_tokens를 구간마다 바로 파일에 쓰기 때문).
#   중간에 실패하면 폴더가 남으므로, 지운 뒤 다시 실행한다.
# ============================================================================
# [공부용 설명] 실행 흐름
#   1. parse_args → 시험지(prepared_data.json) 검증 → 모델 로딩 (noftz 이름으로)
#   2. 구간(window) 목록을 만들고, 결과 폴더와 p0_tokens_<조건>.npy 파일을 미리 만든다
#   3. run_segments: 구간마다 조건 3개로 모델을 실행 → NLL 채점, 층별 줄 P0를 꺼내 npy에 씀
#      (층별 통계는 그동안 ftz_attention_p0.STATS에 GPU 텐서로 누적됨)
#   4. summarize: PPL 비교 + STATS를 숫자로 바꿔 P0·X 통계 계산
#   5. print_report, save_results
#   for_study 폴더에서 실행할 때: uv run attention_ftz/attention_ftz_P0/eval_attn_p0.py --segment-size 2048
#   (COMMON = for_study 이므로 결과는 for_study/results/attention_ftz_P0/ 에 생긴다)
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parent          # attention_ftz/attention_ftz_P0 폴더
COMMON = ROOT.parent.parent                     # 프로젝트 폴더 (config.yaml, data.py, dataset/, results/)
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import numpy as np
import pandas as pd
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM

from data import iter_segment_windows
from device_utils import DEVICE_CHOICES, resolve_device, resolve_dtype
import ftz_attention_p0
from ftz_attention_p0 import (CONDITIONS, DEFAULT_CONDITIONS, LABEL_NOFTZ, NAME_NOFTZ, P0_BINS, P0_LOG_MAX,
                              P0_LOG_MIN, POS_BINS, POS_BUCKET, STATS, X_BINS, X_SUB_END)

EXPERIMENT = "attention_ftz_p0"
RESULTS_FOLDER = "attention_ftz_P0"
# [공부용] 0~15360 정수를 int16으로 만든 뒤 같은 비트를 FP16으로 다시 읽으면(view) 각 비트 패턴의 실제 값이 된다.
#   예) 0x3C00 = 15360 → 1.0, 0x0400 = 1024 → 2^-14, 1 → 2^-24
X_VALUES = torch.arange(X_BINS, dtype=torch.int16).view(torch.float16).double()   # 비트 패턴 → FP16 값
P0_EDGES = torch.linspace(P0_LOG_MIN, P0_LOG_MAX, P0_BINS + 1, dtype=torch.float64)


# ----------------------------------------------------------------------------
# parse_args : 명령줄 > config.yaml > 코드 기본값
# ----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=COMMON / "config.yaml")
    known, _ = pre.parse_known_args()
    cfg = {}
    if known.config.exists():
        with known.config.open(encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream) or {}

    parser = argparse.ArgumentParser(description="attention 2차 FTZ 손실 P0 + 재정규화 실험", parents=[pre])
    parser.add_argument("--data", type=Path, default=COMMON / "dataset" / "prepared_data.json")
    parser.add_argument("--model", default=cfg.get("model", "meta-llama/Llama-3.2-3B"))
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=None,
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu (기본: config device, 없으면 auto)")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default=None,
                        help="모델 가중치 자료형 (기본: config dtype, 없으면 auto). float16 권장")
    parser.add_argument("--segment-size", type=int, required=True, help="구간 크기 N")
    parser.add_argument("--max-segments", type=int, default=None,
                        help="앞에서부터 이 개수의 구간만 채점 (시간 측정·시험용). 기본: 전체")
    parser.add_argument("--attn-chunk", type=int, default=256,
                        help="attention에서 query를 나누는 줄 수 (메모리 절약, 결과와 무관)")
    parser.add_argument("--chunk", type=int, default=256,
                        help="FP32 채점에서 한 번에 계산할 logits 줄 수 (메모리 절약, 결과와 무관)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"결과 폴더 (기본: results/{RESULTS_FOLDER}/N<구간 크기>). 이미 있으면 멈춤")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                        help=f"실행할 조건, 쉼표 구분, 첫 번째는 noftz. 가능: {', '.join(CONDITIONS)}")
    parser.add_argument("--no-token-p0", action="store_true",
                        help="토큰·층·head별 P0 파일(p0_tokens_<조건>.npy)을 저장하지 않음")
    args = parser.parse_args()
    args.cfg = cfg

    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature는 유한한 양수여야 합니다.")
    if args.chunk < 1 or args.attn_chunk < 1:
        parser.error("chunk와 attn-chunk는 양수여야 합니다.")
    if args.segment_size < 2:
        parser.error("--segment-size는 2 이상이어야 합니다.")
    if args.max_segments is not None and args.max_segments < 1:
        parser.error("--max-segments는 1 이상이어야 합니다.")
    keys = [k.strip() for k in args.conditions.split(",") if k.strip()]
    unknown = [k for k in keys if k not in CONDITIONS]
    if unknown:
        parser.error(f"알 수 없는 조건: {unknown}. 가능: {list(CONDITIONS)}")
    if len(set(keys)) != len(keys):
        parser.error("--conditions에 같은 조건이 두 번 있습니다.")
    if len(keys) < 2 or keys[0] != "noftz":
        parser.error("--conditions의 첫 번째는 noftz(기준)이고, FTZ 조건이 하나 이상 있어야 합니다.")
    args.condition_keys = keys
    args.conditions = [CONDITIONS[k] for k in keys]
    args.device_strict = args.device is not None
    args.dtype_from_default = args.dtype is None
    args.device = args.device or cfg.get("device", "auto")
    args.dtype = args.dtype or cfg.get("dtype", "auto")
    return args


# ----------------------------------------------------------------------------
# load_prepared : 시험지 읽기 + 검증 (eval_attn_ftz.py와 같은 검사)
# ----------------------------------------------------------------------------
def load_prepared(path: Path, args) -> tuple[list[int], dict]:
    if not path.exists():
        raise SystemExit(f"시험지가 없습니다: {path}\n"
                         "data.py로 만들거나 --data로 prepared_data.json 위치를 지정하세요.")
    with path.open(encoding="utf-8") as stream:
        prepared = json.load(stream)
    meta, ids = prepared["metadata"], prepared["token_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if digest != meta["token_ids_sha256"]:
        raise SystemExit("prepared_data.json의 토큰 해시가 메타데이터와 다릅니다. 파일이 손상되었습니다.")
    for key in ("dataset", "dataset_config", "split"):
        if key in args.cfg and args.cfg[key] != meta[key]:
            raise SystemExit(f"config {key}={args.cfg[key]!r}와 시험지 {meta[key]!r}가 다릅니다.")
    if meta.get("saved_input_tokens") != meta.get("total_split_tokens"):
        raise SystemExit("prepared_data.json에 split 전체 토큰이 저장되어 있지 않습니다. 수정된 data.py로 다시 만드세요.")
    if args.segment_size > len(ids):
        raise SystemExit(f"구간 크기 {args.segment_size:,}가 시험지 토큰 수 {len(ids):,}보다 큽니다.")
    return ids, meta


# ----------------------------------------------------------------------------
# load_model : 처음부터 noftz 이름으로 불러온다 (sdpa를 거치지 않음)
# ----------------------------------------------------------------------------
def load_model(args, ids):
    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype}, attention={NAME_NOFTZ})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device_map={"": args.device}, low_cpu_mem_usage=True,
        attn_implementation=NAME_NOFTZ)
    model.eval()
    if model.config.vocab_size <= max(ids):
        raise SystemExit("모델 어휘 크기가 시험지 토큰 ID보다 작습니다. 같은 토크나이저의 모델인지 확인하세요.")
    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is not None and args.segment_size > max_positions:
        raise SystemExit(f"구간 크기 {args.segment_size:,}가 모델 최대 길이 {max_positions:,}보다 큽니다.")
    weight_dtype = next(model.parameters()).dtype
    if weight_dtype != torch.float16:
        print(f"[주의] 모델 가중치가 {weight_dtype}입니다. --dtype float16을 권장합니다.", flush=True)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return model


# ----------------------------------------------------------------------------
# fp32_nll : logits 여러 줄 → 정답 NLL (FP32 log_softmax, FTZ 없음)
# ----------------------------------------------------------------------------
def fp32_nll(logits, targets, temperature):
    z = logits.float() / temperature
    return (torch.logsumexp(z, dim=-1) - z.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).double()


# ----------------------------------------------------------------------------
# open_p0_files : 조건마다 토큰·층·head별 P0 파일을 미리 만든다 (구간마다 바로 씀, RAM에 다 올리지 않음)
# ----------------------------------------------------------------------------
# [공부용] np.lib.format.open_memmap : 디스크에 .npy 파일을 미리 만들고, 배열처럼 잘라서 쓰면 바로 파일에 기록된다.
#   780MB짜리 배열 3개를 RAM에 모두 올리지 않아도 된다. 나중에 np.load(..., mmap_mode='r')로 일부만 읽을 수 있다.
def open_p0_files(output_dir: Path, args, model, tokens: int) -> dict:
    shape = (tokens, model.config.num_hidden_layers, model.config.num_attention_heads)
    gib = np.prod(shape) * 4 / 1024**3
    print(f"토큰별 P0 파일: 조건당 {shape} float32 ≈ {gib:.2f} GiB × {len(args.conditions)}조건", flush=True)
    return {c.label: np.lib.format.open_memmap(output_dir / f"p0_tokens_{c.label}.npy", mode="w+",
                                               dtype=np.float32, shape=shape)
            for c in args.conditions}


# ----------------------------------------------------------------------------
# run_segments : 구간마다 선택한 조건들로 모델을 한 번씩 실행하고 FP32로 채점
#   p0_files가 있으면 forward마다 층별 [head, L] P0를 꺼내 정답 토큰 줄만 파일에 쓴다.
# ----------------------------------------------------------------------------
def run_segments(model, windows, args, p0_files):
    nll = {c.label: [] for c in args.conditions}
    positions, segments, targets_all = [], [], []
    n_layers = model.config.num_hidden_layers
    STATS.keep_rows = p0_files is not None
    offset = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for number, window in enumerate(windows, 1):
            length = len(window.input_ids)
            input_ids = torch.tensor([window.input_ids], dtype=torch.long, device=args.device)
            scored = window.scored_tokens
            targets = input_ids[0, -scored:]                     # 정답 = 실제 문서의 다음 토큰
            for c in args.conditions:
                model.set_attn_implementation(c.name)            # 28층 attention이 이 이름의 함수로 계산됨
                if model.config._attn_implementation != c.name:
                    raise RuntimeError(f"attention 구현 전환 실패: {model.config._attn_implementation} != {c.name}")
                # 위치 i의 logits는 토큰 i+1을 예측 → 끝 1개(구간 밖 예측)를 버려 정답 scored개와 줄을 맞춤
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=scored + 1).logits[0, :-1]
                parts = [fp32_nll(logits[b:b + args.chunk], targets[b:b + args.chunk], args.temperature).cpu()
                         for b in range(0, scored, args.chunk)]
                nll[c.label].append(torch.cat(parts))
                del logits
                if p0_files is not None:
                    rows = STATS.take_rows()
                    if sorted(rows) != list(range(n_layers)):
                        raise RuntimeError(f"층별 P0가 {len(rows)}개 층에서만 왔습니다 (기대 {n_layers}).")
                    block = torch.stack([rows[layer] for layer in range(n_layers)])   # [층, head, L]
                    # 정답 토큰 j(구간 안 위치)를 예측한 query = 위치 j−1 → logits와 같은 줄
                    # [공부용] 줄 맞추기: logits[i]는 토큰 i+1을 예측한다. 구간 길이 L, 채점 scored = L−1 이면
                    #   정답 토큰 위치 1..L−1 ↔ 예측한 query 위치 0..L−2 = [L−1−scored : L−1].
                    #   그래서 npy의 한 행 = tokens.parquet의 같은 행 정답을 예측할 때 그 query가 잃은 확률 P0 (층 × head).
                    #   마지막 query(L−1)의 P0는 구간 밖 토큰을 예측하므로 npy에는 없다 (층별 통계에는 들어 있음).
                    block = block[:, :, length - 1 - scored:length - 1]
                    p0_files[c.label][offset:offset + scored] = block.permute(2, 0, 1).cpu().numpy()
                    del rows, block
            offset += scored
            positions.append(torch.tensor(window.target_positions[1:], dtype=torch.int64))
            segments.append(torch.full((scored,), window.segment, dtype=torch.int64))
            targets_all.append(targets.cpu())
            del input_ids
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {number}/{len(windows)} 채점 {scored}개 × {len(args.conditions)}조건 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    STATS.keep_rows = False
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return ({k: torch.cat(v) for k, v in nll.items()}, torch.cat(positions),
            torch.cat(segments), torch.cat(targets_all), seconds)


# ----------------------------------------------------------------------------
# summarize : PPL 비교 + 층별 P0 통계 + X 분포 요약
# ----------------------------------------------------------------------------
def ppl(values) -> float:
    return math.exp(values.mean().item())


# compare_fields : noftz 대비 각 FTZ 조건의 PPL·차이 (sel로 구간 선택, 기본 전체)
def compare_fields(nll, labels, sel=slice(None)) -> dict:
    base = nll[LABEL_NOFTZ][sel]
    row = {f"ppl[{LABEL_NOFTZ}]": ppl(base)}
    for label in labels:
        vals = nll[label][sel]
        row[f"ppl[{label}]"] = ppl(vals)
        row[f"ppl_diff[{label}]"] = row[f"ppl[{label}]"] - row[f"ppl[{LABEL_NOFTZ}]"]
        row[f"ppl_rel_diff[{label}]"] = row[f"ppl_diff[{label}]"] / row[f"ppl[{LABEL_NOFTZ}]"]
        row[f"nll_changed_tokens[{label}]"] = int((vals != base).sum())
    return row


# x_summary : X의 개수 배열(causal 자리 뺀 것) → 평균, 분산, 분위수, subnormal 비율·조건부 평균
# [공부용] cnt[k] = FP16 값 X_VALUES[k]가 나온 횟수 → prob[k] = cnt[k] / 전체
#   E[X] = Σ x·P(x),  Var[X] = Σ x²·P(x) − E[X]²
#   x_sub_rate = P(0 < X < 2^-14) = 비트 1~0x03FF의 확률 합 (= 기존 sub_prob_rate와 같아야 함)
#   x_sub_mean = E[X | 0 < X < 2^-14] = Σ_sub x·cnt / Σ_sub cnt
#   분위수: 누적확률 cdf가 처음으로 a 이상이 되는 값 (searchsorted). 근사가 아니라 정확한 값.
#   참고: 줄마다 X의 합이 1이므로 E[X] = 줄 수 / 유효 가중치 수 ≈ 2/(L+1) 로 거의 정해진다.
def x_summary(cnt: torch.Tensor) -> dict:
    total = cnt.sum().item()
    prob = cnt / total
    mean = (prob * X_VALUES).sum().item()
    var = max((prob * X_VALUES * X_VALUES).sum().item() - mean * mean, 0.0)
    sub = cnt[1:X_SUB_END]
    n_sub = sub.sum().item()
    cdf = prob.cumsum(0)

    def quantile(a: float) -> float:
        i = int(torch.searchsorted(cdf, torch.tensor([a], dtype=torch.float64))[0].clamp_max(X_BINS - 1))
        return X_VALUES[i].item()

    return {"x_count": int(total), "x_mean": mean, "x_std": math.sqrt(var),
            "x_zero_rate": prob[0].item(), "x_sub_rate": n_sub / total,
            "x_sub_mean": (sub * X_VALUES[1:X_SUB_END]).sum().item() / n_sub if n_sub else 0.0,
            "x_median": quantile(0.5), "x_q90": quantile(0.9), "x_q99": quantile(0.99),
            "x_q999": quantile(0.999)}


# p0_summary : 누적값 → P0 평균, 표준편차, 최댓값, 0인 줄 비율, 분위수(히스토그램 구간 위 경계로 근사)
# [공부용] 평균 = ΣP0 / n,  표준편차 = sqrt(ΣP0²/n − 평균²)  (합과 제곱합만 누적해도 계산 가능)
#   분위수는 P0 값을 다 저장하지 않으므로 히스토그램(0.05 decade 간격, 약 12%)으로 근사한다.
#   정확한 값이 필요하면 p0_tokens_*.npy에서 직접 계산할 수 있다 (단, 마지막 query 줄은 빠져 있음).
def p0_summary(c: dict) -> dict:
    n = c["p0_rows"]
    mean = c["p0_sum"] / n
    hist = c["p0_hist"]
    outside = n - c["p0_zero"] - sum(hist)       # 범위 밖 양수 P0 (이론상 0)

    def quantile(a: float) -> float:
        target, acc = a * n, c["p0_zero"]
        if acc >= target:
            return 0.0
        for i, h in enumerate(hist):
            acc += h
            if acc >= target:
                return float(10 ** P0_EDGES[i + 1])
        return float(10 ** P0_LOG_MAX)

    return {"p0_mean": mean, "p0_std": math.sqrt(max(c["p0_sumsq"] / n - mean * mean, 0.0)),
            "p0_zero_rate": c["p0_zero"] / n, "p0_hist_outside": int(outside),
            "p0_median": quantile(0.5), "p0_q90": quantile(0.9), "p0_q99": quantile(0.99),
            "p0_pos_mean": [s / k if k else None for s, k in zip(c["p0_pos_sum"], c["p0_pos_cnt"])]}


# [공부용] 결과 구조 (summary.json['results'])
#   overall / segments           : PPL과 noftz 대비 차이
#   attention_subnormal[조건][층] : sub_prob, P0 통계(p0_mean, p0_std, p0_max, p0_hist ...), X 요약(x_mean ...)
#   layer_stats_total[조건]       : 모든 층을 합친 값 (보고용 대표값)
#   X의 전체 분포(층마다 15,361칸)는 너무 커서 summary.json 대신 x_pmf.npz에 저장한다.
def summarize(nll, positions, segment_ids, windows, model, n, conditions):
    labels = [c.label for c in conditions[1:]]
    overall = {"scored": int(nll[LABEL_NOFTZ].numel()), **compare_fields(nll, labels)}

    rows = []
    for seg in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == seg
        rows.append({"segment": seg, "first_position": int(positions[sel].min()),
                     "last_position": int(positions[sel].max()), "scored": int(sel.sum()),
                     **compare_fields(nll, labels, sel)})

    # 층마다: 유효 가중치 = 헤드 × Σ L(L+1)/2, 줄 수 = 헤드 × Σ L
    #   (x_pmf에서 causal 자리는 ftz_attention_p0.chunk_stats가 이미 뺐다)
    heads = model.config.num_attention_heads
    lengths = [len(w.input_ids) for w in windows]
    valid = heads * sum(L * (L + 1) // 2 for L in lengths)
    n_rows = heads * sum(lengths)

    stats = STATS.as_dict()
    x_pmf = {}                                   # {조건: [층, X_BINS]} → x_pmf.npz (summary.json에는 넣지 않음)
    totals = {}
    for label, layers in stats.items():
        pmfs = []
        for layer, c in layers.items():
            cnt = torch.tensor(c.pop("x_pmf"), dtype=torch.float64)
            if c["p0_rows"] != n_rows or int(cnt.sum().item()) != valid:
                raise RuntimeError(f"{label} 층 {layer}: 줄 수 또는 X 개수가 맞지 않습니다.")
            pmfs.append(cnt)
            c["valid_weights"] = valid
            c["sub_exp_rate"] = c["sub_exp"] / valid
            c["sub_prob_rate"] = c["sub_prob"] / valid
            c.update(x_summary(cnt))
            c.update(p0_summary(c))
        x_pmf[label] = torch.stack(pmfs).numpy().astype(np.int64)

        # 모든 층 합계
        allc = list(layers.values())
        p0_sum = sum(c["p0_sum"] for c in allc)
        p0_rows = sum(c["p0_rows"] for c in allc)
        p0_mean = p0_sum / p0_rows
        totals[label] = {
            "sub_prob": sum(c["sub_prob"] for c in allc),
            "sub_prob_rate": sum(c["sub_prob"] for c in allc) / (valid * len(allc)),
            "p0_mean": p0_mean,
            "p0_std": math.sqrt(max(sum(c["p0_sumsq"] for c in allc) / p0_rows - p0_mean ** 2, 0.0)),
            "p0_max": max(c["p0_max"] for c in allc),
            "p0_zero_rate": sum(c["p0_zero"] for c in allc) / p0_rows,
            **x_summary(torch.stack(pmfs).sum(0)),
        }
    return {"segment_size": n, "overall": overall, "segments": rows,
            "layer_stats_total": totals, "attention_subnormal": stats}, x_pmf


def print_report(table, conditions) -> None:
    o = table["overall"]
    print(f"\nN={table['segment_size']:,}  정답 {o['scored']:,}개  (logits는 FP32 채점, FTZ 없음)")
    print(f"  {LABEL_NOFTZ:<17} PPL {o[f'ppl[{LABEL_NOFTZ}]']:.6f}  (기준)")
    for c in conditions[1:]:
        l = c.label
        print(f"  {l:<17} PPL {o[f'ppl[{l}]']:.6f}  차이 {o[f'ppl_diff[{l}]']:+.6f} "
              f"({o[f'ppl_rel_diff[{l}]']:+.4%}), NLL이 달라진 정답 {o[f'nll_changed_tokens[{l}]']:,}개")
    print("2차 FTZ 대상 X (0 < X < 2^-14)와 줄마다 잃는 확률 P0 (층 합계)")
    for label, t in table["layer_stats_total"].items():
        print(f"  {label:<17} P(0<X<2^-14) {t['sub_prob_rate']:.4%}  E[X|sub] {t['x_sub_mean']:.3e}  "
              f"E[X] {t['x_mean']:.3e}  P0 평균 {t['p0_mean']:.3e} (표준편차 {t['p0_std']:.3e}, 최대 {t['p0_max']:.3e})")


def save_results(output_dir: Path, args, meta, table, x_pmf, positions, segments, targets, nll,
                 seconds, started_at, model, token_p0: bool) -> None:
    labels = [c.label for c in args.conditions]
    summary = {
        "settings": {
            "experiment": EXPERIMENT,
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": labels,
            "condition_meaning": {c.label: f"{c.meaning} ({c.name})" for c in args.conditions},
            "ftz_stages": {c.label: c.stages for c in args.conditions},
            "first_ftz_on_exp": False,
            "logit_scoring": "FP32 log_softmax (no FP16 softmax, no FTZ on logits)",
            "softmax_dtype": "float16", "temperature": args.temperature,
            "segment_size": args.segment_size, "max_segments": args.max_segments,
            "attn_chunk": args.attn_chunk, "chunk": args.chunk, "seed": args.seed,
            "eval_tokens": int(positions.numel()),
            "definitions": {
                "X": "attention softmax의 2차 FTZ 직전 확률값 (FP16), causal로 가려진 자리 제외",
                "P0": "한 줄(한 head의 한 query)에서 0 < X < 2^-14 인 X의 합 = 2차 FTZ로 잃는 확률",
                "p0_hist": f"log10(P0) 히스토그램, [{P0_LOG_MIN}, {P0_LOG_MAX}] {P0_BINS}칸, P0=0인 줄 제외",
                "p0_pos_mean": f"query 위치 {POS_BUCKET}개 단위 평균 ({POS_BINS}칸)",
                "p0_quantiles": "히스토그램 구간 위 경계로 근사",
            },
            "files": {
                "x_pmf.npz": f"values[{X_BINS}] = FP16 값, <조건>[층, {X_BINS}] = 개수 (합 = valid_weights)",
                "p0_tokens_<조건>.npy": ("float32 [정답 토큰, 층, head], 행 순서 = tokens.parquet, "
                                        "값 = 그 정답을 예측한 query 위치의 P0") if token_p0 else "저장 안 함",
            },
        },
        "data": {k: meta[k] for k in ("dataset", "dataset_config", "split", "tokenizer", "token_ids_sha256")},
        "results": table,
        "seconds": seconds,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    pd.DataFrame([{"segment_size": table["segment_size"], **s} for s in table["segments"]]).to_csv(
        output_dir / "segments.csv", index=False, encoding="utf-8")
    pd.DataFrame({"position": positions.numpy(), "segment": segments.numpy(), "target_id": targets.numpy(),
                  **{f"nll_{c.label}": nll[c.label].numpy() for c in args.conditions}}
                 ).to_parquet(output_dir / "tokens.parquet", index=False)
    np.savez_compressed(output_dir / "x_pmf.npz", values=X_VALUES.numpy(), **x_pmf)
    env = {"started_at": started_at.isoformat(timespec="seconds"), "seconds": seconds, "command": sys.argv,
           "python": sys.version, "platform": platform.platform(),
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "torch_cuda": torch.version.cuda},
           "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
           "gpu": None}
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        env["gpu"] = {"name": props.name, "total_memory_gib": props.total_memory / 1024**3,
                      "peak_memory_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3}
    with (output_dir / "environment.json").open("w", encoding="utf-8") as stream:
        json.dump(env, stream, ensure_ascii=False, indent=2)
    print(f"\n저장 폴더: {output_dir}")


def main() -> None:
    args = parse_args()
    started_at = datetime.now()
    args.device = resolve_device(args.device, strict=args.device_strict)
    args.dtype = resolve_dtype(args.dtype, args.device, from_default=args.dtype_from_default)
    torch.manual_seed(args.seed)
    ftz_attention_p0.configure(attn_chunk=args.attn_chunk)
    ids, meta = load_prepared(args.data, args)
    output_dir = args.output_dir or COMMON / "results" / RESULTS_FOLDER / f"N{args.segment_size}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    model = load_model(args, ids)
    windows = list(iter_segment_windows(ids, segment_size=args.segment_size))
    if args.max_segments is not None:
        windows = windows[:args.max_segments]
    expected = sum(w.scored_tokens for w in windows)
    n_cond = len(args.conditions)
    print(f"구간 크기 N={args.segment_size:,}: 구간 {len(windows)}개 × 조건 {n_cond}개 "
          f"({', '.join(c.label for c in args.conditions)}, 모델 {n_cond * len(windows)}번 실행), "
          f"정답 {expected:,}개", flush=True)

    output_dir.mkdir(parents=True)
    token_p0 = not args.no_token_p0
    p0_files = open_p0_files(output_dir, args, model, expected) if token_p0 else None

    STATS.reset()
    nll, positions, segments, targets, seconds = run_segments(model, windows, args, p0_files)
    if positions.unique().numel() != positions.numel() or positions.numel() != expected:
        raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
    if p0_files is not None:
        for f in p0_files.values():
            f.flush()
        del p0_files
    table, x_pmf = summarize(nll, positions, segments, windows, model, args.segment_size, args.conditions)
    print_report(table, args.conditions)
    save_results(output_dir, args, meta, table, x_pmf, positions, segments, targets, nll, seconds,
                 started_at, model, token_p0)


if __name__ == "__main__":
    main()
