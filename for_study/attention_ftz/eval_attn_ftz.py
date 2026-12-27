# ============================================================================
# eval_attn_ftz.py : attention softmax FTZ 실험의 실행 진입점
#   실행 (for_study 폴더에서): uv run attention_ftz/eval_attn_ftz.py --segment-size 2048
#   빠른 시간 측정:            uv run attention_ftz/eval_attn_ftz.py --segment-size 2048 --max-segments 2
#   1차·2차 각각:              uv run attention_ftz/eval_attn_ftz.py --segment-size 2048 --conditions noftz,ftz_exp,ftz_prob
# ----------------------------------------------------------------------------
# 무엇을 비교하나 (--conditions로 고름. 첫 번째 noftz가 기준, 기본 noftz,ftz)
#   noftz    (attn_noftz)    : 28층 attention softmax를 FP16으로 계산, FTZ 없음
#   ftz      (attn_ftz)      : 같은 계산 + FTZ 두 번 (e와 p)
#   ftz_exp  (attn_ftz_exp)  : 같은 계산 + 1차(e) FTZ만
#   ftz_prob (attn_ftz_prob) : 같은 계산 + 2차(p) FTZ만
#   모든 조건이 ftz_attention.py의 같은 함수를 쓰고 FTZ 두 줄의 켜짐만 다르다.
#
# 채점 (logits에는 FTZ가 들어가지 않는다)
#   NLL = logsumexp(z) − z_정답   (z = logits / T, FP32)
#   확률표를 만들지 않으므로 확률이 0이 되지 않고 PPL에 inf가 생기지 않는다.
#   → noftz와 각 조건의 PPL 차이 = 그 조건의 attention softmax FTZ 영향만.
#
# 순서 (구간마다)
#   조건마다 set_attn_implementation(등록 이름) → logits → FP32 채점 → del
#   여러 조건의 logits가 동시에 GPU에 있지 않게, 채점이 끝나면 바로 지운다.
#
# 구간 나누기와 시험지는 logit_ftz와 같다 (상위 폴더 data.py, dataset/prepared_data.json).
# 결과: summary.json, segments.csv, tokens.parquet, environment.json
#   기본 조건(noftz,ftz)  → results/attention_ftz/N<구간 크기>/
#   그 밖의 조건          → results/attention_ftz_<단계들>/N<구간 크기>/  (예: attention_ftz_exp_prob)
#   그림과 N 사이 비교는 plot_results.py, compare_segments.py (run_segments.sh가 자동 실행)
# ============================================================================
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

# 상위 폴더(for_study)의 공통 파일(data.py, device_utils.py, ftz_rule.py)을 import할 수 있게 경로에 추가
ROOT = Path(__file__).resolve().parent          # attention_ftz 폴더
COMMON = ROOT.parent                             # for_study 폴더. config.yaml, dataset/, results/ 기준 위치
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

import pandas as pd
import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM

from data import iter_segment_windows
from device_utils import DEVICE_CHOICES, resolve_device, resolve_dtype
import ftz_attention
from ftz_attention import CONDITIONS, DEFAULT_CONDITIONS, LABEL_FTZ, LABEL_NOFTZ, NAME_NOFTZ, STATS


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

    parser = argparse.ArgumentParser(description="attention softmax FTZ 실험", parents=[pre])
    parser.add_argument("--data", type=Path, default=COMMON / "dataset" / "prepared_data.json")
    parser.add_argument("--model", default=cfg.get("model", "meta-llama/Llama-3.2-3B"))
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=None,
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu (기본: config device, 없으면 auto)")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default=None,
                        help="모델 가중치 자료형 (기본: config dtype, 없으면 auto). FP16 attention 실험이므로 float16 권장")
    parser.add_argument("--segment-size", type=int, required=True, help="구간 크기 N (logit_ftz와 같은 의미)")
    parser.add_argument("--max-segments", type=int, default=None,
                        help="앞에서부터 이 개수의 구간만 채점 (시간 측정·시험용). 기본: 전체")
    parser.add_argument("--attn-chunk", type=int, default=256,
                        help="attention에서 query를 나누는 줄 수 (메모리 절약, 결과와 무관)")
    parser.add_argument("--chunk", type=int, default=256,
                        help="FP32 채점에서 한 번에 계산할 logits 줄 수 (메모리 절약, 결과와 무관)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="결과 폴더 (기본: 조건에 따라 results/attention_ftz[_단계들]/N<구간 크기>). 이미 있으면 멈춤")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                        help=f"실행할 조건, 쉼표 구분, 첫 번째는 noftz. 가능: {', '.join(CONDITIONS)} "
                             f"(기본: {','.join(DEFAULT_CONDITIONS)})")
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
    args.conditions = [CONDITIONS[k] for k in keys]      # 이후로는 Condition 목록
    args.device_strict = args.device is not None
    args.dtype_from_default = args.dtype is None
    args.device = args.device or cfg.get("device", "auto")
    args.dtype = args.dtype or cfg.get("dtype", "auto")
    return args


# ----------------------------------------------------------------------------
# load_prepared : 시험지 읽기 + 검증 (logit_ftz/eval_setup.py와 같은 검사)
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
# load_model : 처음부터 조건 A 이름으로 불러온다 (sdpa를 거치지 않음)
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
        print(f"[주의] 모델 가중치가 {weight_dtype}입니다. attention softmax는 FP16으로 계산하지만 "
              "Q·K·V가 FP16이 아니므로 실제 FP16 추론과 다를 수 있습니다. --dtype float16을 권장합니다.", flush=True)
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
# run_segments : 구간마다 선택한 조건들로 모델을 한 번씩 실행하고 FP32로 채점
# ----------------------------------------------------------------------------
def run_segments(model, windows, args):
    nll = {c.label: [] for c in args.conditions}
    positions, segments, targets_all = [], [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for number, window in enumerate(windows, 1):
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
                del logits                                       # 다음 조건 실행 전에 이 조건의 logits 해제
            positions.append(torch.tensor(window.target_positions[1:], dtype=torch.int64))
            segments.append(torch.full((scored,), window.segment, dtype=torch.int64))
            targets_all.append(targets.cpu())
            del input_ids
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {number}/{len(windows)} 채점 {scored}개 × {len(args.conditions)}조건 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return ({k: torch.cat(v) for k, v in nll.items()}, torch.cat(positions),
            torch.cat(segments), torch.cat(targets_all), seconds)


# ----------------------------------------------------------------------------
# summarize : 전체·구간별 PPL과 noftz 대비 각 조건의 차이, 층별 attention subnormal 통계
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
        row[f"nll_changed_tokens[{label}]"] = int((vals != base).sum())   # NLL이 조금이라도 달라진 정답 수
    if LABEL_FTZ in labels:   # 기존 compare_segments.py·plot_results.py가 읽는 키 (both 기준)
        for key in ("ppl_diff", "ppl_rel_diff", "nll_changed_tokens"):
            row[key] = row[f"{key}[{LABEL_FTZ}]"]
    return row


def summarize(nll, positions, segment_ids, windows, model, n, conditions):
    labels = [c.label for c in conditions[1:]]           # noftz 제외한 FTZ 조건들
    overall = {"scored": int(nll[LABEL_NOFTZ].numel()), **compare_fields(nll, labels)}

    rows = []
    for seg in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == seg
        row = {"segment": seg, "first_position": int(positions[sel].min()),
               "last_position": int(positions[sel].max()), "scored": int(sel.sum()),
               **compare_fields(nll, labels, sel)}
        rows.append(row)

    # 층마다 유효한 attention 가중치 수 = 헤드 수 × Σ_구간 L(L+1)/2  (causal로 가려진 자리 제외)
    heads = model.config.num_attention_heads
    valid = heads * sum(len(w.input_ids) * (len(w.input_ids) + 1) // 2 for w in windows)
    stats = STATS.as_dict()
    for layers in stats.values():
        for c in layers.values():
            c["valid_weights"] = valid
            c["sub_exp_rate"] = c["sub_exp"] / valid
            c["sub_prob_rate"] = c["sub_prob"] / valid
    return {"segment_size": n, "overall": overall, "segments": rows, "attention_subnormal": stats}


def print_report(table, conditions) -> None:
    o = table["overall"]
    print(f"\nN={table['segment_size']:,}  정답 {o['scored']:,}개  (logits는 FP32 채점, FTZ 없음)")
    print(f"  {LABEL_NOFTZ:<14} PPL {o[f'ppl[{LABEL_NOFTZ}]']:.6f}  (기준)")
    for c in conditions[1:]:
        l = c.label
        print(f"  {l:<14} PPL {o[f'ppl[{l}]']:.6f}  차이 {o[f'ppl_diff[{l}]']:+.6f} "
              f"({o[f'ppl_rel_diff[{l}]']:+.4%}), NLL이 달라진 정답 {o[f'nll_changed_tokens[{l}]']:,}개")
    print("attention softmax에서 0 < x < 2^-14 인 값 (층 합계)")
    for label, layers in table["attention_subnormal"].items():
        sub_e = sum(c["sub_exp"] for c in layers.values())
        sub_p = sum(c["sub_prob"] for c in layers.values())
        valid = sum(c["valid_weights"] for c in layers.values())
        print(f"  {label:<14} e: {sub_e:,} ({sub_e / valid:.4%})   p: {sub_p:,} ({sub_p / valid:.4%})")


def save_results(output_dir: Path, args, model, meta, table, positions, segments, targets, nll,
                 seconds, started_at) -> None:
    output_dir.mkdir(parents=True)
    summary = {
        "settings": {
            "experiment": "attention_ftz",
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": [c.label for c in args.conditions],
            "condition_meaning": {c.label: f"{c.meaning} ({c.name})" for c in args.conditions},
            "ftz_stages": {c.label: c.stages for c in args.conditions},
            "logit_scoring": "FP32 log_softmax (no FP16 softmax, no FTZ on logits)",
            "softmax_dtype": "float16", "temperature": args.temperature,
            "segment_size": args.segment_size, "max_segments": args.max_segments,
            "attn_chunk": args.attn_chunk, "chunk": args.chunk, "seed": args.seed,
            "eval_tokens": int(positions.numel()),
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


# default_output_dir : 기본 조건이면 기존 폴더, 아니면 FTZ 단계 이름을 붙인 폴더
def default_output_dir(args) -> Path:
    if tuple(args.condition_keys) == DEFAULT_CONDITIONS:
        folder = "attention_ftz"
    else:
        folder = "attention_ftz_" + "_".join(c.stages for c in args.conditions[1:])
    return COMMON / "results" / folder / f"N{args.segment_size}"


def main() -> None:
    args = parse_args()
    started_at = datetime.now()
    args.device = resolve_device(args.device, strict=args.device_strict)
    args.dtype = resolve_dtype(args.dtype, args.device, from_default=args.dtype_from_default)
    torch.manual_seed(args.seed)
    ftz_attention.configure(attn_chunk=args.attn_chunk)
    ids, meta = load_prepared(args.data, args)
    output_dir = args.output_dir or default_output_dir(args)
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

    STATS.reset()
    nll, positions, segments, targets, seconds = run_segments(model, windows, args)
    if positions.unique().numel() != positions.numel() or positions.numel() != expected:
        raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
    table = summarize(nll, positions, segments, windows, model, args.segment_size, args.conditions)
    print_report(table, args.conditions)
    save_results(output_dir, args, model, meta, table, positions, segments, targets, nll, seconds, started_at)


if __name__ == "__main__":
    main()
