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

ROOT = Path(__file__).resolve().parent
COMMON = ROOT.parent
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
from ftz_attention import CONDITIONS, LABEL_FTZ, LABEL_NOFTZ, NAME_NOFTZ, STATS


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
                        help="결과 폴더 (기본: results/attention_ftz/N<구간 크기>). 이미 있으면 멈춤")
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
    args.device_strict = args.device is not None
    args.dtype_from_default = args.dtype is None
    args.device = args.device or cfg.get("device", "auto")
    args.dtype = args.dtype or cfg.get("dtype", "auto")
    return args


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


def fp32_nll(logits, targets, temperature):
    z = logits.float() / temperature
    return (torch.logsumexp(z, dim=-1) - z.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).double()


def run_segments(model, windows, args):
    nll = {label: [] for label, _ in CONDITIONS}
    positions, segments, targets_all = [], [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for number, window in enumerate(windows, 1):
            input_ids = torch.tensor([window.input_ids], dtype=torch.long, device=args.device)
            scored = window.scored_tokens
            targets = input_ids[0, -scored:]
            for label, name in CONDITIONS:
                model.set_attn_implementation(name)
                if model.config._attn_implementation != name:
                    raise RuntimeError(f"attention 구현 전환 실패: {model.config._attn_implementation} != {name}")
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=scored + 1).logits[0, :-1]
                parts = [fp32_nll(logits[b:b + args.chunk], targets[b:b + args.chunk], args.temperature).cpu()
                         for b in range(0, scored, args.chunk)]
                nll[label].append(torch.cat(parts))
                del logits
            positions.append(torch.tensor(window.target_positions[1:], dtype=torch.int64))
            segments.append(torch.full((scored,), window.segment, dtype=torch.int64))
            targets_all.append(targets.cpu())
            del input_ids
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {number}/{len(windows)} 채점 {scored}개 × 2조건 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return ({k: torch.cat(v) for k, v in nll.items()}, torch.cat(positions),
            torch.cat(segments), torch.cat(targets_all), seconds)


def ppl(values) -> float:
    return math.exp(values.mean().item())


def summarize(nll, positions, segment_ids, windows, model, n):
    a, b = nll[LABEL_NOFTZ], nll[LABEL_FTZ]
    overall = {"scored": int(a.numel()), f"ppl[{LABEL_NOFTZ}]": ppl(a), f"ppl[{LABEL_FTZ}]": ppl(b)}
    overall["ppl_diff"] = overall[f"ppl[{LABEL_FTZ}]"] - overall[f"ppl[{LABEL_NOFTZ}]"]
    overall["ppl_rel_diff"] = overall["ppl_diff"] / overall[f"ppl[{LABEL_NOFTZ}]"]
    overall["nll_changed_tokens"] = int((a != b).sum())

    rows = []
    for seg in segment_ids.unique(sorted=True).tolist():
        sel = segment_ids == seg
        row = {"segment": seg, "first_position": int(positions[sel].min()),
               "last_position": int(positions[sel].max()), "scored": int(sel.sum()),
               f"ppl[{LABEL_NOFTZ}]": ppl(a[sel]), f"ppl[{LABEL_FTZ}]": ppl(b[sel])}
        row["ppl_diff"] = row[f"ppl[{LABEL_FTZ}]"] - row[f"ppl[{LABEL_NOFTZ}]"]
        rows.append(row)

    heads = model.config.num_attention_heads
    valid = heads * sum(len(w.input_ids) * (len(w.input_ids) + 1) // 2 for w in windows)
    stats = STATS.as_dict()
    for layers in stats.values():
        for c in layers.values():
            c["valid_weights"] = valid
            c["sub_exp_rate"] = c["sub_exp"] / valid
            c["sub_prob_rate"] = c["sub_prob"] / valid
    return {"segment_size": n, "overall": overall, "segments": rows, "attention_subnormal": stats}


def print_report(table) -> None:
    o = table["overall"]
    print(f"\nN={table['segment_size']:,}  정답 {o['scored']:,}개  (logits는 FP32 채점, FTZ 없음)")
    print(f"  {LABEL_NOFTZ:<11} PPL {o[f'ppl[{LABEL_NOFTZ}]']:.6f}")
    print(f"  {LABEL_FTZ:<11} PPL {o[f'ppl[{LABEL_FTZ}]']:.6f}")
    print(f"  차이 (B − A)  {o['ppl_diff']:+.6f} ({o['ppl_rel_diff']:+.4%}), NLL이 달라진 정답 {o['nll_changed_tokens']:,}개")
    print("attention softmax에서 0 < x < 2^-14 인 값 (층 합계)")
    for label, layers in table["attention_subnormal"].items():
        sub_e = sum(c["sub_exp"] for c in layers.values())
        sub_p = sum(c["sub_prob"] for c in layers.values())
        valid = sum(c["valid_weights"] for c in layers.values())
        print(f"  {label:<11} e: {sub_e:,} ({sub_e / valid:.4%})   p: {sub_p:,} ({sub_p / valid:.4%})")


def save_results(output_dir: Path, args, model, meta, table, positions, segments, targets, nll,
                 seconds, started_at) -> None:
    output_dir.mkdir(parents=True)
    summary = {
        "settings": {
            "experiment": "attention_ftz",
            "model": args.model, "device": args.device, "model_dtype": args.dtype,
            "conditions": [label for label, _ in CONDITIONS],
            "condition_meaning": {LABEL_NOFTZ: "attention softmax FP16, FTZ 끔 (fp16_attn)",
                                  LABEL_FTZ: "attention softmax FP16, e·p 두 번 FTZ (fp16_attn_ftz)"},
            "ftz_stages": "both (exp and probability)",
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
                  f"nll_{LABEL_NOFTZ}": nll[LABEL_NOFTZ].numpy(), f"nll_{LABEL_FTZ}": nll[LABEL_FTZ].numpy()}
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


def main() -> None:
    args = parse_args()
    started_at = datetime.now()
    args.device = resolve_device(args.device, strict=args.device_strict)
    args.dtype = resolve_dtype(args.dtype, args.device, from_default=args.dtype_from_default)
    torch.manual_seed(args.seed)
    ftz_attention.configure(attn_chunk=args.attn_chunk)
    ids, meta = load_prepared(args.data, args)
    output_dir = args.output_dir or COMMON / "results" / "attention_ftz" / f"N{args.segment_size}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    model = load_model(args, ids)
    windows = list(iter_segment_windows(ids, segment_size=args.segment_size))
    if args.max_segments is not None:
        windows = windows[:args.max_segments]
    expected = sum(w.scored_tokens for w in windows)
    print(f"구간 크기 N={args.segment_size:,}: 구간 {len(windows)}개 × 조건 2개 (모델 {2 * len(windows)}번 실행), "
          f"정답 {expected:,}개", flush=True)

    STATS.reset()
    nll, positions, segments, targets, seconds = run_segments(model, windows, args)
    if positions.unique().numel() != positions.numel() or positions.numel() != expected:
        raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
    table = summarize(nll, positions, segments, windows, model, args.segment_size)
    print_report(table)
    save_results(output_dir, args, model, meta, table, positions, segments, targets, nll, seconds, started_at)


if __name__ == "__main__":
    main()
