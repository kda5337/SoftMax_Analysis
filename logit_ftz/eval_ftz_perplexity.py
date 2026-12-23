from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys

_COMMON = str(Path(__file__).resolve().parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from device_utils import resolve_device, resolve_dtype
from eval_setup import config_warnings, load_prepared, parse_args
from eval_scoring import score_rows, summarize
from eval_outputs import print_report, save_results
from transformers import AutoModelForCausalLM
from data import iter_segment_windows

import time
import torch

ROOT = Path(__file__).resolve().parent


@dataclass
class ScoreParts:
    nll: dict = field(default_factory=dict)
    positions: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    seconds: float = 0.0

    def add_chunk(self, nll) -> None:
        for k, v in nll.items():
            self.nll.setdefault(k, []).append(v.cpu())

    def finish(self, expected: int):
        positions = torch.cat(self.positions)
        if positions.unique().numel() != positions.numel() or positions.numel() != expected:
            raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
        segments = torch.cat(self.segments)
        targets = torch.cat(self.targets)
        nll = {k: torch.cat(v) for k, v in self.nll.items()}
        return positions, segments, targets, nll


def load_model(args, ids):
    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device_map={"": args.device}, low_cpu_mem_usage=True)
    model.eval()
    if model.config.vocab_size <= max(ids):
        raise SystemExit("모델 어휘 크기가 시험지 토큰 ID보다 작습니다. 같은 토크나이저의 모델인지 확인하세요.")
    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is not None and args.segment_size > max_positions:
        raise SystemExit(f"구간 크기 {args.segment_size:,}가 모델 최대 길이 {max_positions:,}보다 큽니다.")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return model


def run_segments(model, windows, args) -> ScoreParts:
    parts = ScoreParts()
    started = time.perf_counter()
    with torch.inference_mode():
        for number, window in enumerate(windows, 1):
            batch = window.as_tensors(args.device)
            scored = window.scored_tokens

            logits = model(input_ids=batch["input_ids"], use_cache=False,
                           logits_to_keep=scored + 1).logits[0, :-1]
            targets = batch["input_ids"][0, -scored:]
            positions = batch["target_positions"][0, -scored:]
            if not batch["score_mask"][0, -scored:].all():
                raise RuntimeError("채점 마스크가 구간 끝에 연속되어 있지 않습니다.")

            for begin in range(0, scored, args.chunk):
                part = slice(begin, begin + args.chunk)
                parts.add_chunk(score_rows(logits[part], targets[part], args.temperature))

            parts.positions.append(positions.cpu())
            parts.segments.append(torch.full((scored,), window.segment, dtype=torch.int64))
            parts.targets.append(targets.cpu())
            del logits, batch
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {number}/{len(windows)} 채점 {scored}개 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()
    parts.seconds = time.perf_counter() - started
    return parts


def main() -> None:
    args = parse_args()
    started_at = datetime.now()
    args.device = resolve_device(args.device, strict=args.device_strict)
    args.dtype = resolve_dtype(args.dtype, args.device, from_default=args.dtype_from_default)
    torch.manual_seed(args.seed)
    ids, meta = load_prepared(args.data, args)
    notes = config_warnings(args)
    for note in notes:
        print(f"[주의] {note}")
    output_dir = args.output_dir or ROOT.parent / "results" / "logit_ftz" / f"N{args.segment_size}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    model = load_model(args, ids)
    windows = list(iter_segment_windows(ids, segment_size=args.segment_size))
    expected = sum(w.scored_tokens for w in windows)
    print(f"구간 크기 N={args.segment_size:,}: 구간 {len(windows)}개 (구간마다 모델 1번 실행), "
          f"정답 {expected:,}개", flush=True)

    parts = run_segments(model, windows, args)

    positions, segments, targets, nll = parts.finish(expected)
    table = summarize(nll, positions, segments, args.segment_size)
    print_report(table)
    save_results(output_dir, args, model, meta, ids, notes, table,
                 positions, segments, targets, nll, parts.seconds, started_at)


if __name__ == "__main__":
    main()
