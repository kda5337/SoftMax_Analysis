from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from device_utils import resolve_device, resolve_dtype
from eval_setup import config_warnings, load_prepared, parse_args
from eval_scoring import BASE, PROB_DTYPE, histogram_layout, score_rows, summarize
from eval_outputs import print_report, save_results
from transformers import AutoModelForCausalLM
from e_i_and_p_i import exp_and_post_ftz_softmax
from data import iter_segment_windows

import heapq
import time
import torch

ROOT = Path(__file__).resolve().parent
CASE_TOP_CANDIDATES = 10

@dataclass
class ScoreParts:
    nll: dict = field(default_factory=dict)
    cols: dict = field(default_factory=dict)
    hist_total: dict = field(default_factory=dict)
    hist_rows: dict = field(default_factory=dict)
    positions: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    windows_of: list = field(default_factory=list)
    context: list = field(default_factory=list)
    window_rows: list = field(default_factory=list)
    cases: list = field(default_factory=list)
    seconds: float = 0.0

    def add_chunk(self, nll, cols, hist, hist_rows) -> None:
        for k, v in nll.items():
            self.nll.setdefault(k, []).append(v.cpu())
        for k, v in cols.items():
            self.cols.setdefault(k, []).append(v.cpu())
        for k, v in hist.items():
            self.hist_total[k] += v.cpu()
        for k, v in hist_rows.items():
            self.hist_rows.setdefault(k, []).append(v.cpu())

    def finish(self, expected: int):
        positions = torch.cat(self.positions)
        if positions.unique().numel() != positions.numel() or positions.numel() != expected:
            raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
        segments = torch.cat(self.segments)
        nll = {k: torch.cat(v) for k, v in self.nll.items()}
        cols = {k: torch.cat(v) for k, v in self.cols.items()}
        return positions, segments, nll, cols

def load_model(args, ids):
    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device_map={"": args.device}, low_cpu_mem_usage=True)
    model.eval()
    if model.config.vocab_size <= max(ids):
        raise SystemExit("모델 어휘 크기가 시험지 토큰 ID보다 작습니다. 같은 토크나이저의 모델인지 확인하세요.")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    return model

def collect_cases(cases, limit, number, logits, targets, positions, nll, cols, temperature) -> None:
    for row in cols["target_flushed"].nonzero().flatten().tolist():
        key = -nll[BASE][row].item()
        if len(cases) == limit and key <= cases[0][0]:
            continue
        row_logits = logits[row].float()
        top = exp_and_post_ftz_softmax(row_logits.unsqueeze(0), temperature=temperature,
                                       apply_ftz=False).probs[0].topk(CASE_TOP_CANDIDATES)
        info = {"window": number - 1, "target_id": int(targets[row]),
                "rank": int(cols["rank_target"][row]),
                "z_minus_m": cols["target_z_minus_m"][row].item(),
                "stage": int(cols["target_flushed_stage"][row]),
                "p_no_ftz": cols["p_target_no_ftz"][row].item(),
                "top_ids": top.indices.tolist(), "top_p": top.values.double().tolist()}
        entry = (key, int(positions[row]), info, row_logits.cpu().numpy())
        if len(cases) < limit:
            heapq.heappush(cases, entry)
        else:
            heapq.heapreplace(cases, entry)

def run_windows(model, windows, args, layouts) -> ScoreParts:
    parts = ScoreParts(hist_total={PROB_DTYPE: torch.zeros(layouts[PROB_DTYPE]["bins"], dtype=torch.int64)})
    started = time.perf_counter()
    with torch.inference_mode():
        for number, window in enumerate(windows, 1):
            window_started = time.perf_counter()
            batch = window.as_tensors(args.device)
            scored = window.scored_tokens
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           logits_to_keep=scored + 1).logits[0, :-1]
            targets = batch["input_ids"][0, -scored:]
            positions = batch["target_positions"][0, -scored:]
            if not batch["score_mask"][0, -scored:].all():
                raise RuntimeError("채점 마스크가 윈도 끝에 연속되어 있지 않습니다.")
            
            for begin in range(0, scored, args.chunk):
                part = slice(begin, begin + args.chunk)
                nll, cols, hist, hist_rows = score_rows(logits[part], targets[part], args, layouts)
                parts.add_chunk(nll, cols, hist, hist_rows)
                if args.dump_cases:
                    collect_cases(parts.cases, args.dump_cases, number, logits[part], targets[part],
                                  positions[part], nll, cols, args.temperature)
            parts.positions.append(positions.cpu())
            parts.segments.append(torch.full((scored,), window.segment, dtype=torch.int64))
            parts.targets.append(targets.cpu())
            parts.windows_of.append(torch.full((scored,), number - 1, dtype=torch.int64))
            parts.context.append((positions - window.start).cpu())
            if args.device == "cuda":
                torch.cuda.synchronize()
            parts.window_rows.append({"window": number - 1, "segment": window.segment, "start": window.start,
                                      "end": window.start + len(window.input_ids),
                                      "first_target": int(positions[0]), "last_target": int(positions[-1]),
                                      "scored": scored, "seconds": time.perf_counter() - window_started})
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {window.segment} 윈도 {number}/{len(windows)} 채점 {scored}개 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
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
    output_dir = args.output_dir or ROOT / "results" / f"{started_at:%Y%m%d_%H%M%S}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    model = load_model(args, ids)
    layouts = {PROB_DTYPE: histogram_layout(PROB_DTYPE)}
    windows = list(iter_segment_windows(ids, segment_size=args.segment_size,
                                        context_length=args.context_length, stride=args.stride))
    expected = sum(w.scored_tokens for w in windows)
    print(f"구간 크기 N={args.segment_size:,}: 구간 {len({w.segment for w in windows})}개, "
          f"정답 {expected:,}개, 창 {len(windows)}개", flush=True)
    parts = run_windows(model, windows, args, layouts)

    positions, segments, nll, cols = parts.finish(expected)
    table = summarize(nll, cols, positions, segments, args.segment_size)
    print_report(table, list(nll))
    save_results(output_dir, args, model, meta, ids, notes, len(windows),
                 layouts, table, parts, positions, segments, nll, cols, started_at)

if __name__ == "__main__":
    main()
