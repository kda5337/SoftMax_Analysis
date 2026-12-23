# ============================================================================
# eval_ftz_perplexity.py : 채점의 실행 진입점 (for_study 폴더에서 uv run logit_ftz/eval_ftz_perplexity.py)
#   logit_ftz = 모델 출력 logits의 vocab softmax에만 FTZ를 적용하는 실험 (attention은 그대로 sdpa)
# ----------------------------------------------------------------------------
# 하는 일
#   1. 설정과 시험지(prepared_data.json)를 읽는다.          → eval_setup.py
#   2. 모델을 한 번 불러온다.                               → load_model()
#   3. 시험지 전체를 --segment-size N개씩 구간으로 자른다. → data.py iter_segment_windows()
#      (구간 안을 창으로 다시 나누지 않는다. 구간 1개 = 모델 입력 1개)
#   4. 구간마다 모델을 1번 실행해 원점수(logits)를 얻는다.  → run_segments()
#   5. 같은 logits로 정답 NLL을 세 조건으로 계산한다.        → eval_scoring.py
#      (ref_fp32 = FP32 정확한 값, no_ftz = FP16, exp_post_ftz = FP16 + FTZ)
#   6. 전체·구간별 PPL을 화면에 출력하고 파일로 저장한다.   → eval_outputs.py
#
# 실행 1번에 구간 크기 N 하나만 채점한다. N마다 모델 입력(구간 길이)이 달라지기 때문이다.
# 2K~32K를 모두 돌리려면 run_segments.sh가 N을 바꿔 가며 5번 실행한다.
# 이 파일은 순서를 조립만 하고, 실제 계산은 다른 세 파일에 있다.
# ============================================================================
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys

# 상위 폴더(for_study)의 공통 파일(device_utils.py, data.py, ftz_rule.py)을 import할 수 있게 경로에 추가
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

ROOT = Path(__file__).resolve().parent   # logit_ftz 폴더. 결과 기본 위치 = (상위 폴더)/results/logit_ftz/N<구간 크기>/


# ----------------------------------------------------------------------------
# ScoreParts : 구간을 돌며 나온 채점 결과 조각을 모아 두는 상자
#   - 채점은 구간 단위, 그 안에서도 chunk(기본 256행) 단위로 나뉘어 나온다.
#   - 조각들을 리스트에 쌓아 두었다가 finish()에서 한 번에 이어 붙인다.
#   - GPU 메모리를 아끼려고 쌓을 때 .cpu()로 옮긴다. (정답 1개당 NLL 3개뿐이라 작다)
# ----------------------------------------------------------------------------
@dataclass
class ScoreParts:
    nll: dict = field(default_factory=dict)         # 조건별("ref_fp32","no_ftz","exp_post_ftz") NLL 조각 목록
    positions: list = field(default_factory=list)   # 정답 토큰의 문서 안 위치 (구간마다 1개 텐서)
    segments: list = field(default_factory=list)    # 각 정답이 속한 구간 번호 (구간별 PPL 집계에 씀)
    targets: list = field(default_factory=list)     # 정답 토큰 ID
    seconds: float = 0.0                            # 전체 구간 처리 시간

    # chunk 하나의 NLL을 CPU로 옮겨 쌓는다.
    def add_chunk(self, nll) -> None:
        for k, v in nll.items():
            self.nll.setdefault(k, []).append(v.cpu())

    # 모든 조각을 이어 붙여 (positions, segments, targets, nll)로 돌려준다.
    # 각 정답은 정확히 한 번씩, 총 expected개 채점되어야 한다 → 아니면 중단.
    # (expected = 전체 토큰 수 - 구간 수. 구간마다 첫 토큰은 채점하지 않기 때문)
    def finish(self, expected: int):
        positions = torch.cat(self.positions)
        if positions.unique().numel() != positions.numel() or positions.numel() != expected:
            raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
        segments = torch.cat(self.segments)
        targets = torch.cat(self.targets)
        nll = {k: torch.cat(v) for k, v in self.nll.items()}
        return positions, segments, targets, nll


# ----------------------------------------------------------------------------
# load_model : Llama 모델을 한 번만 불러온다 (이후 모든 구간에서 재사용)
# ----------------------------------------------------------------------------
def load_model(args, ids):
    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device_map={"": args.device}, low_cpu_mem_usage=True)
    model.eval()   # 학습 모드 끄기 (dropout 등 비활성)
    # 시험지의 토큰 ID가 모델 어휘 범위를 넘으면 다른 토크나이저로 만든 시험지다.
    if model.config.vocab_size <= max(ids):
        raise SystemExit("모델 어휘 크기가 시험지 토큰 ID보다 작습니다. 같은 토크나이저의 모델인지 확인하세요.")
    # 구간 전체를 한 번에 넣으므로 N이 모델 최대 길이를 넘으면 안 된다 (Llama 3.2는 131,072)
    max_positions = getattr(model.config, "max_position_embeddings", None)
    if max_positions is not None and args.segment_size > max_positions:
        raise SystemExit(f"구간 크기 {args.segment_size:,}가 모델 최대 길이 {max_positions:,}보다 큽니다.")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()   # 최대 GPU 메모리 측정을 여기서부터 시작
    return model


# ----------------------------------------------------------------------------
# run_segments : 채점의 본체. 구간마다 모델을 1번 실행하고 정답 NLL을 모은다.
#
#   입력 구조 (data.py의 iter_segment_windows가 구간마다 1개씩 만든다)
#     - 구간 전체(최대 N개 토큰)를 한 번에 넣는다. 구간 안을 창으로 나누거나 밀지 않는다.
#       예) N=4096 → 입력 0~4095 → 채점 1~4095 (4095개). 정답 i는 구간 안의 앞 토큰을 모두 본다.
#     - 구간의 첫 토큰만 채점하지 않는다 (앞 문맥이 없고 BOS도 붙이지 않음).
#     - 구간끼리는 KV cache를 넘기지 않는다. 구간마다 독립적으로 forward 1번.
# ----------------------------------------------------------------------------
def run_segments(model, windows, args) -> ScoreParts:
    parts = ScoreParts()
    started = time.perf_counter()
    with torch.inference_mode():   # 기울기(gradient) 계산 끄기 → 메모리·속도 절약
        for number, window in enumerate(windows, 1):
            batch = window.as_tensors(args.device)
            scored = window.scored_tokens   # 이 구간에서 채점할 정답 수 (= 구간 길이 - 1)

            # ★ 모델 실행 (Llama forward 1번).
            #   구간의 토큰 전체가 한꺼번에 들어가고, causal mask 때문에 각 위치는
            #   자기 앞 토큰만 보고 "다음 토큰"의 원점수를 낸다.
            #   위치 i의 logits는 토큰 i+1을 예측한다. 그래서 끝에서 scored+1개(= 구간 전체)를 받고
            #   마지막 1개(구간 밖의 토큰 예측)를 버리면([:-1]) 정답 scored개와 줄이 맞는다.
            #   결과 shape: [scored, 어휘 수 V]. 크기 = 위치 수 × 128,256 × 2바이트(FP16)
            #   → N=32K면 약 8.4GB. H100(80GB) 기준으로 한 번에 만든다.
            #   attention_mask는 넘기지 않는다: 패딩이 없어 전부 1이고, 넘기면 버전에 따라
            #   N×N 마스크를 만들어 빠른 attention(flash)을 못 쓰고 메모리가 크게 늘 수 있다.
            #   use_cache=False: 생성용 KV cache를 만들지 않는다.
            logits = model(input_ids=batch["input_ids"], use_cache=False,
                           logits_to_keep=scored + 1).logits[0, :-1]
            targets = batch["input_ids"][0, -scored:]             # 정답 = 실제 문서의 다음 토큰
            positions = batch["target_positions"][0, -scored:]    # 정답의 문서 안 위치
            if not batch["score_mask"][0, -scored:].all():
                raise RuntimeError("채점 마스크가 구간 끝에 연속되어 있지 않습니다.")

            # 정답 NLL 계산은 chunk행(기본 256)씩 나눠서 한다.
            # 한 행을 계산할 때 FP32·FP16 사본과 softmax 결과가 생겨 logits보다 몇 배 크기 때문.
            # 행끼리는 서로 관계가 없어서 나눠도 결과는 같다.
            for begin in range(0, scored, args.chunk):
                part = slice(begin, begin + args.chunk)
                parts.add_chunk(score_rows(logits[part], targets[part], args.temperature))

            # 정답별 부가 정보 (나중에 tokens.parquet의 열이 된다)
            parts.positions.append(positions.cpu())
            parts.segments.append(torch.full((scored,), window.segment, dtype=torch.int64))  # 구간 번호
            parts.targets.append(targets.cpu())
            # 이 구간의 logits를 바로 해제한다. 이 줄이 없으면 다음 구간의 모델 실행 중에도
            # 이전 logits가 남아 있어 GPU에 두 구간 분량(32K면 약 16.8GB)이 잠깐 함께 있게 된다.
            del logits, batch
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {number}/{len(windows)} 채점 {scored}개 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    if args.device == "cuda":
        torch.cuda.synchronize()   # GPU 작업이 끝날 때까지 기다려야 시간이 정확하다
    parts.seconds = time.perf_counter() - started
    return parts


# ----------------------------------------------------------------------------
# main : 전체 순서
#   준비 → 모델 로드 → 구간 만들기 → 구간별 채점 → 이어 붙이기 → PPL 정리 → 출력·저장
# ----------------------------------------------------------------------------
def main() -> None:
    # 1) 준비: 설정 읽기, 장치/정밀도 결정, 시험지 검증
    args = parse_args()
    started_at = datetime.now()
    args.device = resolve_device(args.device, strict=args.device_strict)
    args.dtype = resolve_dtype(args.dtype, args.device, from_default=args.dtype_from_default)
    torch.manual_seed(args.seed)
    ids, meta = load_prepared(args.data, args)
    notes = config_warnings(args)
    for note in notes:
        print(f"[주의] {note}")
    # 결과 폴더는 results/logit_ftz/N<구간 크기>. 이미 있으면 덮어쓰지 않고 멈춘다.
    output_dir = args.output_dir or ROOT.parent / "results" / "logit_ftz" / f"N{args.segment_size}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    # 2) 모델 로드와 구간 목록 만들기
    model = load_model(args, ids)
    # 전체 토큰을 N개씩 구간으로 자른다. 구간 1개 = 모델 입력 1개.
    # 예) N=4096 → 0번 구간(토큰 0~4095), 1번 구간(4096~8191), ... 마지막 70번 구간(2,356개)
    windows = list(iter_segment_windows(ids, segment_size=args.segment_size))
    expected = sum(w.scored_tokens for w in windows)    # 채점할 정답 수 = 전체 토큰 - 구간 수
    print(f"구간 크기 N={args.segment_size:,}: 구간 {len(windows)}개 (구간마다 모델 1번 실행), "
          f"정답 {expected:,}개", flush=True)

    # 3) 구간별 모델 실행 + 정답 NLL 계산
    parts = run_segments(model, windows, args)

    # 4) 결과 정리 → 전체·구간별 PPL → 출력·저장
    positions, segments, targets, nll = parts.finish(expected)
    table = summarize(nll, positions, segments, args.segment_size)
    print_report(table)
    save_results(output_dir, args, model, meta, ids, notes, table,
                 positions, segments, targets, nll, parts.seconds, started_at)


if __name__ == "__main__":
    main()
