# ============================================================================
# eval_ftz_perplexity.py : 채점의 실행 진입점 (uv run eval_ftz_perplexity.py)
# ----------------------------------------------------------------------------
# 하는 일
#   1. 설정과 시험지(prepared_data.json)를 읽는다.          → eval_setup.py
#   2. 모델을 한 번 불러온다.                               → load_model()
#   3. 시험지 전체를 --segment-size N개씩 구간으로 자르고, 구간마다
#      창(window)을 만든다.                                 → data.py iter_segment_windows()
#   4. 창마다 모델을 1번 실행해 원점수(logits)를 얻는다.    → run_windows()
#   5. 같은 logits로 FTZ 끔/켬 확률을 만들어 채점한다.     → eval_scoring.py
#   6. 구간별 PPL과 그 통계를 화면에 출력하고 파일로 저장한다. → eval_outputs.py
#
# 실행 1번에 구간 크기 N 하나만 채점한다. N마다 모델 입력(창)이 달라지기 때문이다.
# 2K~32K를 모두 돌리려면 run_segments.sh가 N을 바꿔 가며 5번 실행한다.
# 이 파일은 순서를 조립만 하고, 실제 계산은 다른 세 파일에 있다.
# ============================================================================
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

ROOT = Path(__file__).resolve().parent   # 이 파일이 있는 폴더. results/ 기본 위치의 기준
CASE_TOP_CANDIDATES = 10                 # 사례 저장 시 함께 기록할 상위 후보 수


# ----------------------------------------------------------------------------
# ScoreParts : 창을 돌며 나온 채점 결과 조각을 모아 두는 상자
#   - 채점은 창 단위, 그 안에서도 chunk(기본 256행) 단위로 나뉘어 나온다.
#   - 조각들을 리스트에 쌓아 두었다가 finish()에서 한 번에 이어 붙인다.
#   - GPU 메모리를 아끼려고 쌓을 때 .cpu()로 옮긴다.
# ----------------------------------------------------------------------------
@dataclass
class ScoreParts:
    nll: dict = field(default_factory=dict)         # 조건별("no_ftz","exp_post_ftz") 정답 NLL 조각 목록
    cols: dict = field(default_factory=dict)        # 정답별 보조 기록(순위, 지워진 개수 등) 조각 목록
    hist_total: dict = field(default_factory=dict)  # e_i 크기 구간별 개수의 누적 합 (전체 히스토그램)
    hist_rows: dict = field(default_factory=dict)   # 정답 위치마다의 히스토그램 (옵션)
    positions: list = field(default_factory=list)   # 정답 토큰의 문서 안 위치 (창마다 1개 텐서)
    segments: list = field(default_factory=list)    # 각 정답이 속한 구간 번호 (구간별 PPL 집계에 씀)
    targets: list = field(default_factory=list)     # 정답 토큰 ID
    windows_of: list = field(default_factory=list)  # 각 정답이 몇 번째 창에서 채점됐는지
    context: list = field(default_factory=list)     # 각 정답 앞에 모델이 본 토큰 수 = 정답 위치 - 창 시작 위치
    window_rows: list = field(default_factory=list) # 창 1개당 요약 1줄 → windows.csv
    cases: list = field(default_factory=list)       # FTZ로 정답이 0이 된 사례 (heap, 옵션)
    seconds: float = 0.0                            # 전체 창 처리 시간

    # chunk 하나의 채점 결과를 CPU로 옮겨 쌓는다.
    def add_chunk(self, nll, cols, hist, hist_rows) -> None:
        for k, v in nll.items():
            self.nll.setdefault(k, []).append(v.cpu())
        for k, v in cols.items():
            self.cols.setdefault(k, []).append(v.cpu())
        for k, v in hist.items():
            self.hist_total[k] += v.cpu()      # 히스토그램은 리스트가 아니라 바로 더한다
        for k, v in hist_rows.items():
            self.hist_rows.setdefault(k, []).append(v.cpu())

    # 모든 조각을 이어 붙여 (positions, segments, nll, cols)로 돌려준다.
    # 각 정답은 정확히 한 번씩, 총 expected개 채점되어야 한다 → 아니면 중단.
    # (expected = 전체 토큰 수 - 구간 수. 구간마다 첫 토큰은 채점하지 않기 때문)
    def finish(self, expected: int):
        positions = torch.cat(self.positions)
        if positions.unique().numel() != positions.numel() or positions.numel() != expected:
            raise RuntimeError("정답 위치가 중복되었거나 누락되었습니다.")
        segments = torch.cat(self.segments)
        nll = {k: torch.cat(v) for k, v in self.nll.items()}
        cols = {k: torch.cat(v) for k, v in self.cols.items()}
        return positions, segments, nll, cols


# ----------------------------------------------------------------------------
# load_model : Llama 모델을 한 번만 불러온다 (이후 모든 창에서 재사용)
# ----------------------------------------------------------------------------
def load_model(args, ids):
    print(f"모델 로딩: {args.model} (device={args.device}, dtype={args.dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, device_map={"": args.device}, low_cpu_mem_usage=True)
    model.eval()   # 학습 모드 끄기 (dropout 등 비활성)
    # 시험지의 토큰 ID가 모델 어휘 범위를 넘으면 다른 토크나이저로 만든 시험지다.
    if model.config.vocab_size <= max(ids):
        raise SystemExit("모델 어휘 크기가 시험지 토큰 ID보다 작습니다. 같은 토크나이저의 모델인지 확인하세요.")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()   # 최대 GPU 메모리 측정을 여기서부터 시작
    return model


# ----------------------------------------------------------------------------
# collect_cases : (--dump-cases N일 때) FTZ 때문에 정답 확률이 0이 된 사례 중
#                 "FTZ 끔에서는 정답 확률이 높았던" 상위 N개만 보관한다.
#   - key = -NLL(FTZ 끔) = log p(정답). 클수록 원래 확률이 높았던 사례.
#   - heapq는 가장 작은 key가 cases[0]에 오는 최소 힙 → 새 사례가 그보다 크면 교체.
#     이렇게 하면 전체를 정렬하지 않고도 상위 N개만 유지된다.
# ----------------------------------------------------------------------------
def collect_cases(cases, limit, number, logits, targets, positions, nll, cols, temperature) -> None:
    for row in cols["target_flushed"].nonzero().flatten().tolist():   # 정답이 0이 된 행만
        key = -nll[BASE][row].item()
        if len(cases) == limit and key <= cases[0][0]:
            continue                                                  # 이미 보관한 N개보다 약하면 건너뜀
        row_logits = logits[row].float()
        # FTZ 끔 확률 기준 상위 10개 후보 (그 위치에서 모델이 무엇을 예상했는지)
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


# ----------------------------------------------------------------------------
# run_windows : 채점의 본체. 창마다 모델을 1번 실행하고 채점 결과를 모은다.
#
#   창(window) 구조 (data.py의 iter_segment_windows가 구간마다 만든다)
#     - 창 길이 최대 2048 토큰, 다음 창은 512 토큰씩 밀린다.
#     - 창 끝쪽의 "새 정답"만 채점한다 (scored개). 앞부분은 문맥으로만 쓰인다.
#       예) 입력 512~2559(2048개) → 채점 2048~2559(512개), 512~2047(1536개)은 문맥
#     - 창은 구간 밖으로 나가지 않는다. 다음 구간의 첫 창은 그 구간 시작부터 다시 시작.
#     - 창끼리는 KV cache를 넘기지 않는다. 창마다 독립적으로 forward 1번.
# ----------------------------------------------------------------------------
def run_windows(model, windows, args, layouts) -> ScoreParts:
    parts = ScoreParts(hist_total={PROB_DTYPE: torch.zeros(layouts[PROB_DTYPE]["bins"], dtype=torch.int64)})
    started = time.perf_counter()
    with torch.inference_mode():   # 기울기(gradient) 계산 끄기 → 메모리·속도 절약
        for number, window in enumerate(windows, 1):
            window_started = time.perf_counter()
            batch = window.as_tensors(args.device)
            scored = window.scored_tokens   # 이 창에서 채점할 정답 수

            # ★ 모델 실행 (Llama forward 1번).
            #   창의 토큰 전체가 한꺼번에 들어가고, causal mask 때문에 각 위치는
            #   자기 앞 토큰만 보고 "다음 토큰"의 원점수를 낸다.
            #   위치 i의 logits는 토큰 i+1을 예측한다. 그래서 끝에서 scored+1개만 받고
            #   마지막 1개(창 밖의 토큰 예측)를 버리면([:-1]) 정답 scored개와 줄이 맞는다.
            #   결과 shape: [scored, 어휘 수 V]
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           logits_to_keep=scored + 1).logits[0, :-1]
            targets = batch["input_ids"][0, -scored:]             # 정답 = 실제 문서의 다음 토큰
            positions = batch["target_positions"][0, -scored:]    # 정답의 문서 안 위치
            if not batch["score_mask"][0, -scored:].all():
                raise RuntimeError("채점 마스크가 윈도 끝에 연속되어 있지 않습니다.")

            # 어휘가 약 12.8만 개라 한 번에 계산하면 메모리가 크다 → chunk행씩 나눠 채점
            for begin in range(0, scored, args.chunk):
                part = slice(begin, begin + args.chunk)
                nll, cols, hist, hist_rows = score_rows(logits[part], targets[part], args, layouts)
                parts.add_chunk(nll, cols, hist, hist_rows)
                if args.dump_cases:
                    collect_cases(parts.cases, args.dump_cases, number, logits[part], targets[part],
                                  positions[part], nll, cols, args.temperature)

            # 정답별 부가 정보 (나중에 tokens.parquet의 열이 된다)
            parts.positions.append(positions.cpu())
            parts.segments.append(torch.full((scored,), window.segment, dtype=torch.int64))  # 이 창의 구간 번호
            parts.targets.append(targets.cpu())
            parts.windows_of.append(torch.full((scored,), number - 1, dtype=torch.int64))
            parts.context.append((positions - window.start).cpu())
            if args.device == "cuda":
                torch.cuda.synchronize()   # GPU 작업이 끝날 때까지 기다려야 시간이 정확하다
            # 창 1개 요약 → windows.csv의 한 줄
            parts.window_rows.append({"window": number - 1, "segment": window.segment, "start": window.start,
                                      "end": window.start + len(window.input_ids),
                                      "first_target": int(positions[0]), "last_target": int(positions[-1]),
                                      "scored": scored, "seconds": time.perf_counter() - window_started})
            elapsed = time.perf_counter() - started
            print(f"N={args.segment_size} 구간 {window.segment} 윈도 {number}/{len(windows)} 채점 {scored}개 "
                  f"({elapsed:.0f}s, 남은 예상 {elapsed / number * (len(windows) - number):.0f}s)", flush=True)
    parts.seconds = time.perf_counter() - started
    return parts


# ----------------------------------------------------------------------------
# main : 전체 순서
#   준비 → 모델 로드 → 구간·창 만들기 → 창별 채점 → 이어 붙이기 → 구간별 PPL → 출력·저장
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
    # 결과 폴더는 실행 시각 이름. 이미 있으면 덮어쓰지 않고 멈춘다.
    output_dir = args.output_dir or ROOT / "results" / f"{started_at:%Y%m%d_%H%M%S}"
    if output_dir.exists():
        raise SystemExit(f"결과 폴더가 이미 있습니다. 기존 결과를 보존하려고 멈춥니다: {output_dir}")

    # 2) 모델 로드와 창 목록 만들기
    model = load_model(args, ids)
    layouts = {PROB_DTYPE: histogram_layout(PROB_DTYPE)}
    # 전체 토큰을 N개씩 구간으로 자르고, 구간마다 독립적으로 창을 만든다.
    # 예) N=4096 → 0번 구간(토큰 0~4095)의 창 5개, 1번 구간(4096~8191)의 창 5개, ...
    windows = list(iter_segment_windows(ids, segment_size=args.segment_size,
                                        context_length=args.context_length, stride=args.stride))
    expected = sum(w.scored_tokens for w in windows)    # 채점할 정답 수 = 전체 토큰 - 구간 수
    print(f"구간 크기 N={args.segment_size:,}: 구간 {len({w.segment for w in windows})}개, "
          f"정답 {expected:,}개, 창 {len(windows)}개", flush=True)

    # 3) 창별 모델 실행 + 채점
    parts = run_windows(model, windows, args, layouts)

    # 4) 결과 정리 → 구간별 PPL과 통계 → 출력·저장
    positions, segments, nll, cols = parts.finish(expected)
    table = summarize(nll, cols, positions, segments, args.segment_size)
    print_report(table, list(nll))
    save_results(output_dir, args, model, meta, ids, notes, len(windows),
                 layouts, table, parts, positions, segments, nll, cols, started_at)

if __name__ == "__main__":
    main()
