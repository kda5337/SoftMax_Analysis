# ============================================================================
# compare_segments.py : 구간 크기 N 사이의 결과 비교
# ----------------------------------------------------------------------------
# 왜 필요한가
#   구간 독립 채점에서는 N마다 모델 입력(창)이 달라서, eval_ftz_perplexity.py를
#   N 하나당 한 번씩 5번 실행한다 (run_segments.sh). 그래서 결과도
#   results/<stamp>/N2048/, N4096/, ... 처럼 N별 폴더에 따로 저장된다.
#   이 파일은 그 폴더들의 summary.json을 모아 N끼리 나란히 비교한다.
#
# 만드는 파일 (results/<stamp>/ 안)
#   segment_compare.csv : N마다 한 줄. 구간 수, 정답 수, N 전체 PPL(FTZ 끔/켬),
#                         구간 PPL 통계(평균·표준편차·최소·최대·무게 평균), 같은 구간 차이 통계
#   segments_all.csv    : 모든 N의 segments.csv를 합친 표 (구간마다 한 줄)
#   compare_figures/fig_ppl_compare.png : plot_results.fig_ppl()로 그린 N별 비교 그림
#
# 결과를 읽을 때 주의
#   - N이 작을수록 구간 앞쪽(문맥이 짧은) 정답의 비율이 커진다
#     (2K는 100%, 4K 약 50%, 8K 약 25%, 16K 약 12.5%, 32K 약 6%).
#     그래서 N 사이의 PPL 차이에는 문맥 길이 효과가 섞여 있다.
#     FTZ의 영향은 같은 N 안에서 같은 구간끼리의 차이(*_diff)로 보는 것이 맞다.
#   - N마다 채점한 정답 수(eval_tokens)도 조금씩 다르다 (전체 토큰 - 구간 수).
#
# 실행: uv run compare_segments.py results/<stamp>
#       (run_segments.sh가 마지막에 자동으로 실행한다)
# ============================================================================
"""구간 크기 N별 실행 결과를 한데 모아 비교합니다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # 화면 없는 서버에서도 파일로 저장
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import BASE, FTZ, fig_ppl   # 그림은 plot_results.py와 같은 함수를 쓴다

KINDS = ("ppl", "ppl_finite")   # 모든 정답으로 낸 PPL / 두 조건 모두 유한한 정답만으로 낸 PPL
STATS = ("count", "mean", "std", "min", "max", "weighted_mean")   # eval_scoring.describe()가 만드는 항목


# ----------------------------------------------------------------------------
# load_runs : root 바로 아래의 */summary.json을 모두 읽어 구간 크기 순으로 정렬한다.
#   - 구간 독립 채점 이전 형식(settings에 segment_size가 없음)은 건너뛴다.
#   - 같은 N이 두 번 있으면 어느 것을 쓸지 모르므로 멈춘다.
# ----------------------------------------------------------------------------
def load_runs(root: Path) -> list[tuple[Path, dict]]:
    runs = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "segment_size" not in summary.get("settings", {}):
            print(f"[건너뜀] 구간 독립 채점 형식이 아님: {path.parent}")
            continue
        runs.append((path.parent, summary))
    runs.sort(key=lambda item: item[1]["settings"]["segment_size"])
    sizes = [s["settings"]["segment_size"] for _, s in runs]
    if len(sizes) != len(set(sizes)):
        raise SystemExit(f"같은 구간 크기의 결과가 여러 개 있습니다: {sizes}")
    return runs


# 통계 딕셔너리 하나를 "접두어_항목" 열들로 펼친다. 통계가 없으면(None) 모두 빈 값.
#   예) flatten("ppl[no_ftz]", {...}) → {"ppl[no_ftz]_mean": ..., "ppl[no_ftz]_std": ..., ...}
def flatten(prefix: str, stats: dict | None) -> dict:
    return {f"{prefix}_{k}": (None if stats is None else stats[k]) for k in STATS}


# ----------------------------------------------------------------------------
# compare_row : 실행 하나(N 하나)의 summary.json → segment_compare.csv의 한 줄
#   overall_* : 그 N에서 채점한 모든 정답으로 계산한 값
#   ppl[...]_* / ppl_finite[...]_* : 구간 PPL들의 통계 (FTZ 끔/켬 각각)
#   *_diff_*  : 같은 구간끼리 짝지은 차이(FTZ 켬 - 끔)의 통계
# ----------------------------------------------------------------------------
def compare_row(summary: dict) -> dict:
    settings, results = summary["settings"], summary["results"]
    overall = results["overall"]
    group = results["by_size"][0]   # 실행 하나에는 N이 하나뿐
    agg = group["aggregate"]
    row = {"segment_size": settings["segment_size"],
           "segments": agg["segments"],
           "full_segments": agg["full_segments"],
           "last_segment_scored": agg["last_segment_scored"],
           "eval_tokens": settings["eval_tokens"],
           "window_count": settings["window_count"],
           "seconds": summary["seconds"]}
    for label in (BASE, FTZ):
        row[f"overall_ppl[{label}]"] = overall[f"ppl[{label}]"]
        row[f"overall_ppl_finite[{label}]"] = overall[f"ppl_finite[{label}]"]
        row[f"infinite_nll_tokens[{label}]"] = overall[f"infinite_nll_tokens[{label}]"]
    row["finite_shared_tokens"] = overall["finite_shared_tokens"]
    row["target_flushed_tokens"] = overall["ftz"]["target_flushed_tokens"]
    for kind in KINDS:
        for label in (BASE, FTZ):
            row.update(flatten(f"{kind}[{label}]", agg[f"{kind}[{label}]"]))
            row[f"{kind}_none_segments[{label}]"] = agg[f"{kind}_none_segments[{label}]"]
        row.update(flatten(f"{kind}_diff", agg[f"{kind}_diff"]))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="run_segments.sh가 만든 results/<stamp> 폴더")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"{args.root}/*/summary.json에 구간 독립 채점 결과가 없습니다.")

    # 1) segment_compare.csv : N마다 한 줄
    compare = pd.DataFrame([compare_row(summary) for _, summary in runs])
    compare.to_csv(args.root / "segment_compare.csv", index=False, encoding="utf-8")

    # 2) segments_all.csv : N별 segments.csv를 위아래로 이어 붙임 (segment_size 열로 구분)
    frames = []
    for run, summary in runs:
        path = run / "segments.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            print(f"[주의] segments.csv 없음: {run}")
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(args.root / "segments_all.csv", index=False, encoding="utf-8")

    # 3) 비교 그림 : x축에 N 여러 개를 놓고 fig_ppl()로 그린다
    out = args.root / "compare_figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = fig_ppl([s["results"]["by_size"][0] for _, s in runs], [s["results"]["overall"] for _, s in runs])
    fig.savefig(out / "fig_ppl_compare.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # 4) 화면 요약 : N마다 한 줄
    print(f"비교한 구간 크기: {[s['settings']['segment_size'] for _, s in runs]}")
    for _, r in compare.iterrows():
        def show(v):
            return "inf" if pd.isna(v) else f"{v:.4f}"
        print(f"N={int(r['segment_size']):,}: 구간 {int(r['segments'])}개, 정답 {int(r['eval_tokens']):,}개 | "
              f"N 전체 PPL {show(r[f'overall_ppl[{BASE}]'])} -> {show(r[f'overall_ppl[{FTZ}]'])} | "
              f"구간 PPL 평균 {show(r[f'ppl[{BASE}]_mean'])} -> {show(r[f'ppl[{FTZ}]_mean'])} | "
              f"유한 정답만 구간 차이 평균 {show(r['ppl_finite_diff_mean'])}")
    print(f"\n저장: {args.root / 'segment_compare.csv'}, {args.root / 'segments_all.csv'}, {out}")


if __name__ == "__main__":
    main()
