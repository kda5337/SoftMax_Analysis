# ============================================================================
# compare_segments.py : 구간 크기 N 사이의 PPL 비교
# ----------------------------------------------------------------------------
# 왜 필요한가
#   N마다 모델 입력(구간 길이)이 달라서, eval_ftz_perplexity.py를 N 하나당 한 번씩
#   5번 실행한다 (run_segments.sh). 그래서 결과도 results/logit_ftz/N2048/, N4096/, ...
#   처럼 N별 폴더에 따로 저장된다. 이 파일은 그 폴더들의 summary.json을 모아 N끼리 비교한다.
#
# 만드는 파일 (results/logit_ftz/ 안)
#   segment_compare.csv : N마다 한 줄. 구간 수, 정답 수, 유한 정답 수, 걸린 시간,
#                         세 조건의 전체 PPL·확률 0인 정답 수(비율)·유한 정답만 PPL,
#                         구간 PPL 평균·표준편차 (ref_fp32도 저장. 그림·화면 출력에서만 뺀다)
#   segments_all.csv    : 모든 N의 segments.csv를 합친 표 (구간마다 한 줄)
#   compare_figures/fig_ppl_compare.png : plot_results.fig_ppl_compare()로 그린 N별 비교 그림
#
# 결과를 읽을 때 주의
#   - N이 클수록 구간 안의 정답이 더 긴 앞 문맥을 본다. 그래서 N 사이의 PPL 차이는
#     주로 문맥 길이 효과다. FTZ의 영향은 같은 N 안에서 세 조건을 비교해서 본다.
#   - N마다 채점한 정답 수(eval_tokens)도 조금씩 다르다 (전체 토큰 - 구간 수).
#
# 실행 (for_study 폴더에서): uv run logit_ftz/compare_segments.py results/logit_ftz
#       (run_segments.sh가 마지막에 자동으로 실행한다)
# ============================================================================
"""구간 크기 N별 실행 결과의 PPL을 한데 모아 비교합니다."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import COMPARE, LABELS, REF, fig_ppl_compare, is_ppl_format


# results/logit_ftz/*/summary.json을 모두 읽어 N 순서로 정렬한다.
#   예전 형식(ref_fp32 없음)은 건너뛴다. 같은 N이 두 번 있으면 멈춘다.
def load_runs(root: Path) -> list[tuple[Path, dict]]:
    runs = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if "segment_size" not in summary.get("settings", {}) or not is_ppl_format(summary):
            print(f"[건너뜀] PPL 결과 형식이 아님(예전 형식): {path.parent}")
            continue
        runs.append((path.parent, summary))
    runs.sort(key=lambda item: item[1]["settings"]["segment_size"])
    sizes = [s["settings"]["segment_size"] for _, s in runs]
    if len(sizes) != len(set(sizes)):
        raise SystemExit(f"같은 구간 크기의 결과가 여러 개 있습니다: {sizes}")
    return runs


# summary.json 하나 → segment_compare.csv의 한 줄
#   segment_ppl[ref_fp32]_mean/std        : 구간별 정확한 PPL의 평균·표준편차
#   segment_ppl_finite[조건]_mean/std     : 구간별 유한 정답만 PPL의 평균·표준편차
def compare_row(summary: dict) -> dict:
    table = summary["results"]
    o, a = table["overall"], table["aggregate"]
    row = {"segment_size": table["segment_size"],
           "segments": a["segments"],
           "eval_tokens": o["scored"],
           "finite_tokens": o["finite_tokens"],
           "seconds": summary["seconds"]}
    for label in LABELS:
        row[f"ppl[{label}]"] = o[f"ppl[{label}]"]
        row[f"zero_targets[{label}]"] = o[f"zero_targets[{label}]"]
        row[f"zero_rate[{label}]"] = o[f"zero_rate[{label}]"]
        row[f"ppl_finite[{label}]"] = o[f"ppl_finite[{label}]"]
    for kind, label in [("ppl", REF)] + [("ppl_finite", label) for label in LABELS]:
        stats = a[f"{kind}[{label}]"]
        row[f"segment_{kind}[{label}]_mean"] = None if stats is None else stats["mean"]
        row[f"segment_{kind}[{label}]_std"] = None if stats is None else stats["std"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="N별 결과 폴더들이 있는 폴더 (예: results/logit_ftz)")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"{args.root}/*/summary.json에 PPL 결과가 없습니다.")

    # 1) N마다 한 줄 비교표
    compare = pd.DataFrame([compare_row(summary) for _, summary in runs])
    compare.to_csv(args.root / "segment_compare.csv", index=False, encoding="utf-8")

    # 2) 모든 N의 구간 표를 하나로 합침
    frames = []
    for run, _ in runs:
        path = run / "segments.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            print(f"[주의] segments.csv 없음: {run}")
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(args.root / "segments_all.csv", index=False, encoding="utf-8")

    # 3) N별 비교 그림
    out = args.root / "compare_figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = fig_ppl_compare([summary for _, summary in runs])
    fig.savefig(out / "fig_ppl_compare.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    # 4) 화면 요약: N마다 비교 두 조건(COMPARE)의 유한 정답만 PPL
    #    ref_fp32 값은 segment_compare.csv에 그대로 남아 있다.
    def show(v):
        return "inf" if pd.isna(v) else f"{v:.4f}"

    print(f"비교한 구간 크기: {[s['settings']['segment_size'] for _, s in runs]}")
    for _, r in compare.iterrows():
        finite = " | ".join(f"{label} {show(r[f'ppl_finite[{label}]'])}" for label in COMPARE)
        print(f"N={int(r['segment_size']):,}: 정답 {int(r['eval_tokens']):,}개 | "
              f"유한 정답만 ({int(r['finite_tokens']):,}개) {finite}")
    print(f"\n저장: {args.root / 'segment_compare.csv'}, {args.root / 'segments_all.csv'}, {out}")


if __name__ == "__main__":
    main()
