# ============================================================================
# compare_segments.py : attention_ftz 구간 크기 N 사이의 비교
# ----------------------------------------------------------------------------
# 왜 필요한가
#   N마다 모델 입력(구간 길이)이 달라서 eval_attn_ftz.py를 N 하나당 한 번씩 실행한다
#   (run_segments.sh). 결과도 results/attention_ftz/N2048/, N4096/, ... 처럼 따로 저장된다.
#   이 파일은 그 폴더들의 summary.json을 모아 N끼리 비교한다.
#
# 만드는 파일 (results/attention_ftz/ 안)
#   segment_compare.csv : N마다 한 줄. 구간 수, 정답 수, 걸린 시간, 두 조건의 PPL,
#                         PPL 차이(B − A)·상대 차이, NLL이 바뀐 정답 수,
#                         구간 PPL·차이의 평균·표준편차, 전체 층 subnormal 비율(e, p)
#   segments_all.csv    : 모든 N의 segments.csv를 합친 표 (구간마다 한 줄)
#   compare_figures/fig_ppl_compare.png   : plot_results.fig_ppl_compare()  (PPL, 차이, subnormal 비율)
#   compare_figures/fig_layer_compare.png : plot_results.fig_layer_compare() (층별 subnormal 비율)
#
# 결과를 읽을 때 주의
#   - N이 클수록 구간 안의 정답이 더 긴 앞 문맥을 본다. 그래서 N 사이의 PPL 차이는
#     주로 문맥 길이 효과다. FTZ의 영향은 같은 N 안에서 두 조건의 차이(ppl_diff)로 본다.
#   - N마다 채점한 정답 수(eval_tokens)도 조금씩 다르다 (전체 토큰 − 구간 수).
#
# 실행 (for_study 폴더에서): uv run attention_ftz/compare_segments.py results/attention_ftz
#       (run_segments.sh가 마지막에 자동으로 실행한다)
# ============================================================================
"""attention_ftz의 구간 크기 N별 결과를 한데 모아 비교합니다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_results import FTZ, LABELS, STAGE, fig_layer_compare, fig_ppl_compare, is_attn_format, total_rates


# <root>/*/summary.json을 모두 읽어 N 순서로 정렬한다.
#   attention_ftz 결과가 아니면 건너뛴다. 같은 N이 두 번 있으면 멈춘다.
def load_runs(root: Path) -> list[tuple[Path, dict]]:
    runs = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if not is_attn_format(summary):
            print(f"[건너뜀] attention_ftz 결과가 아님: {path.parent}")
            continue
        runs.append((path.parent, summary))
    runs.sort(key=lambda item: item[1]["settings"]["segment_size"])
    sizes = [s["settings"]["segment_size"] for _, s in runs]
    if len(sizes) != len(set(sizes)):
        raise SystemExit(f"같은 구간 크기의 결과가 여러 개 있습니다: {sizes}")
    return runs


# 평균·표준편차 (구간이 1개면 표준편차 None)
def mean_std(values: list[float]) -> tuple[float, float | None]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None)


# summary.json 하나 → segment_compare.csv의 한 줄
def compare_row(summary: dict) -> dict:
    table = summary["results"]
    o, segs = table["overall"], table["segments"]
    row = {"segment_size": table["segment_size"],
           "segments": len(segs),
           "eval_tokens": o["scored"],
           "seconds": summary["seconds"]}
    for label in LABELS:
        row[f"ppl[{label}]"] = o[f"ppl[{label}]"]
    row["ppl_diff"] = o["ppl_diff"]
    row["ppl_rel_diff"] = o["ppl_rel_diff"]
    row["nll_changed_tokens"] = o["nll_changed_tokens"]
    for key in [f"ppl[{label}]" for label in LABELS] + ["ppl_diff"]:
        row[f"segment_{key}_mean"], row[f"segment_{key}_std"] = mean_std([s[key] for s in segs])
    for label in LABELS:
        for stage, rate in total_rates(table, label).items():
            row[f"{stage}_rate[{label}]"] = rate
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="N별 결과 폴더들이 있는 폴더 (예: results/attention_ftz)")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"{args.root}/*/summary.json에 attention_ftz 결과가 없습니다.")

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
    summaries = [summary for _, summary in runs]
    for name, draw in (("fig_ppl_compare", fig_ppl_compare), ("fig_layer_compare", fig_layer_compare)):
        fig = draw(summaries)
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    # 4) 화면 요약
    print(f"비교한 구간 크기: {[s['settings']['segment_size'] for s in summaries]}")
    for _, r in compare.iterrows():
        ppls = " | ".join(f"{label} {r[f'ppl[{label}]']:.4f}" for label in LABELS)
        flushed = ", ".join(f"{stage} {r[f'{stage}_rate[{FTZ}]']:.4%}" for stage in STAGE)
        print(f"N={int(r['segment_size']):,}: 정답 {int(r['eval_tokens']):,}개 | {ppls} | "
              f"차이 {r['ppl_diff']:+.6f} ({r['ppl_rel_diff']:+.4%}) | FTZ로 0이 된 비율 {flushed}")
    print(f"\n저장: {args.root / 'segment_compare.csv'}, {args.root / 'segments_all.csv'}, {out}")


if __name__ == "__main__":
    main()
