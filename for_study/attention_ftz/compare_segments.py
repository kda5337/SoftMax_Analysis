# ============================================================================
# compare_segments.py : attention_ftz 구간 크기 N 사이의 비교
# ----------------------------------------------------------------------------
# 왜 필요한가
#   N마다 모델 입력(구간 길이)이 달라서 eval_attn_ftz.py를 N 하나당 한 번씩 실행한다
#   (run_segments.sh). 결과도 results/attention_ftz/N2048/, N4096/, ... 처럼 따로 저장된다.
#   이 파일은 그 폴더들의 summary.json을 모아 N끼리 비교한다.
#   <root>/*/summary.json (바로 아래 폴더)만 읽으므로, 더 깊은 ftz_each/ 안의 결과는 섞이지 않는다.
#
# 만드는 파일 (<root> 안)
#   segment_compare.csv : N마다 한 줄. 구간 수, 정답 수, 걸린 시간, 조건별 PPL,
#                         PPL 차이(FTZ − 끔)·상대 차이, NLL이 바뀐 정답 수,
#                         구간 PPL·차이의 평균·표준편차, 전체 층 subnormal 비율(e, p)
#                         FTZ 조건이 both 하나면 기존 열 이름(ppl_diff 등) 그대로,
#                         그 밖에는 ppl_diff[attn_ftz_exp] 처럼 조건 이름이 붙는다.
#   segments_all.csv    : 모든 N의 segments.csv를 합친 표 (구간마다 한 줄)
#   compare_figures/fig_ppl_compare.png   : plot_results.fig_ppl_compare()  (PPL, 차이, subnormal 비율)
#   compare_figures/fig_layer_compare.png : plot_results.fig_layer_compare() (층별 subnormal 비율)
#                         FTZ 조건이 여러 개면 fig_layer_compare_<조건>.png 처럼 조건마다 하나씩
#
# 결과를 읽을 때 주의
#   - N이 클수록 구간 안의 정답이 더 긴 앞 문맥을 본다. 그래서 N 사이의 PPL 차이는
#     주로 문맥 길이 효과다. FTZ의 영향은 같은 N 안에서 FTZ − 끔의 차이(ppl_diff)로 본다.
#   - N마다 채점한 정답 수(eval_tokens)도 조금씩 다르다 (전체 토큰 − 구간 수).
#   - N 폴더마다 조건이 다르면 멈춘다 (같은 조건끼리만 비교).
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

from plot_results import (FLUSHED, FTZ, TAG, check_labels, conditions, fig_layer_compare, fig_ppl_compare,
                          file_name, ftz_labels, is_attn_format, total_rates, val)


# <root>/*/summary.json을 모두 읽어 N 순서로 정렬한다.
#   attention_ftz 결과가 아니면 건너뛴다. 같은 N이 두 번 있거나, N마다 조건이 다르면 멈춘다.
def load_runs(root: Path) -> list[tuple[Path, dict]]:
    runs = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if not is_attn_format(summary):
            print(f"[건너뜀] attention_ftz 결과가 아님: {path.parent}")
            continue
        check_labels(summary, path.parent)
        runs.append((path.parent, summary))
    runs.sort(key=lambda item: item[1]["settings"]["segment_size"])
    sizes = [s["settings"]["segment_size"] for _, s in runs]
    if len(sizes) != len(set(sizes)):
        raise SystemExit(f"같은 구간 크기의 결과가 여러 개 있습니다: {sizes}")
    found = {tuple(conditions(s)) for _, s in runs}
    if len(found) > 1:
        detail = ", ".join(f"{run.name}: {conditions(s)}" for run, s in runs)
        raise SystemExit(f"{root} 안의 N 폴더마다 조건이 다릅니다. 같은 조건끼리만 비교할 수 있습니다 ({detail})")
    return runs


# 평균·표준편차 (구간이 1개면 표준편차 None)
def mean_std(values: list[float]) -> tuple[float, float | None]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None)


# 열 이름: FTZ 조건이 both 하나면 기존 이름("ppl_diff"), 아니면 "ppl_diff[attn_ftz_exp]"
def col(key: str, label: str, fl: list[str]) -> str:
    return key if fl == [FTZ] else f"{key}[{label}]"


# summary.json 하나 → segment_compare.csv의 한 줄 (열 순서는 기존과 같게)
def compare_row(summary: dict) -> dict:
    table = summary["results"]
    o, segs = table["overall"], table["segments"]
    labels, fl = conditions(summary), ftz_labels(summary)
    row = {"segment_size": table["segment_size"],
           "segments": len(segs),
           "eval_tokens": o["scored"],
           "seconds": summary["seconds"]}
    for label in labels:
        row[f"ppl[{label}]"] = o[f"ppl[{label}]"]
    for key in ("ppl_diff", "ppl_rel_diff", "nll_changed_tokens"):
        for label in fl:
            row[col(key, label, fl)] = val(o, key, label)
    for label in labels:   # 구간 PPL의 평균·표준편차
        key = f"ppl[{label}]"
        row[f"segment_{key}_mean"], row[f"segment_{key}_std"] = mean_std([s[key] for s in segs])
    for label in fl:       # 구간 PPL 차이의 평균·표준편차
        key = col("ppl_diff", label, fl)
        row[f"segment_{key}_mean"], row[f"segment_{key}_std"] = mean_std([val(s, "ppl_diff", label) for s in segs])
    for label in labels:   # 전체 층 subnormal 비율 (noftz 포함 모든 조건)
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
    labels, fl = conditions(runs[0][1]), ftz_labels(runs[0][1])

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

    # 3) N별 비교 그림 (층별 그림은 FTZ 조건마다 하나)
    out = args.root / "compare_figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    summaries = [summary for _, summary in runs]
    jobs = [("fig_ppl_compare", lambda: fig_ppl_compare(summaries))]
    jobs += [(file_name("fig_layer_compare", label, fl), lambda label=label: fig_layer_compare(summaries, label))
             for label in fl]
    for name, draw in jobs:
        fig = draw()
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    # 4) 화면 요약 (조건마다 실제로 0이 된 단계의 비율만)
    print(f"비교한 구간 크기: {[s['settings']['segment_size'] for s in summaries]}")
    for _, r in compare.iterrows():
        ppls = " | ".join(f"{label} {r[f'ppl[{label}]']:.4f}" for label in labels)
        effects = []
        for label in fl:
            flushed = ", ".join(f"{stage} {r[f'{stage}_rate[{label}]']:.4%}" for stage in FLUSHED[label])
            effects.append(f"{TAG[label]}: 차이 {r[col('ppl_diff', label, fl)]:+.6f} "
                           f"({r[col('ppl_rel_diff', label, fl)]:+.4%}), 0이 된 비율 {flushed}")
        print(f"N={int(r['segment_size']):,}: 정답 {int(r['eval_tokens']):,}개 | {ppls} | " + " | ".join(effects))
    print(f"\n저장: {args.root / 'segment_compare.csv'}, {args.root / 'segments_all.csv'}, {out}")


if __name__ == "__main__":
    main()
