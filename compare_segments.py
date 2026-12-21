from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import BASE, FTZ, fig_ppl

KINDS = ("ppl", "ppl_finite")
STATS = ("count", "mean", "std", "min", "max", "weighted_mean")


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


def flatten(prefix: str, stats: dict | None) -> dict:
    return {f"{prefix}_{k}": (None if stats is None else stats[k]) for k in STATS}


def compare_row(summary: dict) -> dict:
    settings, results = summary["settings"], summary["results"]
    overall = results["overall"]
    group = results["by_size"][0]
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

    compare = pd.DataFrame([compare_row(summary) for _, summary in runs])
    compare.to_csv(args.root / "segment_compare.csv", index=False, encoding="utf-8")

    frames = []
    for run, summary in runs:
        path = run / "segments.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            print(f"[주의] segments.csv 없음: {run}")
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(args.root / "segments_all.csv", index=False, encoding="utf-8")

    out = args.root / "compare_figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = fig_ppl([s["results"]["by_size"][0] for _, s in runs], [s["results"]["overall"] for _, s in runs])
    fig.savefig(out / "fig_ppl_compare.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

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
