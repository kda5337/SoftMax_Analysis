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


def mean_std(values: list[float]) -> tuple[float, float | None]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None)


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

    compare = pd.DataFrame([compare_row(summary) for _, summary in runs])
    compare.to_csv(args.root / "segment_compare.csv", index=False, encoding="utf-8")

    frames = []
    for run, _ in runs:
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
    summaries = [summary for _, summary in runs]
    for name, draw in (("fig_ppl_compare", fig_ppl_compare), ("fig_layer_compare", fig_layer_compare)):
        fig = draw(summaries)
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    print(f"비교한 구간 크기: {[s['settings']['segment_size'] for s in summaries]}")
    for _, r in compare.iterrows():
        ppls = " | ".join(f"{label} {r[f'ppl[{label}]']:.4f}" for label in LABELS)
        flushed = ", ".join(f"{stage} {r[f'{stage}_rate[{FTZ}]']:.4%}" for stage in STAGE)
        print(f"N={int(r['segment_size']):,}: 정답 {int(r['eval_tokens']):,}개 | {ppls} | "
              f"차이 {r['ppl_diff']:+.6f} ({r['ppl_rel_diff']:+.4%}) | FTZ로 0이 된 비율 {flushed}")
    print(f"\n저장: {args.root / 'segment_compare.csv'}, {args.root / 'segments_all.csv'}, {out}")


if __name__ == "__main__":
    main()
