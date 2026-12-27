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


def mean_std(values: list[float]) -> tuple[float, float | None]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else None)


def col(key: str, label: str, fl: list[str]) -> str:
    return key if fl == [FTZ] else f"{key}[{label}]"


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
    for label in labels:
        key = f"ppl[{label}]"
        row[f"segment_{key}_mean"], row[f"segment_{key}_std"] = mean_std([s[key] for s in segs])
    for label in fl:
        key = col("ppl_diff", label, fl)
        row[f"segment_{key}_mean"], row[f"segment_{key}_std"] = mean_std([val(s, "ppl_diff", label) for s in segs])
    for label in labels:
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
    jobs = [("fig_ppl_compare", lambda: fig_ppl_compare(summaries))]
    jobs += [(file_name("fig_layer_compare", label, fl), lambda label=label: fig_layer_compare(summaries, label))
             for label in fl]
    for name, draw in jobs:
        fig = draw()
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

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
