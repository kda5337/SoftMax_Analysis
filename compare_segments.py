from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import LABELS, REF, fig_ppl_compare, is_ppl_format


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
    parser.add_argument("root", type=Path, help="run_segments.sh가 만든 results/<stamp> 폴더")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"{args.root}/*/summary.json에 PPL 결과가 없습니다.")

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
    fig = fig_ppl_compare([summary for _, summary in runs])
    fig.savefig(out / "fig_ppl_compare.png", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    def show(v):
        return "inf" if pd.isna(v) else f"{v:.4f}"

    print(f"비교한 구간 크기: {[s['settings']['segment_size'] for _, s in runs]}")
    for _, r in compare.iterrows():
        finite = " | ".join(f"{label} {show(r[f'ppl_finite[{label}]'])}" for label in LABELS)
        print(f"N={int(r['segment_size']):,}: 정답 {int(r['eval_tokens']):,}개 | "
              f"정확한 PPL {show(r[f'ppl[{REF}]'])} | 유한 정답만 ({int(r['finite_tokens']):,}개) {finite}")
    print(f"\n저장: {args.root / 'segment_compare.csv'}, {args.root / 'segments_all.csv'}, {out}")


if __name__ == "__main__":
    main()
