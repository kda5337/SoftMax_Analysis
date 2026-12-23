from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
REF, BASE, FTZ = "ref_fp32", "no_ftz", "exp_post_ftz"
LABELS = (REF, BASE, FTZ)
COMPARE = (BASE, FTZ)
COLOR = {REF: "#2b6cb0", BASE: "#3a3a3a", FTZ: "#e4002b"}
NAME = {REF: "FP32 reference", BASE: "FP16, FTZ off", FTZ: "FP16, FTZ on"}
GRAY = "#b5b5b5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=None,
                        help="결과 폴더 (기본: results/logit_ftz/ 안에서 가장 최근 폴더)")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def find_run(path: Path | None) -> Path:
    if path is not None:
        if not (path / "summary.json").exists():
            raise SystemExit(f"{path}에 summary.json이 없습니다. 결과 폴더가 맞는지 확인하세요.")
        return path
    runs = [p.parent for p in (ROOT.parent / "results" / "logit_ftz").rglob("summary.json")]
    if not runs:
        raise SystemExit("results/logit_ftz/ 안에 결과 폴더가 없습니다. 먼저 eval_ftz_perplexity.py를 실행하세요.")
    return max(runs, key=lambda p: (p / "summary.json").stat().st_mtime)


def is_ppl_format(summary: dict) -> bool:
    return REF in summary.get("settings", {}).get("conditions", [])


def fmt(x) -> str:
    return "inf" if x is None else f"{x:.3f}"


def fig_ppl_segments(summary: dict):
    table = summary["results"]
    o, segs = table["overall"], table["segments"]
    x = [s["segment"] for s in segs]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    style = {BASE: dict(lw=1.2, ls="--", ms=3, zorder=3),
             FTZ: dict(lw=1.2, ms=3, zorder=2)}
    for label in COMPARE:
        y = [np.nan if s[f"ppl_finite[{label}]"] is None else s[f"ppl_finite[{label}]"] for s in segs]
        ax.plot(x, y, color=COLOR[label], marker="o", **style[label],
                label=f"{NAME[label]}  (all segments: {fmt(o[f'ppl_finite[{label}]'])})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("segment index")
    ax.set_ylabel("segment PPL, finite targets only (lower is better)")
    ax.set_title(f"Segment PPL  (N = {table['segment_size']:,}, {len(segs)} segments, "
                 f"finite targets {o['finite_tokens']:,} of {o['scored']:,})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def fig_ppl_compare(summaries: list[dict]):
    tables = [s["results"] for s in summaries]
    ns = [t["segment_size"] for t in tables]
    x = np.arange(len(ns))
    ticks = [f"{n:,}" for n in ns]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    w = 0.38

    ax = axes[0]
    for k, label in enumerate(COMPARE):
        y = [t["overall"][f"ppl_finite[{label}]"] for t in tables]
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == BASE else "-", marker="o",
                label=f"{NAME[label]} (finite targets)")
        for xi, v in zip(x, y):
            if v is not None:
                ax.annotate(fmt(v), (xi, v), textcoords="offset points", xytext=(0, 6 if k == 0 else -12),
                            ha="center", fontsize=8, color=COLOR[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL, finite targets only (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    ax = axes[1]
    for k, label in enumerate(COMPARE):
        data = [[s[f"ppl_finite[{label}]"] for s in t["segments"] if s[f"ppl_finite[{label}]"] is not None]
                for t in tables]
        c = COLOR[label]
        ax.boxplot(data, positions=x + (k - 0.5) * w, widths=w * 0.9,
                   boxprops={"color": c}, medianprops={"color": c},
                   whiskerprops={"color": c}, capprops={"color": c},
                   flierprops={"markeredgecolor": c, "markersize": 3})
        ax.plot([], [], color=c, label=NAME[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("segment PPL, finite targets only")
    ax.set_title("Spread of segment PPL")
    ax.legend(fontsize=8)

    ax = axes[2]
    for k, label in enumerate(COMPARE):
        zeros = [t["overall"][f"zero_targets[{label}]"] for t in tables]
        rates = [t["overall"][f"zero_rate[{label}]"] for t in tables]
        pos = x + (k - 0.5) * w
        ax.bar(pos, zeros, width=w, color=COLOR[label], label=NAME[label])
        for xi, z, r in zip(pos, zeros, rates):
            ax.text(xi, z, f"{z:,}\n{r:.2%}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("targets with probability 0")
    ax.set_title("Targets whose probability became 0 (makes PPL inf)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def main() -> None:
    args = parse_args()
    run = find_run(args.run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if not is_ppl_format(summary):
        raise SystemExit("이 결과 폴더는 예전 형식입니다(ref_fp32 없음). 수정된 eval_ftz_perplexity.py로 다시 채점하세요.")
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = fig_ppl_segments(summary)
    for fmt_name in args.formats:
        fig.savefig(out / f"fig_ppl_segments.{fmt_name}", dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"그림 저장: {out / 'fig_ppl_segments'}.{args.formats[0]}")


if __name__ == "__main__":
    main()
