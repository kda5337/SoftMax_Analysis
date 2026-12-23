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
RESULTS = ROOT.parent / "results" / "attention_ftz"
NOFTZ, FTZ = "attn_noftz", "attn_ftz"
LABELS = (NOFTZ, FTZ)
COLOR = {NOFTZ: "#3a3a3a", FTZ: "#e4002b"}
NAME = {NOFTZ: "FP16 attention, FTZ off", FTZ: "FP16 attention, FTZ on"}
STAGE = {"sub_exp": "e (1st FTZ, exp values)", "sub_prob": "p (2nd FTZ, probabilities)"}
STAGE_COLOR = {"sub_exp": "#d97706", "sub_prob": "#7c3aed"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=None,
                        help="결과 폴더 (기본: results/attention_ftz/ 안에서 가장 최근 폴더)")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def find_run(path: Path | None) -> Path:
    if path is not None:
        if not (path / "summary.json").exists():
            raise SystemExit(f"{path}에 summary.json이 없습니다. 결과 폴더가 맞는지 확인하세요.")
        return path
    runs = [p.parent for p in RESULTS.rglob("summary.json")]
    if not runs:
        raise SystemExit(f"{RESULTS} 안에 결과 폴더가 없습니다. 먼저 eval_attn_ftz.py를 실행하세요.")
    return max(runs, key=lambda p: (p / "summary.json").stat().st_mtime)


def is_attn_format(summary: dict) -> bool:
    return summary.get("settings", {}).get("experiment") == "attention_ftz"


def layer_rates(table: dict, label: str = FTZ):
    layers = table["attention_subnormal"].get(label, {})
    idx = sorted(layers, key=int)
    return [int(i) for i in idx], {k: [layers[i][f"{k}_rate"] for i in idx] for k in STAGE}


def total_rates(table: dict, label: str = FTZ) -> dict:
    layers = table["attention_subnormal"].get(label, {}).values()
    valid = sum(c["valid_weights"] for c in layers)
    return {k: (sum(c[k] for c in layers) / valid if valid else float("nan")) for k in STAGE}


def fig_ppl_segments(summary: dict):
    table = summary["results"]
    o, segs = table["overall"], table["segments"]
    x = [s["segment"] for s in segs]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 6.6), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    style = {NOFTZ: dict(lw=1.2, ls="--", ms=3, zorder=3), FTZ: dict(lw=1.2, ms=3, zorder=2)}
    for label in LABELS:
        top.plot(x, [s[f"ppl[{label}]"] for s in segs], color=COLOR[label], marker="o", **style[label],
                 label=f"{NAME[label]}  (all segments: {o[f'ppl[{label}]']:.4f})")
    top.set_ylabel("segment PPL (lower is better)")
    top.set_title(f"Segment PPL  (N = {table['segment_size']:,}, {len(segs)} segments, "
                  f"{o['scored']:,} targets, logits scored in FP32)")
    top.legend(fontsize=9)

    diff = [s["ppl_diff"] for s in segs]
    bottom.bar(x, diff, color=[COLOR[FTZ] if d > 0 else "#2b6cb0" for d in diff], width=0.8)
    bottom.axhline(0, color="#3a3a3a", lw=0.8)
    bottom.set_ylabel("PPL diff (FTZ on − off)")
    bottom.set_title(f"Difference per segment  (all segments: {o['ppl_diff']:+.6f}, "
                     f"{o['ppl_rel_diff']:+.4%}; targets with changed NLL {o['nll_changed_tokens']:,})",
                     fontsize=10)
    bottom.xaxis.set_major_locator(MaxNLocator(integer=True))
    bottom.set_xlabel("segment index")
    fig.tight_layout()
    return fig


def fig_layer_subnormal(summary: dict):
    table = summary["results"]
    layers, rates = layer_rates(table)
    totals = total_rates(table)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    w = 0.4
    x = np.array(layers)
    for k, (key, name) in enumerate(STAGE.items()):
        ax.bar(x + (k - 0.5) * w, [r * 100 for r in rates[key]], width=w, color=STAGE_COLOR[key],
               label=f"{name}  (all layers: {totals[key]:.4%})")
    ax.set_xticks(x)
    ax.set_xlabel("layer")
    ax.set_ylabel("share of attention weights flushed (%)")
    ax.set_title(f"Attention weights with 0 < x < 2^-14 per layer  (N = {table['segment_size']:,}, FTZ on)")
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
    for k, label in enumerate(LABELS):
        y = [t["overall"][f"ppl[{label}]"] for t in tables]
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == NOFTZ else "-", marker="o",
                label=NAME[label])
        for xi, v in zip(x, y):
            ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 6 if k == 0 else -12),
                        ha="center", fontsize=8, color=COLOR[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    ax = axes[1]
    diff = [t["overall"]["ppl_diff"] for t in tables]
    rel = [t["overall"]["ppl_rel_diff"] for t in tables]
    ax.bar(x, diff, width=0.6, color=[COLOR[FTZ] if d > 0 else "#2b6cb0" for d in diff])
    ax.axhline(0, color="#3a3a3a", lw=0.8)
    for xi, d, r in zip(x, diff, rel):
        ax.annotate(f"{d:+.5f}\n{r:+.4%}", (xi, d), textcoords="offset points",
                    xytext=(0, 4 if d >= 0 else -22), ha="center", fontsize=8)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL diff (FTZ on − off)")
    ax.set_title("Effect of attention FTZ on PPL")

    ax = axes[2]
    for k, (key, name) in enumerate(STAGE.items()):
        vals = [total_rates(t)[key] * 100 for t in tables]
        pos = x + (k - 0.5) * w
        ax.bar(pos, vals, width=w, color=STAGE_COLOR[key], label=name)
        for xi, v in zip(pos, vals):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("share of attention weights flushed (%)")
    ax.set_title("Flushed attention weights, all layers (FTZ on)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_layer_compare(summaries: list[dict]):
    tables = [s["results"] for s in summaries]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, (key, name) in zip(axes, STAGE.items()):
        for k, t in enumerate(tables):
            layers, rates = layer_rates(t)
            ax.plot(layers, [r * 100 for r in rates[key]], marker="o", ms=3, lw=1.3,
                    color=cmap(k / max(len(tables) - 1, 1)), label=f"N = {t['segment_size']:,}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("layer")
        ax.set_title(f"Flushed {name} per layer (FTZ on)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("share of attention weights flushed (%)")
    fig.tight_layout()
    return fig


def main() -> None:
    args = parse_args()
    run = find_run(args.run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if not is_attn_format(summary):
        raise SystemExit(f"{run}는 attention_ftz 결과가 아닙니다 (settings.experiment 확인).")
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for name, draw in (("fig_ppl_segments", fig_ppl_segments), ("fig_layer_subnormal", fig_layer_subnormal)):
        fig = draw(summary)
        for fmt_name in args.formats:
            fig.savefig(out / f"{name}.{fmt_name}", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"그림 저장: {out}  (fig_ppl_segments, fig_layer_subnormal)")


if __name__ == "__main__":
    main()
