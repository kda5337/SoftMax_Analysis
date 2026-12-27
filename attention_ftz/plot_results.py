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
EXP, PROB = "attn_ftz_exp", "attn_ftz_prob"
LABELS = (NOFTZ, FTZ)
COLOR = {NOFTZ: "#3a3a3a", FTZ: "#e4002b", EXP: "#0f766e", PROB: "#b45309"}
NAME = {NOFTZ: "FP16 attention, FTZ off", FTZ: "FP16 attention, FTZ on",
        EXP: "FP16 attention, 1st FTZ only (e)", PROB: "FP16 attention, 2nd FTZ only (p)"}
TAG = {FTZ: "FTZ on", EXP: "1st FTZ only (e)", PROB: "2nd FTZ only (p)"}
STAGE = {"sub_exp": "e (1st FTZ, exp values)", "sub_prob": "p (2nd FTZ, probabilities)"}
STAGE_COLOR = {"sub_exp": "#d97706", "sub_prob": "#7c3aed"}
FLUSHED = {FTZ: ("sub_exp", "sub_prob"), EXP: ("sub_exp",), PROB: ("sub_prob",)}
NOT_FLUSHED = {"sub_exp": "e (counted only, not flushed)", "sub_prob": "p (left as subnormal, not flushed)"}
NEG_COLOR = "#2b6cb0"
HATCH = (None, "//", "..", "xx")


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


def conditions(summary: dict) -> list[str]:
    return list(summary.get("settings", {}).get("conditions") or LABELS)


def ftz_labels(summary: dict) -> list[str]:
    return [label for label in conditions(summary) if label != NOFTZ]


def check_labels(summary: dict, where) -> None:
    labels = conditions(summary)
    unknown = [label for label in labels if label not in NAME]
    if unknown or not labels or labels[0] != NOFTZ or len(labels) < 2:
        raise SystemExit(f"{where}: 그림으로 그릴 수 없는 조건 {labels} (알려진 조건: {list(NAME)})")


def val(row: dict, key: str, label: str):
    name = f"{key}[{label}]"
    if name in row or label != FTZ:
        return row[name]
    return row[key]


def stage_name(key: str, label: str) -> str:
    return STAGE[key] if key in FLUSHED[label] else NOT_FLUSHED[key]


def rate_ylabel(label: str) -> str:
    if len(FLUSHED[label]) == len(STAGE):
        return "share of attention weights flushed (%)"
    return "share of attention weights with 0 < x < 2^-14 (%)"


def file_name(base: str, label: str, labels: list[str]) -> str:
    return base if len(labels) == 1 else f"{base}_{label}"


def offsets(n: int, width: float) -> list[float]:
    return [(k - (n - 1) / 2) * width for k in range(n)]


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
    labels, fl = conditions(summary), ftz_labels(summary)
    x = [s["segment"] for s in segs]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 6.6), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    for label in labels:
        style = dict(lw=1.2, ls="--", ms=3, zorder=3) if label == NOFTZ else dict(lw=1.2, ms=3, zorder=2)
        top.plot(x, [s[f"ppl[{label}]"] for s in segs], color=COLOR[label], marker="o", **style,
                 label=f"{NAME[label]}  (all segments: {o[f'ppl[{label}]']:.4f})")
    top.set_ylabel("segment PPL (lower is better)")
    top.set_title(f"Segment PPL  (N = {table['segment_size']:,}, {len(segs)} segments, "
                  f"{o['scored']:,} targets, logits scored in FP32)")
    top.legend(fontsize=9)

    if len(fl) == 1:
        label = fl[0]
        diff = [val(s, "ppl_diff", label) for s in segs]
        bottom.bar(x, diff, color=[COLOR[label] if d > 0 else NEG_COLOR for d in diff], width=0.8)
        bottom.set_ylabel(f"PPL diff ({TAG[label]} − off)")
        bottom.set_title(f"Difference per segment  (all segments: {val(o, 'ppl_diff', label):+.6f}, "
                         f"{val(o, 'ppl_rel_diff', label):+.4%}; "
                         f"targets with changed NLL {val(o, 'nll_changed_tokens', label):,})", fontsize=10)
    else:
        w = 0.8 / len(fl)
        for dx, label in zip(offsets(len(fl), w), fl):
            bottom.bar(np.array(x) + dx, [val(s, "ppl_diff", label) for s in segs], width=w, color=COLOR[label],
                       label=f"{TAG[label]}  (all segments: {val(o, 'ppl_diff', label):+.6f}, "
                             f"{val(o, 'ppl_rel_diff', label):+.4%})")
        bottom.set_ylabel("PPL diff (FTZ − off)")
        bottom.set_title("Difference per segment vs FTZ off", fontsize=10)
        bottom.legend(fontsize=8)
    bottom.axhline(0, color="#3a3a3a", lw=0.8)
    bottom.xaxis.set_major_locator(MaxNLocator(integer=True))
    bottom.set_xlabel("segment index")
    fig.tight_layout()
    return fig


def fig_layer_subnormal(summary: dict, label: str = FTZ):
    table = summary["results"]
    layers, rates = layer_rates(table, label)
    totals = total_rates(table, label)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    w = 0.4
    x = np.array(layers)
    for k, key in enumerate(STAGE):
        extra = {} if key in FLUSHED[label] else dict(hatch="//", alpha=0.45)
        ax.bar(x + (k - 0.5) * w, [r * 100 for r in rates[key]], width=w, color=STAGE_COLOR[key],
               label=f"{stage_name(key, label)}  (all layers: {totals[key]:.4%})", **extra)
    ax.set_xticks(x)
    ax.set_xlabel("layer")
    ax.set_ylabel(rate_ylabel(label))
    ax.set_title(f"Attention weights with 0 < x < 2^-14 per layer  (N = {table['segment_size']:,}, {TAG[label]})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def fig_ppl_compare(summaries: list[dict]):
    tables = [s["results"] for s in summaries]
    labels, fl = conditions(summaries[0]), ftz_labels(summaries[0])
    ns = [t["segment_size"] for t in tables]
    x = np.arange(len(ns))
    ticks = [f"{n:,}" for n in ns]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    ax = axes[0]
    for k, label in enumerate(labels):
        y = [t["overall"][f"ppl[{label}]"] for t in tables]
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == NOFTZ else "-", marker="o",
                label=NAME[label])
        for xi, v in zip(x, y):
            ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                        xytext=(0, 6 if k == 0 else -12 - 10 * (k - 1)),
                        ha="center", fontsize=8, color=COLOR[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    ax = axes[1]
    w = 0.6 / len(fl)
    for dx, label in zip(offsets(len(fl), w), fl):
        diff = [val(t["overall"], "ppl_diff", label) for t in tables]
        rel = [val(t["overall"], "ppl_rel_diff", label) for t in tables]
        if len(fl) == 1:
            ax.bar(x, diff, width=w, color=[COLOR[label] if d > 0 else NEG_COLOR for d in diff])
        else:
            ax.bar(x + dx, diff, width=w, color=COLOR[label], label=TAG[label])
        for xi, d, r in zip(x + dx, diff, rel):
            if len(fl) == 1:
                ax.annotate(f"{d:+.5f}\n{r:+.4%}", (xi, d), textcoords="offset points",
                            xytext=(0, 4 if d >= 0 else -22), ha="center", fontsize=8)
            else:
                ax.annotate(f"{d:+.5f} ({r:+.3%})", (xi, d), textcoords="offset points",
                            xytext=(0, 3 if d >= 0 else -3), ha="center", va="bottom" if d >= 0 else "top",
                            rotation=90, fontsize=6)
    ax.axhline(0, color="#3a3a3a", lw=0.8)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    if len(fl) == 1:
        ax.set_ylabel(f"PPL diff ({TAG[fl[0]]} − off)")
    else:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.45 * (hi - lo) if lo < 0 else lo, hi + 0.45 * (hi - lo))
        ax.set_ylabel("PPL diff (FTZ − off)")
        ax.legend(fontsize=8)
    ax.set_title("Effect of attention FTZ on PPL")

    ax = axes[2]
    pairs = [(label, key) for label in fl for key in FLUSHED[label]]
    w = 0.76 / len(pairs)
    for dx, (label, key) in zip(offsets(len(pairs), w), pairs):
        vals = [total_rates(t, label)[key] * 100 for t in tables]
        pos = x + dx
        if len(fl) == 1:
            ax.bar(pos, vals, width=w, color=STAGE_COLOR[key], label=STAGE[key])
        else:
            ax.bar(pos, vals, width=w, color=COLOR[label], hatch=HATCH[list(STAGE).index(key)],
                   edgecolor="white", label=f"{TAG[label]}: {key.split('_')[1]}")
        for xi, v in zip(pos, vals):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("share of attention weights flushed (%)")
    ax.set_title(f"Flushed attention weights, all layers ({', '.join(TAG[label] for label in fl)})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_layer_compare(summaries: list[dict], label: str = FTZ):
    tables = [s["results"] for s in summaries]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, key in zip(axes, STAGE):
        for k, t in enumerate(tables):
            layers, rates = layer_rates(t, label)
            ax.plot(layers, [r * 100 for r in rates[key]], marker="o", ms=3, lw=1.3,
                    color=cmap(k / max(len(tables) - 1, 1)), label=f"N = {t['segment_size']:,}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("layer")
        if key in FLUSHED[label]:
            ax.set_title(f"Flushed {STAGE[key]} per layer ({TAG[label]})")
        else:
            ax.set_title(f"Subnormal {NOT_FLUSHED[key]} per layer ({TAG[label]})")
        ax.legend(fontsize=8)
    axes[0].set_ylabel(rate_ylabel(label))
    fig.tight_layout()
    return fig


def main() -> None:
    args = parse_args()
    run = find_run(args.run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if not is_attn_format(summary):
        raise SystemExit(f"{run}는 attention_ftz 결과가 아닙니다 (settings.experiment 확인).")
    check_labels(summary, run)
    fl = ftz_labels(summary)
    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    jobs = [("fig_ppl_segments", lambda: fig_ppl_segments(summary))]
    jobs += [(file_name("fig_layer_subnormal", label, fl), lambda label=label: fig_layer_subnormal(summary, label))
             for label in fl]
    for name, draw in jobs:
        fig = draw()
        for fmt_name in args.formats:
            fig.savefig(out / f"{name}.{fmt_name}", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"그림 저장: {out}  ({', '.join(name for name, _ in jobs)})")


if __name__ == "__main__":
    main()
