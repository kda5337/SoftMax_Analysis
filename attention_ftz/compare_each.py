from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from compare_segments import load_runs
from plot_results import (COLOR, EXP, FLUSHED, FTZ, HATCH, NAME, NOFTZ, PROB, STAGE, TAG, ftz_labels,
                          layer_rates, offsets, total_rates, val)

ORDER = (EXP, PROB, FTZ)
LINE = {"sub_exp": "-", "sub_prob": "--"}


def load_group(folder: Path):
    runs = load_runs(folder)
    if not runs:
        print(f"[건너뜀] N별 결과가 없음: {folder}")
        return None
    fl = ftz_labels(runs[0][1])
    if len(fl) != 1:
        raise SystemExit(f"{folder}: FTZ 조건이 하나인 폴더만 비교합니다 (지금 {fl}).")
    return {"label": fl[0], "folder": folder,
            "runs": {s["settings"]["segment_size"]: s for _, s in runs}}


def load_groups(root: Path, both: Path | None) -> list[dict]:
    folders = [p for p in sorted(root.iterdir()) if p.is_dir() and p.name != "compare_figures"]
    if both is not None:
        folders.append(both)
    groups = [g for g in (load_group(p) for p in folders) if g is not None]
    labels = [g["label"] for g in groups]
    if len(labels) != len(set(labels)):
        detail = ", ".join(f"{g['folder']}: {g['label']}" for g in groups)
        raise SystemExit(f"같은 FTZ 조건의 폴더가 여러 개 있습니다 ({detail})")
    if not groups:
        raise SystemExit(f"{root}/*/N*/summary.json에 attention_ftz 결과가 없습니다.")
    if len(groups) < 2:
        print(f"[주의] 비교할 조건이 하나뿐입니다: {labels}")
    return sorted(groups, key=lambda g: ORDER.index(g["label"]))


def common_sizes(groups: list[dict]) -> list[int]:
    every = set().union(*(g["runs"] for g in groups))
    common = sorted(set.intersection(*(set(g["runs"]) for g in groups)))
    for g in groups:
        missing = sorted(every - set(g["runs"]))
        if missing:
            print(f"[주의] {g['folder']}에 없는 N: {missing} → 비교에서 뺌")
    if not common:
        raise SystemExit("모든 폴더에 공통으로 있는 N이 없습니다.")
    return common


def check_baseline(groups: list[dict], sizes: list[int]) -> dict[int, float]:
    spread = {}
    for n in sizes:
        runs = [g["runs"][n] for g in groups]
        base = [s["results"]["overall"][f"ppl[{NOFTZ}]"] for s in runs]
        spread[n] = max(base) - min(base)
        tokens = {s["results"]["overall"]["scored"] for s in runs}
        data = {s.get("data", {}).get("token_ids_sha256") for s in runs}
        if spread[n] != 0:
            detail = ", ".join(f"{g['label']} {b:.10f}" for g, b in zip(groups, base))
            print(f"[주의] N={n:,}: 폴더마다 noftz PPL이 다릅니다 (최대 차이 {spread[n]:.3e}; {detail})")
        if len(tokens) > 1:
            print(f"[주의] N={n:,}: 폴더마다 채점한 정답 수가 다릅니다 {sorted(tokens)}")
        if len(data - {None}) > 1:
            print(f"[주의] N={n:,}: 폴더마다 데이터(token_ids_sha256)가 다릅니다")
    return spread


def each_row(groups: list[dict], n: int, spread: float) -> dict:
    first = groups[0]["runs"][n]["results"]["overall"]
    row = {"segment_size": n, "eval_tokens": first["scored"], f"ppl[{NOFTZ}]": first[f"ppl[{NOFTZ}]"],
           "noftz_ppl_spread": spread}
    for g in groups:
        label, table = g["label"], g["runs"][n]["results"]
        o = table["overall"]
        row[f"ppl[{label}]"] = o[f"ppl[{label}]"]
        for key in ("ppl_diff", "ppl_rel_diff", "nll_changed_tokens"):
            row[f"{key}[{label}]"] = val(o, key, label)
        for stage, rate in total_rates(table, label).items():
            row[f"{stage}_rate[{label}]"] = rate
    return row


def fig_ppl_each(groups: list[dict], sizes: list[int]):
    x = np.arange(len(sizes))
    ticks = [f"{n:,}" for n in sizes]
    labels = [g["label"] for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    ax = axes[0]
    lines = [(NOFTZ, [groups[0]["runs"][n]["results"]["overall"][f"ppl[{NOFTZ}]"] for n in sizes])]
    lines += [(g["label"], [g["runs"][n]["results"]["overall"][f"ppl[{g['label']}]"] for n in sizes])
              for g in groups]
    for k, (label, y) in enumerate(lines):
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == NOFTZ else "-", marker="o", label=NAME[label])
        for xi, v in zip(x, y):
            ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                        xytext=(0, 6 if k == 0 else -12 - 10 * (k - 1)),
                        ha="center", fontsize=7, color=COLOR[label])
    ax.margins(x=0.08, y=0.15)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    ax = axes[1]
    w = 0.76 / len(groups)
    for dx, g in zip(offsets(len(groups), w), groups):
        label = g["label"]
        diff = [val(g["runs"][n]["results"]["overall"], "ppl_diff", label) for n in sizes]
        rel = [val(g["runs"][n]["results"]["overall"], "ppl_rel_diff", label) for n in sizes]
        ax.bar(x + dx, diff, width=w, color=COLOR[label], label=TAG[label])
        for xi, d, r in zip(x + dx, diff, rel):
            ax.annotate(f"{d:+.5f} ({r:+.3%})", (xi, d), textcoords="offset points",
                        xytext=(0, 3 if d >= 0 else -3), ha="center", va="bottom" if d >= 0 else "top",
                        rotation=90, fontsize=6)
    ax.axhline(0, color="#3a3a3a", lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.45 * (hi - lo) if lo < 0 else lo, hi + 0.45 * (hi - lo))
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL diff (FTZ − off)")
    ax.set_title("Effect of each FTZ on PPL")
    ax.legend(fontsize=8)

    ax = axes[2]
    pairs = [(g, key) for g in groups for key in FLUSHED[g["label"]]]
    w = 0.76 / len(pairs)
    for dx, (g, key) in zip(offsets(len(pairs), w), pairs):
        label = g["label"]
        vals = [total_rates(g["runs"][n]["results"], label)[key] * 100 for n in sizes]
        ax.bar(x + dx, vals, width=w, color=COLOR[label], hatch=HATCH[list(STAGE).index(key)],
               edgecolor="white", label=f"{TAG[label]}: {STAGE[key]}")
        for xi, v in zip(x + dx, vals):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("share of attention weights flushed (%)")
    ax.set_title("Flushed attention weights, all layers")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Attention FTZ applied separately: {', '.join(TAG[l] for l in labels)}  (vs FTZ off)",
                 fontsize=11)
    fig.tight_layout()
    return fig


def fig_layer_each(groups: list[dict], n: int):
    fig, ax = plt.subplots(figsize=(14, 4.8))
    for g in groups:
        label = g["label"]
        table = g["runs"][n]["results"]
        layers, rates = layer_rates(table, label)
        totals = total_rates(table, label)
        for key in FLUSHED[label]:
            ax.plot(layers, [r * 100 for r in rates[key]], color=COLOR[label], ls=LINE[key], marker="o", ms=3,
                    lw=1.3, label=f"{TAG[label]}: {STAGE[key]}  (all layers: {totals[key]:.4%})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("layer")
    ax.set_ylabel("share of attention weights flushed (%)")
    ax.set_title(f"Flushed attention weights per layer  (N = {n:,})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="조건별 폴더가 있는 폴더 (예: results/attention_ftz/ftz_each)")
    parser.add_argument("--both", type=Path, default=None,
                        help="함께 비교할 both(e·p 모두 FTZ) 결과 폴더 (예: results/attention_ftz)")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    groups = load_groups(args.root, args.both)
    sizes = common_sizes(groups)
    spread = check_baseline(groups, sizes)

    table = pd.DataFrame([each_row(groups, n, spread[n]) for n in sizes])
    table.to_csv(args.root / "each_compare.csv", index=False, encoding="utf-8")

    out = args.root / "compare_figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    jobs = [("fig_ppl_each", lambda: fig_ppl_each(groups, sizes))]
    jobs += [(f"fig_layer_each_N{n}", lambda n=n: fig_layer_each(groups, n)) for n in sizes]
    for name, draw in jobs:
        fig = draw()
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    names = ", ".join(f"{g['label']} ({g['folder']})" for g in groups)
    print(f"비교한 조건: {names}")
    print(f"비교한 구간 크기: {sizes}")
    for _, r in table.iterrows():
        parts = []
        for g in groups:
            label = g["label"]
            flushed = ", ".join(f"{stage} {r[f'{stage}_rate[{label}]']:.4%}" for stage in FLUSHED[label])
            parts.append(f"{TAG[label]} {r[f'ppl[{label}]']:.4f} (차이 {r[f'ppl_diff[{label}]']:+.6f}, "
                         f"{r[f'ppl_rel_diff[{label}]']:+.4%}; 0이 된 비율 {flushed})")
        print(f"N={int(r['segment_size']):,}: noftz {r[f'ppl[{NOFTZ}]']:.4f} | " + " | ".join(parts))
    print(f"\n저장: {args.root / 'each_compare.csv'}, {out}")


if __name__ == "__main__":
    main()
