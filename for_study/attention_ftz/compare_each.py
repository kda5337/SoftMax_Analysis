# ============================================================================
# compare_each.py : attention FTZ를 하나씩만 켠 결과(1차만, 2차만)를 N별로 비교
# ----------------------------------------------------------------------------
# 폴더 구조 (서버에서 OUT으로 지정해 실행)
#   results/attention_ftz/ftz_each/
#   ├─ ftz_exp/   --conditions noftz,ftz_exp  로 실행한 결과 (N2048/ … N32768/, compare_figures/)
#   ├─ ftz_p/     --conditions noftz,ftz_prob 로 실행한 결과
#   ├─ compare_figures/   ← 이 파일이 만드는 그림
#   └─ each_compare.csv   ← 이 파일이 만드는 표
#   하위 폴더 이름은 정해 두지 않는다. <root> 아래 폴더를 모두 읽고(compare_figures 제외),
#   각 폴더의 FTZ 조건(settings.conditions)으로 1차만·2차만을 구분한다.
#
# 먼저 검사하는 것
#   - 폴더마다 FTZ 조건이 하나인지 (예: ftz_exp에는 attn_ftz_exp만). 아니면 멈춘다.
#   - 같은 FTZ 조건의 폴더가 두 개면 멈춘다.
#   - 폴더마다 N 목록이 다르면 공통 N만 비교하고, 빠진 N을 알려 준다.
#   - N마다 폴더 사이의 noftz PPL이 같은지. 같아야 두 차이(FTZ − 끔)를 바로 비교할 수 있다.
#     다르면 경고와 최대 차이를 출력한다 (채점 정답 수, 데이터 해시도 함께 본다).
#
# 만드는 파일
#   each_compare.csv : N마다 한 줄. noftz PPL, 폴더 사이 noftz PPL 최대 차이(noftz_ppl_spread),
#                      조건마다 PPL, 차이, 상대 차이, NLL이 달라진 정답 수, 전체 층 subnormal 비율(e, p)
#   compare_figures/fig_ppl_each.png : ① N별 PPL 선  ② N별 PPL 차이 막대 (조건별 나란히)
#                                      ③ N별 실제로 0이 된 비율 (1차만은 e, 2차만은 p, both는 e·p)
#   compare_figures/fig_layer_each_N<크기>.png : N마다 층별로 0이 된 비율 (조건별 선, e 실선·p 점선)
#
# --both results/attention_ftz : 기존 both(e·p 모두 FTZ) 결과도 세 번째 조건으로 함께 그린다.
#                                 both 폴더의 noftz도 함께 검사한다.
#
# 실행 (for_study 폴더에서):
#   uv run attention_ftz/compare_each.py results/attention_ftz/ftz_each
#   uv run attention_ftz/compare_each.py results/attention_ftz/ftz_each --both results/attention_ftz
# ============================================================================
"""1차만·2차만(필요하면 both도) FTZ 결과를 N별로 비교합니다."""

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

ORDER = (EXP, PROB, FTZ)                 # 표·그림에 놓는 순서: 1차만, 2차만, both
LINE = {"sub_exp": "-", "sub_prob": "--"}   # 층별 그림에서 e는 실선, p는 점선


# 폴더 하나(예: ftz_each/ftz_exp) → {"label": FTZ 조건, "folder": 폴더, "runs": {N: summary}}
#   N 폴더 읽기·검사는 compare_segments.load_runs를 그대로 쓴다.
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


# <root> 아래 폴더 모두(+ --both 폴더) 읽기. 같은 조건이 두 번 있으면 멈춘다.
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


# 모든 폴더에 있는 N만 남긴다. 어느 폴더에 빠진 N이 있으면 알려 준다.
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


# N마다 폴더 사이의 noftz PPL이 같은지 확인 → {N: 최대 − 최소}
#   noftz는 어느 실행이든 같은 계산이라, 다르면 데이터나 환경이 다른 것이다.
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


# N 하나 → each_compare.csv의 한 줄 (noftz는 첫 번째 폴더의 값)
def each_row(groups: list[dict], n: int, spread: float) -> dict:
    first = groups[0]["runs"][n]["results"]["overall"]
    row = {"segment_size": n, "eval_tokens": first["scored"], f"ppl[{NOFTZ}]": first[f"ppl[{NOFTZ}]"],
           "noftz_ppl_spread": spread}
    for g in groups:
        label, table = g["label"], g["runs"][n]["results"]
        o = table["overall"]
        row[f"ppl[{label}]"] = o[f"ppl[{label}]"]
        for key in ("ppl_diff", "ppl_rel_diff", "nll_changed_tokens"):
            row[f"{key}[{label}]"] = val(o, key, label)   # 옛 both 결과도 val()로 읽는다
        for stage, rate in total_rates(table, label).items():
            row[f"{stage}_rate[{label}]"] = rate
    return row


# ----------------------------------------------------------------------------
# fig_ppl_each : 조건별 비교 (3칸)
#   ① N별 PPL: noftz(점선)와 조건마다 한 선
#   ② N별 PPL 차이(FTZ − 끔): 조건마다 나란히 막대, 숫자는 세로로
#   ③ N별 실제로 0이 된 비율: 색 = 조건, 무늬 = 단계(e 민무늬, p 빗금)
# ----------------------------------------------------------------------------
def fig_ppl_each(groups: list[dict], sizes: list[int]):
    x = np.arange(len(sizes))
    ticks = [f"{n:,}" for n in sizes]
    labels = [g["label"] for g in groups]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # ① N별 PPL
    ax = axes[0]
    lines = [(NOFTZ, [groups[0]["runs"][n]["results"]["overall"][f"ppl[{NOFTZ}]"] for n in sizes])]
    lines += [(g["label"], [g["runs"][n]["results"]["overall"][f"ppl[{g['label']}]"] for n in sizes])
              for g in groups]
    for k, (label, y) in enumerate(lines):
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == NOFTZ else "-", marker="o", label=NAME[label])
        for xi, v in zip(x, y):   # noftz 숫자는 위, 조건 숫자는 아래로 한 줄씩
            ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                        xytext=(0, 6 if k == 0 else -12 - 10 * (k - 1)),
                        ha="center", fontsize=7, color=COLOR[label])
    ax.margins(x=0.08, y=0.15)
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    # ② N별 PPL 차이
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
    lo, hi = ax.get_ylim()   # 세로 숫자가 들어갈 여백
    ax.set_ylim(lo - 0.45 * (hi - lo) if lo < 0 else lo, hi + 0.45 * (hi - lo))
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL diff (FTZ − off)")
    ax.set_title("Effect of each FTZ on PPL")
    ax.legend(fontsize=8)

    # ③ N별 실제로 0이 된 비율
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
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)   # 범례가 막대를 가리지 않게 위쪽 여백
    ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Attention FTZ applied separately: {', '.join(TAG[l] for l in labels)}  (vs FTZ off)",
                 fontsize=11)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# fig_layer_each : N 하나에서 층별로 실제로 0이 된 비율
#   색 = 조건, 선 모양 = 단계 (e 실선, p 점선). 범례에 전체 층 비율.
# ----------------------------------------------------------------------------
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

    # 1) 읽기와 검사
    groups = load_groups(args.root, args.both)
    sizes = common_sizes(groups)
    spread = check_baseline(groups, sizes)

    # 2) N마다 한 줄 비교표
    table = pd.DataFrame([each_row(groups, n, spread[n]) for n in sizes])
    table.to_csv(args.root / "each_compare.csv", index=False, encoding="utf-8")

    # 3) 그림: 조건 비교 하나 + N마다 층별 그림 하나
    out = args.root / "compare_figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    jobs = [("fig_ppl_each", lambda: fig_ppl_each(groups, sizes))]
    jobs += [(f"fig_layer_each_N{n}", lambda n=n: fig_layer_each(groups, n)) for n in sizes]
    for name, draw in jobs:
        fig = draw()
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    # 4) 화면 요약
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
