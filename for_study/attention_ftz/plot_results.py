# ============================================================================
# plot_results.py : attention_ftz 결과 폴더 하나(구간 크기 N 하나)의 그림
# ----------------------------------------------------------------------------
# 채점은 다시 하지 않고 eval_attn_ftz.py가 저장한 summary.json만 읽는다.
# 여러 N을 비교하는 그림(fig_ppl_compare, fig_layer_compare)도 이 파일에 있고,
# compare_segments.py가 불러서 그린다.
#
# 실행 (for_study 폴더에서):
#   uv run attention_ftz/plot_results.py                                # 가장 최근 결과 폴더
#   uv run attention_ftz/plot_results.py results/attention_ftz/N2048    # 특정 결과 폴더
#   uv run attention_ftz/plot_results.py --formats png pdf              # PDF도 함께 저장
# 저장: <결과 폴더>/figures/fig_ppl_segments.png, fig_layer_subnormal.png
# 그림 안의 글자는 한글 글꼴이 없는 서버에서도 깨지지 않도록 영어로 적는다.
#
# 그림
#   fig_ppl_segments    (N 하나) : 위 = 구간별 PPL (A, B 두 선), 아래 = 구간별 PPL 차이 (B − A)
#   fig_layer_subnormal (N 하나) : 층(0~27)마다 attention softmax에서 0 < x < 2^-14 인 값의 비율
#                                   e = 1차 FTZ 대상(exp 값), p = 2차 FTZ 대상(확률)
#   fig_ppl_compare     (N 사이) : ① N별 PPL (A, B)  ② N별 PPL 차이  ③ N별 전체 층 subnormal 비율
#   fig_layer_compare   (N 사이) : 층별 subnormal 비율을 N마다 한 선으로 (e, p 두 칸)
#
# subnormal 비율의 분모 = 층 하나의 유효 attention 가중치 수 (헤드 수 × Σ L(L+1)/2, causal로 가려진 자리 제외)
# 비율은 조건 B(attn_ftz)의 값을 그린다. B에서 이 값들이 실제로 0이 되었다.
# ============================================================================
"""attention_ftz 결과를 그림으로 그립니다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없는 서버에서도 파일로 저장
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent              # attention_ftz 폴더
RESULTS = ROOT.parent / "results" / "attention_ftz"   # 결과 기본 위치
NOFTZ, FTZ = "attn_noftz", "attn_ftz"                 # ftz_attention.py와 같은 조건 이름
LABELS = (NOFTZ, FTZ)
COLOR = {NOFTZ: "#3a3a3a", FTZ: "#e4002b"}            # 검정 = FTZ 끔, 빨강 = FTZ 켬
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


# 결과 폴더 찾기: 지정하지 않으면 results/attention_ftz/ 아래에서 summary.json이 가장 최근인 폴더
def find_run(path: Path | None) -> Path:
    if path is not None:
        if not (path / "summary.json").exists():
            raise SystemExit(f"{path}에 summary.json이 없습니다. 결과 폴더가 맞는지 확인하세요.")
        return path
    runs = [p.parent for p in RESULTS.rglob("summary.json")]
    if not runs:
        raise SystemExit(f"{RESULTS} 안에 결과 폴더가 없습니다. 먼저 eval_attn_ftz.py를 실행하세요.")
    return max(runs, key=lambda p: (p / "summary.json").stat().st_mtime)


# attention_ftz 실험의 결과인지 확인 (logit_ftz 결과 폴더를 잘못 넘긴 경우를 막는다)
def is_attn_format(summary: dict) -> bool:
    return summary.get("settings", {}).get("experiment") == "attention_ftz"


# 조건 하나의 층별 subnormal 정보 → (층 번호 목록, {"sub_exp": 비율 목록, "sub_prob": 비율 목록})
def layer_rates(table: dict, label: str = FTZ):
    layers = table["attention_subnormal"].get(label, {})
    idx = sorted(layers, key=int)
    return [int(i) for i in idx], {k: [layers[i][f"{k}_rate"] for i in idx] for k in STAGE}


# 조건 하나의 전체 층 합계 비율 → {"sub_exp": 비율, "sub_prob": 비율}
def total_rates(table: dict, label: str = FTZ) -> dict:
    layers = table["attention_subnormal"].get(label, {}).values()
    valid = sum(c["valid_weights"] for c in layers)
    return {k: (sum(c[k] for c in layers) / valid if valid else float("nan")) for k in STAGE}


# ----------------------------------------------------------------------------
# fig_ppl_segments : N 하나의 구간별 PPL
#   위: 구간 번호마다 A, B의 PPL (범례에 N 전체 PPL)
#   아래: 구간마다 B − A. 0보다 크면 FTZ 때문에 PPL이 올라간(나빠진) 구간.
# ----------------------------------------------------------------------------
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
    bottom.xaxis.set_major_locator(MaxNLocator(integer=True))  # 구간 번호는 정수만
    bottom.set_xlabel("segment index")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# fig_layer_subnormal : N 하나의 층별 subnormal 비율 (조건 B)
#   e: 1차 FTZ로 0이 된 exp 값의 비율, p: 2차 FTZ로 0이 된 확률의 비율
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# fig_ppl_compare : 여러 N의 비교 (compare_segments.py가 부른다)
#   summaries: N별 summary.json 내용 목록 (N 오름차순)
#   ① N별 PPL (A, B). N이 커지면 문맥이 길어져 PPL이 낮아지는지 본다.
#   ② N별 PPL 차이 B − A (막대 위에 차이와 상대 차이). FTZ의 영향이 N에 따라 커지는지 본다.
#   ③ N별 전체 층 subnormal 비율 (e, p). 키가 많아질수록 아주 작은 가중치가 늘어나는지 본다.
# ----------------------------------------------------------------------------
def fig_ppl_compare(summaries: list[dict]):
    tables = [s["results"] for s in summaries]
    ns = [t["segment_size"] for t in tables]
    x = np.arange(len(ns))
    ticks = [f"{n:,}" for n in ns]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    w = 0.38   # ③에서 두 막대를 나란히 놓을 때의 폭

    # ① N별 PPL
    ax = axes[0]
    for k, label in enumerate(LABELS):
        y = [t["overall"][f"ppl[{label}]"] for t in tables]
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == NOFTZ else "-", marker="o",
                label=NAME[label])
        for xi, v in zip(x, y):   # 숫자는 FTZ 끔 위쪽, FTZ 켬 아래쪽에 적어 겹치지 않게
            ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points", xytext=(0, 6 if k == 0 else -12),
                        ha="center", fontsize=8, color=COLOR[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    # ② N별 PPL 차이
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

    # ③ N별 전체 층 subnormal 비율 (조건 B)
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


# ----------------------------------------------------------------------------
# fig_layer_compare : 층별 subnormal 비율을 N마다 한 선으로 (왼쪽 e, 오른쪽 p)
#   어느 층에서 FTZ가 많이 일어나는지, 그 모양이 N에 따라 어떻게 바뀌는지 본다.
# ----------------------------------------------------------------------------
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
