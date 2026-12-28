# ============================================================================
# plot_p0.py : attention_ftz_P0 결과 폴더 하나(구간 크기 N 하나)의 그림
# ----------------------------------------------------------------------------
# 채점은 다시 하지 않고 eval_attn_p0.py가 저장한 summary.json, x_pmf.npz만 읽는다
# (p0_tokens_*.npy는 크기가 커서 그림에 쓰지 않는다).
#
# 실행 (프로젝트 폴더에서):
#   uv run attention_ftz/attention_ftz_P0/plot_p0.py results/attention_ftz_P0/N2048
#   uv run attention_ftz/attention_ftz_P0/plot_p0.py results/attention_ftz_P0/N2048 --formats png pdf
# 저장: <결과 폴더>/figures/
#   fig_ppl_segments : 위 = 구간별 PPL (조건마다 한 선), 아래 = 구간별 PPL 차이 (조건 − noftz)
#   fig_p0_layer     : 층별 P0 평균(±표준편차)과 최댓값, 층별 P(0 < X < 2^-14)
#   fig_p0_hist      : P0 분포 (모든 층 합친 조건별 분포 + noftz 층×P0 히트맵)
#   fig_p0_position  : query 위치별 P0 평균 (모든 층 평균)
#   fig_x_dist       : X 분포 (FP16 지수 구간별 확률, 2^-14 경계) + 층별 E[X | 0 < X < 2^-14]
# 그림 안의 글자는 한글 글꼴이 없는 서버에서도 깨지지 않도록 영어로 적는다.
# ============================================================================
"""attention_ftz_P0 결과를 그림으로 그립니다."""

# [공부용 설명] 그림 읽는 법
#   fig_p0_layer    : 어느 층에서 P0가 큰지. 왼쪽 평균, 가운데 최악의 줄, 오른쪽 subnormal X 비율
#   fig_p0_hist     : P0가 어떤 크기로 퍼져 있는지 (로그 축). 오른쪽 히트맵은 층마다 분포
#   fig_p0_position : 문맥 위치(키 개수)가 늘수록 P0가 커지는지 → N을 키울수록 PPL 차이가 커지는 이유 확인
#   fig_x_dist      : X의 분포를 FP16 지수 구간으로 묶어 표시. 분홍 영역 = 2차 FTZ로 지워지는 X
#   for_study 폴더에서: uv run attention_ftz/attention_ftz_P0/plot_p0.py results/attention_ftz_P0/N2048
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없는 서버에서도 파일로 저장
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

NOFTZ, PROB, PROB_RN = "attn_noftz", "attn_ftz_prob", "attn_ftz_prob_rn"
COLOR = {NOFTZ: "#3a3a3a", PROB: "#b45309", PROB_RN: "#2563eb"}
NAME = {NOFTZ: "FTZ off", PROB: "2nd FTZ (p)", PROB_RN: "2nd FTZ + renorm 1/(1-P0)"}
SUB_LIMIT = 2.0 ** -14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="결과 폴더 (예: results/attention_ftz_P0/N2048)")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def load(run: Path):
    path = run / "summary.json"
    if not path.exists():
        raise SystemExit(f"{run}에 summary.json이 없습니다. 결과 폴더가 맞는지 확인하세요.")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("settings", {}).get("experiment") != "attention_ftz_p0":
        raise SystemExit(f"{run}는 attention_ftz_P0 결과가 아닙니다 (settings.experiment 확인).")
    pmf = np.load(run / "x_pmf.npz")
    return summary, pmf


def layer_values(summary: dict, label: str, key: str):
    layers = summary["results"]["attention_subnormal"][label]
    idx = sorted(layers, key=int)
    return np.array([int(i) for i in idx]), [layers[i][key] for i in idx]


# ----------------------------------------------------------------------------
def fig_ppl_segments(summary: dict):
    table, labels = summary["results"], summary["settings"]["conditions"]
    segs = table["segments"]
    x = np.array([s["segment"] for s in segs])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 6.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for label in labels:
        total = table["overall"][f"ppl[{label}]"]
        top.plot(x, [s[f"ppl[{label}]"] for s in segs], color=COLOR[label], lw=1.2,
                 ls="--" if label == NOFTZ else "-", label=f"{NAME[label]} (all: {total:.4f})")
    top.set_ylabel("perplexity")
    top.legend(fontsize=8)
    top.set_title(f"N={table['segment_size']:,}: perplexity per segment")
    ftz = labels[1:]
    width = 0.8 / len(ftz)
    for k, label in enumerate(ftz):
        off = (k - (len(ftz) - 1) / 2) * width
        bottom.bar(x + off, [s[f"ppl_diff[{label}]"] for s in segs], width=width, color=COLOR[label],
                   label=NAME[label])
    bottom.axhline(0, color="black", lw=0.6)
    bottom.set_ylabel("PPL - FTZ off")
    bottom.set_xlabel("segment")
    bottom.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_p0_layer(summary: dict):
    labels = summary["settings"]["conditions"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.6))
    for label in labels:
        x, mean = layer_values(summary, label, "p0_mean")
        _, std = layer_values(summary, label, "p0_std")
        _, mx = layer_values(summary, label, "p0_max")
        _, rate = layer_values(summary, label, "sub_prob_rate")
        mean, std = np.array(mean), np.array(std)
        a.plot(x, mean, color=COLOR[label], marker="o", ms=3, label=NAME[label])
        a.fill_between(x, np.maximum(mean - std, 1e-12), mean + std, color=COLOR[label], alpha=0.12)
        b.plot(x, mx, color=COLOR[label], marker="o", ms=3, label=NAME[label])
        c.plot(x, np.array(rate) * 100, color=COLOR[label], marker="o", ms=3, label=NAME[label])
    a.set_yscale("log")
    a.set_title("mean P0 per layer (band = ±1 std)")
    b.set_yscale("log")
    b.set_title("max P0 per layer")
    c.set_title("P(0 < X < 2^-14) per layer (%)")
    for ax in (a, b, c):
        ax.set_xlabel("layer")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=8)
    a.set_ylabel("P0 = probability lost by 2nd FTZ (per row)")
    fig.suptitle(f"N={summary['results']['segment_size']:,}: P0 and subnormal X by layer")
    fig.tight_layout()
    return fig


def fig_p0_hist(summary: dict):
    s = summary["settings"]
    labels = s["conditions"]
    layers_all = summary["results"]["attention_subnormal"]
    lo, hi = -8.0, 0.0
    first = next(iter(layers_all[labels[0]].values()))
    bins = len(first["p0_hist"])
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    for label in labels:
        layers = layers_all[label].values()
        hist = np.sum([c["p0_hist"] for c in layers], axis=0)
        rows = sum(c["p0_rows"] for c in layers)
        zero = sum(c["p0_zero"] for c in layers)
        a.step(centers, hist / rows, where="mid", color=COLOR[label],
               label=f"{NAME[label]} (P0=0 rows: {zero / rows:.1%})")
    a.set_yscale("log")
    a.set_xlabel("log10(P0)")
    a.set_ylabel("share of rows (all layers)")
    a.set_title("P0 distribution (rows with P0 = 0 not shown)")
    a.legend(fontsize=8)
    # noftz 층 × log10(P0) 히트맵 (층마다 줄 수로 나눔)
    idx = sorted(layers_all[NOFTZ], key=int)
    mat = np.array([np.array(layers_all[NOFTZ][i]["p0_hist"]) / layers_all[NOFTZ][i]["p0_rows"] for i in idx])
    im = b.imshow(np.log10(np.maximum(mat, 1e-9)), aspect="auto", origin="lower",
                  extent=[lo, hi, -0.5, len(idx) - 0.5], cmap="magma", vmin=-7)
    b.set_xlabel("log10(P0)")
    b.set_ylabel("layer")
    b.set_title(f"{NAME[NOFTZ]}: share of rows per layer (log10)")
    fig.colorbar(im, ax=b)
    fig.suptitle(f"N={summary['results']['segment_size']:,}: distribution of P0 per (head, query) row")
    fig.tight_layout()
    return fig


def fig_p0_position(summary: dict):
    labels = summary["settings"]["conditions"]
    layers_all = summary["results"]["attention_subnormal"]
    bucket = 1024
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for label in labels:
        layers = list(layers_all[label].values())
        psum = np.sum([c["p0_pos_sum"] for c in layers], axis=0)
        pcnt = np.sum([c["p0_pos_cnt"] for c in layers], axis=0)
        keep = pcnt > 0
        x = (np.arange(len(psum))[keep] + 0.5) * bucket
        ax.plot(x, psum[keep] / pcnt[keep], color=COLOR[label], marker="o", ms=3, label=NAME[label])
    ax.set_yscale("log")
    ax.set_xlabel(f"query position in segment (bins of {bucket})")
    ax.set_ylabel("mean P0 (all layers, heads)")
    ax.set_title(f"N={summary['results']['segment_size']:,}: mean P0 vs context position")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_x_dist(summary: dict, pmf):
    labels = summary["settings"]["conditions"]
    values = pmf["values"].astype(np.float64)
    # [공부용] frexp: x = m·2^e (0.5 ≤ m < 1) 로 나눔 → x가 [2^(e−1), 2^e) 구간에 있으므로 구간 번호 = e−1
    _, exp = np.frexp(values)                  # values = m·2^exp, m∈[0.5,1) → floor(log2) = exp-1
    binade = np.where(values > 0, np.clip(exp - 1, -24, -1), -25)   # -25 = 값 0, 1.0은 -1 구간에 포함
    ks = np.arange(-25, 0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    width = 0.8 / len(labels)
    for j, label in enumerate(labels):
        cnt = pmf[label].sum(axis=0).astype(np.float64)     # 모든 층 합
        prob = np.array([cnt[binade == k].sum() for k in ks]) / cnt.sum()
        t = summary["results"]["layer_stats_total"][label]
        a.bar(ks + (j - (len(labels) - 1) / 2) * width, prob, width=width, color=COLOR[label],
              label=f"{NAME[label]}: E[X]={t['x_mean']:.2e}, E[X|sub]={t['x_sub_mean']:.2e}")
    a.axvspan(-24.5, -14.5, color="#ff2e7e", alpha=0.08)
    a.axvline(-14.5, color="#ff2e7e", ls="--", lw=1)
    a.text(-19.5, 0.98, "flushed by 2nd FTZ", ha="center", va="top",
           transform=a.get_xaxis_transform(), color="#ff2e7e", fontsize=9)
    a.set_yscale("log")
    a.set_xticks([-25, -24, -20, -14, -10, -5, -1])
    a.set_xticklabels(["0", "2^-24", "2^-20", "2^-14", "2^-10", "2^-5", "2^-1"])
    a.set_xlabel("X (FP16 binade [2^k, 2^(k+1)))")
    a.set_ylabel("probability (all layers)")
    a.set_title("distribution of X (attention probability before 2nd FTZ)")
    a.legend(fontsize=8)
    for label in labels:
        x, sub_mean = layer_values(summary, label, "x_sub_mean")
        b.plot(x, sub_mean, color=COLOR[label], marker="o", ms=3, label=NAME[label])
    b.axhline(SUB_LIMIT, color="#ff2e7e", ls="--", lw=1, label="2^-14")
    b.set_yscale("log")
    b.set_xlabel("layer")
    b.xaxis.set_major_locator(MaxNLocator(integer=True))
    b.set_ylabel("E[X | 0 < X < 2^-14]")
    b.set_title("mean of flushed X per layer")
    b.legend(fontsize=8)
    fig.suptitle(f"N={summary['results']['segment_size']:,}: X distribution")
    fig.tight_layout()
    return fig


def main() -> None:
    args = parse_args()
    summary, pmf = load(args.run)
    out = args.run / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    jobs = [("fig_ppl_segments", lambda: fig_ppl_segments(summary)),
            ("fig_p0_layer", lambda: fig_p0_layer(summary)),
            ("fig_p0_hist", lambda: fig_p0_hist(summary)),
            ("fig_p0_position", lambda: fig_p0_position(summary)),
            ("fig_x_dist", lambda: fig_x_dist(summary, pmf))]
    for name, draw in jobs:
        fig = draw()
        for fmt_name in args.formats:
            fig.savefig(out / f"{name}.{fmt_name}", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
    print(f"그림 저장: {out}  ({', '.join(name for name, _ in jobs)})")


if __name__ == "__main__":
    main()
