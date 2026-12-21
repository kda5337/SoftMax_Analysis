# 역할: eval_ftz_perplexity.py가 만든 결과 폴더 하나(구간 크기 N 하나)를 읽어 논문용 그림을 만듭니다.
#       채점은 다시 하지 않고, 저장된 파일만 읽습니다.
#       여러 N을 한 그림에서 비교하는 것은 compare_segments.py가 합니다.
# 실행: uv run plot_results.py                                  # 가장 최근 결과 폴더
#       uv run plot_results.py results/20261222_013000/N2048    # 특정 결과 폴더
#       uv run plot_results.py --formats png pdf                # PDF도 함께 저장
# 저장: <결과 폴더>/figures/ 에 그림 파일과 그림 설명(index.md)
# 그림 안의 글자는 한글 글꼴이 없는 서버에서도 깨지지 않도록 영어로 적습니다.
"""채점 결과를 그림으로 그립니다."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없는 서버에서도 파일로 저장
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE, FTZ = "no_ftz", "exp_post_ftz"
LN2 = math.log(2)
C_BASE, C_FTZ, C_S2, C_GRAY = "#3a3a3a", "#e4002b", "#ff8c42", "#b5b5b5"
LABEL = {BASE: "FTZ off", FTZ: "FTZ on e_i and p_i"}

CAPTIONS = {
    "fig01_ppl_by_scale": "전체 토큰을 크기 N 구간으로 잘라(마지막 남는 구간 포함) 구간마다 독립 문서로 채점한 구간별 PPL. 왼쪽: 두 조건의 구간 PPL 분포(상자그림, 무한대 구간은 제외하고 위에 개수 표시, 점선은 그 N의 모든 정답으로 계산한 PPL). 가운데: 정답 확률이 0이 되어 PPL이 무한대인 구간 수 / 전체 구간 수. 오른쪽: 두 조건 모두 유한한 정답만으로 계산한 구간 PPL의 같은 구간 차이(FTZ 켬 − 끔).",
    "fig02_exp_histogram": "1차 FTZ 전 지수값 e_i = R(exp(z_i − m))의 크기 분포(모든 정답 위치의 모든 후보). 빨간 막대가 2^-14 미만, 즉 1차 FTZ로 지워지는 구간. 회색은 반올림만으로 이미 0인 후보.",
    "fig03_counts_per_token": "예측 한 번(정답 하나)당 후보 수 분포: FTZ 전부터 0, 1차 FTZ로 지운 수, 나누기 반올림으로 0, 2차 FTZ로 지운 수.",
    "fig04_removed_mass": "예측 한 번당 지워진 양의 분포: 최종적으로 잃어버린 확률(FTZ 끔 분포 기준), 2차 FTZ로 지운 확률 합, 1차 FTZ로 지운 지수값 합.",
    "fig05_target_flushed_stage": "정답이 0이 된 단계별 개수(0 = 지워지지 않음, 1 = 1차, 2 = 2차 또는 나누기 반올림)와 합 넘침 개수.",
    "fig06_target_gap": "정답의 원점수와 1위 원점수의 차이(z − m) 분포. 점선은 1차 FTZ 경계(−14 ln2 × T)와 반올림만으로 0이 되는 경계(−25 ln2 × T).",
    "fig07_entropy_vs_flushed": "FTZ 끔 분포의 엔트로피(확률이 퍼진 정도)와 지워진 후보 수·잃어버린 확률의 관계. 빨간 점은 정답이 0이 된 위치.",
    "fig08_target_rank": "모델 원점수 기준 정답 순위의 분포. 빨간색은 정답이 0이 된 위치.",
    "fig09_nll_change": "정답별 NLL 비교. 왼쪽: FTZ 끔 vs 두 번 FTZ(두 조건 모두 유한한 정답). 오른쪽: NLL 변화량 분포.",
    "fig10_along_text": "글의 위치에 따른 변화. 위: 지워진 후보 수(이동 평균). 아래: 잃어버린 확률(이동 평균). 빨간 눈금은 정답이 0이 된 위치.",
    "fig11_windows": "창별 소요 시간과 채점한 정답 수.",
    "fig12_nucleus": "top-p 후보 수 분포와 정답이 후보 안에 들어간 비율(FTZ 끔 vs 두 번 FTZ). --nucleus-top-p로 실행했을 때만 생성.",
    "fig13_per_token_histogram": "정답별 e_i 크기 분포(가로: 정답 위치, 세로: 2의 거듭제곱 구간, 색: 후보 수의 로그). --per-token-histogram으로 실행했을 때만 생성.",
    "fig14_cases": "정답이 0이 된 대표 사례의 FTZ 끔 상위 후보 확률과 정답 확률. --dump-cases로 실행했을 때만 생성.",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=None,
                        help="결과 폴더 (기본: results/ 안에서 가장 최근 폴더)")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--max-cases", type=int, default=6, help="사례 그림에 넣을 최대 사례 수")
    return parser.parse_args()


def find_run(path: Path | None) -> Path:
    if path is not None:
        if not (path / "summary.json").exists():
            raise SystemExit(f"{path}에 summary.json이 없습니다. 결과 폴더가 맞는지 확인하세요.")
        return path
    # results/<실행시각>/ 과 run_segments.sh가 만든 results/<stamp>/N<크기>/ 를 모두 찾는다
    runs = [p.parent for p in (ROOT / "results").rglob("summary.json")]
    if not runs:
        raise SystemExit("results/ 안에 결과 폴더가 없습니다. 먼저 eval_ftz_perplexity.py를 실행하세요.")
    return max(runs, key=lambda p: (p / "summary.json").stat().st_mtime)


def load_tokens(run: Path) -> pd.DataFrame:
    if (run / "tokens.parquet").exists():
        return pd.read_parquet(run / "tokens.parquet")
    if (run / "tokens.csv").exists():
        return pd.read_csv(run / "tokens.csv")
    raise SystemExit(f"{run}에 tokens.parquet 또는 tokens.csv가 없습니다.")


def log_bins(values, n=60):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return None
    lo, hi = v.min(), v.max()
    if hi <= lo:
        hi = lo * 10
    return np.logspace(np.log10(lo), np.log10(hi), n)


def plain(text) -> str:
    """토큰 글자를 그림 제목에 안전하게 넣기 ($는 수식 기호로 해석되므로 이스케이프)."""
    return repr(str(text))[1:-1].replace("$", r"\$")


def fig_ppl(groups, overalls):
    """구간 PPL 그림 (fig01). plot_results.py(N 하나)와 compare_segments.py(N 여러 개)가 함께 쓴다.

    groups   : N별 {"segment_size", "segments", "aggregate"} 목록 (summary.json의 results.by_size)
    overalls : 같은 순서의 N별 전체 결과 (summary.json의 results.overall)
    """
    ns = [g["segment_size"] for g in groups]
    x = np.arange(len(ns))
    w = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # 구간 결과에서 key 값만 모은다. None(= PPL 무한대)인 구간은 그릴 수 없으므로 뺀다.
    def values(g, key):
        return [s[key] for s in g["segments"] if s[key] is not None]

    # N마다 FTZ 끔(왼쪽)/켬(오른쪽) 상자그림을 나란히 그린다.
    # 상자 = 구간 PPL의 사분위 범위, 가운데 선 = 중앙값, 점 = 튀는 구간
    def boxes(ax, key_of, colors):
        for k, (label, color) in enumerate(colors):
            data = [values(g, key_of(label)) for g in groups]
            pos = x + (k - 0.5) * w if len(colors) > 1 else x
            keep = [i for i, d in enumerate(data) if d]
            if keep:
                ax.boxplot([data[i] for i in keep], positions=[pos[i] for i in keep], widths=w * 0.85,
                           patch_artist=True, showfliers=True,
                           boxprops={"facecolor": "none", "edgecolor": color},
                           medianprops={"color": color}, whiskerprops={"color": color},
                           capprops={"color": color}, flierprops={"markeredgecolor": color, "markersize": 3})

    # 왼쪽: 구간 PPL 분포. 점선 = 그 N의 모든 정답으로 계산한 PPL
    #       (구간 PPL의 평균과는 다른 값. exp를 언제 씌우느냐가 다르기 때문)
    ax = axes[0]
    boxes(ax, lambda l: f"ppl[{l}]", ((BASE, C_BASE), (FTZ, C_FTZ)))
    for k, (label, color) in enumerate(((BASE, C_BASE), (FTZ, C_FTZ))):
        for i, overall in enumerate(overalls):
            v = overall[f"ppl[{label}]"]
            if v is not None:
                xi = x[i] + (k - 0.5) * w
                ax.hlines(v, xi - w * 0.45, xi + w * 0.45, colors=color, linestyles=":", lw=1.5)
    for i, g in enumerate(groups):
        none = g["aggregate"][f"ppl_none_segments[{FTZ}]"]
        if none:   # 상자에서 빠진 무한대 구간 수를 위에 적는다
            ax.annotate(f"inf {none}", (x[i] + 0.5 * w, 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="bottom", color=C_FTZ, fontsize=8)
    ax.set_xticks(x, [f"{n:,}" for n in ns])
    ax.set_xlabel("segment size N")
    ax.set_ylabel("segment perplexity (lower is better)")
    ax.set_title("Segment PPL by size (dotted: PPL over all targets of that N)")
    ax.legend(handles=[Patch(color=C_BASE, label=LABEL[BASE]), Patch(color=C_FTZ, label=LABEL[FTZ])],
              loc="upper right", fontsize=8)

    # 가운데: FTZ PPL이 무한대인 구간 수 / 전체 구간 수, 괄호는 정답이 0이 된 정답 수
    ax = axes[1]
    inf = [g["aggregate"][f"ppl_none_segments[{FTZ}]"] for g in groups]
    total = [g["aggregate"]["segments"] for g in groups]
    ax.bar(x, total, color="none", edgecolor=C_GRAY, label="all segments")
    ax.bar(x, inf, color=C_FTZ, label="segments with inf PPL")
    flushed = [o[f"infinite_nll_tokens[{FTZ}]"] for o in overalls]
    for i, (v, t, f) in enumerate(zip(inf, total, flushed)):
        ax.text(i, t, f"{v}/{t}\n({f:,} targets)", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"{n:,}" for n in ns])
    ax.set_xlabel("segment size N")
    ax.set_ylabel("segments")
    ax.set_title("Segments with a target flushed to zero (inf PPL)")
    ax.legend(loc="upper right", fontsize=8)

    # 오른쪽: 같은 구간끼리 짝지은 PPL 차이(FTZ 켬 - 끔). 유한한 정답만으로 계산한 ppl_finite 사용.
    #         0보다 위면 FTZ 때문에 PPL이 나빠진 구간이다.
    ax = axes[2]
    data = [[s[f"ppl_finite[{FTZ}]"] - s[f"ppl_finite[{BASE}]"] for s in g["segments"]
             if s[f"ppl_finite[{FTZ}]"] is not None and s[f"ppl_finite[{BASE}]"] is not None]
            for g in groups]
    keep = [i for i, d in enumerate(data) if d]
    if keep:
        ax.boxplot([data[i] for i in keep], positions=[x[i] for i in keep], widths=w,
                   boxprops={"color": C_FTZ}, medianprops={"color": C_FTZ},
                   flierprops={"markeredgecolor": C_FTZ, "markersize": 3})
    ax.axhline(0, color=C_GRAY, lw=1)
    ax.set_xticks(x, [f"{n:,}" for n in ns])
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL(FTZ on) − PPL(FTZ off)")
    ax.set_title("Paired change per segment, finite targets only")
    fig.tight_layout()
    return fig


def fig_exp_hist(hist):
    d = hist["dtypes"]["float16"]
    counts = np.asarray(d["counts"], dtype=float)
    fsb = d["first_subnormal_bin"]
    b = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.bar(b, counts, color=[C_FTZ if i >= fsb else C_BASE for i in b], width=0.85)
    zero_x = len(counts) + 1
    ax.bar(zero_x, d["zero_count"], color=C_GRAY, width=0.85)
    ax.set_yscale("log")
    ticks = list(range(0, len(counts), 2)) + [zero_x]
    ax.set_xticks(ticks, [f"$2^{{-{i}}}$" for i in range(0, len(counts), 2)] + ["0"])
    ax.axvline(fsb - 0.5, ls="--", color=C_FTZ)
    ax.text(fsb - 0.4, ax.get_ylim()[1], " $2^{-14}$: stage-1 FTZ removes bins to the right",
            color=C_FTZ, va="top", fontsize=9)
    ax.set_xlabel("bin lower edge of e_i  (bin b: $2^{-b} \\leq e < 2^{-(b-1)}$, bin 0: e = 1)")
    ax.set_ylabel("number of candidates (log)")
    ax.set_title(f"e_i = R(exp(z_i - m)) before stage-1 FTZ  "
                 f"({d['total_candidates']:,} candidates, T = {hist['temperature']})")
    fig.tight_layout()
    return fig


def fig_counts(tok):
    items = [("zeros_before_ftz", "already 0 before FTZ (rounding)", C_GRAY),
             ("stage1_flushed_count", "stage-1 FTZ on e_i", C_FTZ),
             ("zeros_after_division", "0 after division (rounding)", C_GRAY),
             ("stage2_flushed_count", "stage-2 FTZ on p_i", C_S2)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    for ax, (col, title, color) in zip(axes.flat, items):
        v = tok[col].to_numpy()
        ax.hist(v, bins=60, color=color, log=True)
        ax.set_title(f"{title}\nmean {v.mean():,.1f} / max {v.max():,} per token", fontsize=10)
        ax.set_xlabel("candidates per prediction")
        ax.set_ylabel("predictions (log)")
    fig.tight_layout()
    return fig


def fig_mass(tok):
    items = [("removed_mass_total", "total probability lost (FTZ-off distribution)", C_FTZ),
             ("stage2_removed_mass", "probability removed by stage-2 FTZ", C_S2),
             ("stage1_removed_exp_sum", "sum of e_i removed by stage-1 FTZ", C_FTZ)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, (col, title, color) in zip(axes, items):
        v = tok[col].to_numpy(dtype=float)
        bins = log_bins(v)
        zeros = int((v == 0).sum())
        if bins is not None:
            ax.hist(v[v > 0], bins=bins, color=color)
            ax.set_xscale("log")
        ax.set_title(f"{title}\nmean {v.mean():.3e} / max {v.max():.3e} ({zeros:,} predictions = 0)",
                     fontsize=10)
        ax.set_xlabel("value per prediction (log)")
        ax.set_ylabel("predictions")
    fig.tight_layout()
    return fig


def fig_stage(tok):
    stage = tok["target_flushed_stage"].to_numpy()
    counts = [int((stage == s).sum()) for s in (0, 1, 2)]
    overflow = int(tok["sum_overflow"].astype(bool).sum())
    labels = ["not flushed", "stage 1 (e_i)", "stage 2 (p_i)", "sum overflow"]
    values = counts + [overflow]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(labels, values, color=[C_BASE, C_FTZ, C_S2, C_GRAY])
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, max(v, 1), f"{v:,}", ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(values + [1]) * 3)
    ax.set_ylabel("targets (log)")
    ax.set_title(f"Where the target probability became 0  ({len(stage):,} targets)")
    fig.tight_layout()
    return fig


def fig_gap(tok, T):
    gap = tok["target_z_minus_m"].to_numpy()
    stage = tok["target_flushed_stage"].to_numpy()
    bins = np.linspace(min(gap.min(), -25 * LN2 * T - 1), 0, 80)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.hist([gap[stage == 0], gap[stage == 1], gap[stage == 2]], bins=bins, stacked=True, log=True,
            color=[C_BASE, C_FTZ, C_S2], label=["not flushed", "flushed at stage 1", "flushed at stage 2"])
    for value, text in ((-14 * LN2 * T, "stage-1 FTZ boundary"), (-25 * LN2 * T, "rounds to 0")):
        ax.axvline(value, ls="--", color=C_FTZ if "FTZ" in text else C_GRAY)
        ax.text(value, ax.get_ylim()[1], f" {text}\n {value:.2f}", va="top", fontsize=9)
    ax.set_xlabel("target logit gap to the top candidate  z_target - m")
    ax.set_ylabel("targets (log)")
    ax.set_title(f"How far below the top candidate the target was  (T = {T})")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_entropy(tok):
    h = tok["entropy_no_ftz"].to_numpy()
    flushed = tok["target_flushed"].astype(bool).to_numpy()
    items = [("stage1_flushed_count", "stage-1 flushed count", False),
             ("stage2_flushed_count", "stage-2 flushed count", False),
             ("removed_mass_total", "total probability lost", True)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (col, title, logy) in zip(axes, items):
        v = tok[col].to_numpy(dtype=float)
        ax.scatter(h[~flushed], v[~flushed], s=3, alpha=0.3, color=C_BASE, label="target kept")
        ax.scatter(h[flushed], v[flushed], s=12, color=C_FTZ, label="target flushed")
        if logy and (v > 0).any():
            ax.set_yscale("log")
        ax.set_xlabel("entropy of FTZ-off distribution (nats)")
        ax.set_ylabel(title)
        ax.set_title(f"entropy vs {title}", fontsize=10)
    axes[0].legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    return fig


def fig_rank(tok):
    rank = tok["rank_target"].to_numpy(dtype=float)
    flushed = tok["target_flushed"].astype(bool).to_numpy()
    bins = log_bins(rank, 60)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.hist([rank[~flushed], rank[flushed]], bins=bins, stacked=True, log=True,
            color=[C_BASE, C_FTZ], label=["target kept", "target flushed"])
    ax.set_xscale("log")
    ax.set_xlabel("rank of the target by logit (1 = top)")
    ax.set_ylabel("targets (log)")
    ax.set_title(f"Target rank  (rank 1: {(rank == 1).mean():.1%} of targets)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def fig_nll(tok):
    nb, nf = tok[f"nll_{BASE}"].to_numpy(), tok[f"nll_{FTZ}"].to_numpy()
    ok = np.isfinite(nb) & np.isfinite(nf)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.scatter(nb[ok], nf[ok], s=3, alpha=0.3, color=C_BASE)
    lim = max(nb[ok].max(), nf[ok].max()) if ok.any() else 1
    ax.plot([0, lim], [0, lim], color=C_FTZ, lw=1)
    ax.set_xlabel(f"NLL {LABEL[BASE]}")
    ax.set_ylabel(f"NLL {LABEL[FTZ]}")
    ax.set_title(f"Per-target NLL  ({(~ok).sum():,} targets with NLL = inf not shown)", fontsize=10)
    ax = axes[1]
    diff = (nf - nb)[ok]
    ax.hist(diff, bins=80, color=C_FTZ, log=True)
    ax.set_xlabel("NLL change (FTZ on - FTZ off)")
    ax.set_ylabel("targets (log)")
    ax.set_title(f"NLL change for finite targets  (max |change| {np.abs(diff).max() if diff.size else 0:.3e})",
                 fontsize=10)
    fig.tight_layout()
    return fig


def fig_along(tok):
    tok = tok.sort_values("position")
    pos = tok["position"].to_numpy()
    flushed_count = (tok["stage1_flushed_count"] + tok["stage2_flushed_count"]).rolling(256, min_periods=1).mean()
    mass = tok["removed_mass_total"].rolling(256, min_periods=1).mean()
    hits = pos[tok["target_flushed"].astype(bool).to_numpy()]
    fig, axes = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
    axes[0].plot(pos, flushed_count, color=C_FTZ, lw=1)
    axes[0].set_ylabel("flushed candidates\n(moving avg, 256)")
    axes[1].plot(pos, mass, color=C_S2, lw=1)
    axes[1].set_ylabel("probability lost\n(moving avg, 256)")
    for ax in axes:
        ax.vlines(hits, 0, 1, transform=ax.get_xaxis_transform(), color=C_FTZ, alpha=0.25, lw=0.6)
    axes[1].set_xlabel("target position in the text")
    axes[0].set_title(f"Along the text  (red ticks: {len(hits):,} targets flushed to 0)")
    fig.tight_layout()
    return fig


def fig_windows(run: Path):
    path = run / "windows.csv"
    if not path.exists():
        return None
    w = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(w["window"], w["seconds"], color=C_BASE)
    ax.set_xlabel("window")
    ax.set_ylabel("seconds")
    ax2 = ax.twinx()
    ax2.plot(w["window"], w["scored"], color=C_FTZ, marker="o", ms=3, lw=1)
    ax2.set_ylabel("targets scored", color=C_FTZ)
    ax.set_title(f"Time per window  (total {w['seconds'].sum():,.0f} s, {len(w)} windows)")
    fig.tight_layout()
    return fig


def fig_nucleus(tok, summary):
    cols = [f"nucleus_size_{BASE}", f"nucleus_size_{FTZ}"]
    if not all(c in tok for c in cols):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    ax = axes[0]
    allv = np.concatenate([tok[c].to_numpy(dtype=float) for c in cols])
    bins = log_bins(allv, 50)
    for c, color, label in ((cols[0], C_BASE, BASE), (cols[1], C_FTZ, FTZ)):
        v = tok[c].to_numpy(dtype=float)
        ax.hist(v[v > 0], bins=bins, histtype="step", lw=1.6, color=color, label=LABEL[label])
    ax.set_xscale("log")
    ax.set_xlabel("top-p candidate count")
    ax.set_ylabel("predictions")
    s = summary["settings"]
    ax.set_title(f"top-p = {s.get('nucleus_top_p')}, T = {s.get('nucleus_temperature')}")
    ax.legend(fontsize=9)
    ax = axes[1]
    rates = [tok[f"target_in_nucleus_{l}"].astype(bool).mean() for l in (BASE, FTZ)]
    bars = ax.bar([LABEL[BASE], LABEL[FTZ]], rates, color=[C_BASE, C_FTZ])
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, r, f"{r:.4%}", ha="center", va="bottom")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of targets inside top-p")
    ax.set_title("Target inside the top-p candidates")
    fig.tight_layout()
    return fig


def fig_per_token(run: Path, hist):
    path = run / "prob_histogram_per_token.npz"
    if not path.exists():
        return None
    data = np.load(path)
    rows = data["float16"]  # [정답 수, bins + 1], 마지막 열은 0인 값의 개수
    order = np.argsort(data["position"])
    rows = rows[order]
    fsb = hist["dtypes"]["float16"]["first_subnormal_bin"]
    fig, ax = plt.subplots(figsize=(14, 5))
    image = ax.imshow(np.log10(rows.T + 1), aspect="auto", interpolation="nearest", cmap="magma_r",
                      extent=[0, rows.shape[0], rows.shape[1] - 0.5, -0.5])
    ax.axhline(fsb - 0.5, color=C_FTZ, ls="--", lw=1)
    ax.set_xlabel("targets in text order")
    ax.set_ylabel("bin b of e_i ($2^{-b}$); last row = 0")
    ax.set_title("Per-target size distribution of e_i (red line: $2^{-14}$)")
    fig.colorbar(image, ax=ax, label="log10(candidates + 1)")
    fig.tight_layout()
    return fig


def fig_cases(run: Path, limit: int):
    path = run / "cases" / "cases.json"
    if not path.exists():
        return None
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"][:limit]
    if not cases:
        return None
    cols = 2
    rows = math.ceil(len(cases) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.6 * rows), squeeze=False)
    for ax, case in zip(axes.flat, cases):
        names = [plain(c["text"]) for c in case["top_candidates"]] + [f"TARGET {plain(case['target_text'])}"]
        probs = [c["probability_no_ftz"] for c in case["top_candidates"]] + [case["p_target_no_ftz"]]
        colors = [C_BASE] * len(case["top_candidates"]) + [C_FTZ]
        y = np.arange(len(names))[::-1]
        ax.barh(y, [max(p, 1e-30) for p in probs], color=colors)
        ax.set_yticks(y, names, fontsize=8)
        ax.set_xscale("log")
        ax.axvline(2 ** -14, color=C_FTZ, ls="--", lw=1)
        ax.set_title(f"pos {case['position']:,}: rank {case['rank_target']:,}, "
                     f"z-m {case['target_z_minus_m']:.2f}, stage {case['target_flushed_stage']}", fontsize=9)
        ax.set_xlabel("probability with FTZ off (log); dashed = $2^{-14}$", fontsize=8)
    for ax in list(axes.flat)[len(cases):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    args = parse_args()
    run = find_run(args.run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    hist = json.loads((run / "prob_histogram.json").read_text(encoding="utf-8"))
    tok = load_tokens(run)
    temperature = summary["settings"]["temperature"]
    if summary["settings"].get("conditions") != [BASE, FTZ]:
        raise SystemExit("이 결과 폴더는 'FTZ 끔 vs e_i·p_i 두 번 FTZ' 채점 결과가 아닙니다(이전 형식).")
    # 구간 독립 채점 이전의 결과(앞에서부터 N개 누적 집계)는 summary 구조가 달라 그릴 수 없다
    if "segment_size" not in summary["settings"]:
        raise SystemExit("이 결과 폴더는 구간 독립 채점 이전 형식입니다. 수정된 eval_ftz_perplexity.py로 다시 채점하세요.")

    out = run / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    figures = {
        "fig01_ppl_by_scale": lambda: fig_ppl(summary["results"]["by_size"], [summary["results"]["overall"]]),
        "fig02_exp_histogram": lambda: fig_exp_hist(hist),
        "fig03_counts_per_token": lambda: fig_counts(tok),
        "fig04_removed_mass": lambda: fig_mass(tok),
        "fig05_target_flushed_stage": lambda: fig_stage(tok),
        "fig06_target_gap": lambda: fig_gap(tok, temperature),
        "fig07_entropy_vs_flushed": lambda: fig_entropy(tok),
        "fig08_target_rank": lambda: fig_rank(tok),
        "fig09_nll_change": lambda: fig_nll(tok),
        "fig10_along_text": lambda: fig_along(tok),
        "fig11_windows": lambda: fig_windows(run),
        "fig12_nucleus": lambda: fig_nucleus(tok, summary),
        "fig13_per_token_histogram": lambda: fig_per_token(run, hist),
        "fig14_cases": lambda: fig_cases(run, args.max_cases),
    }
    made, skipped = [], []
    for name, build in figures.items():
        fig = build()
        if fig is None:
            skipped.append(name)
            continue
        for fmt in args.formats:
            fig.savefig(out / f"{name}.{fmt}", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
        made.append(name)
        print(f"  {name}")

    with (out / "index.md").open("w", encoding="utf-8") as stream:
        stream.write(f"# 그림 목록\n\n결과 폴더: `{run.name}`  \n")
        stream.write(f"구간 크기 N = {summary['settings']['segment_size']:,}, "
                     f"채점 정답 수: {len(tok):,}, 온도 T = {temperature}\n\n")
        for name in made:
            stream.write(f"## {name}\n\n![{name}]({name}.{args.formats[0]})\n\n{CAPTIONS[name]}\n\n")
        if skipped:
            stream.write("## 만들지 않은 그림\n\n")
            for name in skipped:
                stream.write(f"- `{name}`: {CAPTIONS[name]}\n")
    print(f"\n그림 {len(made)}개를 저장했습니다: {out}")
    if skipped:
        print(f"필요한 파일이 없어 건너뜀: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
