# ============================================================================
# plot_results.py : attention_ftz 결과 폴더 하나(구간 크기 N 하나)의 그림
# ----------------------------------------------------------------------------
# 채점은 다시 하지 않고 eval_attn_ftz.py가 저장한 summary.json만 읽는다.
# 여러 N을 비교하는 그림(fig_ppl_compare, fig_layer_compare)도 이 파일에 있고,
# compare_segments.py가 불러서 그린다. compare_each.py도 이 파일의 표와 도우미 함수를 쓴다.
#
# 실행 (for_study 폴더에서):
#   uv run attention_ftz/plot_results.py                                # 가장 최근 결과 폴더
#   uv run attention_ftz/plot_results.py results/attention_ftz/N2048    # 특정 결과 폴더
#   uv run attention_ftz/plot_results.py --formats png pdf              # PDF도 함께 저장
# 저장: <결과 폴더>/figures/fig_ppl_segments.png, fig_layer_subnormal.png
#       FTZ 조건이 여러 개면 fig_layer_subnormal_<조건>.png 처럼 조건마다 하나씩
# 그림 안의 글자는 한글 글꼴이 없는 서버에서도 깨지지 않도록 영어로 적는다.
#
# 조건 (summary.json의 settings.conditions를 읽는다. 첫 번째는 항상 attn_noftz)
#   attn_noftz    : FTZ 끔 (기준)
#   attn_ftz      : 1차(e)·2차(p) 모두 FTZ  ("FTZ on")
#   attn_ftz_exp  : 1차(e)만 FTZ             ("1st FTZ only (e)")
#   attn_ftz_prob : 2차(p)만 FTZ             ("2nd FTZ only (p)")
#   settings.conditions가 없는 옛 결과는 (attn_noftz, attn_ftz)로 본다.
#
# 그림
#   fig_ppl_segments    (N 하나) : 위 = 구간별 PPL (조건마다 한 선), 아래 = 구간별 PPL 차이 (FTZ − 끔)
#   fig_layer_subnormal (N 하나) : 층(0~27)마다 attention softmax에서 0 < x < 2^-14 인 값의 비율
#                                   e = 1차 FTZ 대상(exp 값), p = 2차 FTZ 대상(확률)
#                                   실제로 0이 되지 않은 쪽은 빗금 막대로 그린다
#   fig_ppl_compare     (N 사이) : ① N별 PPL  ② N별 PPL 차이  ③ N별 전체 층에서 0이 된 비율
#   fig_layer_compare   (N 사이) : 층별 subnormal 비율을 N마다 한 선으로 (e, p 두 칸)
#
# subnormal 비율의 분모 = 층 하나의 유효 attention 가중치 수 (헤드 수 × Σ L(L+1)/2, causal로 가려진 자리 제외)
#
# 옛 결과(both만 있는 형식)는 이 파일을 고치기 전과 똑같은 그림이 나오도록 만들었다.
#   옛 summary.json에는 ppl_diff처럼 [조건]이 붙지 않은 키만 있다 → val()이 대신 읽어 준다.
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
EXP, PROB = "attn_ftz_exp", "attn_ftz_prob"           # 1차만, 2차만
LABELS = (NOFTZ, FTZ)                                 # 조건 목록이 없는 옛 결과의 조건
# 검정 = FTZ 끔, 빨강 = both, 청록 = 1차만, 갈색 = 2차만
COLOR = {NOFTZ: "#3a3a3a", FTZ: "#e4002b", EXP: "#0f766e", PROB: "#b45309"}
NAME = {NOFTZ: "FP16 attention, FTZ off", FTZ: "FP16 attention, FTZ on",
        EXP: "FP16 attention, 1st FTZ only (e)", PROB: "FP16 attention, 2nd FTZ only (p)"}
TAG = {FTZ: "FTZ on", EXP: "1st FTZ only (e)", PROB: "2nd FTZ only (p)"}   # 제목·축에 쓰는 짧은 이름
STAGE = {"sub_exp": "e (1st FTZ, exp values)", "sub_prob": "p (2nd FTZ, probabilities)"}
STAGE_COLOR = {"sub_exp": "#d97706", "sub_prob": "#7c3aed"}
# 조건마다 실제로 0으로 바꾼 단계
#   1차만: sub_prob는 0이 되지 않고 남은 subnormal p 수
#   2차만: sub_exp는 세기만 하고 0으로 바꾸지 않은 수
FLUSHED = {FTZ: ("sub_exp", "sub_prob"), EXP: ("sub_exp",), PROB: ("sub_prob",)}
NOT_FLUSHED = {"sub_exp": "e (counted only, not flushed)", "sub_prob": "p (left as subnormal, not flushed)"}
NEG_COLOR = "#2b6cb0"              # PPL 차이가 음수(좋아짐)인 막대
HATCH = (None, "//", "..", "xx")   # 여러 조건을 한 칸에 그릴 때 단계(e, p)를 무늬로 구분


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


# summary.json에 적힌 조건 목록 (예: ["attn_noftz", "attn_ftz_exp"]). 없으면 옛 결과로 본다.
def conditions(summary: dict) -> list[str]:
    return list(summary.get("settings", {}).get("conditions") or LABELS)


# 기준(noftz)을 뺀 FTZ 조건들
def ftz_labels(summary: dict) -> list[str]:
    return [label for label in conditions(summary) if label != NOFTZ]


# 이 파일이 아는 조건인지, 첫 번째가 noftz이고 FTZ 조건이 하나 이상 있는지 확인
def check_labels(summary: dict, where) -> None:
    labels = conditions(summary)
    unknown = [label for label in labels if label not in NAME]
    if unknown or not labels or labels[0] != NOFTZ or len(labels) < 2:
        raise SystemExit(f"{where}: 그림으로 그릴 수 없는 조건 {labels} (알려진 조건: {list(NAME)})")


# 조건 하나의 값 읽기: 새 키 "ppl_diff[attn_ftz_exp]"를 읽고,
# 옛 결과의 both(attn_ftz)는 [조건]이 없는 "ppl_diff"를 대신 읽는다.
def val(row: dict, key: str, label: str):
    name = f"{key}[{label}]"
    if name in row or label != FTZ:
        return row[name]
    return row[key]


# 범례 이름: 실제로 0이 된 단계면 STAGE, 아니면 "0이 되지 않음"을 밝힌 이름
def stage_name(key: str, label: str) -> str:
    return STAGE[key] if key in FLUSHED[label] else NOT_FLUSHED[key]


# y축 이름: 두 단계 모두 0이 된 경우(both)만 "flushed"라고 쓴다
def rate_ylabel(label: str) -> str:
    if len(FLUSHED[label]) == len(STAGE):
        return "share of attention weights flushed (%)"
    return "share of attention weights with 0 < x < 2^-14 (%)"


# FTZ 조건이 하나면 기존 파일 이름 그대로, 여러 개면 뒤에 _<조건>을 붙인다
def file_name(base: str, label: str, labels: list[str]) -> str:
    return base if len(labels) == 1 else f"{base}_{label}"


# 막대 n개를 나란히 놓을 때 가운데에서 벗어나는 거리 (n=2면 -0.5w, +0.5w)
def offsets(n: int, width: float) -> list[float]:
    return [(k - (n - 1) / 2) * width for k in range(n)]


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
#   위: 구간 번호마다 조건별 PPL (범례에 N 전체 PPL)
#   아래: 구간마다 FTZ − 끔. 0보다 크면 FTZ 때문에 PPL이 올라간(나빠진) 구간.
#         FTZ 조건이 하나면 기존처럼 양수 = 조건 색, 음수 = 파랑.
#         여러 개면 조건마다 색을 달리해 나란히 막대.
# ----------------------------------------------------------------------------
def fig_ppl_segments(summary: dict):
    table = summary["results"]
    o, segs = table["overall"], table["segments"]
    labels, fl = conditions(summary), ftz_labels(summary)
    x = [s["segment"] for s in segs]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 6.6), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    for label in labels:   # FTZ 끔은 점선으로 맨 위에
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
    bottom.xaxis.set_major_locator(MaxNLocator(integer=True))  # 구간 번호는 정수만
    bottom.set_xlabel("segment index")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# fig_layer_subnormal : N 하나, FTZ 조건 하나의 층별 subnormal 비율
#   e: 1차 FTZ 대상(exp 값), p: 2차 FTZ 대상(확률)
#   그 조건에서 실제로 0이 되지 않은 단계는 빗금·연한 막대로 그린다.
#   (1차만이면 p, 2차만이면 e가 빗금)
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# fig_ppl_compare : 여러 N의 비교 (compare_segments.py가 부른다)
#   summaries: N별 summary.json 내용 목록 (N 오름차순, 모두 같은 조건)
#   ① N별 PPL (조건마다 한 선). N이 커지면 문맥이 길어져 PPL이 낮아지는지 본다.
#   ② N별 PPL 차이 FTZ − 끔 (막대 위에 차이와 상대 차이). FTZ의 영향이 N에 따라 커지는지 본다.
#   ③ N별 전체 층에서 실제로 0이 된 비율. 키가 많아질수록 아주 작은 가중치가 늘어나는지 본다.
# ----------------------------------------------------------------------------
def fig_ppl_compare(summaries: list[dict]):
    tables = [s["results"] for s in summaries]
    labels, fl = conditions(summaries[0]), ftz_labels(summaries[0])
    ns = [t["segment_size"] for t in tables]
    x = np.arange(len(ns))
    ticks = [f"{n:,}" for n in ns]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # ① N별 PPL
    ax = axes[0]
    for k, label in enumerate(labels):
        y = [t["overall"][f"ppl[{label}]"] for t in tables]
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == NOFTZ else "-", marker="o",
                label=NAME[label])
        for xi, v in zip(x, y):   # 숫자는 FTZ 끔 위쪽, FTZ 조건은 아래로 한 줄씩 내려 겹치지 않게
            ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                        xytext=(0, 6 if k == 0 else -12 - 10 * (k - 1)),
                        ha="center", fontsize=8, color=COLOR[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    # ② N별 PPL 차이 (FTZ 조건이 여러 개면 나란히 막대, 숫자는 세로로)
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
        lo, hi = ax.get_ylim()   # 세로 숫자가 들어갈 여백
        ax.set_ylim(lo - 0.45 * (hi - lo) if lo < 0 else lo, hi + 0.45 * (hi - lo))
        ax.set_ylabel("PPL diff (FTZ − off)")
        ax.legend(fontsize=8)
    ax.set_title("Effect of attention FTZ on PPL")

    # ③ N별 전체 층에서 실제로 0이 된 비율 (조건마다 0이 된 단계만)
    ax = axes[2]
    pairs = [(label, key) for label in fl for key in FLUSHED[label]]
    w = 0.76 / len(pairs)   # both만 있으면 막대 2개, 폭 0.38 (기존과 같음)
    for dx, (label, key) in zip(offsets(len(pairs), w), pairs):
        vals = [total_rates(t, label)[key] * 100 for t in tables]
        pos = x + dx
        if len(fl) == 1:
            ax.bar(pos, vals, width=w, color=STAGE_COLOR[key], label=STAGE[key])
        else:   # 색 = 조건, 무늬 = 단계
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


# ----------------------------------------------------------------------------
# fig_layer_compare : FTZ 조건 하나의 층별 subnormal 비율을 N마다 한 선으로 (왼쪽 e, 오른쪽 p)
#   어느 층에서 FTZ가 많이 일어나는지, 그 모양이 N에 따라 어떻게 바뀌는지 본다.
#   그 조건에서 0이 되지 않은 단계는 제목에 "Subnormal ... not flushed"로 적는다.
# ----------------------------------------------------------------------------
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
    # 그릴 그림: 구간별 PPL 하나 + FTZ 조건마다 층별 subnormal 하나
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
