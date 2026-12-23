# 역할: eval_ftz_perplexity.py가 만든 결과 폴더 하나(구간 크기 N 하나)를 읽어 PPL 그림을 만듭니다.
#       채점은 다시 하지 않고, summary.json만 읽습니다.
#       여러 N을 한 그림에서 비교하는 그림(fig_ppl_compare)도 이 파일에 있고,
#       compare_segments.py가 불러서 그립니다.
# 실행 (for_study 폴더에서):
#       uv run logit_ftz/plot_results.py                               # 가장 최근 결과 폴더
#       uv run logit_ftz/plot_results.py results/logit_ftz/N2048       # 특정 결과 폴더
#       uv run logit_ftz/plot_results.py --formats png pdf                          # PDF도 함께 저장
# 저장: <결과 폴더>/figures/fig_ppl_segments.png
# 그림 안의 글자는 한글 글꼴이 없는 서버에서도 깨지지 않도록 영어로 적습니다.
#
# 그림 두 개 (비교 조건 COMPARE = FP16 FTZ 끔 / FP16 FTZ 켬만 그린다.
#             ref_fp32는 summary.json에 저장되어 있지만 그림에서는 뺀다)
#   fig_ppl_segments (N 하나)  : 가로 구간 번호, 세로 구간 PPL(유한 정답만). 비교 조건 2개를 선으로.
#   fig_ppl_compare  (N 사이)  : ① N별 PPL 꺾은선 (비교 두 조건의 유한 정답만 PPL)
#                                ② N별 구간 PPL 상자그림 (비교 두 조건, 유한 정답만)
#                                ③ N별 확률이 0이 된 정답 수 (PPL이 inf가 된 이유)
"""PPL 결과를 그림으로 그립니다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 없는 서버에서도 파일로 저장
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
REF, BASE, FTZ = "ref_fp32", "no_ftz", "exp_post_ftz"    # eval_scoring.py와 같은 조건 이름
LABELS = (REF, BASE, FTZ)    # 결과 파일에 저장된 조건
COMPARE = (BASE, FTZ)        # 그림에서 비교하는 조건 (eval_scoring.COMPARE와 같음)
COLOR = {REF: "#2b6cb0", BASE: "#3a3a3a", FTZ: "#e4002b"}  # 파랑 = 정확한 값, 검정 = FP16, 빨강 = FP16+FTZ
NAME = {REF: "FP32 reference", BASE: "FP16, FTZ off", FTZ: "FP16, FTZ on"}
GRAY = "#b5b5b5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=None,
                        help="결과 폴더 (기본: results/logit_ftz/ 안에서 가장 최근 폴더)")
    parser.add_argument("--formats", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


# 결과 폴더 찾기: 지정하지 않으면 results/logit_ftz/ 아래에서 summary.json이 가장 최근인 폴더
def find_run(path: Path | None) -> Path:
    if path is not None:
        if not (path / "summary.json").exists():
            raise SystemExit(f"{path}에 summary.json이 없습니다. 결과 폴더가 맞는지 확인하세요.")
        return path
    runs = [p.parent for p in (ROOT.parent / "results" / "logit_ftz").rglob("summary.json")]
    if not runs:
        raise SystemExit("results/logit_ftz/ 안에 결과 폴더가 없습니다. 먼저 eval_ftz_perplexity.py를 실행하세요.")
    return max(runs, key=lambda p: (p / "summary.json").stat().st_mtime)


# 지금 형식(세 조건, ref_fp32 포함)의 결과인지 확인. 예전 결과 폴더는 그릴 수 없다.
def is_ppl_format(summary: dict) -> bool:
    return REF in summary.get("settings", {}).get("conditions", [])


# PPL 숫자 표시. None은 무한대.
def fmt(x) -> str:
    return "inf" if x is None else f"{x:.3f}"


# ----------------------------------------------------------------------------
# fig_ppl_segments : N 하나의 구간별 PPL
#   - 가로: 구간 번호, 세로: 그 구간의 유한 정답만 PPL
#   - 선 2개: no_ftz(FP16), exp_post_ftz(FP16+FTZ)
#   - 범례에 N 전체의 유한 정답만 PPL, 제목에 유한 정답 수
#   유한 정답만 쓰는 이유: FP16 조건은 구간마다 확률 0인 정답이 있어 PPL이 거의 항상 inf다.
# ----------------------------------------------------------------------------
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
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # 구간 번호는 정수만
    ax.set_xlabel("segment index")
    ax.set_ylabel("segment PPL, finite targets only (lower is better)")
    ax.set_title(f"Segment PPL  (N = {table['segment_size']:,}, {len(segs)} segments, "
                 f"finite targets {o['finite_tokens']:,} of {o['scored']:,})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# fig_ppl_compare : 여러 N의 PPL 비교 (compare_segments.py가 부른다)
#   summaries: N별 summary.json 내용 목록 (N 오름차순)
#   ① 비교 두 조건의 유한 정답만 PPL (점 위에 숫자).
#      N이 커지면 모델이 보는 문맥이 길어지므로 PPL이 낮아지는지 본다.
#   ② 구간마다의 유한 정답만 PPL이 얼마나 퍼져 있는지. N마다 두 조건의 상자를 나란히 그린다.
#   ③ 확률이 0이 된 정답 수와 비율. FP16(검정)은 반올림 때문, FP16+FTZ(빨강)는 FTZ까지 더해진 것.
# ----------------------------------------------------------------------------
def fig_ppl_compare(summaries: list[dict]):
    tables = [s["results"] for s in summaries]
    ns = [t["segment_size"] for t in tables]
    x = np.arange(len(ns))
    ticks = [f"{n:,}" for n in ns]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    w = 0.38   # ②·③에서 두 조건을 나란히 놓을 때의 폭

    # ① N별 PPL 꺾은선 (유한 정답만)
    ax = axes[0]
    for k, label in enumerate(COMPARE):
        y = [t["overall"][f"ppl_finite[{label}]"] for t in tables]
        ax.plot(x, y, color=COLOR[label], lw=1.4, ls="--" if label == BASE else "-", marker="o",
                label=f"{NAME[label]} (finite targets)")
        for xi, v in zip(x, y):   # 숫자는 FP16 위쪽, FP16+FTZ 아래쪽에 적어 겹치지 않게
            if v is not None:
                ax.annotate(fmt(v), (xi, v), textcoords="offset points", xytext=(0, 6 if k == 0 else -12),
                            ha="center", fontsize=8, color=COLOR[label])
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("PPL, finite targets only (lower is better)")
    ax.set_title("PPL by segment size")
    ax.legend(fontsize=8)

    # ② N별 구간 PPL 상자그림 (유한 정답만, 두 조건 나란히)
    ax = axes[1]
    for k, label in enumerate(COMPARE):
        data = [[s[f"ppl_finite[{label}]"] for s in t["segments"] if s[f"ppl_finite[{label}]"] is not None]
                for t in tables]
        c = COLOR[label]
        ax.boxplot(data, positions=x + (k - 0.5) * w, widths=w * 0.9,
                   boxprops={"color": c}, medianprops={"color": c},
                   whiskerprops={"color": c}, capprops={"color": c},
                   flierprops={"markeredgecolor": c, "markersize": 3})
        ax.plot([], [], color=c, label=NAME[label])   # 범례용
    ax.set_xticks(x, ticks)
    ax.set_xlabel("segment size N")
    ax.set_ylabel("segment PPL, finite targets only")
    ax.set_title("Spread of segment PPL")
    ax.legend(fontsize=8)

    # ③ N별 확률 0인 정답 수 (막대 위에 개수와 비율)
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
