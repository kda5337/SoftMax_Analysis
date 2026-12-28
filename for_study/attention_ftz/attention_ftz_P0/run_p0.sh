#!/usr/bin/env bash
# 역할: attention_ftz_P0 실험을 구간 크기 N마다 채점 → 그림까지 차례대로 실행합니다.
#
# 사용법 (어느 폴더에서든, 보통 tmux 안에서):
#   bash attention_ftz/attention_ftz_P0/run_p0.sh [채점 옵션...]
#   예) bash attention_ftz/attention_ftz_P0/run_p0.sh --data dataset_full/prepared_data.json
#       SIZES="2048 4096" bash attention_ftz/attention_ftz_P0/run_p0.sh --data dataset_full/prepared_data.json
#       N=32K에서 메모리가 부족하면 옵션에 --attn-chunk 128 (결과는 같음)
#
# 환경 변수:
#   SIZES="2048 4096"   실행할 구간 크기 (기본: 2048 4096 8192 16384 32768)
#   OUT=results/xxx     결과 폴더 (기본: results/attention_ftz_P0)
#
# 저장 위치:
#   <OUT>/N<크기>/            summary.json, segments.csv, tokens.parquet, x_pmf.npz, environment.json,
#                             p0_tokens_<조건>.npy (조건당 약 780MB, .gitignore)
#   <OUT>/N<크기>/figures/    N별 그림
#   실행할 N의 폴더가 이미 있으면 기존 결과를 지키려고 아무것도 실행하지 않고 멈춥니다.
#
# 한 N이 실패해도 다음 N으로 넘어가고, 마지막에 실패한 N을 알려 줍니다.
# 디스크: N 하나당 p0_tokens 3개 ≈ 2.3GB, N 5개 ≈ 11.6GB. 시작 전에 df -h로 확인하세요.

# [공부용] for_study 사본에서 실행하면 ROOT = for_study 가 되고, 결과는 for_study/results/attention_ftz_P0/ 에 생긴다.
#          서버에서 실제 실험은 루트의 attention_ftz/attention_ftz_P0/run_p0.sh 를 쓴다 (코드는 같다).

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"          # 프로젝트 폴더
cd "$ROOT"

EVAL="attention_ftz/attention_ftz_P0/eval_attn_p0.py"
PLOT="attention_ftz/attention_ftz_P0/plot_p0.py"
SIZES="${SIZES:-2048 4096 8192 16384 32768}"
OUT="${OUT:-results/attention_ftz_P0}"
failed=()

existing=()
for N in $SIZES; do
    if [ -e "$OUT/N$N" ]; then existing+=("$OUT/N$N"); fi
done
if [ "${#existing[@]}" -gt 0 ]; then
    echo "이미 결과 폴더가 있어 멈춥니다 (기존 결과 보호): ${existing[*]}" >&2
    echo "  옮기거나 지운 뒤 다시 실행하거나, OUT=다른/폴더 로 지정하세요." >&2
    exit 1
fi

echo "실험: attention_ftz_P0 ($EVAL)"
echo "구간 크기: $SIZES"
echo "결과 폴더: $OUT"
for N in $SIZES; do
    echo
    echo "===== N=$N 시작 ($(date '+%F %T')) ====="
    if uv run "$EVAL" --segment-size "$N" --output-dir "$OUT/N$N" "$@"; then
        uv run "$PLOT" "$OUT/N$N" || echo "[주의] N=$N 그림 만들기 실패 (채점 결과는 저장됨)"
    else
        echo "[실패] N=$N  (중간 결과 폴더 $OUT/N$N 이 남아 있으면 지운 뒤 다시 실행)"
        failed+=("$N")
    fi
    echo "===== N=$N 끝 ($(date '+%F %T')) ====="
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "실패한 구간 크기: ${failed[*]}"
    exit 1
fi
echo "모든 구간 크기 완료: $OUT"
