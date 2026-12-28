#!/usr/bin/env bash

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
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
