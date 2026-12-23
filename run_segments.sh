#!/usr/bin/env bash
# 역할: 구간 크기 N마다 채점 → 그림을 차례대로 실행하고, 마지막에 N 사이 비교를 만듭니다.
#       실험은 EXP로 고릅니다.
#   EXP=logit_ftz     (기본) logits softmax FTZ: logit_ftz/eval_ftz_perplexity.py
#   EXP=attention_ftz attention softmax FTZ: attention_ftz/eval_attn_ftz.py
#   두 실험 모두 <EXP>/plot_results.py(N별 그림)와 <EXP>/compare_segments.py(N 사이 비교)를 실행합니다.
#
# 사용법 (프로젝트 폴더에서, 보통은 tmux_ftz.sh start-all로 실행):
#   bash run_segments.sh [채점 옵션...]
#   예) bash run_segments.sh --data dataset_full/prepared_data.json
#       EXP=attention_ftz SIZES="2048 4096 8192" bash run_segments.sh --data dataset_full/prepared_data.json
#
# 환경 변수:
#   EXP=logit_ftz       실험 (logit_ftz 또는 attention_ftz)
#   SIZES="2048 4096"   실행할 구간 크기 (기본: 2048 4096 8192 16384 32768)
#   OUT=results/xxx     결과 폴더 (기본: results/<EXP>)
#
# 저장 위치:
#   <OUT>/N<크기>/                 채점 결과 (summary.json, segments.csv, tokens.parquet, environment.json)
#   <OUT>/N<크기>/figures/         N별 그림
#   <OUT>/compare_figures/         N 사이 비교 그림 (+ <OUT>/segment_compare.csv, segments_all.csv)
#   실행할 N의 폴더가 이미 있으면 기존 결과를 지키려고 아무것도 실행하지 않고 멈춥니다.
#   (옮기거나 지운 뒤 다시 실행하거나, OUT을 다른 폴더로 지정하세요.)
#   N 사이 비교는 <OUT> 안의 모든 N 폴더를 대상으로 하므로, 나중에 다른 N을 추가로 돌려도 함께 비교됩니다.
#
# 한 N이 실패해도 다음 N으로 넘어가고, 마지막에 실패한 N을 알려 줍니다.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

EXP="${EXP:-logit_ftz}"
case "$EXP" in
    logit_ftz)     EVAL="logit_ftz/eval_ftz_perplexity.py" ;;
    attention_ftz) EVAL="attention_ftz/eval_attn_ftz.py" ;;
    *) echo "알 수 없는 EXP=$EXP (logit_ftz 또는 attention_ftz)" >&2; exit 2 ;;
esac
PLOT="$EXP/plot_results.py"
COMPARE="$EXP/compare_segments.py"

SIZES="${SIZES:-2048 4096 8192 16384 32768}"
OUT="${OUT:-results/$EXP}"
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

echo "실험: $EXP ($EVAL)"
echo "구간 크기: $SIZES"
echo "결과 폴더: $OUT"
for N in $SIZES; do
    echo
    echo "===== N=$N 시작 ($(date '+%F %T')) ====="
    if uv run "$EVAL" --segment-size "$N" --output-dir "$OUT/N$N" "$@"; then
        uv run "$PLOT" "$OUT/N$N" || echo "[주의] N=$N 그림 만들기 실패 (채점 결과는 저장됨)"
    else
        echo "[실패] N=$N"
        failed+=("$N")
    fi
    echo "===== N=$N 끝 ($(date '+%F %T')) ====="
done

echo
echo "===== N 사이 비교 ====="
uv run "$COMPARE" "$OUT" || echo "[주의] 비교 결과 만들기 실패"

if [ "${#failed[@]}" -gt 0 ]; then
    echo "실패한 구간 크기: ${failed[*]}"
    exit 1
fi
echo "모든 구간 크기 완료: $OUT"
