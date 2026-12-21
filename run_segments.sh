#!/usr/bin/env bash
# 역할: 구간 크기 N마다 eval_ftz_perplexity.py(구간 독립 채점)를 차례대로 실행하고,
#       N별 그림(plot_results.py)과 N 사이 비교(compare_segments.py)까지 만듭니다.
#
# 사용법 (프로젝트 폴더에서, 보통은 tmux_ftz.sh start-all로 실행):
#   bash run_segments.sh [채점 옵션...]
#   예) bash run_segments.sh --data dataset_full/prepared_data.json
#
# 환경 변수:
#   SIZES="2048 4096"   실행할 구간 크기 (기본: 2048 4096 8192 16384 32768)
#   STAMP=20261222_1200 결과 폴더 이름 (기본: 실행 시각). 결과는 results/<STAMP>/N<크기>/
#
# 한 N이 실패해도 다음 N으로 넘어가고, 마지막에 실패한 N을 알려 줍니다.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SIZES="${SIZES:-2048 4096 8192 16384 32768}"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
OUT="results/$STAMP"
failed=()

echo "구간 크기: $SIZES"
echo "결과 폴더: $OUT"
for N in $SIZES; do
    echo
    echo "===== N=$N 시작 ($(date '+%F %T')) ====="
    if uv run eval_ftz_perplexity.py --segment-size "$N" --output-dir "$OUT/N$N" "$@"; then
        uv run plot_results.py "$OUT/N$N" || echo "[주의] N=$N 그림 만들기 실패 (채점 결과는 저장됨)"
    else
        echo "[실패] N=$N"
        failed+=("$N")
    fi
    echo "===== N=$N 끝 ($(date '+%F %T')) ====="
done

echo
echo "===== N 사이 비교 ====="
uv run compare_segments.py "$OUT" || echo "[주의] 비교 결과 만들기 실패"

if [ "${#failed[@]}" -gt 0 ]; then
    echo "실패한 구간 크기: ${failed[*]}"
    exit 1
fi
echo "모든 구간 크기 완료: $OUT"
