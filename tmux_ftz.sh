#!/usr/bin/env bash
# 역할: 서버에서 채점을 tmux 세션 안에서 실행하고, 다시 접속합니다.
#       SSH 연결이 끊겨도 채점은 계속되며, 화면 출력은 logs/ 폴더에도 저장됩니다.
#       실험은 EXP로 고릅니다: logit_ftz(기본, logit_ftz/eval_ftz_perplexity.py)
#                             attention_ftz(attention_ftz/eval_attn_ftz.py)
#
# 사용법 (프로젝트 폴더에서):
#   bash tmux_ftz.sh start-all [채점 옵션...]  모든 구간 크기(2K~32K)를 차례로 채점(run_segments.sh) + 비교
#                                          예) bash tmux_ftz.sh start-all --data dataset_full/prepared_data.json
#                                          일부만: SIZES="2048 4096" bash tmux_ftz.sh start-all --data ...
#                                          attention: EXP=attention_ftz bash tmux_ftz.sh start-all --data ...
#                                          결과: results/<EXP>/N<크기>/ (그림 figures/), N 비교 results/<EXP>/compare_figures/
#   bash tmux_ftz.sh start [채점 옵션...]   구간 크기 하나만 채점
#                                          예) bash tmux_ftz.sh start --segment-size 2048 --data dataset_full/prepared_data.json
#   bash tmux_ftz.sh attach                 실행 중이거나 끝난 세션 화면으로 다시 들어감
#   bash tmux_ftz.sh status                 세션이 있는지, 최근 로그 마지막 줄, GPU 사용 현황
#   bash tmux_ftz.sh log                    최근 로그를 실시간으로 보기 (Ctrl+C로 보기만 종료)
#   bash tmux_ftz.sh stop                   세션 종료 (실행 중인 채점도 멈춤)
#
# 세션 이름은 기본 ftz입니다. 여러 개를 동시에 쓰려면: FTZ_SESSION=ftz2 bash tmux_ftz.sh start ...
# 세션에서 빠져나오기(채점은 계속): Ctrl+B를 누르고 손을 뗀 뒤 D

set -euo pipefail

SESSION="${FTZ_SESSION:-ftz}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$ROOT/logs"
EXP="${EXP:-logit_ftz}"
case "$EXP" in
    logit_ftz)     EVAL="logit_ftz/eval_ftz_perplexity.py" ;;
    attention_ftz) EVAL="attention_ftz/eval_attn_ftz.py" ;;
    *) echo "알 수 없는 EXP=$EXP (logit_ftz 또는 attention_ftz)" >&2; exit 2 ;;
esac

need_tmux() {
    if ! command -v tmux >/dev/null 2>&1; then
        echo "tmux가 설치되어 있지 않습니다. 먼저 설치하세요: apt-get install -y tmux" >&2
        exit 1
    fi
}

has_session() {
    tmux has-session -t "=$SESSION" 2>/dev/null
}

latest_log() {
    ls -t "$LOG_DIR"/eval_*.log 2>/dev/null | head -n 1 || true
}

enter_session() {
    # 이미 tmux 안에 있으면 중첩하지 않고 세션만 바꿉니다.
    if [ -n "${TMUX:-}" ]; then
        tmux switch-client -t "=$SESSION"
    else
        tmux attach -t "=$SESSION"
    fi
}

case "${1:-}" in
    start|start-all)
        mode="$1"
        shift
        need_tmux
        if has_session; then
            echo "세션 '$SESSION'이 이미 있습니다." >&2
            echo "  다시 들어가기: bash tmux_ftz.sh attach" >&2
            echo "  다른 이름으로 새로 시작: FTZ_SESSION=ftz2 bash tmux_ftz.sh start ..." >&2
            exit 1
        fi
        mkdir -p "$LOG_DIR"
        log="$LOG_DIR/eval_$(date +%Y%m%d_%H%M%S).log"
        args=""
        if [ "$#" -gt 0 ]; then
            args="$(printf '%q ' "$@")"   # 옵션 안의 공백·특수문자를 안전하게 전달
        fi
        if [ "$mode" = "start-all" ]; then
            # SIZES·OUT 환경 변수를 세션 안의 명령에도 넘깁니다.
            env_prefix="EXP=$(printf '%q' "$EXP") "
            if [ -n "${SIZES:-}" ]; then env_prefix+="SIZES=$(printf '%q' "$SIZES") "; fi
            if [ -n "${OUT:-}" ]; then env_prefix+="OUT=$(printf '%q' "$OUT") "; fi
            command="${env_prefix}bash run_segments.sh $args"
        else
            command="uv run $EVAL $args"
        fi
        # bash를 띄우고 그 안에서 명령을 입력하므로, 채점이 끝나도 화면과 세션이 남습니다.
        tmux new-session -d -s "$SESSION" -c "$ROOT" bash
        tmux send-keys -t "=$SESSION:" \
            "$command 2>&1 | tee $(printf '%q' "$log"); echo; echo \"[끝] 종료 코드 \${PIPESTATUS[0]} (0이면 정상). 로그: $(printf '%q' "$log")\"" C-m
        echo "세션 '$SESSION'에서 채점을 시작했습니다. (실험: $EXP)"
        echo "  로그 파일: $log"
        echo "  빠져나오기: Ctrl+B 누르고 D  /  다시 들어가기: bash tmux_ftz.sh attach"
        if [ -t 1 ]; then
            enter_session
        fi
        ;;
    attach)
        need_tmux
        if ! has_session; then
            echo "세션 '$SESSION'이 없습니다. 컨테이너가 다시 시작됐거나 세션을 종료했을 수 있습니다." >&2
            log="$(latest_log)"
            if [ -n "$log" ]; then
                echo "  최근 로그: $log  (보기: tail -n 40 \"$log\")" >&2
            fi
            echo "  결과 폴더: ls \"$ROOT/results/$EXP\"" >&2
            exit 1
        fi
        enter_session
        ;;
    status)
        need_tmux
        if has_session; then
            echo "세션 '$SESSION': 있음"
        else
            echo "세션 '$SESSION': 없음"
        fi
        log="$(latest_log)"
        if [ -n "$log" ]; then
            echo "최근 로그: $log"
            echo "----- 마지막 5줄 -----"
            tail -n 5 "$log"
            echo "----------------------"
        else
            echo "로그가 아직 없습니다."
        fi
        if command -v nvidia-smi >/dev/null 2>&1; then
            echo "GPU 사용 프로세스:"
            nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader \
                || echo "  (조회 실패)"
        fi
        ;;
    log)
        log="$(latest_log)"
        if [ -z "$log" ]; then
            echo "로그가 아직 없습니다." >&2
            exit 1
        fi
        echo "보는 중: $log  (Ctrl+C를 눌러도 채점은 멈추지 않습니다)"
        tail -n 40 -f "$log"
        ;;
    stop)
        need_tmux
        if ! has_session; then
            echo "세션 '$SESSION'이 없습니다." >&2
            exit 1
        fi
        read -r -p "세션 '$SESSION'을 종료하면 실행 중인 채점도 멈춥니다. 종료할까요? [y/N] " answer
        if [ "$answer" = "y" ] || [ "$answer" = "Y" ]; then
            tmux kill-session -t "=$SESSION"
            echo "세션 '$SESSION'을 종료했습니다."
        else
            echo "취소했습니다."
        fi
        ;;
    *)
        sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
