# ============================================================================
# eval_setup.py : 채점 준비
# ----------------------------------------------------------------------------
# 하는 일
#   - parse_args()       : config.yaml 값을 기본값으로, 명령줄 옵션이 있으면 그 값을 쓴다.
#   - load_prepared()    : 시험지(prepared_data.json)를 읽고 손상·불일치를 검사한다.
#   - config_warnings()  : config.yaml의 설명용 값이 실제 동작과 다르면 경고한다.
# 모델이나 확률 계산은 하지 않는다.
# ============================================================================
from __future__ import annotations
from pathlib import Path
from device_utils import DEVICE_CHOICES
from eval_scoring import PROB_DTYPE

import argparse
import hashlib
import json
import math
import yaml
import torch

ROOT = Path(__file__).resolve().parent


# config.yaml을 dict로 읽는다. 파일이 없거나 비어 있으면 빈 dict.
def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


# ----------------------------------------------------------------------------
# parse_args : 실행 옵션 결정
#   우선순위: 명령줄 옵션 > config.yaml > 코드 안 기본값
#   --config로 다른 설정 파일을 줄 수 있어서, 먼저 --config만 읽고(pre)
#   그 파일의 값으로 나머지 옵션의 기본값을 채운다.
# ----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    known, _ = pre.parse_known_args()
    cfg = load_config(known.config)

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    # 입력: 시험지와 모델
    parser.add_argument("--data", type=Path, default=ROOT / "dataset" / "prepared_data.json")
    parser.add_argument("--model", default=cfg.get("model", "meta-llama/Llama-3.2-3B"))
    # 실행 장치와 모델 가중치 정밀도 (실제 결정은 device_utils.py)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=None,
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu (기본: config device, 없으면 auto)")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"],
                        default=None, help="모델 가중치 자료형 (기본: config dtype, 없으면 auto)")
    # 구간 크기와 창 구조
    #   --segment-size N : 전체 토큰을 N개씩 자른 구간마다 독립 문서로 채점 (실행 1번 = N 하나)
    #                      2K~32K를 모두 돌리려면 run_segments.sh가 N을 바꿔 가며 5번 실행한다.
    #   구간 안의 창: 길이 2048(--context-length), 간격 512(--stride)
    parser.add_argument("--segment-size", type=int, required=True,
                        help="구간 크기 N. 전체 토큰을 N개씩 겹치지 않게 잘라(마지막 남는 구간 포함) 구간마다 "
                             "독립 문서로 채점 (BOS 없음, 구간 첫 토큰은 채점 안 함). "
                             "여러 N은 run_segments.sh로 차례대로 실행")
    parser.add_argument("--context-length", type=int, default=cfg.get("context_length", 2048))
    parser.add_argument("--stride", type=int, default=cfg.get("stride", 512))
    # 확률 계산: logits를 T로 나눈 뒤 softmax. 채점 기본은 T=1 (모델 그대로의 확률)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--chunk", type=int, default=256,
                        help="한 번에 확률을 계산할 위치 수 (메모리 절약)")
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    # 출력 위치와 형식
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="결과 폴더 (기본: results/<실행시각>). 이미 있으면 멈춤")
    parser.add_argument("--token-format", choices=["parquet", "csv", "both"], default="parquet",
                        help="정답별 기록 형식")
    # 추가 분석 옵션 (기본은 꺼짐. 켜면 그림 fig12~14용 자료가 생긴다)
    parser.add_argument("--nucleus-top-p", type=float, default=None,
                        help="지정 시 top-p 후보 수와 정답 포함 여부를 FTZ 끔/켬으로 기록 (느림, 예: 0.9)")
    parser.add_argument("--nucleus-temperature", type=float, default=0.6,
                        help="top-p 후보 계산에 쓸 온도. 기본 0.6은 post_softmax_ftz.py 생성 기본값")
    parser.add_argument("--per-token-histogram", action="store_true",
                        help="정답별 확률 크기 분포도 저장 (prob_histogram_per_token.npz)")
    parser.add_argument("--dump-cases", type=int, default=0, metavar="N",
                        help="FTZ로 정답이 0이 된 사례 중 FTZ 전 정답 확률이 높은 N개의 상세 자료 저장")
    args = parser.parse_args()
    args.cfg = cfg   # 다른 함수에서 config 원본을 다시 쓰려고 보관

    # 값 검증: 잘못된 값이면 parser.error로 즉시 종료
    for name in ("temperature", "nucleus_temperature"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name}는 유한한 양수여야 합니다.")
    if args.nucleus_top_p is not None and not 0 < args.nucleus_top_p <= 1:
        parser.error("--nucleus-top-p는 0 초과 1 이하이어야 합니다.")
    if args.chunk < 1 or args.dump_cases < 0:
        parser.error("chunk는 양수, dump-cases는 0 이상이어야 합니다.")
    if args.segment_size < 2:    # 구간에 토큰이 2개는 있어야 정답이 1개 생김
        parser.error("--segment-size는 2 이상이어야 합니다.")
    if cfg.get("batch_size", 1) != 1:
        parser.error("윈도 구조상 batch_size는 1만 지원합니다.")

    # device/dtype을 "명령줄에서 직접 줬는지"를 기록해 둔다.
    #   device_strict=True    : 직접 cuda를 요구했는데 GPU가 없으면 오류로 멈춤
    #   dtype_from_default=True: 기본값에서 온 float16이면 CPU에서 float32로 바꿔도 됨
    args.device_strict = args.device is not None
    args.dtype_from_default = args.dtype is None
    args.device = args.device or cfg.get("device", "auto")
    args.dtype = args.dtype or cfg.get("dtype", "auto")
    return args


# ----------------------------------------------------------------------------
# load_prepared : 시험지 읽기 + 검증
#   반환: (토큰 ID 목록, 메타데이터)
#   검사 1. 토큰 목록의 sha256이 저장 당시 값과 같은가 → 파일 손상 여부
#   검사 2. config의 dataset/dataset_config/split이 시험지와 같은가
#   검사 3. 창 설정이 시험지를 만들 때와 다르면 경고만 출력
#   검사 4. 시험지에 split 전체 토큰이 저장되어 있는가
#           (예전 data.py로 만든 앞 32K만 있는 파일로 돌리면 구간 수가 조용히 줄어드는 것을 막음)
#   검사 5. 구간 크기 N이 전체 토큰 수보다 크지 않은가
# ----------------------------------------------------------------------------
def load_prepared(path: Path, args: argparse.Namespace) -> tuple[list[int], dict]:
    with path.open(encoding="utf-8") as stream:
        prepared = json.load(stream)
    meta, ids = prepared["metadata"], prepared["token_ids"]
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if digest != meta["token_ids_sha256"]:
        raise SystemExit("prepared_data.json의 토큰 해시가 메타데이터와 다릅니다. 파일이 손상되었습니다.")
    cfg = args.cfg
    for key, meta_key in (("dataset", "dataset"), ("dataset_config", "dataset_config"), ("split", "split")):
        if key in cfg and cfg[key] != meta[meta_key]:
            raise SystemExit(f"config {key}={cfg[key]!r}와 시험지 {meta[meta_key]!r}가 다릅니다.")
    for key in ("context_length", "stride"):
        if key in meta and meta[key] != getattr(args, key):
            print(f"[주의] 시험지는 {key}={meta[key]}로 만들어졌지만 {getattr(args, key)}로 채점합니다.")
    if meta.get("saved_input_tokens") != meta.get("total_split_tokens"):
        raise SystemExit("prepared_data.json에 split 전체 토큰이 저장되어 있지 않습니다. "
                         "수정된 data.py로 다시 만드세요.")
    if args.segment_size > len(ids):
        raise SystemExit(f"구간 크기 {args.segment_size:,}가 시험지 토큰 수 {len(ids):,}보다 큽니다.")
    return ids, meta


# ----------------------------------------------------------------------------
# config_warnings : config.yaml의 ftz_scope / ftz_threshold는 기록용 값이다.
#   실제 FTZ 대상(e_i와 p_i)과 기준값(FP16 tiny = 2^-14 ≈ 6.1e-5)은 코드에 고정되어 있다.
#   config에 다른 값이 적혀 있으면 오해하지 않도록 경고 문구를 만든다.
#   (경고는 화면에 출력되고 summary.json의 warnings에도 저장된다)
# ----------------------------------------------------------------------------
def config_warnings(args: argparse.Namespace) -> list[str]:
    notes = []
    scope = args.cfg.get("ftz_scope")
    if scope not in (None, "exp_and_probabilities"):
        notes.append(f"config ftz_scope={scope!r}이지만 이 스크립트는 softmax 안의 R(e^(z_i-m))와 "
                     "확률 p_i에 FTZ를 적용합니다 (가중치는 바꾸지 않음).")
    threshold = args.cfg.get("ftz_threshold")
    tiny = torch.finfo(getattr(torch, PROB_DTYPE)).tiny
    if threshold is not None and not math.isclose(threshold, tiny, rel_tol=1e-9):
        notes.append(f"config ftz_threshold={threshold}이 실제 기준값 FP16 finfo.tiny={tiny}와 다릅니다.")
    return notes
