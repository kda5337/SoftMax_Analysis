from __future__ import annotations
from pathlib import Path
import sys

COMMON = Path(__file__).resolve().parent.parent
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

from device_utils import DEVICE_CHOICES
from eval_scoring import PROB_DTYPE

import argparse
import hashlib
import json
import math
import yaml
import torch


def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=COMMON / "config.yaml")
    known, _ = pre.parse_known_args()
    cfg = load_config(known.config)

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    parser.add_argument("--data", type=Path, default=COMMON / "dataset" / "prepared_data.json")
    parser.add_argument("--model", default=cfg.get("model", "meta-llama/Llama-3.2-3B"))
    parser.add_argument("--device", choices=DEVICE_CHOICES, default=None,
                        help="auto: GPU 탐지 시 cuda, 없으면 cpu (기본: config device, 없으면 auto)")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"],
                        default=None, help="모델 가중치 자료형 (기본: config dtype, 없으면 auto)")
    parser.add_argument("--segment-size", type=int, required=True,
                        help="구간 크기 N. 전체 토큰을 N개씩 겹치지 않게 잘라(마지막 남는 구간 포함) 구간마다 "
                             "독립 문서로 채점. 구간 전체를 모델에 한 번에 입력 (BOS 없음, 구간 첫 토큰은 채점 안 함). "
                             "여러 N은 run_segments.sh로 차례대로 실행")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--chunk", type=int, default=256,
                        help="한 번에 NLL을 계산할 위치 수 (메모리 절약)")
    parser.add_argument("--seed", type=int, default=cfg.get("seed", 42))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="결과 폴더 (기본: results/logit_ftz/N<구간 크기>). 이미 있으면 멈춤")
    parser.add_argument("--token-format", choices=["parquet", "csv", "both"], default="parquet",
                        help="정답별 NLL 기록 형식")
    args = parser.parse_args()
    args.cfg = cfg

    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature는 유한한 양수여야 합니다.")
    if args.chunk < 1:
        parser.error("chunk는 양수여야 합니다.")
    if args.segment_size < 2:
        parser.error("--segment-size는 2 이상이어야 합니다.")
    if cfg.get("batch_size", 1) != 1:
        parser.error("구간을 하나씩 모델에 넣으므로 batch_size는 1만 지원합니다.")

    args.device_strict = args.device is not None
    args.dtype_from_default = args.dtype is None
    args.device = args.device or cfg.get("device", "auto")
    args.dtype = args.dtype or cfg.get("dtype", "auto")
    return args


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
    if meta.get("saved_input_tokens") != meta.get("total_split_tokens"):
        raise SystemExit("prepared_data.json에 split 전체 토큰이 저장되어 있지 않습니다. "
                         "수정된 data.py로 다시 만드세요.")
    if args.segment_size > len(ids):
        raise SystemExit(f"구간 크기 {args.segment_size:,}가 시험지 토큰 수 {len(ids):,}보다 큽니다.")
    return ids, meta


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
