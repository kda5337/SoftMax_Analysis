# 역할: WikiText test 데이터 **전체**를 Llama 토큰으로 변환해 저장하고,
# FP16/FTZ 비교에 쓸 평가 윈도를 만드는 규칙을 담습니다.
#
# 용어
#   구간(segment) : 전체 토큰을 N개씩 겹치지 않게 자른 단위. N = 2K, 4K, 8K, 16K, 32K (K=1024).
#                   마지막에 남는 짧은 구간도 포함합니다.
#   윈도(window)  : 구간 안에서 모델에 한 번에 넣는 최대 2048 토큰 묶음.
#                   첫 윈도는 구간 시작부터 2048개, 이후 512개(stride)씩 밀며 새로 들어온 512개만 채점.
#
# 구간은 서로 독립된 문서처럼 다룹니다(구간 경계에서 문맥이 끊김).
#   - 윈도는 구간 밖으로 나가지 않으므로 다음 구간은 앞 구간의 토큰을 보지 않습니다.
#   - BOS/EOS를 추가하지 않으므로 각 구간의 첫 토큰은 앞 문맥이 없어 채점하지 않고 입력으로만 씁니다.
#     그래서 꽉 찬 구간 하나에서 채점하는 정답은 N-1개입니다.
#
# 모델 로딩과 FTZ는 하지 않습니다. 빈 줄을 유지하여 text 행을 '\n\n'으로 연결합니다.
# 실행: python data.py --output-dir dataset_full --cache-dir dataset/cache
# 기본 저장: 이 파일 옆 dataset/cache/{hub,datasets}, dataset/prepared_data.json
# GPU는 필요하지 않습니다. 토큰 ID는 정수이므로 FP16으로 변환하지 않습니다.
"""재현 가능한 WikiText 토큰 준비 및 구간별 batch size 1 슬라이딩 윈도."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, Sequence


DEFAULT_COUNTS = (2048, 4096, 8192, 16384, 32768)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "dataset"


@dataclass(frozen=True)
class EvalWindow:
    """마스크는 입력/정답 위치 기준이며 logits 위치 기준이 아닙니다.

    수동 평가: logits[:, :-1, :]와 input_ids[:, 1:]을 비교하고
    score_mask[:, 1:]로 선택합니다. target_positions도 같은 마스크로
    선택하면 문서 전체 기준의 정답 위치를 얻습니다. 모델 loss에는
    as_tensors()의 labels를 그대로 전달합니다. CausalLM이 내부 shift하므로
    labels를 미리 이동하지 마세요.
    """

    input_ids: tuple[int, ...]          # 모델에 넣는 토큰 (최대 2048개)
    score_mask: tuple[bool, ...]        # True = 이 위치의 토큰을 정답으로 채점 (윈도 끝쪽에 연속)
    target_positions: tuple[int, ...]   # 각 토큰의 문서 전체 기준 위치
    start: int                          # 윈도 첫 토큰의 문서 전체 기준 위치
    segment: int = 0                    # 이 윈도가 속한 구간 번호 (0부터)

    @property
    def scored_tokens(self) -> int:
        return sum(self.score_mask)

    def as_tensors(self, device: str = "cpu") -> dict:
        """모두 [1, sequence_length]. 모델에는 메타데이터를 전달하지 마세요."""
        import torch

        ids = torch.tensor([self.input_ids], dtype=torch.long, device=device)
        mask = torch.tensor([self.score_mask], dtype=torch.bool, device=device)
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "labels": ids.masked_fill(~mask, -100),
            "score_mask": mask,
            "target_positions": torch.tensor(
                [self.target_positions], dtype=torch.long, device=device
            ),
        }


def iter_eval_windows(
    token_ids: Sequence[int],
    *,
    eval_tokens: int = 32768,
    context_length: int = 2048,
    stride: int = 512,
) -> Iterator[EvalWindow]:
    """token_ids 앞에서부터 eval_tokens개의 정답을 중복 없이 평가할 윈도를 반환합니다.

    처음에는 최대 context_length 길이를 사용하고, 이후 stride개씩
    새 정답을 채점합니다. 마지막 부분 윈도도 앞 문맥을 최대한 유지합니다.
    첫 토큰(위치 0)은 앞 문맥이 없으므로 채점하지 않습니다.
    채점에서는 구간 하나의 토큰만 넘겨 받아 쓰입니다(iter_segment_windows 참고).

    예) 토큰 4096개, context_length=2048, stride=512
        윈도 1: 입력 0~2047,    채점 1~2047   (2047개, 문맥 1~2047)
        윈도 2: 입력 512~2559,  채점 2048~2559 (512개, 문맥 1536~2047)
        ...
        윈도 5: 입력 2048~4095, 채점 3584~4095
    """
    if eval_tokens < 1:
        raise ValueError("eval_tokens는 1 이상이어야 합니다.")
    if context_length < 2 or not 1 <= stride < context_length:
        raise ValueError("context_length >= 2, 1 <= stride < context_length가 필요합니다.")
    if len(token_ids) < eval_tokens + 1:
        raise ValueError(
            f"정답 {eval_tokens}개에는 최소 {eval_tokens + 1}개 토큰이 필요하지만 "
            f"{len(token_ids)}개만 있습니다."
        )

    stop = eval_tokens + 1
    next_target = 1
    end = min(context_length, stop)
    while next_target < stop:
        start = max(0, end - context_length)
        positions = tuple(range(start, end))
        yield EvalWindow(
            input_ids=tuple(token_ids[start:end]),
            score_mask=tuple(position >= next_target for position in positions),
            target_positions=positions,
            start=start,
        )
        next_target = end
        end = min(end + stride, stop)


def iter_segment_windows(
    token_ids: Sequence[int],
    *,
    segment_size: int,
    context_length: int = 2048,
    stride: int = 512,
) -> Iterator[EvalWindow]:
    """전체 토큰을 segment_size개씩 겹치지 않게 잘라(마지막 남는 구간 포함) 구간마다 독립 문서로 창을 만듭니다.

    구간 안에서는 iter_eval_windows와 같이 첫 창 context_length, 이후 stride씩 밀며, 창은 구간 밖으로
    나가지 않습니다. 구간의 첫 토큰은 앞 문맥이 없어 채점하지 않고(BOS 없음), 위치는 문서 전체 기준입니다.

    예) segment_size=4096
        0번 구간: 토큰 0~4095    → 채점 1~4095    (4095개)
        1번 구간: 토큰 4096~8191 → 채점 4097~8191 (4095개). 토큰 0~4095는 보지 않음
    """
    if segment_size < 2:
        raise ValueError("segment_size는 2 이상이어야 합니다.")
    for segment, seg_start in enumerate(range(0, len(token_ids), segment_size)):
        seg = token_ids[seg_start:seg_start + segment_size]   # 이 구간의 토큰만 잘라냄
        if len(seg) < 2:            # 토큰 1개짜리 구간은 채점할 정답이 없음
            continue
        # 구간 안에서는 기존 윈도 규칙을 그대로 사용 (위치는 구간 기준 0부터)
        for window in iter_eval_windows(seg, eval_tokens=len(seg) - 1,
                                        context_length=context_length, stride=stride):
            # 구간 기준 위치에 구간 시작 위치를 더해 문서 전체 기준으로 바꿈
            yield EvalWindow(
                input_ids=window.input_ids,
                score_mask=window.score_mask,
                target_positions=tuple(p + seg_start for p in window.target_positions),
                start=window.start + seg_start,
                segment=segment,
            )


def prepare_data(
    *,
    model: str = "meta-llama/Llama-3.2-3B",
    dataset: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    eval_token_counts: Sequence[int] = DEFAULT_COUNTS,
    dataset_revision: str = "main",
    tokenizer_revision: str = "main",
    cache_dir: str | None = None,
) -> dict:
    """전체 split을 한 번 토큰화하고 전체 토큰과 메타데이터를 반환.

    eval_token_counts(구간 크기 목록)는 저장할 양을 정하지 않습니다. 가장 큰 구간 크기보다
    데이터가 짧지 않은지 검사하고, metadata에 기록하는 데만 씁니다.

    다운로드 캐시는 dataset/cache로 지정하고 HF_HOME/HF_TOKEN 인증은 유지합니다.
    캐시 환경변수가 라이브러리 import 전에 적용되도록 독립 프로세스로 실행하세요.
    revision을 커밋 해시로 지정하면 원격 자원도 고정할 수 있습니다.
    """
    # Hub의 저장소 조회도 캐시를 사용하므로 load_dataset의 cache_dir만
    # 지정하지 않고, 라이브러리를 불러오기 전에 Hub 캐시도 지정합니다.
    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else DEFAULT_DATA_DIR / "cache"
    hub_cache = cache_root / "hub"
    datasets_cache = cache_root / "datasets"
    for directory in (hub_cache, datasets_cache):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)

    from importlib.metadata import version
    from datasets import load_dataset
    from transformers import AutoTokenizer

    counts = sorted(set(eval_token_counts))
    if not counts or any(count < 1 for count in counts):
        raise ValueError("평가 토큰 수는 하나 이상의 양수여야 합니다.")
    rows = load_dataset(
        dataset, dataset_config, split=split,
        revision=dataset_revision, cache_dir=str(datasets_cache),
    )
    text = "\n\n".join(rows["text"])
    tokenizer = AutoTokenizer.from_pretrained(
        model, revision=tokenizer_revision, cache_dir=str(hub_cache),
    )
    ids = tokenizer(
        text, add_special_tokens=False, truncation=False,
        return_attention_mask=False, return_token_type_ids=False,
    )["input_ids"]
    required = counts[-1] + 1
    if len(ids) < required:
        raise ValueError(f"필요 토큰 {required:,}개, 실제 split 토큰 {len(ids):,}개")
    selected = ids      # split 전체를 저장 (예전에는 앞 32,769개만 저장했음)
    digest = hashlib.sha256(
        json.dumps(selected, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "metadata": {
            "format_version": 1,
            "dataset": dataset,
            "dataset_config": dataset_config,
            "split": split,
            "dataset_revision": dataset_revision,
            "dataset_fingerprint": rows._fingerprint,
            "tokenizer": model,
            "tokenizer_revision": tokenizer_revision,
            "tokenizer_commit": tokenizer.init_kwargs.get("_commit_hash"),
            "preprocessing": "join all rows with two newlines; keep empty rows; no added BOS/EOS",
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "token_ids_sha256": digest,
            "total_split_tokens": len(ids),
            "saved_input_tokens": len(selected),   # = total_split_tokens (eval_setup.py가 검사)
            "eval_token_counts": counts,
            "first_target_position": 1,
            "versions": {name: version(name) for name in ("datasets", "transformers", "tokenizers")},
        },
        "token_ids": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    parser.add_argument("--dataset", default="Salesforce/wikitext")
    parser.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--eval-token-counts", type=int, nargs="+", default=DEFAULT_COUNTS,
                        help="구간 크기 목록. 전체 토큰을 각 크기 N으로 겹치지 않게 잘라(마지막 남는 구간 포함) "
                             "구간마다 독립 문서로 채점. 여기서는 N별 창 수·정답 수만 미리 셉니다")
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--tokenizer-revision", default="main")
    parser.add_argument("--cache-dir", default=None,
                        help="캐시 루트 (기본: output-dir/cache)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="결과 폴더 (기본: data.py 옆 dataset)")
    args = parser.parse_args()
    if any(n < 1 for n in args.eval_token_counts):
        parser.error("평가 토큰 수는 양수여야 합니다.")
    if args.context_length < 2 or not 1 <= args.stride < args.context_length:
        parser.error("context_length >= 2, 1 <= stride < context_length가 필요합니다.")
    output = args.output_dir / "prepared_data.json"
    if output.exists():
        parser.error(f"기존 결과를 보존합니다. 다른 --output-dir을 지정하세요: {output}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(args.output_dir / "cache")
    print(f"결과 폴더: {args.output_dir.resolve()}", flush=True)
    print(f"캐시 폴더: {Path(cache_dir).expanduser().resolve()}", flush=True)

    print("데이터셋과 토크나이저 로딩 중 (모델 가중치는 다운로드하지 않음)", flush=True)
    prepared = prepare_data(
        model=args.model, dataset=args.dataset, dataset_config=args.dataset_config,
        split=args.split, eval_token_counts=args.eval_token_counts,
        dataset_revision=args.dataset_revision, tokenizer_revision=args.tokenizer_revision,
        cache_dir=cache_dir,
    )
    # 구간 크기 N마다 구간 수·정답 수·창 수를 미리 세어 metadata에 기록 (채점 전 확인용)
    # 예상값(토큰 289,076개): N=2K 142구간/정답 288,934/창 142 ... N=32K 9구간/정답 289,067/창 538
    plan = {}
    for size in prepared["metadata"]["eval_token_counts"]:
        scored = windows = 0
        segments = set()
        for window in iter_segment_windows(
            prepared["token_ids"], segment_size=size,
            context_length=args.context_length, stride=args.stride,
        ):
            scored += window.scored_tokens
            windows += 1
            segments.add(window.segment)
        plan[str(size)] = {"segments": len(segments), "scored_tokens": scored, "window_count": windows}
    prepared["metadata"].update(
        context_length=args.context_length, stride=args.stride, segment_plan=plan,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(prepared, stream, ensure_ascii=False, indent=2)
    print(f"저장: {output.resolve()}")
    print(f"입력 토큰 {len(prepared['token_ids']):,}개 (split 전체)")
    for size, p in plan.items():
        print(f"N={int(size):,}: 구간 {p['segments']}개 / 정답 {p['scored_tokens']:,}개 / 창 {p['window_count']}개")


if __name__ == "__main__":
    main()
