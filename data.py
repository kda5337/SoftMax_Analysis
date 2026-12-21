from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
import torch

from pathlib import Path
from typing import Iterator, Sequence


DEFAULT_COUNTS = (2048, 4096, 8192, 16384, 32768)
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "dataset"


@dataclass(frozen=True)
class EvalWindow:

    input_ids: tuple[int, ...]
    score_mask: tuple[bool, ...]
    target_positions: tuple[int, ...]
    start: int
    segment: int = 0

    @property
    def scored_tokens(self) -> int:
        return sum(self.score_mask)

    def as_tensors(self, device: str = "cpu") -> dict:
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
    if segment_size < 2:
        raise ValueError("segment_size는 2 이상이어야 합니다.")
    for segment, seg_start in enumerate(range(0, len(token_ids), segment_size)):
        seg = token_ids[seg_start:seg_start + segment_size]
        if len(seg) < 2:
            continue
        for window in iter_eval_windows(seg, eval_tokens=len(seg) - 1,
                                        context_length=context_length, stride=stride):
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
    selected = ids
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
            "saved_input_tokens": len(selected),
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
        cache_dir=cache_dir,)
    plan = {}
    for size in prepared["metadata"]["eval_token_counts"]:
        scored = windows = 0
        segments = set()
        for window in iter_segment_windows(
            prepared["token_ids"], segment_size=size,
            context_length=args.context_length, stride=args.stride,):
            scored += window.scored_tokens
            windows += 1
            segments.add(window.segment)
        plan[str(size)] = {"segments": len(segments), "scored_tokens": scored, "window_count": windows}
    prepared["metadata"].update(
        context_length=args.context_length, stride=args.stride, segment_plan=plan,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(prepared, stream, ensure_ascii=False, indent=2)
    print(f"저장: {output.resolve()}")
    print(f"입력 토큰 {len(prepared['token_ids']):,}개 (split 전체)")
    for size, p in plan.items():
        print(f"N={int(size):,}: 구간 {p['segments']}개 / 정답 {p['scored_tokens']:,}개 / 창 {p['window_count']}개")


if __name__ == "__main__":
    main()
