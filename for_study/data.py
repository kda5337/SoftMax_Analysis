# 역할: WikiText test 데이터 **전체**를 Llama 토큰으로 변환해 저장하고,
# FP16/FTZ 비교에 쓸 평가 입력(구간)을 만드는 규칙을 담습니다.
#
# 용어
#   구간(segment) : 전체 토큰을 N개씩 겹치지 않게 자른 단위. N = 2K, 4K, 8K, 16K, 32K (K=1024).
#                   마지막에 남는 짧은 구간도 포함합니다.
#   입력 단위     : 구간 하나 전체를 모델에 한 번에 넣습니다 (N=4K면 토큰 0~4095를 한 번에).
#                   구간 안을 다시 창으로 나누거나 밀지 않습니다(stride 없음).
#
# 구간은 서로 독립된 문서처럼 다룹니다(구간 경계에서 문맥이 끊김).
#   - 모델은 구간 안의 토큰만 보므로 다음 구간은 앞 구간의 토큰을 보지 않습니다.
#   - BOS/EOS를 추가하지 않으므로 각 구간의 첫 토큰은 앞 문맥이 없어 채점하지 않고 입력으로만 씁니다.
#     그래서 꽉 찬 구간 하나에서 채점하는 정답은 N-1개이고, 각 정답은 구간 안의 앞 토큰을 모두 봅니다.
#
# 모델 로딩과 FTZ는 하지 않습니다. 빈 줄을 유지하여 text 행을 '\n\n'으로 연결합니다.
# 실행: python data.py --output-dir dataset_full --cache-dir dataset/cache
# 기본 저장: 이 파일 옆 dataset/cache/{hub,datasets}, dataset/prepared_data.json
# GPU는 필요하지 않습니다. 토큰 ID는 정수이므로 FP16으로 변환하지 않습니다.
"""재현 가능한 WikiText 토큰 준비 및 구간별 batch size 1 평가 입력 (구간 전체를 한 번에)."""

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

    input_ids: tuple[int, ...]          # 모델에 넣는 토큰 = 구간 전체 (최대 N개)
    score_mask: tuple[bool, ...]        # True = 이 위치의 토큰을 정답으로 채점 (첫 토큰만 False)
    target_positions: tuple[int, ...]   # 각 토큰의 문서 전체 기준 위치
    start: int                          # 구간 첫 토큰의 문서 전체 기준 위치
    segment: int = 0                    # 구간 번호 (0부터)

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


def iter_segment_windows(
    token_ids: Sequence[int],
    *,
    segment_size: int,
) -> Iterator[EvalWindow]:
    """전체 토큰을 segment_size개씩 겹치지 않게 잘라(마지막 남는 구간 포함) 구간마다 입력 1개를 만듭니다.

    구간 전체가 모델에 한 번에 들어가는 입력입니다(구간 안을 창으로 나누지 않음).
    구간의 첫 토큰은 앞 문맥이 없어 채점하지 않고(BOS 없음), 위치는 문서 전체 기준입니다.
    (이름의 window는 예전 코드와 결과 파일 이름을 맞추려고 남겨 둔 것이며, 지금은 창 1개 = 구간 1개)

    예) segment_size=4096
        0번 구간: 입력 0~4095    → 채점 1~4095    (4095개, 문맥 1~4095)
        1번 구간: 입력 4096~8191 → 채점 4097~8191 (4095개). 토큰 0~4095는 보지 않음
        마지막 구간: 입력 286720~289075 (2,356개) → 채점 286721~289075 (2,355개)
    """
    if segment_size < 2:
        raise ValueError("segment_size는 2 이상이어야 합니다.")
    for segment, seg_start in enumerate(range(0, len(token_ids), segment_size)):
        seg = token_ids[seg_start:seg_start + segment_size]   # 이 구간의 토큰만 잘라냄
        if len(seg) < 2:            # 토큰 1개짜리 구간은 채점할 정답이 없음
            continue
        yield EvalWindow(
            input_ids=tuple(seg),                                       # 구간 전체가 입력
            score_mask=(False,) + (True,) * (len(seg) - 1),             # 첫 토큰만 채점 제외
            target_positions=tuple(range(seg_start, seg_start + len(seg))),  # 문서 전체 기준 위치
            start=seg_start,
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
                             "구간 전체를 모델에 한 번에 넣어 채점. 여기서는 N별 구간 수·정답 수만 미리 셉니다")
    parser.add_argument("--dataset-revision", default="main")
    parser.add_argument("--tokenizer-revision", default="main")
    parser.add_argument("--cache-dir", default=None,
                        help="캐시 루트 (기본: output-dir/cache)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="결과 폴더 (기본: data.py 옆 dataset)")
    args = parser.parse_args()
    if any(n < 1 for n in args.eval_token_counts):
        parser.error("평가 토큰 수는 양수여야 합니다.")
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
    # 구간 크기 N마다 구간 수(= 모델 실행 횟수)·정답 수를 미리 세어 metadata에 기록 (채점 전 확인용)
    # 예상값(토큰 289,076개): 정답 = 전체 토큰 - 구간 수
    #   N=2K 142구간/288,934, 4K 71/289,005, 8K 36/289,040, 16K 18/289,058, 32K 9/289,067
    plan = {}
    for size in prepared["metadata"]["eval_token_counts"]:
        scored = windows = 0
        segments = set()
        for window in iter_segment_windows(prepared["token_ids"], segment_size=size):
            scored += window.scored_tokens
            windows += 1
            segments.add(window.segment)
        plan[str(size)] = {"segments": len(segments), "scored_tokens": scored, "window_count": windows}
    prepared["metadata"].update(segment_plan=plan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(prepared, stream, ensure_ascii=False, indent=2)
    print(f"저장: {output.resolve()}")
    print(f"입력 토큰 {len(prepared['token_ids']):,}개 (split 전체)")
    for size, p in plan.items():
        print(f"N={int(size):,}: 구간 {p['segments']}개 (= 모델 실행 횟수) / 정답 {p['scored_tokens']:,}개")


if __name__ == "__main__":
    main()
