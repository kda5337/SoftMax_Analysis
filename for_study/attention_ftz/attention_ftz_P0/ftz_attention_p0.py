# ============================================================================
# ftz_attention_p0.py : 2차 FTZ로 잃는 확률 P0 측정 + 1/(1-P0) 재정규화 attention 함수 + 등록
# ----------------------------------------------------------------------------
# attention_ftz/ftz_attention.py와 같은 계산·같은 형식이며, 다음이 다르다.
#   - 1차(e) FTZ는 모든 모드에서 끈다 (2차 FTZ의 손실만 본다)
#   - P0(줄마다 2차 FTZ가 지우는 확률의 합)를 계산하고, 재정규화 모드를 추가했다
#   - X(2차 FTZ 직전 확률값)의 정확한 분포, P0 통계, 토큰·층·head별 P0를 모은다
#   기존 파일은 건드리지 않으며, 등록 이름이 달라 같은 프로세스에서 함께 import해도 충돌하지 않는다.
#
# 등록하는 이름 (모드)
#   "fp16_attn_p0_noftz"   → attn_noftz       : FTZ 끔. P0 = 2차 FTZ를 켰다면 잃었을 양 (기준)
#   "fp16_attn_p0_prob"    → attn_ftz_prob    : 2차(p) FTZ만. 줄의 합 = 1 − P0
#   "fp16_attn_p0_prob_rn" → attn_ftz_prob_rn : 2차 FTZ 후 × 1/(1−P0). 줄의 합 = 1 (rn = renormalize)
#
# attention softmax 단계 (한 줄 = 한 head의 한 query, 축은 키 방향)
#   1. s − max(s)                FP32 → FP16 반올림
#   2. e = exp(·)                FP16   (1차 FTZ 없음. 0 < e < 2^-14 개수만 셈 = sub_exp)
#   3. S = Σe                    내부 FP32 → FP16
#   4. X = e / S                 FP32로 나눈 뒤 FP16       ← X 분포, P0를 여기서 잰다
#      P0 = Σ{X | 0 < X < 2^-14}  (FP16 값을 FP32로 합산)
#   5. [prob]    2차 FTZ: 0 < X < 2^-14 → 0
#   6. [prob_rn] 2차 FTZ 후 p × 1/(1 − P0)   (FP32로 곱한 뒤 FP16)
#   noftz·prob 모드의 계산은 기존 fp16_attn·fp16_attn_ftz_prob와 비트 단위로 같다 (check_attention_p0.py ①).
#
# 통계 (STATS, GPU 텐서로 누적. 조각마다 bincount가 한 번 동기화함)
#   층마다 (모드별):
#     sub_exp, sub_prob : 0 < e < 2^-14, 0 < X < 2^-14 인 수 (기존과 같은 정의)
#     x_pmf             : X의 FP16 비트 패턴(0x0000=0 ~ 0x3C00=1.0, 15,361개)별 개수 → X의 정확한 분포
#                         조각 [begin:end, :end] 안의 causal 자리(정확히 0)는 여기서 뺀다
#                         (조각마다 헤드 × C(C−1)/2개) → 층 합계 = 유효 가중치 수 (헤드 × Σ L(L+1)/2)
#     p0_rows, p0_sum, p0_sumsq, p0_max, p0_zero : P0의 줄 수, 합, 제곱합, 최댓값, P0=0인 줄 수
#     p0_hist           : log10(P0) 히스토그램 (−8~0, 160칸). P0=0인 줄은 범위 밖이라 들어가지 않음
#                         (양수 P0의 최솟값은 FP16 최소 subnormal 2^-24 ≈ 6e-8 > 1e-8)
#     p0_pos_sum/cnt    : query 위치 1024개 단위로 묶은 P0 합과 줄 수 → 위치별 평균
#   forward 한 번마다 (STATS.keep_rows가 True일 때):
#     rows[층] = [head, L] P0  → eval이 꺼내 토큰·층·head별 P0 파일로 저장
#
# 마스크·메모리: 기존과 같다 (causal을 직접 처리, query를 ATTN_CHUNK줄씩 계산).
#   X 분포 계산에 조각 크기만큼의 int32 임시 텐서가 더 필요하다
#   (N=32K, chunk=256 마지막 조각: 24×256×32,768×4바이트 ≈ 0.8GB). 부족하면 --attn-chunk 128.
# ============================================================================
# [공부용 설명] 이 파일 한눈에 보기
#   - transformers의 LlamaAttention은 층마다 attention 함수를 이름으로 찾아 부른다
#     (model.config._attn_implementation). 여기서 만든 fp16_ftz_attention을 세 이름으로 등록하면,
#     eval이 model.set_attn_implementation(이름)으로 28개 층 전체를 한 번에 바꿀 수 있다.
#   - 세 모드는 같은 함수이며 ftz_prob, renorm 두 스위치만 다르다 (functools.partial로 고정).
#   - 텐서 모양 (Llama-3.2-3B, 구간 길이 L, 조각 C줄):
#       query [1, 24, L, 128], key/value [1, 8, L, 128] → repeat_kv로 [1, 24, L, 128]
#       점수 s, X, p : [1, 24, C, end]   (end = 조각 마지막 줄 + 1, causal이라 뒤쪽 키는 필요 없음)
#       P0          : [1, 24, C]        (줄마다 하나)
#   - 왜 P0를 2차 FTZ 전에 재나: FTZ 후에는 지워진 값이 0이라 얼마를 잃었는지 알 수 없다.
#     또 1 − Σp로 재면 FTZ와 무관한 FP16 반올림 오차(줄 합이 원래 1에서 약간 벗어남)가 섞인다.
#   - 왜 재정규화를 FP32로 곱하나: FP16은 1 근처 간격이 2^-10 ≈ 1e-3이라 1/(1−P0)를 FP16으로 만들면
#     P0 < 약 5e-4에서 배율이 그냥 1이 된다. FP32로 곱해도 결과를 FP16으로 되돌릴 때
#     p·P0가 p의 반 간격(상대 약 2^-12 ≈ 2.4e-4)보다 작으면 값이 바뀌지 않는다.
#     → P0가 아주 작은 줄에서는 재정규화가 사실상 아무 일도 하지 않는다 (FP16의 한계, 버그 아님).
#   - for_study 폴더에서 실행하면 COMMON = for_study 이므로 결과는 for_study/results/ 아래에 생긴다.
from __future__ import annotations

from collections import namedtuple
from functools import partial
from pathlib import Path
import sys

import torch
from transformers import AttentionInterface
from transformers.models.llama.modeling_llama import repeat_kv

# 프로젝트 폴더(공통 파일 ftz_rule.py 위치)를 import 경로에 추가
_COMMON = str(Path(__file__).resolve().parent.parent.parent)
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)

from ftz_rule import subnormal_mask  # noqa: E402

# [공부용] FP16 비트 구조: 부호 1비트 | 지수 5비트 | 가수 10비트
#   0x0000 = 0.0, 0x0001 = 2^-24 (가장 작은 subnormal), 0x03FF = 2^-14 − 2^-24 (가장 큰 subnormal)
#   0x0400 = 2^-14 (가장 작은 정상수 = tiny, FTZ 기준), 0x3C00 = 1.0
#   양수 FP16은 비트 패턴을 정수로 읽은 순서와 값의 크기 순서가 같다 → 비트 패턴별 개수 = 값별 개수 = 정확한 분포
SOFTMAX_DTYPE = torch.float16                     # attention softmax 정밀도 (FTZ 기준 tiny = 2^-14)
X_BINS = 0x3C00 + 1                               # FP16 비트 패턴 0(0.0) ~ 0x3C00(1.0) → 15,361칸
X_SUB_END = 0x0400                                # 비트 1 ~ 0x03FF = subnormal (0 < X < 2^-14)
P0_LOG_MIN, P0_LOG_MAX, P0_BINS = -8.0, 0.0, 160  # log10(P0) 히스토그램 범위 (0.05 간격)
POS_BUCKET, POS_BINS = 1024, 32                   # 위치별 P0: 1024개씩, 최대 32K

# 조건 표: --conditions에 쓰는 이름 → (결과 라벨, 등록 이름, 2차 FTZ, 재정규화, 단계, 설명)
# [공부용] 1차(e) FTZ 스위치는 일부러 없앴다. 이 실험은 '2차 FTZ로 잃는 확률'만 보기 때문이다.
#   참고: 1차 FTZ는 합을 1에서 빼지 않는다 (e를 지운 뒤 S = Σe로 나누므로 자동으로 다시 정규화됨).
Condition = namedtuple("Condition", "label name ftz_prob renorm stages meaning")
CONDITIONS = {
    "noftz":       Condition("attn_noftz",       "fp16_attn_p0_noftz",   False, False, "none",
                             "attention softmax FP16, FTZ 끔. P0는 2차 FTZ를 켰다면 잃었을 양"),
    "ftz_prob":    Condition("attn_ftz_prob",    "fp16_attn_p0_prob",    True,  False, "prob",
                             "attention softmax FP16, 2차(p) FTZ만. 줄의 합 = 1 - P0"),
    "ftz_prob_rn": Condition("attn_ftz_prob_rn", "fp16_attn_p0_prob_rn", True,  True,  "prob_rn",
                             "attention softmax FP16, 2차(p) FTZ 후 1/(1-P0)로 재정규화. 줄의 합 = 1"),
}
DEFAULT_CONDITIONS = ("noftz", "ftz_prob", "ftz_prob_rn")
NAME_NOFTZ, LABEL_NOFTZ = CONDITIONS["noftz"].name, CONDITIONS["noftz"].label
ATTN_CHUNK = 256                                  # query를 나누는 줄 수 (configure()로 바꿈)


# ----------------------------------------------------------------------------
# AttnStats : 조건·층별 통계 누적 + forward 한 번의 줄별 P0 보관
#   add()는 키 이름대로 더한다. 이름이 _max로 끝나면 최댓값을 취한다.
# ----------------------------------------------------------------------------
# [공부용] 누적 방식
#   조각마다 chunk_stats()가 {키: 텐서}를 만들고, add()가 같은 키끼리 더한다.
#   예) 조각 1의 p0_sum = 0.3, 조각 2의 p0_sum = 0.5 → slot['p0_sum'] = 0.8
#       p0_max는 더하지 않고 큰 쪽을 남긴다 (이름이 _max로 끝나는 키).
#   값은 GPU 텐서로 두고 .item()을 부르지 않아, 매 조각마다 CPU가 GPU를 기다리지 않는다.
#   as_dict()에서 마지막에 한 번만 CPU로 가져온다.
class AttnStats:
    def __init__(self) -> None:
        self.counts: dict = {}   # {조건: {층: {키: 텐서}}}
        self.keep_rows = False   # True면 forward마다 층별 [head, L] P0를 rows에 남긴다
        self.rows: dict = {}     # {층: [head, L] FP32 텐서} (마지막 forward)

    def reset(self) -> None:
        self.counts, self.rows = {}, {}

    def add(self, label: str, layer: int, vals: dict) -> None:
        slot = self.counts.setdefault(label, {}).setdefault(layer, {})
        for key, v in vals.items():
            if key not in slot:
                slot[key] = v.clone()
            elif key.endswith("_max"):
                slot[key] = torch.maximum(slot[key], v)
            else:
                slot[key] += v

    # 마지막 forward의 줄별 P0를 꺼내고 비운다
    def take_rows(self) -> dict:
        rows, self.rows = self.rows, {}
        return rows

    # {조건: {층 번호(문자열): {키: 숫자 또는 리스트}}} (여기서 한 번만 CPU로 가져옴)
    def as_dict(self) -> dict:
        def conv(v):
            return v.item() if v.dim() == 0 else v.tolist()
        return {label: {str(layer): {k: conv(v) for k, v in c.items()}
                        for layer, c in sorted(layers.items())}
                for label, layers in self.counts.items()}


STATS = AttnStats()


def configure(*, attn_chunk: int) -> None:
    global ATTN_CHUNK
    if attn_chunk < 1:
        raise ValueError("attn_chunk는 양수여야 합니다.")
    ATTN_CHUNK = attn_chunk


# ----------------------------------------------------------------------------
# fp16_softmax : attention 점수 s [..., 키 수] → (p, X, sub_exp, sub_prob, P0)
#   s는 FP32이며 causal 자리는 −inf. p = 실제로 V에 곱할 확률, X = 2차 FTZ 직전 확률
#   P0 [..., 1 없음] = 줄마다 0 < X < 2^-14 인 X의 합 (FP32)
# ----------------------------------------------------------------------------
# [공부용] 반환값 5개
#   p        : 실제로 V에 곱할 확률 (모드에 따라 X 그대로 / FTZ 후 / FTZ+재정규화)
#   x        : X = 2차 FTZ 직전 확률. 세 모드에서 같은 방식으로 계산되므로 X 분포를 모드끼리 비교할 수 있다
#   sub_exp  : 0 < e < 2^-14 위치 (1차 FTZ를 했다면 지워졌을 e, 세기만 함)
#   sub_prob : 0 < X < 2^-14 위치 (2차 FTZ 대상)
#   p0       : 줄마다 sub_prob 위치의 X 합
#   noftz 모드에서는 p와 x가 같은 텐서다 (복사하지 않음).
def fp16_softmax(s: torch.Tensor, ftz_prob: bool, renorm: bool):
    m = s.amax(dim=-1, keepdim=True)                     # 자기 자신(대각선)은 항상 유효 → 유한
    e = torch.exp((s - m).to(SOFTMAX_DTYPE))             # 1~2단계 (−inf → 0)
    sub_exp = subnormal_mask(e)                          # 세기만 (1차 FTZ 없음)
    total = e.sum(dim=-1, keepdim=True, dtype=torch.float32).to(SOFTMAX_DTYPE)   # 3단계 (≥ 1)
    x = (e.float() / total.float()).to(SOFTMAX_DTYPE)    # 4단계: X
    del e
    sub_prob = subnormal_mask(x)
    # [공부용] ~sub_prob = subnormal이 아닌 위치 → 0으로 채우면 subnormal X만 남고, 그 합이 P0.
    #   FP16 텐서를 그대로 두고 합만 FP32로 (dtype=torch.float32) 하면 FP32 복사본을 만들지 않아 메모리가 덜 든다.
    p0 = x.masked_fill(~sub_prob, 0.0).sum(dim=-1, dtype=torch.float32)          # 줄마다 P0
    p = x
    if ftz_prob:
        p = x.masked_fill(sub_prob, 0.0)                 # 5단계: 2차 FTZ
        if renorm:                                       # 6단계: 합을 다시 1로 (FP32로 곱함)
            # [공부용] scale [1, 24, C] → unsqueeze(-1)로 [1, 24, C, 1] 이 되어 키 방향 전체에 같은 배율이 곱해진다.
            #   지워진 칸은 0 × 배율 = 0 으로 남고, 남은 칸은 원래 2^-14 이상이었고 배율 ≥ 1이므로 새 subnormal은 생기지 않는다.
            scale = 1.0 / (1.0 - p0).clamp_min(2.0 ** -14)   # 줄 전체가 지워지는 극단적 경우 대비
            p = (p.float() * scale.unsqueeze(-1)).to(SOFTMAX_DTYPE)
    return p, x, sub_exp, sub_prob, p0


# ----------------------------------------------------------------------------
# chunk_stats : query 조각 하나의 통계 (STATS.add에 그대로 넘김)
#   x [1, H, C, K] FP16, p0 [1, H, C], rows [C] = 조각 안 query의 구간 내 위치
# ----------------------------------------------------------------------------
# [공부용] 여기서 쓰는 PyTorch 함수
#   bincount(t, minlength=n) : 정수 t의 각 값이 몇 번 나왔는지 [n] 길이로 센다 (결과 길이를 정하려고 GPU 동기화 1번)
#   histc(t, bins, min, max) : 실수 t를 [min, max] 구간을 bins칸으로 나눠 센다. 범위 밖 값은 버린다
#   index_add_(0, idx, src)  : out[idx[i]] += src[i] (같은 칸에 여러 번 더해도 됨)
# [공부용] causal 자리 빼기 (x_pmf[0] -= ...)
#   조각은 query 줄 begin~end−1, 키 0~end−1 직사각형이다. 그중 키가 query보다 뒤인 자리(−inf → X=0)는
#   줄 begin+i에서 (end−1) − (begin+i) 개 → 조각 전체 합 = 0+1+...+(C−1) = C(C−1)/2 개, head마다.
#   이 수를 빼면 0번 칸에는 '진짜로 0이 된 확률'만 남고, 층 전체 합 = 헤드 × Σ L(L+1)/2 = 유효 가중치 수.
#   (처음 버전은 이것을 eval에서 L(L−1)/2로 한 번에 빼서 틀렸다. 조각 밖 자리는 애초에 계산하지 않기 때문)
def chunk_stats(x, sub_exp, sub_prob, p0, rows) -> dict:
    dev = x.device
    heads = p0.shape[1]
    bits = x.view(torch.int16).flatten().to(torch.int32)          # X ≥ 0 이므로 비트 패턴 0 ~ 0x3C00
    x_pmf = torch.bincount(bits, minlength=X_BINS)
    del bits
    c = rows.numel()
    x_pmf[0] -= heads * (c * (c - 1) // 2)    # 조각 안 causal 자리(정확히 0) 제외 → 합 = 유효 가중치 수
    bucket = (rows // POS_BUCKET).clamp_max(POS_BINS - 1)
    pos_sum = torch.zeros(POS_BINS, dtype=torch.float64, device=dev).index_add_(
        0, bucket, p0[0].sum(0, dtype=torch.float64))
    pos_cnt = torch.zeros(POS_BINS, dtype=torch.int64, device=dev).index_add_(
        0, bucket, torch.full_like(bucket, heads))
    p0d = p0.double()
    return {
        "sub_exp": sub_exp.sum(), "sub_prob": sub_prob.sum(),
        "x_pmf": x_pmf,
        "p0_rows": torch.tensor(p0.numel(), dtype=torch.int64, device=dev),
        "p0_sum": p0d.sum(), "p0_sumsq": (p0d * p0d).sum(),
        "p0_max": p0.max(), "p0_zero": (p0 == 0).sum(),
        "p0_hist": torch.histc(torch.log10(p0.clamp_min(1e-30)), bins=P0_BINS,
                               min=P0_LOG_MIN, max=P0_LOG_MAX).long(),
        "p0_pos_sum": pos_sum, "p0_pos_cnt": pos_cnt,
    }


# ----------------------------------------------------------------------------
# fp16_ftz_attention : transformers가 층마다 부르는 attention 함수
#   입력: query [1, 24, L, 128] (RoPE 적용 후), key/value [1, 8, L, 128] (GQA), attention_mask=None
#   반환: (출력 [1, L, 24, 128], None)  ← sdpa와 같은 모양
# ----------------------------------------------------------------------------
# [공부용] row_p0 : 이번 forward의 이 층에서 줄마다 P0 [head, L]. 조각을 돌며 [:, begin:end]를 채운다.
#   STATS.keep_rows가 켜졌을 때만 만든다 (check 스크립트 등에서는 메모리를 아끼려고 끔).
#   N=32K 기준 24 × 32,768 × 4바이트 ≈ 3MB × 28층 ≈ 88MB → GPU 메모리 부담은 작다.
def fp16_ftz_attention(module, query, key, value, attention_mask, scaling, dropout=0.0,
                       *, ftz_prob: bool, renorm: bool, label: str, **kwargs):
    if key.shape[2] != query.shape[2]:
        raise RuntimeError("KV cache 사용(query와 key 길이가 다름)은 지원하지 않습니다. use_cache=False로 실행하세요.")
    if query.shape[0] != 1:
        raise RuntimeError("배치 크기 1만 지원합니다.")
    k = repeat_kv(key, module.num_key_value_groups)      # 8헤드 → 24헤드
    v = repeat_kv(value, module.num_key_value_groups)
    heads, length = query.shape[1], query.shape[2]
    out = torch.empty_like(query)
    cols = torch.arange(length, device=query.device)
    row_p0 = (torch.empty(heads, length, dtype=torch.float32, device=query.device)
              if STATS.keep_rows else None)

    for begin in range(0, length, ATTN_CHUNK):
        end = min(begin + ATTN_CHUNK, length)
        q = query[:, :, begin:end]                       # [1, 24, C, 128]
        kk, vv = k[:, :, :end], v[:, :, :end]            # causal: 조각 마지막 줄까지의 키만 필요

        # 점수: FP16 행렬곱(GPU 내부 누적 FP32) → FP32 → scale
        s = torch.matmul(q, kk.transpose(2, 3)).float() * scaling   # [1, 24, C, end]
        if attention_mask is not None:                   # 등록 이름에서는 None. 혹시 4D 마스크가 오면 더함
            s = s + attention_mask[:, :, begin:end, :end].float()
        rows = cols[begin:end]
        s = s.masked_fill(cols[:end][None, :] > rows[:, None], float("-inf"))   # 자기보다 뒤의 키 → −inf
        p, x, sub_exp, sub_prob, p0 = fp16_softmax(s, ftz_prob, renorm)
        del s
        STATS.add(label, module.layer_idx, chunk_stats(x, sub_exp, sub_prob, p0, rows))
        if row_p0 is not None:
            row_p0[:, begin:end] = p0[0]
        del x, sub_exp, sub_prob, p0
        out[:, :, begin:end] = torch.matmul(p.to(vv.dtype), vv)    # 확률 × value
        del p

    if row_p0 is not None:
        STATS.rows[module.layer_idx] = row_p0
    return out.transpose(1, 2).contiguous(), None


# CONDITIONS의 모든 이름 등록 (이 파일을 import할 때 한 번). 같은 함수에서 ftz_prob·renorm만 다르다.
for _c in CONDITIONS.values():
    AttentionInterface.register(_c.name, partial(fp16_ftz_attention, ftz_prob=_c.ftz_prob,
                                                 renorm=_c.renorm, label=_c.label))
