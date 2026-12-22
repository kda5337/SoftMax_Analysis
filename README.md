# SoftMax_Analysis

언어모델 **Llama 3.2 3B**가 다음 단어를 고를 때, 아주 작은 확률을 0으로 바꾸면(**FTZ**, Flush-To-Zero) 모델의 예측 성능이 얼마나 달라지는지 측정하는 프로젝트입니다.

📊 **흐름도 모음 (코드 구조와 계산 순서를 그림으로 정리):** https://claude.ai/artifact/Sb761YGn4rwCUheuKJGAVK

---

## 1. 프로젝트 목적

Llama는 다음 단어를 예측할 때 어휘 **128,256개** 모두에 확률을 매깁니다. FP16(16비트 실수)으로 계산하면 확률 대부분이 아주 작은 값이 되고, 하드웨어나 설정에 따라 **2⁻¹⁴(약 0.000061)보다 작은 값이 0으로 바뀔 수 있습니다**(FTZ).

이 프로젝트는 그런 일이 일어났을 때 다음 두 가지를 측정합니다.

- 모델이 정답 단어에 매기는 확률과 예측 점수(perplexity)가 얼마나 변하는가
- 정답 단어의 확률 자체가 0이 되는 경우가 얼마나 자주 생기는가

FTZ는 **모델의 가중치(파라미터)에는 적용하지 않습니다.** 모델이 계산한 점수(logits)로 확률을 만드는 도중의 두 값, 지수값 e_i와 확률 p_i에만 적용합니다.

---

## 2. 폴더 구성: `for_study/`와 나머지 코드

| 위치 | 내용 | 용도 |
|---|---|---|
| `for_study/` | 코드마다 **설명 주석**이 달린 사본 | **공부용.** 코드를 이해하려면 여기를 보세요. |
| 그 밖의 `.py` 파일 | `for_study/`와 **동작이 같은 코드**에서 주석과 설명 문구만 모두 지운 것 | **실행용.** 실제 실행은 이 파일들로 합니다. |

- `for_study/`에는 그 밖에도 계산 순서 설명(`R(e^{z_i})_Softmax_Apply.md`), 서버 실행 안내(`Tmux_Guide.md`), 결과 그림 해설(`result_analyze.md`)이 있습니다.
- `for_study/` 안에는 `config.yaml`, `dataset/`, `tmux_ftz.sh`, `run_segments.sh`가 없습니다. 그래서 **실행은 항상 프로젝트 맨 위 폴더에서** 합니다.

---

## 3. 데이터셋

| 항목 | 값 |
|---|---|
| 데이터셋 | WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `test` 분할) |
| 내용 | 위키백과 문서 글. 줄을 이어 붙여 하나의 긴 글로 만듭니다. |
| 토큰화 | Llama 3.2의 단어 사전(토크나이저)으로 글을 숫자(토큰)로 바꿉니다. |
| 사용하는 양 | `test` 분할 **전체** (289,076개 토큰) |
| 저장 파일 | `dataset_full/prepared_data.json` (토큰 목록 + 검증용 sha256 해시). 예전 `dataset/prepared_data.json`은 앞 32,769개만 들어 있어 지금 코드에서는 쓸 수 없습니다. |

### 구간

채점은 긴 글을 **구간**으로 자르고, **구간 하나를 모델에 한 번에** 넣어 진행합니다.

| 용어 | 뜻 |
|---|---|
| **구간** (segment) | 전체 토큰을 N개씩 겹치지 않게 자른 단위. N = 2K, 4K, 8K, 16K, 32K (K = 1,024). 마지막에 남는 짧은 구간도 포함합니다. **구간 전체(최대 N개 토큰)가 모델 입력 1개입니다.** 구간 안을 다시 창으로 나누거나 밀지(stride) 않습니다. |

- **구간은 서로 독립된 문서로 다룹니다.** 모델은 구간 안의 토큰만 보므로, 다음 구간은 앞 구간의 토큰을 보지 않습니다.
- **구간 안에서는 각 정답이 앞 토큰을 모두 봅니다.** 예를 들어 N = 4K 구간의 마지막 정답은 앞 토큰 4,094개를 봅니다. 그래서 N이 클수록 모델이 보는 문맥이 길어집니다.
- **구간의 첫 토큰은 채점하지 않습니다.** BOS를 붙이지 않아서 첫 토큰은 앞 문맥이 없기 때문입니다. 그래서 꽉 찬 구간 하나에서 채점하는 정답은 N − 1개입니다.
- 각 정답은 정확히 한 번씩만 채점합니다.
- N마다 모델 입력이 달라지므로, **N 하나당 모델을 한 번씩, 총 5번 실행합니다.** 한 번 실행할 때 모델은 구간 수만큼 돌아갑니다.

| N | 구간 수 (= 모델 실행 횟수) | 채점하는 정답 |
|---|---|---|
| 2K | 142 (마지막 308 토큰) | 288,934 |
| 4K | 71 (마지막 2,356 토큰) | 289,005 |
| 8K | 36 (마지막 2,356 토큰) | 289,040 |
| 16K | 18 (마지막 10,548 토큰) | 289,058 |
| 32K | 9 (마지막 26,932 토큰) | 289,067 |

예) N = 4K의 0번 구간은 토큰 0~4,095입니다. 이 4,096개를 모델에 한 번에 넣어 정답 1~4,095를 채점합니다(4,095개). 1번 구간(토큰 4,096~8,191)은 토큰 0~4,095를 보지 않고 따로 한 번 실행합니다.

> **GPU 메모리:** 구간 전체의 점수(logits)를 한 번에 만들므로 N = 32K에서는 logits만 약 8.4 GB(32,768 × 128,256 × 2바이트)입니다. H100(80 GB) 기준으로 설계했습니다.

---

## 4. 채점 기준

### 무엇을 비교하나

모델 출력(logits)은 한 번만 만들고, 같은 출력으로 확률을 세 가지 방법으로 계산해 비교합니다. 세 조건이 쓰는 모델 계산은 같으므로, 결과 차이는 확률 계산 방식에서만 생깁니다.

| 조건 이름 | 뜻 |
|---|---|
| `ref_fp32` | **정확한 PPL(기준).** FP32 log_softmax: NLL = logsumexp(z) − z_정답. 확률을 따로 만들지 않으므로 0이 되지 않고, 항상 유한합니다. |
| `no_ftz` | FP16 softmax를 단계별로 계산하고 FTZ는 끕니다. FP16 지수값이 2⁻²⁴보다 작아지면(z − m < 약 −16.6) 0이 되므로, FTZ 없이도 정답 확률이 0이 될 수 있습니다. |
| `exp_post_ftz` | `no_ftz`와 같은 계산에 FTZ를 두 번 겁니다. **1차**는 지수값 e_i, **2차**는 확률 p_i이고, 2⁻¹⁴보다 작은 양수를 0으로 바꿉니다. |

### 정답이란

채점할 때 모델은 단어를 **생성하지 않습니다.** 위치마다 **실제 문장의 다음 단어**가 정답이고, 모델이 그 정답에 매긴 확률을 기록합니다.

### PPL 계산

```
NLL_t = −ln p(정답_t)            (FP16 조건은 남은 확률 합으로 나눈 뒤, 즉 재정규화 후)
PPL   = exp( Σ NLL_t / 정답 수 )
```

정답 확률이 0인 위치가 하나라도 있으면, NLL이 무한대이므로 PPL도 무한대(inf)입니다.

| 요소 | 뜻 |
|---|---|
| **`ppl[조건]`** | 모든 정답으로 계산한 PPL. inf이면 JSON에는 `null`로 저장됩니다. `ref_fp32`는 항상 유한합니다. |
| **`zero_targets[조건]`**, `zero_rate[조건]` | 정답 확률이 0이 된 위치의 수와 비율. `ref_fp32`는 항상 0입니다. |
| **`ppl_finite[조건]`** | 세 조건 **모두** 정답 확률이 0이 아닌 위치(`finite_tokens`개)만으로 계산한 PPL. 세 조건이 같은 정답 집합을 쓰므로 서로 비교할 수 있습니다. |

위 값은 N 전체(`overall`)와 구간마다(`segments`) 계산합니다. `aggregate`에는 구간 PPL의 평균, 표준편차, 최소·최대, 정답 수 무게 평균과, PPL이 무한대라서 통계에서 뺀 구간 수(`*_inf_segments`)가 들어 있습니다.

> **`ppl_finite`를 읽을 때 주의할 점:** FTZ로 다른 후보의 확률이 0이 되면 남은 확률 합이 1보다 작아지고, 재정규화 때문에 정답 확률이 조금 커집니다. 그래서 `ppl_finite[exp_post_ftz]`는 `no_ftz`보다 **낮게** 나올 수 있습니다. 이것은 성능이 좋아진 것이 아닙니다. 대신 0이 된 정답(`zero_targets`)이 빠져 있다는 점을 함께 보아야 합니다.

### 결과 예시 (N = 2K, 정답 288,934개)

| | `ref_fp32` | `no_ftz` | `exp_post_ftz` |
|---|---|---|---|
| 확률 0인 정답 | 0 | 51 | 4,568 |
| `ppl_finite` (284,366개) | – | 6.702 | 6.585 |

> 이 숫자는 PPL 중심으로 출력을 바꾸기 전의 실행 결과에서 옮긴 것이며, 그때는 `ref_fp32`가 없었습니다.

---

## 5. 처음 시작하는 순서

명령은 Windows는 PowerShell, Linux와 macOS는 터미널에서 입력합니다. 자세한 설명은 `For_Anyone_New.md`에 있습니다.

**0. 미리 준비** (한 번만)
- Git 설치
- Hugging Face 가입 후 [Llama 3.2 3B](https://huggingface.co/meta-llama/Llama-3.2-3B) 사용 승인 신청 (승인 메일을 받아야 다음 단계가 됩니다)
- [Hugging Face 토큰](https://huggingface.co/settings/tokens) 만들기 (`Read` 권한)
- GPU를 쓰려면 NVIDIA 드라이버 525 이상 (560 이상 권장)

**1. uv 설치** (컴퓨터마다 한 번. 설치 후 터미널을 다시 엽니다)
```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. 코드 받기와 환경 만들기** (Python 3.11과 고정된 버전의 패키지가 설치됩니다)
```bash
git clone https://github.com/kda5337/SoftMax_Analysis.git
cd SoftMax_Analysis
uv sync --locked
```

**3. Hugging Face 로그인** (컴퓨터마다 한 번)
```bash
uv run hf auth login
```

**4. 시험지 만들기** (`dataset_full/prepared_data.json` 생성. 이미 있으면 건너뜁니다)
```bash
uv run data.py --output-dir dataset_full --cache-dir dataset/cache
```
마지막에 구간 크기별 구간 수·정답 수가 출력됩니다. `--cache-dir dataset/cache`는 예전에 받아 둔 데이터셋과 토크나이저를 다시 쓰기 위한 것이고, 처음이면 빼도 됩니다.

**5. 구간 크기 하나만 채점해 보기** (N = 2K, 구간 142개)
```bash
uv run eval_ftz_perplexity.py --segment-size 2048 --data dataset_full/prepared_data.json
```

**6. 전체 채점** (구간 크기 2K~32K를 차례로 5번 실행 + 그림 + N 사이 비교. GPU 권장)
```bash
bash run_segments.sh --data dataset_full/prepared_data.json
# 서버에서 SSH가 끊겨도 계속 돌리려면 대신:
bash tmux_ftz.sh start-all --data dataset_full/prepared_data.json
```
일부 N만 돌리려면 앞에 `SIZES="2048 4096"`을 붙입니다. 자세한 내용은 `for_study/Tmux_Guide.md`에 있습니다.

**7. 결과 그림 그리기** (6번으로 돌렸다면 이미 만들어져 있습니다)
```bash
uv run plot_results.py results/<stamp>/N2048     # N 하나의 그림 → figures/fig_ppl_segments.png
uv run compare_segments.py results/<stamp>       # N 사이 비교 표와 그림
```

**(선택) FTZ를 켜고 끄며 문장 생성 비교**
```bash
uv run post_softmax_ftz.py --prompt "Once upon a time"
uv run post_softmax_ftz.py --prompt "Once upon a time" --no-ftz
```

채점 결과는 실행할 때마다 새 폴더에 저장되며, 이전 결과를 덮어쓰지 않습니다. `run_segments.sh`로 돌리면 `results/<날짜_시각>/N<구간 크기>/`에 N별로 저장됩니다.

| 결과 파일 (N 폴더 안) | 내용 |
|---|---|
| `summary.json` | 설정, 조건별 뜻, 그 N의 `overall`(전체 PPL), `segments`(구간별 PPL), `aggregate`(구간 PPL 통계) |
| `segments.csv` | 구간 1개당 1줄: 범위, 정답 수, 조건별 `ppl`, `zero_targets`, `zero_rate`, `ppl_finite` |
| `tokens.parquet` | 정답 1개당 1줄: `position`, `segment`, `target_id`, 조건별 NLL(`nll_ref_fp32`, `nll_no_ftz`, `nll_exp_post_ftz`) |
| `environment.json` | 재현 정보 (코드 버전, 패키지, GPU, 최대 GPU 메모리 등) |
| `figures/fig_ppl_segments.png` | 구간 번호별 `ppl_finite` (세 조건 선 3개) |

| 결과 파일 (`results/<날짜_시각>/` 바로 아래) | 내용 |
|---|---|
| `segment_compare.csv` | N마다 1줄: 구간 수, 정답 수, 걸린 시간, 조건별 `ppl`·`zero_targets`·`zero_rate`·`ppl_finite`, 구간 PPL 평균·표준편차 |
| `segments_all.csv` | 모든 N의 `segments.csv`를 합친 표 |
| `compare_figures/fig_ppl_compare.png` | N별 비교 그림 3칸. 왼쪽: N별 PPL(`ref_fp32` 전체 정답은 실선, 세 조건의 `ppl_finite`는 점선). 가운데: 구간 PPL(`ref_fp32`) 분포 상자그림. 오른쪽: 확률 0인 정답 수(`no_ftz`, `exp_post_ftz`) |

> **PPL 그림을 보려면:** N 하나는 `results/<날짜_시각>/N<구간 크기>/figures/fig_ppl_segments.png`, N 사이 비교는 `results/<날짜_시각>/compare_figures/fig_ppl_compare.png`를 엽니다. 예전 형식의 결과 폴더(조건이 2개뿐인 것)는 그림과 비교에서 건너뜁니다.

---

## 6. 핵심 코드

전체 코드가 아니라 핵심 줄만 옮겼습니다. 줄 번호는 주석이 없는 실행용 코드 기준입니다.

### ① FTZ 규칙: `post_softmax_ftz.py` `ftz()` (:14-16)
2⁻¹⁴보다 작은 양수를 0으로 바꿉니다. 채점과 문장 생성이 모두 이 함수를 씁니다.
```python
tiny = torch.finfo(probabilities.dtype).tiny          # FP16이면 2^-14
subnormal = (probabilities > 0) & (probabilities < tiny)
return probabilities.masked_fill(subnormal, 0.0)
```

> **FTZ 규칙과 적용 위치는 다른 파일에서 정합니다.**
> - **규칙** (무엇을 0으로 바꾸나, 기준값 2⁻¹⁴): 위 `ftz()` 함수를 수정합니다. 이 함수는 채점의 1차·2차와 문장 생성이 함께 쓰므로, 고치면 세 곳이 모두 바뀝니다.
> - **적용 위치** (softmax 계산의 어느 단계에 거나): `e_i_and_p_i.py`의 `exp_and_post_ftz_softmax()`에서 `ftz()`를 부르는 줄을 옮기거나 더하거나 뺍니다.
>   ```python
>   exp_kept = ftz(exp) if apply_ftz else exp          # :35  1차 (e_i)
>   probs_kept = ftz(probs) if apply_ftz else probs    # :44  2차 (p_i)
>   ```
>   예를 들어 2차(p_i)에만 걸려면 :35를 `exp_kept = exp`로 바꿉니다.
> - 위치를 바꾸면 기록도 맞춰야 합니다: summary.json에 들어가는 조건 설명 `eval_outputs.py`의 `MEANING`(:16-18). 채점은 최종 확률(`probs`)만 쓰므로 다른 채점 코드는 고칠 필요가 없습니다.
> - `ftz()`는 음수가 들어오면 오류를 냅니다(:11). 그래서 음수인 z − m 같은 값에는 바로 걸 수 없습니다.

### ② 구간 만들기: `data.py` `iter_segment_windows()` (:45-62)
전체 토큰을 N개씩 자르고, 구간 하나를 모델 입력 1개로 만듭니다. 구간의 첫 토큰만 채점에서 빼고, 위치는 문서 전체 기준입니다.
```python
for segment, seg_start in enumerate(range(0, len(token_ids), segment_size)):
    seg = token_ids[seg_start:seg_start + segment_size]          # 이 구간의 토큰만
    yield EvalWindow(input_ids=tuple(seg),                         # 구간 전체가 입력
                     score_mask=(False,) + (True,) * (len(seg) - 1),   # 첫 토큰만 채점 제외
                     target_positions=tuple(range(seg_start, seg_start + len(seg))),
                     start=seg_start, segment=segment)
```

### ③ 모델의 다음 단어 점수 계산: `eval_ftz_perplexity.py` `run_segments()` (:62-64)
구간마다 모델을 한 번 실행해 위치별 점수(logits)를 얻습니다. 구간의 토큰이 모두 한 번에 입력되고, causal mask 때문에 각 위치는 자기 앞 토큰만 봅니다. 정답은 실제 문장의 다음 단어이고, 구간의 첫 토큰을 뺀 정답(꽉 찬 구간이면 N − 1개)을 꺼냅니다. `attention_mask`는 넘기지 않습니다. 패딩이 없어 전부 1인데, 넘기면 버전에 따라 N × N 마스크를 만들어 빠른 attention을 못 쓰고 메모리가 크게 늘 수 있기 때문입니다.
```python
logits = model(input_ids=batch["input_ids"], use_cache=False,
               logits_to_keep=scored + 1).logits[0, :-1]
targets = batch["input_ids"][0, -scored:]
```
logits는 구간 전체를 한 번에 만들어 둔 채, `--chunk`(기본 256)줄씩 ⑤의 `score_rows()`로 넘겨 정답 NLL을 계산합니다. 모델을 다시 실행하지 않고, 이미 있는 logits를 나눠 쓰는 것입니다. FP32·FP16 softmax 중간값이 128,256칸짜리이므로, 이렇게 나누면 중간값의 메모리가 줄어듭니다. 구간이 끝나면 `del logits`로 지워, 두 구간의 logits가 동시에 메모리에 있지 않게 합니다.

### ④ FP16 softmax와 FTZ 두 번: `e_i_and_p_i.py` `exp_and_post_ftz_softmax()` (:31-44)
```python
shifted = (z - z.amax(dim=-1, keepdim=True)).to(DTYPE)                       # z - m (FP16)
exp = torch.exp(shifted)                                                      # e_i
exp_kept = ftz(exp) if apply_ftz else exp                                     # 1차 FTZ
exp_sum = exp_kept.sum(dim=-1, keepdim=True, dtype=torch.float32).to(DTYPE)   # S
probs = (exp_kept.float() / exp_sum.float()).to(DTYPE)                        # p_i
probs_kept = ftz(probs) if apply_ftz else probs                               # 2차 FTZ
```

### ⑤ 같은 점수로 세 조건의 정답 NLL: `eval_scoring.py` `score_rows()` (:12-23)
```python
z = logits.float() / temperature
nll = {REF: (torch.logsumexp(z, dim=-1) - z.gather(-1, idx).squeeze(-1)).double()}   # ref_fp32
for label, apply_ftz in ((BASE, False), (FTZ, True)):                                  # no_ftz, exp_post_ftz
    p = exp_and_post_ftz_softmax(logits, temperature=temperature, apply_ftz=apply_ftz).probs
    mass = p.double().sum(-1)                                   # 남은 확률 합
    target_p = p.gather(-1, idx).squeeze(-1).double()           # 정답 확률
    nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                             torch.full_like(target_p, math.inf))   # 0이면 inf
```

### ⑥ PPL: `eval_scoring.py` `ppl_stats()` (:26-41), `summarize()` (:68-77)
`summarize()`는 N 전체와, 구간 번호로 묶은 구간마다 `ppl_stats()`를 부릅니다. 분모는 N이 아니라 **그 범위의 실제 정답 수**입니다(마지막 남는 구간은 정답이 적기 때문). 이어서 `aggregate()`(:55-65)가 구간 PPL의 평균·표준편차·최소·최대·무게 평균을 조건별로 정리합니다.
```python
finite &= torch.isfinite(nll[label])                         # 세 조건 모두 유한한 정답
row[f"ppl[{label}]"] = math.exp(total / count) if math.isfinite(total) else None   # None = 무한대
row[f"zero_targets[{label}]"] = zeros                        # 확률 0인 정답 수
row[f"ppl_finite[{label}]"] = math.exp(shared.mean().item()) # 유한 정답만 PPL
```

---

## 7. 파일별 역할

| 파일 | 하는 일 |
|---|---|
| `data.py` | **시험지를 만듭니다.** 위키백과 글 전체를 내려받아 Llama가 읽는 숫자(토큰)로 바꾸고 파일로 저장합니다. 글을 N 토큰 구간으로 자르는 규칙도 여기에 있습니다. |
| `eval_ftz_perplexity.py` | **채점을 실행하는 시작 파일입니다.** `--segment-size N` 하나를 받아, 모델을 불러오고 구간마다 모델을 한 번 실행해 다음 단어 점수를 얻은 뒤, 아래 세 파일의 기능을 순서대로 부릅니다. |
| `eval_setup.py` | **채점 준비.** 설정 파일과 명령어 옵션을 읽고, 시험지 파일이 손상되지 않았는지, split 전체가 저장되어 있는지 검사합니다. |
| `eval_scoring.py` | **채점 계산.** 같은 모델 점수로 세 조건(`ref_fp32`, `no_ftz`, `exp_post_ftz`)의 정답 NLL을 계산하고, N 전체와 구간별 PPL, 확률 0인 정답 수, 유한 정답만 PPL, 구간 PPL 통계를 만듭니다. |
| `eval_outputs.py` | **결과 저장.** PPL 표를 화면에 보여 주고, 결과(`summary.json`, `segments.csv`, `tokens.parquet`)와 실행 환경을 파일로 저장합니다. |
| `compare_segments.py` | **N 사이 비교.** N별 결과 폴더를 모아 `segment_compare.csv`, `segments_all.csv`, `fig_ppl_compare.png`를 만듭니다. |
| `e_i_and_p_i.py` | **확률 계산기.** 모델 점수를 확률로 바꾸는 softmax를 단계별로 FP16 계산하고, 중간값 e_i와 최종 확률 p_i에 FTZ를 적용합니다. |
| `post_softmax_ftz.py` | **FTZ 규칙과 문장 생성.** "2⁻¹⁴보다 작으면 0"이라는 규칙(`ftz()`)이 있고, FTZ를 켜거나 끈 채 모델이 실제로 문장을 이어 쓰게 해 볼 수 있습니다. |
| `plot_results.py` | **결과 그림.** N 하나의 결과를 읽어 구간별 PPL 그림(`fig_ppl_segments.png`)을 그립니다. N 사이 비교 그림 함수도 여기에 있습니다. |
| `inspect_llamma_parameters.py` | **모델 들여다보기.** Llama의 층 수, 가중치의 모양, 실제 숫자 일부를 출력합니다. 채점에는 쓰이지 않습니다. |
| `device_utils.py` | **장치 선택.** GPU가 있으면 GPU를, 없으면 CPU를 고르고, 장치에 맞는 계산 정밀도를 정합니다. |
| `run_segments.sh` | **전체 채점.** 구간 크기 2K~32K마다 채점과 그림을 차례로 실행하고, 마지막에 `compare_segments.py`로 비교를 만듭니다. |
| `tmux_ftz.sh` | **서버 장기 실행.** SSH 연결이 끊겨도 채점이 계속되도록 tmux 안에서 실행하고(`start-all` = `run_segments.sh`, `start` = N 하나), 화면 기록을 `logs/`에 남깁니다. |
| `config.yaml` | **실험 설정.** 모델 이름, 데이터셋, 구간 크기 목록(2K~32K, 참고용), seed 등을 한곳에 적어 둡니다. 실제로 돌릴 N 목록은 `run_segments.sh`의 `SIZES`입니다. 단, `ftz_scope`와 `ftz_threshold`는 기록용입니다. FTZ의 실제 대상(e_i, p_i)과 기준(2⁻¹⁴)은 코드에 고정되어 있고, 두 값이 다르면 실행할 때 경고가 나옵니다. |
| `pyproject.toml`, `uv.lock` | **환경 고정.** 어느 컴퓨터에서든 같은 버전의 Python 패키지가 설치되도록 버전을 고정합니다. |
| `For_Anyone_New.md` | **처음 설치하는 사람을 위한 안내서.** |
