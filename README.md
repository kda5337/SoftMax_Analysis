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
- `for_study/` 안에는 `config.yaml`, `dataset/`, `tmux_ftz.sh`가 없습니다. 그래서 **실행은 항상 프로젝트 맨 위 폴더에서** 합니다.

---

## 3. 데이터셋

| 항목 | 값 |
|---|---|
| 데이터셋 | WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `test` 분할) |
| 내용 | 위키백과 문서 글. 줄을 이어 붙여 하나의 긴 글로 만듭니다. |
| 토큰화 | Llama 3.2의 단어 사전(토크나이저)으로 글을 숫자(토큰)로 바꿉니다. |
| 사용하는 양 | 앞에서부터 32,769개 토큰 (정답 최대 32,768개 + 첫 토큰 1개) |
| 저장 파일 | `dataset/prepared_data.json` (토큰 목록 + 검증용 sha256 해시) |

채점은 긴 글을 **창(window)** 으로 나눠 진행합니다. 창 하나는 최대 2,048개 토큰이고, 다음 창은 512개씩 밀려 시작합니다. 각 정답은 정확히 한 번씩만 채점합니다.

---

## 4. 채점 기준

### 무엇을 비교하나

같은 모델 출력(logits)에서 확률을 두 번 만들어 비교합니다. 비교에 쓰는 모델 계산이 같으므로, 두 결과의 차이는 FTZ에서만 생깁니다.

| 조건 이름 | 뜻 |
|---|---|
| `no_ftz` | FTZ 끔. FP16 softmax를 단계별로 계산합니다(비교 기준). |
| `exp_post_ftz` | 같은 계산에 FTZ 2번: **1차** 지수값 e_i, **2차** 확률 p_i. 2⁻¹⁴ 미만의 양수를 0으로 바꿉니다. |

### 정답이란

채점에서는 모델이 단어를 **생성하지 않습니다.** 위치마다 **실제 문장의 다음 단어**가 정답이고, 모델이 그 정답에 매긴 확률을 기록합니다.

### 점수 요소

| 요소 | 뜻 | 좋은 방향 |
|---|---|---|
| **NLL** (정답 1개의 점수) | −log(정답 확률). FTZ 뒤에는 남은 확률 합으로 나눠(재정규화) 계산합니다. **정답 확률이 0이면 무한대(inf)** 입니다. | 작을수록 좋음 |
| **PPL** (perplexity, 전체 점수) | exp(NLL 합 / 정답 수). 2K, 4K, 8K, 16K, 32K 정답 규모별로 계산합니다. NLL에 inf가 하나라도 있으면 PPL도 inf입니다. | 작을수록 좋음 |
| **정답이 0이 된 수** | FTZ 때문에 정답 확률이 0이 된 위치 수. 1차(e_i)와 2차(p_i)로 나눠 셉니다. | 0이 이상적 |
| **지워진 후보 수** | 정답 1개당 FTZ로 0이 된 후보 단어 수 (1차, 2차 각각) | 참고값 |
| **잃은 확률** | FTZ로 0이 된 후보들이 원래 가지고 있던 확률의 합 | 작을수록 좋음 |
| **정답 순위** (`rank_target`) | 모델 예측에서 정답이 몇 등이었는지 (1 = 1등) | 참고값 |
| **e_i 크기 분포** | 1차 FTZ 전 지수값을 2의 거듭제곱 구간별로 센 분포 | 참고값 |

### 결과 예시 (정답 2,048개, `--eval-token-counts 2048`)

| | FTZ 끔 | FTZ 켬 |
|---|---|---|
| PPL | 6.262 | **inf** |
| 정답 확률이 0이 된 위치 | 0 | 34개 (1차 18, 2차 16) |
| 정답 1개당 FTZ로 지워진 후보 | – | 1차 약 22,195개 + 2차 약 341개 |

정답 확률이 0이 되는 위치가 하나만 있어도 PPL은 무한대가 됩니다. 그림별 해설은 `for_study/result_analyze.md`에 있습니다.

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

**4. 시험지 만들기** (`dataset/prepared_data.json` 생성. 이미 있으면 건너뜁니다)
```bash
uv run data.py
```

**5. 짧게 채점해 보기** (정답 2,048개만)
```bash
uv run eval_ftz_perplexity.py --eval-token-counts 2048
```

**6. 전체 채점** (`config.yaml` 설정: 정답 2K~32K. GPU 권장)
```bash
uv run eval_ftz_perplexity.py
# 서버에서 SSH가 끊겨도 계속 돌리려면 대신:
bash tmux_ftz.sh start
```

**7. 결과 그림 그리기** (가장 최근 결과 폴더 안에 `figures/`가 생깁니다)
```bash
uv run plot_results.py
```

**(선택) FTZ를 켜고 끄며 문장 생성 비교**
```bash
uv run post_softmax_ftz.py --prompt "Once upon a time"
uv run post_softmax_ftz.py --prompt "Once upon a time" --no-ftz
```

채점 결과는 실행할 때마다 `results/<날짜_시각>/`에 새로 저장되며, 이전 결과를 덮어쓰지 않습니다.

| 결과 파일 | 내용 |
|---|---|
| `summary.json` | 규모별 PPL과 FTZ 통계 요약 |
| `tokens.parquet` | 정답 1개당 1줄: 두 조건의 NLL, 정답 순위, 지워진 후보 수 등 |
| `windows.csv` | 창별 범위, 채점 수, 걸린 시간 |
| `prob_histogram.json` | 1차 FTZ 전 e_i 크기 분포 |
| `environment.json` | 재현 정보 (코드 버전, 패키지, GPU 등) |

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
> - 위치를 바꾸면 기록도 맞춰야 합니다: 단계별로 지워진 개수를 세는 `e_i_and_p_i.py`의 `stage1_mask`(:36)·`stage2_mask`(:45), 정답이 1차에서 지워졌는지 판정하는 `eval_scoring.py`(:54), summary.json의 규칙 설명 `eval_outputs.py`(:176-179).
> - `ftz()`는 음수가 들어오면 오류를 냅니다(:11). 그래서 음수인 z − m 같은 값에는 바로 걸 수 없습니다.

### ② 모델의 다음 단어 점수 계산: `eval_ftz_perplexity.py` `run_windows()` (:91-93)
창마다 모델을 한 번 실행해 위치별 점수(logits)를 얻습니다. 정답은 실제 문장의 다음 단어입니다.
```python
logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
               logits_to_keep=scored + 1).logits[0, :-1]
targets = batch["input_ids"][0, -scored:]
```

### ③ FP16 softmax와 FTZ 두 번: `e_i_and_p_i.py` `exp_and_post_ftz_softmax()` (:31-44)
```python
shifted = (z - z.amax(dim=-1, keepdim=True)).to(DTYPE)                       # z - m (FP16)
exp = torch.exp(shifted)                                                      # e_i
exp_kept = ftz(exp) if apply_ftz else exp                                     # 1차 FTZ
exp_sum = exp_kept.sum(dim=-1, keepdim=True, dtype=torch.float32).to(DTYPE)   # S
probs = (exp_kept.float() / exp_sum.float()).to(DTYPE)                        # p_i
probs_kept = ftz(probs) if apply_ftz else probs                               # 2차 FTZ
```

### ④ 같은 점수로 두 조건 계산, 정답 NLL: `eval_scoring.py` `score_rows()` (:42-51)
```python
off = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=False)
on = exp_and_post_ftz_softmax(logits, temperature=args.temperature, apply_ftz=True)
...
mass = p.double().sum(-1)                                   # 남은 확률 합
target_p = p.gather(-1, idx).squeeze(-1).double()           # 정답 확률
nll[label] = torch.where((target_p > 0) & (mass > 0), -(target_p / mass).log(),
                         torch.full_like(target_p, math.inf))   # 0이면 inf
```

### ⑤ 규모별 PPL: `eval_scoring.py` `summarize()` (:100-106)
```python
sel = positions <= n                                         # 정답 위치 ≤ N
total = part.sum().item()                                    # NLL 합
row[f"ppl[{label}]"] = math.exp(total / n) if finite else None   # None = 무한대
```

---

## 7. 파일별 역할

| 파일 | 하는 일 |
|---|---|
| `data.py` | **시험지를 만듭니다.** 위키백과 글을 내려받아 Llama가 읽는 숫자(토큰)로 바꾸고 파일로 저장합니다. 채점할 글을 2,048 토큰 길이의 창으로 나누는 규칙도 여기에 있습니다. |
| `eval_ftz_perplexity.py` | **채점을 실행하는 시작 파일입니다.** 모델을 불러오고, 창마다 모델을 실행해 다음 단어 점수를 얻은 뒤, 아래 세 파일의 기능을 순서대로 부릅니다. |
| `eval_setup.py` | **채점 준비.** 설정 파일과 명령어 옵션을 읽고, 시험지 파일이 손상되지 않았는지 검사합니다. |
| `eval_scoring.py` | **채점 계산.** 같은 모델 점수로 FTZ 끔/켬 확률을 만들고, 정답 단어의 점수(NLL)와 전체 점수(PPL)를 계산합니다. |
| `eval_outputs.py` | **결과 저장.** 점수 표를 화면에 보여 주고, 결과와 실행 환경을 파일로 저장합니다. |
| `e_i_and_p_i.py` | **확률 계산기.** 모델 점수를 확률로 바꾸는 softmax를 단계별로 FP16 계산하고, 중간값 e_i와 최종 확률 p_i에 FTZ를 적용합니다. |
| `post_softmax_ftz.py` | **FTZ 규칙과 문장 생성.** "2⁻¹⁴보다 작으면 0"이라는 규칙(`ftz()`)이 있고, FTZ를 켜거나 끈 채 모델이 실제로 문장을 이어 쓰게 해 볼 수 있습니다. |
| `plot_results.py` | **결과 그림.** 채점 결과 파일을 읽어 점수 비교, 지워진 후보 수 등의 그림을 그립니다. |
| `inspect_llamma_parameters.py` | **모델 들여다보기.** Llama의 층 수, 가중치의 모양, 실제 숫자 일부를 출력합니다. 채점에는 쓰이지 않습니다. |
| `device_utils.py` | **장치 선택.** GPU가 있으면 GPU를, 없으면 CPU를 고르고, 장치에 맞는 계산 정밀도를 정합니다. |
| `tmux_ftz.sh` | **서버 장기 실행.** SSH 연결이 끊겨도 채점이 계속되도록 tmux 안에서 실행하고, 화면 기록을 `logs/`에 남깁니다. |
| `config.yaml` | **실험 설정.** 모델 이름, 데이터셋, 채점 규모(2K~32K), 창 길이, seed 등을 한곳에 적어 둡니다. 단, `ftz_scope`와 `ftz_threshold`는 기록용입니다. FTZ의 실제 대상(e_i, p_i)과 기준(2⁻¹⁴)은 코드에 고정되어 있고, 두 값이 다르면 실행할 때 경고가 나옵니다. |
| `pyproject.toml`, `uv.lock` | **환경 고정.** 어느 컴퓨터에서든 같은 버전의 Python 패키지가 설치되도록 버전을 고정합니다. |
| `For_Anyone_New.md` | **처음 설치하는 사람을 위한 안내서.** |
