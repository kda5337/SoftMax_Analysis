# 처음 시작하는 분을 위한 안내

이 문서의 명령을 위에서부터 차례로 실행하면, 어느 PC나 서버에서든 같은 실행 환경을 만들고 실험까지 돌릴 수 있습니다.

- 이 프로젝트가 무엇을 하는지는 아래 [이 프로젝트가 하는 일](#이-프로젝트가-하는-일)에 짧게 정리했습니다.
- 명령은 Windows는 **PowerShell**, Linux와 macOS는 **터미널**에서 입력합니다. 운영체제마다 명령이 다를 때만 따로 적었습니다.

---

## 0단계. 미리 준비할 것

| 준비물 | 설명 |
|---|---|
| Git | 코드를 내려받는 도구. `git --version`으로 설치 여부를 확인합니다. |
| Hugging Face 계정 | https://huggingface.co 에서 가입합니다. |
| Llama 3.2 사용 승인 | https://huggingface.co/meta-llama/Llama-3.2-3B 에 들어가 이용 약관에 동의하고 승인을 신청합니다. **승인 메일을 받아야 모델과 단어 사전을 내려받을 수 있습니다.** |
| Hugging Face 토큰 | https://huggingface.co/settings/tokens 에서 `Read` 권한 토큰을 만들어 둡니다. 3단계에서 붙여 넣습니다. |
| (GPU 사용 시) NVIDIA 드라이버 | 버전 525 이상, 560 이상 권장. 아래 명령으로 확인합니다. |

```bash
nvidia-smi
```

결과의 오른쪽 위 `Driver Version`이 525 이상이면 됩니다. 명령이 없다고 나오면 GPU가 없거나 드라이버가 설치되지 않은 것입니다. 이때도 CPU로 실행할 수 있지만 훨씬 느립니다.

> CUDA Toolkit은 따로 설치하지 않아도 됩니다. 필요한 CUDA 12.6 라이브러리는 2단계에서 PyTorch와 함께 설치됩니다.

---

## 1단계. uv 설치 (컴퓨터마다 한 번만)

uv는 Python과 패키지를 설치하고 관리하는 도구입니다.

**Windows (PowerShell)**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Linux / macOS**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

설치 후 터미널을 **닫았다가 다시 열고** 확인합니다.
```bash
uv --version
```

---

## 2단계. 코드 받기와 환경 만들기

```bash
git clone https://github.com/kda5337/SoftMax_Analysis.git
cd SoftMax_Analysis
uv sync --locked
```

`uv sync --locked` 한 줄이 하는 일:
1. Python 3.11이 없으면 자동으로 설치합니다. 버전은 `.python-version` 파일에 적혀 있습니다.
2. 프로젝트 폴더 안에 `.venv`(이 프로젝트 전용 Python 환경)를 만듭니다.
3. `uv.lock`에 적힌 **정확히 같은 버전**의 패키지를 설치합니다.
   - Linux와 Windows에는 CUDA 12.6용 PyTorch 2.14.1이 설치됩니다.
   - macOS에는 같은 버전의 일반 PyTorch가 설치됩니다.
   - PyTorch 파일이 커서 처음 설치에는 몇 분이 걸릴 수 있습니다.
4. `--locked`는 `uv.lock`이 `pyproject.toml`과 맞지 않으면 설치하지 않고 멈추라는 뜻입니다. 이 옵션 덕분에 모든 사람이 같은 환경을 쓰게 됩니다.

설치가 잘 됐는지 확인합니다.
```bash
uv run python -c "import torch; print(torch.__version__, '| CUDA', torch.version.cuda, '| GPU 사용 가능', torch.cuda.is_available())"
```

| 결과 | 의미 |
|---|---|
| `2.14.1+cu126 \| CUDA 12.6 \| GPU 사용 가능 True` | GPU 준비 완료 |
| `2.14.1+cu126 \| CUDA 12.6 \| GPU 사용 가능 False` | CUDA용 PyTorch는 설치됐지만 GPU나 드라이버를 찾지 못함. 이 상태로는 CPU로 실행됨 |
| `2.14.1 \| CUDA None \| ...` | macOS. CPU로 실행됨 |

> `uv run 명령`은 `.venv`를 따로 활성화하지 않아도 그 환경 안에서 명령을 실행해 줍니다. 이 문서의 모든 실행 명령은 `uv run`으로 시작합니다.

---

## 3단계. Hugging Face 로그인 (컴퓨터마다 한 번만)

```bash
uv run hf auth login
```

0단계에서 만든 토큰을 붙여 넣습니다. 화면에 입력한 글자가 보이지 않아도 정상입니다. Git 자격 증명으로 저장할지 물으면 `n`을 입력해도 됩니다.

---

## 4단계. 시험지 만들기

```bash
uv run data.py
```

- WikiText 글을 내려받아 Llama의 단어 사전으로 숫자(토큰)로 바꾸고, `dataset/prepared_data.json`에 저장합니다.
- 모델 가중치는 내려받지 않으며 GPU도 필요 없습니다.
- 이미 `dataset/prepared_data.json`이 있으면 덮어쓰지 않고 멈춥니다. 이 경우 이 단계를 건너뛰면 됩니다.

---

## 5단계. 실험 실행

GPU가 있으면 세 프로그램 모두 **자동으로 GPU를 사용**합니다. 직접 정하고 싶으면 `--device cpu` 또는 `--device cuda`를 붙입니다. 처음 실행할 때 모델 가중치 약 6GB를 내려받습니다.

**① (선택) 모델 구조 살펴보기**
```bash
uv run inspect_llamma_parameters.py --filter layers.0
```

**② FTZ를 켜고 끄며 문장 생성 비교**
```bash
uv run post_softmax_ftz.py --prompt "Once upon a time"
uv run post_softmax_ftz.py --prompt "Once upon a time" --no-ftz
```
> 문장 생성은 아직 예전 방식입니다. FP16 최종 확률 p_i에 FTZ를 **한 번만** 적용합니다.

**③ 비교 채점 (이 프로젝트의 핵심)**

같은 원점수에서 FP16 softmax를 단계별로 계산해 두 조건을 비교합니다. 계산 코드는 `e_i_and_p_i.py`에 있고, 자세한 계산 순서는 `R(e^{z_i})_Softmax_Apply.md`에 정리되어 있습니다.

| 조건 이름 | 뜻 |
|---|---|
| `no_ftz` | FTZ 끔 (비교 기준) |
| `exp_post_ftz` | 지수값 e_i = R(e^{z_i−m})에 1차 FTZ, 확률 p_i = R(e_i/S)에 2차 FTZ (기준 2⁻¹⁴) |

먼저 짧게 확인합니다. 첫 2,048개만 채점하며, CPU에서는 몇 분 걸립니다.
```bash
uv run eval_ftz_perplexity.py --eval-token-counts 2048
```

그다음 `config.yaml` 설정으로 전체(2K~32K)를 채점합니다. GPU를 권장합니다.
```bash
uv run eval_ftz_perplexity.py
```

결과는 실행할 때마다 `results/<날짜_시각>/` 폴더 하나에 저장됩니다. 이전 폴더는 덮어쓰지 않습니다.

| 파일 | 내용 |
|---|---|
| `summary.json` | 규모별 점수(PPL)와 FTZ 통계 요약 (1차·2차 단계별) |
| `tokens.parquet` | 정답 하나당 한 줄의 원자료 21개 항목(`--nucleus-top-p`를 주면 25개). 두 조건의 점수, 정답 확률과 순위, 정답의 z_i−m, 1차·2차에서 0이 된 후보 수와 지워진 양, 정답이 0이 된 단계 등 |
| `windows.csv` | 창별 범위, 채점 수, 걸린 시간 |
| `prob_histogram.json` | 1차 FTZ 전 지수값 e_i를 크기 구간(2⁰, 2⁻¹, …)별로 센 분포 |
| `environment.json` | 재현 정보 (git 커밋, uv.lock 지문, GPU·CUDA, TF32 등) |

논문용 자료가 더 필요하면 옵션을 붙입니다. 옵션을 붙이면 실행 시간이 늘어납니다.
```bash
uv run eval_ftz_perplexity.py --dump-cases 20 --nucleus-top-p 0.9 --per-token-histogram --token-format both
```
- `--dump-cases 20`: FTZ로 정답이 사라진 대표 사례 20개의 문맥, 상위 후보, 원점수, 사라진 단계(1차/2차)를 `cases/`에 저장
- `--nucleus-top-p 0.9`: 문장 생성 규칙(top-p 0.9, 온도 0.6)에서 FTZ가 후보 수를 바꾸는지 기록
- `--per-token-histogram`: 정답별 e_i 크기 분포를 저장
- `--token-format both`: 정답별 기록을 CSV로도 저장 (엑셀 등으로 열람)

참고 사항:
- 실행할 때 `[주의] config ftz_scope='weights'...` 경고가 나오는 것은 알려진 설정 차이로, 정상입니다.
- `summary.json`에서 점수가 `null`이면 무한대, 즉 FTZ 때문에 정답 단어의 확률이 0이 되었다는 뜻입니다. 그런 정답의 개수는 `infinite_nll_tokens`에 있습니다.
- `[주의] 합 S가 FP16 범위를 넘어...`가 나오면, 후보 지수값의 합이 FP16 최댓값(65504)을 넘어 그 위치의 확률이 모두 0이 된 것입니다. 개수는 `sum_overflow`에 기록됩니다.
- `tokens.parquet`는 Python에서 `pandas.read_parquet`로 엽니다.

---

## 한눈에 보는 전체 순서

```bash
# (한 번만) uv 설치 → 터미널 다시 열기
git clone https://github.com/kda5337/SoftMax_Analysis.git
cd SoftMax_Analysis
uv sync --locked
uv run hf auth login
uv run data.py
uv run eval_ftz_perplexity.py --eval-token-counts 2048
uv run eval_ftz_perplexity.py
```

---

## 패키지를 추가하거나 바꿀 때

환경을 모두 같게 유지하려면 **`pip install`을 직접 쓰지 마세요.** 아래처럼 uv로 바꾸고 두 파일을 함께 커밋합니다.

```bash
uv add 패키지이름            # 추가 (pyproject.toml과 uv.lock이 함께 바뀜)
uv remove 패키지이름         # 제거
git add pyproject.toml uv.lock
git commit -m "패키지 변경 내용"
```

다른 사람은 코드를 받은 뒤 `uv sync --locked`만 다시 실행하면 같은 환경이 됩니다.

- `.venv` 폴더는 운영체제마다 달라서 복사하거나 커밋하지 않습니다. 각 컴퓨터에서 `uv sync`로 새로 만듭니다.
- PyTorch의 CUDA 버전을 바꾸려면 `pyproject.toml`의 `[[tool.uv.index]]` 주소(현재 `cu126`)와 `torch` 버전을 함께 고친 뒤 `uv lock`을 실행합니다.

---

## 자주 겪는 문제

| 증상 | 해결 |
|---|---|
| `uv: command not found` | uv 설치 후 터미널을 다시 열지 않음. 다시 열고 `uv --version` 확인 |
| `401` / `403` / `gated repo` 오류 | Llama 3.2 승인을 받지 못했거나 로그인하지 않음. 0단계 승인 확인 후 `uv run hf auth login` |
| GPU가 있는데 `장치: CPU`로 나옴 | `nvidia-smi`로 드라이버 확인. 2단계의 확인 명령 결과가 `+cu126`이 아니면 `uv sync --locked` 다시 실행 |
| `The NVIDIA driver on your system is too old` | 드라이버가 너무 오래됨. 525 이상(560 이상 권장)으로 업데이트 |
| `CUDA GPU를 찾을 수 없습니다` | GPU가 없는 컴퓨터에서 `--device cuda`를 직접 지정함. 옵션을 빼면 자동으로 CPU 사용 |
| `기존 결과를 보존합니다` (data.py) | 시험지가 이미 있음. 4단계는 건너뛰면 됨 |
| `uv sync --locked`가 lock이 맞지 않는다며 멈춤 | 누군가 `pyproject.toml`만 고치고 `uv.lock`을 갱신하지 않음. 고친 사람이 `uv lock` 실행 후 `uv.lock`도 커밋해야 함 |

---

## 이 프로젝트가 하는 일

AI 언어모델(Llama 3.2 3B)은 다음 단어를 고를 때 약 12만 8천 개의 단어 후보마다 확률을 매깁니다. 이 프로젝트는 그중 컴퓨터가 정밀하게 담기 어려운 **극히 작은 확률을 0으로 바꾸는 것(FTZ, Flush-To-Zero)** 이 결과를 바꾸는지 실험합니다.

| 파일 | 역할 |
|---|---|
| `data.py` | 위키백과 글로 채점용 시험지(`dataset/prepared_data.json`)를 만듦 |
| `post_softmax_ftz.py` | FTZ 규칙(0 < x < 2⁻¹⁴ → 0)을 담고 있으며, FTZ를 적용하며 문장을 생성함 (확률에 한 번 적용) |
| `e_i_and_p_i.py` | FP16 softmax를 단계별로 계산하며 e_i와 p_i에 FTZ를 두 번 적용함 |
| `eval_ftz_perplexity.py` | 시험지로 FTZ 끔과 두 번 FTZ의 점수(perplexity)를 비교 채점함 |
| `R(e^{z_i})_Softmax_Apply.md` | 두 번 FTZ의 계산 순서, 지우는 범위, 검증 계획 |
| `inspect_llamma_parameters.py` | 모델의 내부 구조와 숫자를 출력함 |
| `device_utils.py` | GPU를 자동으로 찾아 쓰도록 장치를 고름 |
| `config.yaml` | 실험 설정 (모델, 장치, 채점 규모 등) |
| `pyproject.toml`, `uv.lock` | 실행 환경 정의와, 정확한 패키지 버전 고정 |

---

## 처음 실행할 때 필요한 명령 모음 (GPU 서버 기준, 위에서부터 차례로)

SSH로 접속한 Linux GPU 서버(Docker 컨테이너 포함)에서 처음부터 채점까지 가는 순서입니다. 각 단계의 자세한 설명은 위의 0~5단계를, tmux 사용법은 `Tmux_Guide.md`를 참고하세요. `root` 계정이 아니면 `apt-get` 앞에 `sudo`를 붙입니다.

```bash
# 1. 서버 확인: x86_64와 GPU가 보여야 함
uname -m
nvidia-smi

# 2. 기본 도구 설치
apt-get update && apt-get install -y git curl tmux

# 3. 코드 받기 (작업 폴더는 서버에 맞게)
cd ~/workspace
git clone https://github.com/kda5337/SoftMax_Analysis.git
cd SoftMax_Analysis

# 4. uv 설치 후 지금 터미널에 바로 적용
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version

# 5. 실행 환경 설치 (Python 3.11 + CUDA 12.6용 PyTorch, 처음엔 몇 분 걸림)
uv sync --locked

# 6. GPU 인식 확인: "2.14.1+cu126 | CUDA 12.6 | GPU True <GPU 이름>"이면 정상
uv run python -c "import torch; print(torch.__version__, '| CUDA', torch.version.cuda, '| GPU', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 7. Hugging Face 저장 폴더 준비
#    서버에 따라 ~/.cache/huggingface가 다른 폴더로의 연결(링크)로 되어 있는데,
#    연결된 폴더가 없으면 로그인이 FileExistsError로 실패합니다. 아래 줄이 그 폴더를 만들어 줍니다.
ls -la ~/.cache/ | grep huggingface
mkdir -p "$(readlink -m ~/.cache/huggingface)"

# 8. Hugging Face 로그인 (Llama 3.2 승인을 받은 계정의 토큰)
uv run hf auth login
uv run hf auth whoami

# 9. Llama 접근 확인: "접근 OK"가 나와야 함 (403/gated 오류면 승인 또는 토큰 권한 확인)
uv run python -c "from transformers import AutoConfig; AutoConfig.from_pretrained('meta-llama/Llama-3.2-3B'); print('접근 OK')"

# 10. 시험지: dataset/prepared_data.json이 저장소에 들어 있으므로 보통 건너뜀
ls dataset/prepared_data.json || uv run data.py

# 11. tmux 안에서 짧게 확인 실행 (첫 2,048개, 모델 약 6GB를 처음 한 번 내려받음)
bash tmux_ftz.sh start --eval-token-counts 2048
#     빠져나오기(채점은 계속): Ctrl+B를 누르고 손을 뗀 뒤 D
#     다시 들어가기:
bash tmux_ftz.sh attach

# 12. 전체 채점 (2K~32K)
bash tmux_ftz.sh start

# 13. 결과 확인
ls -t results/
cat results/<가장 최근 폴더>/summary.json
```

결과를 내 PC로 가져오려면 내 PC의 PowerShell에서 실행합니다. `gpu-docker`는 `~/.ssh/config`에 적은 서버 이름입니다.
```powershell
scp -r gpu-docker:~/workspace/SoftMax_Analysis/results ./results_server
```
