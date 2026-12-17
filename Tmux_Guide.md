# tmux로 서버에서 채점 실행하기

SSH로 서버에 접속해 프로그램을 실행하면, 보통 **접속이 끊길 때 프로그램도 함께 종료됩니다.** 노트북을 덮거나, 와이파이가 잠깐 끊기거나, VS Code를 닫으면 채점이 멈춥니다.

**tmux**는 서버 안에 터미널을 하나 따로 띄워 두는 프로그램입니다. 그 안에서 실행한 작업은 내 접속이 끊겨도 서버에서 계속 돌아가고, 나중에 다시 접속해 그 터미널로 돌아갈 수 있습니다.

```
내 PC ──SSH──▶ 서버
                └─ tmux 세션 "ftz"  ← 채점 실행 (SSH가 끊겨도 계속됨)
```

---

## 1. 설치 (서버에서 한 번만)

```bash
tmux -V                       # 버전이 나오면 이미 설치됨
apt-get install -y tmux       # 없으면 설치 (root가 아니면 앞에 sudo)
```

---

## 2. 스크립트로 실행하기 (권장)

프로젝트 폴더의 `tmux_ftz.sh`가 세션 만들기, 채점 실행, 로그 저장, 다시 접속을 한 번에 처리합니다. 프로젝트 폴더에서 실행하세요.

```bash
cd ~/workspace/SoftMax_Analysis      # clone한 위치에 맞게
```

| 하고 싶은 것 | 명령 |
|---|---|
| 채점 시작 (2,048개 확인) | `bash tmux_ftz.sh start --eval-token-counts 2048` |
| 채점 시작 (전체 2K~32K) | `bash tmux_ftz.sh start` |
| 옵션을 붙여 시작 | `bash tmux_ftz.sh start --dump-cases 20 --nucleus-top-p 0.9` |
| 세션에서 빠져나오기 (채점은 계속) | `Ctrl+B`를 누르고 손을 뗀 뒤 `D` |
| 다시 들어가기 | `bash tmux_ftz.sh attach` |
| 진행 상황만 확인 | `bash tmux_ftz.sh status` |
| 로그를 실시간으로 보기 | `bash tmux_ftz.sh log` (`Ctrl+C`로 보기만 종료) |
| 세션 종료 (채점도 멈춤) | `bash tmux_ftz.sh stop` |

`start` 뒤에 붙인 옵션은 `eval_ftz_perplexity.py`에 그대로 전달됩니다.

**`start`가 하는 일**
1. `ftz`라는 이름의 tmux 세션을 만듭니다.
2. 그 안에서 `uv run eval_ftz_perplexity.py ...`를 실행합니다.
3. 화면 출력을 `logs/eval_<날짜_시각>.log`에도 함께 저장합니다.
4. 세션 화면으로 바로 들어갑니다.
5. 채점이 끝나면 마지막 줄에 `[끝] 종료 코드 0 (0이면 정상)`이 표시되고, 세션은 그대로 남아 결과 화면을 다시 볼 수 있습니다.

**여러 개를 동시에 실행하려면** 세션 이름을 바꿉니다.
```bash
FTZ_SESSION=ftz2 bash tmux_ftz.sh start --eval-token-counts 4096
FTZ_SESSION=ftz2 bash tmux_ftz.sh attach
```

### 나가기와 다시 들어가기

**나가기 (채점은 서버에서 계속됨)**
```text
Ctrl+B 를 누르고 손을 뗀 뒤  D
```
화면에 `[detached (from session ftz)]`가 나오면 성공입니다. 이제 VS Code를 닫거나 SSH를 끊어도 됩니다.

> `Ctrl+C`는 나가는 키가 아니라 **채점을 멈추는 키**입니다. 세션 안에서 `exit`를 입력해도 세션이 종료되고 채점이 멈춥니다.

**다시 들어가기**
```bash
ssh gpu-docker                          # 1. 서버에 다시 접속 (VS Code라면 Remote-SSH로 접속)
cd ~/workspace/SoftMax_Analysis         # 2. 프로젝트 폴더로 이동
bash tmux_ftz.sh status                 # 3. (선택) 세션이 살아 있는지, 로그 마지막 줄 확인
bash tmux_ftz.sh attach                 # 4. 세션 화면으로 들어가기
```

스크립트 없이 tmux 명령만 쓸 때는 다음과 같습니다.
```bash
tmux ls                     # 세션 목록 (예: "ftz: 1 windows ...")
tmux attach -t ftz          # ftz 세션으로 들어가기
tmux attach                 # 세션이 하나뿐이면 이름 없이도 됨
```

**지금 tmux 안에 있는지 헷갈릴 때**
```bash
echo $TMUX                  # 무언가 출력되면 tmux 안, 빈 줄이면 tmux 밖
```
화면 맨 아래에 초록색 줄(`[ftz] 0:bash*`)이 보이면 tmux 안입니다.

---

## 3. 직접 명령으로 실행하기

스크립트 없이 tmux 명령만으로도 같은 일을 할 수 있습니다.

```bash
tmux new -s ftz                     # 1. 세션 만들고 들어가기 (화면 아래에 초록 줄이 생김)
cd ~/workspace/SoftMax_Analysis     # 2. 프로젝트 폴더로 이동
uv run eval_ftz_perplexity.py --eval-token-counts 2048 2>&1 | tee run_2048.log   # 3. 실행
                                    # 4. 빠져나오기: Ctrl+B를 누르고 손을 뗀 뒤 D
tmux attach -t ftz                  # 5. 나중에 다시 들어가기
```

| 명령 | 뜻 |
|---|---|
| `tmux new -s ftz` | `ftz`라는 이름의 새 세션을 만들고 들어감 |
| `tmux attach -t ftz` | `ftz` 세션으로 다시 들어감 |
| `tmux ls` | 실행 중인 세션 목록 |
| `tmux kill-session -t ftz` | `ftz` 세션 종료 (안에서 실행 중인 작업도 멈춤) |
| `exit` (세션 안에서) | 지금 세션 종료 |

`2>&1 | tee 파일이름`은 화면 출력을 그대로 보여 주면서 같은 내용을 파일에도 저장하는 부분입니다.

---

## 4. 세션 안에서 쓰는 키

tmux 단축키는 모두 **`Ctrl+B`를 먼저 누르고 손을 뗀 뒤** 다음 키를 누릅니다.

| 키 | 하는 일 |
|---|---|
| `Ctrl+B` → `D` | 세션에서 빠져나오기 (작업은 계속) |
| `Ctrl+B` → `[` | 스크롤 모드. 방향키·PageUp/PageDown으로 이전 출력 보기, `q`로 끝내기 |
| `Ctrl+B` → `C` | 세션 안에 새 창 만들기 (예: `nvidia-smi` 확인용) |
| `Ctrl+B` → `0`, `1`, … | 창 번호로 이동 |

> 세션 안에서 `Ctrl+C`를 누르면 **실행 중인 채점이 멈춥니다.** 빠져나올 때는 `Ctrl+B` → `D`를 쓰세요.

---

## 5. 나갔다가 다시 접속했을 때

```bash
cd ~/workspace/SoftMax_Analysis
bash tmux_ftz.sh status      # 세션이 있는지, 로그 마지막 줄, GPU 사용 현황
bash tmux_ftz.sh attach      # 세션 화면으로 돌아가기
```

- **아직 실행 중이면**: 진행 줄(`윈도 n/62 채점 …, 남은 예상 …s`)이 보입니다.
- **끝났으면**: PPL 표, 1차·2차 FTZ 통계, 저장 폴더 경로, `[끝] 종료 코드`가 화면에 남아 있습니다.

결과는 화면과 별개로 파일에도 저장되어 있습니다.
```bash
ls -t results/                          # 실행 시각별 폴더 (맨 위가 최신)
cat results/<가장 최근 폴더>/summary.json
ls -t logs/                             # 화면 출력 기록 (tmux_ftz.sh로 실행했을 때)
```

내 PC로 결과를 가져오려면 내 PC의 PowerShell에서 실행합니다.
```powershell
scp -r gpu-docker:~/workspace/SoftMax_Analysis/results ./results_server
```

---

## 6. tmux로도 막을 수 없는 경우

tmux는 SSH 연결이 끊기는 것만 막아 줍니다. 아래 경우에는 실행이 멈추고 세션도 사라집니다.

| 상황 | 결과 |
|---|---|
| Docker 컨테이너가 멈추거나 다시 시작됨 | 세션과 실행 중인 작업 모두 사라짐 |
| 서버 재부팅 | 위와 같음 |
| 세션 안에서 `Ctrl+C` 또는 `exit` | 작업 멈춤 또는 세션 종료 |
| `bash tmux_ftz.sh stop` | 세션 종료 |

이미 저장된 `results/`와 `logs/` 파일은 남습니다. 단, 컨테이너를 **삭제**하면 그 안의 파일도 사라지므로 결과는 미리 내 PC로 옮겨 두세요.

---

## 7. 자주 겪는 문제

| 증상 | 해결 |
|---|---|
| `tmux: command not found` | `apt-get install -y tmux` |
| `세션 'ftz'이 이미 있습니다` | 이전 세션이 남아 있음. `bash tmux_ftz.sh attach`로 들어가 확인하거나, 끝난 세션이면 `bash tmux_ftz.sh stop` 후 다시 시작 |
| `$'\r': command not found` | 스크립트 줄바꿈이 Windows 형식(CRLF)으로 바뀜. 서버에서 `sed -i 's/\r$//' tmux_ftz.sh` 실행. 저장소의 `.gitattributes`가 이를 막아 주지만, 그 전에 받은 파일이면 필요함 |
| `sessions should be nested with care` | 이미 tmux 안에 있음. 스크립트의 `attach`는 이 경우 자동으로 세션을 바꿔 줌 |
| VS Code 터미널에서 마우스 스크롤이 안 됨 | `Ctrl+B` → `[` 후 방향키로 스크롤 |
| 세션이 없다고 나오는데 결과가 궁금함 | `ls -t logs/`와 `ls -t results/`로 마지막 기록 확인 |
