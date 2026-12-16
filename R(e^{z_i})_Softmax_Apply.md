# R(e^{z_i})와 p_i에 FTZ를 두 번 적용하는 방식

> **상태**
> - 채점 쪽은 코드로 작성했습니다. 계산은 [e_i_and_p_i.py](e_i_and_p_i.py)에 있고, 채점은 [eval_ftz_perplexity.py](eval_ftz_perplexity.py)가 합니다. 채점 조건은 **FTZ 끔**과 **e_i·p_i 두 번 FTZ** 두 가지뿐입니다.
> - **새 코드는 아직 한 번도 실행하지 않았습니다.** 검증(5장)은 사용자 허락을 받은 뒤 진행합니다.
> - 문장 생성 쪽([post_softmax_ftz.py](post_softmax_ftz.py))은 아직 바꾸지 않았습니다. 지금도 최종 확률 p_i에 FTZ를 한 번만 적용합니다(4장).
> - FTZ 기준은 FP16 finfo.tiny = 2⁻¹⁴ ≈ 6.1035e-5입니다. 이 기준을 두 번 적용합니다. 한 번은 지수값 e_i에, 한 번은 나눈 결과 p_i에 적용합니다.

---

## 1. 계산식

R(·)은 FP16으로 반올림하는 것을 뜻합니다. 기호는 다음과 같습니다.

- z_i = logit_i / T: 후보 i의 원점수를 온도 T로 나눈 값
- m = max_j z_j: 그중 가장 큰 값

$$\tilde e_i = \mathrm{FTZ}\big(R(e^{z_i-m})\big),\qquad \tilde S = R\Big(\sum_j \tilde e_j\Big),\qquad \tilde p_i = \mathrm{FTZ}\big(R(\tilde e_i/\tilde S)\big)$$

FTZ(x)는 0 < x < 2⁻¹⁴이면 x를 0으로 바꾸고, 그 밖의 값은 그대로 둡니다. 2차 FTZ 뒤에는 남은 확률의 합이 1보다 작아지므로, 남은 확률을 다시 합 1로 맞춥니다(재정규화).

### 확정된 결정 (D1~D6)

| 번호 | 항목 | 결정 |
|---|---|---|
| D1 | 최댓값 빼기 | m을 뺀다 |
| D2 | z_i − m 정밀도 | FP32로 빼고 FP16으로 반올림 |
| D3 | 합 S 정밀도 | 내부 FP32로 더한 뒤 FP16으로 반올림 |
| D4 | FTZ 적용 위치 | **(b) e_i와 p_i 모두** |
| D5 | 나누기 정밀도 | FP32로 나눈 뒤 FP16으로 반올림 |
| D6 | 온도 | 채점 1.0, 생성 0.6 |

### 계산 순서 (코드: `e_i_and_p_i.exp_and_post_ftz_softmax`)

| 순서 | 계산 | 정밀도 |
|---|---|---|
| 1 | z_i = logit_i / T, z_i − m | FP32로 계산 후 FP16 반올림 (D2) |
| 2 | e_i = R(exp(z_i − m)) | FP16 |
| 3 | **1차 FTZ:** 0 < e_i < 2⁻¹⁴ → 0 | 기존 `post_softmax_ftz` 함수 재사용 |
| 4 | S̃ = R(Σ ẽ_j) | 내부 FP32로 더한 뒤 FP16 반올림 (D3) |
| 5 | p̃_i = R(ẽ_i / S̃) | FP32로 나눈 뒤 FP16 반올림 (D5) |
| 6 | **2차 FTZ:** 0 < p̃_i < 2⁻¹⁴ → 0 | 기존 `post_softmax_ftz` 함수 재사용 |
| 7 | 남은 확률을 다시 합 1로 맞춤 | FP64 (채점 코드에서 수행) |

`apply_ftz=False`로 부르면 3단계와 6단계만 건너뜁니다. **비교 기준인 FTZ 끔도 이 함수로 계산합니다.** 그래야 두 조건의 차이에 반올림 방식의 차이가 섞이지 않고 FTZ 효과만 남습니다.

---

## 2. 두 FTZ가 지우는 범위 (원점수 기준)

| | 조건 | 채점 (T=1.0) | 생성 (T=0.6) |
|---|---|---|---|
| FTZ 전에 이미 0 | z_i − m < 약 −25·ln2 ≈ −17.33 | FP16 반올림만으로 0 | 같음 (×T) |
| 1차 | z_i − m < −14·ln2 ≈ −9.704 | 1위보다 9.70 넘게 낮은 후보 | 1위보다 5.82 넘게 낮은 후보 |
| 2차 | z_i − m < −9.704 + ln S̃ | 1차보다 ln S̃만큼 더 넓음 | 같음 |

- S̃ ≥ 1이므로(1위 후보는 e⁰ = 1) 2차 범위가 1차 범위보다 넓습니다. 1차에서 지워진 후보는 모두 2차 범위 안에도 들어갑니다.
- 그래서 최종적으로 지워지는 후보는 ẽ_i < S̃·2⁻¹⁴입니다. 예전 방식(post-softmax FTZ: e_i < S·2⁻¹⁴)과는 **분모가 S̃인지 S인지**만 다릅니다. 1차에서 지운 만큼 S̃가 작기 때문에, 경계에 걸친 일부 후보는 새 방식에서 살아남을 수 있습니다.
- **합 S̃의 FP16 넘침:** S̃가 65504를 넘으면 무한대가 되어 모든 확률이 0이 됩니다. 실제 모델에서는 드물 것으로 보이지만, 넘친 경우는 `sum_overflow`로 기록하고 화면에도 경고를 띄웁니다.

---

## 3. 비교 채점 (작성 완료)

**[e_i_and_p_i.py](e_i_and_p_i.py)**
- `exp_and_post_ftz_softmax(logits, temperature, apply_ftz)`는 확률과 함께 단계별 통계를 돌려줍니다.
  - FTZ 전부터 0이던 개수
  - 1차 FTZ로 0이 된 개수와 그 지수값의 합
  - 나누기 반올림으로 0이 된 개수
  - 2차 FTZ로 0이 된 개수와 그 확률의 합
  - 합 S̃ 값과 넘침 여부

**[eval_ftz_perplexity.py](eval_ftz_perplexity.py)**

| 위치 | 내용 |
|---|---|
| 채점 조건 | `no_ftz`(FTZ 끔)와 `exp_post_ftz`(e_i·p_i 두 번 FTZ). 모델은 창마다 한 번만 실행하고, 두 조건이 같은 원점수를 함께 씀 |
| `score_rows` | 두 조건의 확률을 만들고, 재정규화한 뒤 정답의 −log p를 계산함. 정답 확률이 0이면 무한대로 기록함 |
| 정답별 기록 열 | `rank_target`, `target_z_minus_m`, `p_target_no_ftz`, `entropy_no_ftz`, `zeros_before_ftz`, `stage1_flushed_count`, `stage1_removed_exp_sum`, `stage2_flushed_count`, `stage2_removed_mass`, `zeros_after_division`, `removed_mass_total`, `target_flushed`, `target_flushed_stage`(0 = 안 됨, 1 = 1차, 2 = 2차 또는 나누기 반올림), `sum_overflow` |
| `nucleus_columns` | `--nucleus-top-p`를 주면 같은 두 조건으로 top-p 후보 수를 계산함 (생성 온도 0.6) |
| `prob_histogram.json` | **1차 FTZ 전 e_i**의 크기 분포. 2⁻¹⁴보다 작은 구간이 1차 FTZ 대상 |
| `cases/` | 정답이 0이 된 사례마다 0이 된 단계, z_i − m 값, FTZ 끔 상위 후보를 저장 |
| `summary.json` | `conditions`, `prob_dtype`(float16), `ftz_rule`(1장의 순서)을 기록 |

---

## 4. 문장 생성 코드 (아직 하지 않음)

[post_softmax_ftz.py](post_softmax_ftz.py)의 `select_next_token`은 지금도 `torch.softmax` 뒤에 `post_softmax_ftz`를 한 번만 적용합니다. 채점과 같은 방식으로 생성하려면 다음과 같이 바꿀 수 있습니다.

1. 확률을 만드는 부분을 `exp_and_post_ftz_softmax(scores, temperature=0.6, apply_ftz=not no_ftz)`로 바꿉니다.
2. 재정규화, top-p, 샘플링(`top_p_probabilities`)은 그대로 둡니다.
3. 생성 단계별 통계에 1차와 2차 통계를 따로 출력합니다.

예전 방식(한 번 FTZ)을 남겨 둘지는 정해야 합니다(6장).

---

## 5. 검증 (실행은 사용자 허락 후)

| 순서 | 검증 | 통과 기준 |
|---|---|---|
| V1 | FTZ 끔: 단계별 함수 vs `torch.softmax(dtype=float16)` | 최대 차이를 측정해 기록. 0이 아니면 그 크기를 논문에 적음 |
| V2 | 원점수 기준 확인 | 1차에서 0이 된 모든 후보가 z_i − m < −9.704 범위에 있음. 경계 근처는 반올림 때문에 따로 확인 |
| V3 | 포함 관계 | 1차에서 0이 된 후보는 최종 결과에서도 0 |
| V3c | 재정규화 확인 | 2차 FTZ 뒤 합이 1보다 작고, 재정규화 뒤 다시 1이 됨 |
| V4 | 합계 일치 | 정답별 기록의 합 = 요약 파일의 합 |
| V5 | 예전 결과와 비교 | 첫 2,048개에서 예전 방식(PPL 6.259657, 정답 35개 0)과 새 방식의 차이를 기록. 1장 결과처럼 같거나 조금 적게 지워져야 함 |
| V6 | 재실행 일치 | 같은 설정으로 두 번 실행하면 모든 열이 같음 (CPU, 이후 GPU) |

검증 순서: 작은 시험 모델 → 실제 3B 모델 첫 2,048개 → 전체 32,768개(GPU 권장).

---

## 6. 논문에 적어야 할 것

- FTZ 적용 위치는 R(e^{z_i − m})과 R(ẽ_i / S̃) 두 곳이고, m을 뺀다는 점
- 2차 FTZ 뒤에 재정규화한다는 점
- 정밀도: 뺄셈은 FP32 → FP16, 합은 내부 FP32 → FP16, 나누기는 FP32 → FP16
- FTZ 기준: FP16 finfo.tiny = 2⁻¹⁴. 원점수로는 1위보다 9.704·T 낮은 경계
- FTZ 전에 이미 0인 구간(z_i − m < 약 −17.33)과 FTZ가 지운 구간을 나눠 보고
- **소프트웨어로 흉내 낸 FTZ**라는 점. 실제 GPU 하드웨어 FTZ는 커널 안의 exp 구현과 덧셈 순서에 따라 다를 수 있음
- 모델 내부(attention 안의 softmax 등)에는 FTZ를 적용하지 않았다는 점

---

## 7. 남은 일

- [x] D1~D6 결정
- [x] 두 번 FTZ 계산 함수 작성 ([e_i_and_p_i.py](e_i_and_p_i.py))
- [x] 채점을 FTZ 끔 vs e_i·p_i 두 번 FTZ로 변경 ([eval_ftz_perplexity.py](eval_ftz_perplexity.py))
- [ ] 검증 V1~V6 실행 허락
- [ ] 문장 생성 코드를 두 번 FTZ로 바꿀지, 예전 방식을 옵션으로 남길지
- [ ] `config.yaml`의 `ftz_scope` 값을 `exp_and_probabilities`로 바꿀지 (지금 값 `weights`는 실행할 때 경고만 띄움)
- [ ] 설명 페이지(아티팩트) 두 개를 새 방식으로 수정
