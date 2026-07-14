# 스트레스 점수 예측 모델 (Stress Score Prediction)

> AI 헬스케어 4기 해커톤 — LightGBM 기반 회귀 모델
> 데이터 탐색부터 최종 제출까지의 전체 의사결정 과정 기록

| 항목 | 내용 |
|---|---|
| 문제 유형 | 회귀 (Regression) |
| 평가지표 | MAE (Mean Absolute Error) |
| 학습 데이터 | 3,000행 (Train) / 3,000행 (Test) |
| 최종 Public Score | **0.1720** |
| 사용 모델 | LightGBM (구성 A + 구성 B, 각 25-seed 앙상블 블렌딩) |

## 1. 문제 정의

건강·생활습관 데이터를 기반으로 0~1 범위의 `stress_score`를 예측하는 회귀 문제입니다.
일일 제출 3회 제한, 외부 데이터 사용 불가, 사전학습 모델 사용은 허용되는 조건에서 진행했습니다.

- **피처 개수**: 16개 (수치형 9 + 범주형 7)
  - 수치형: `age`, `height`, `weight`, `cholesterol`, 수축/이완 혈압, `glucose`, `bone_density`, `mean_working`
  - 범주형: `gender`, `activity`, `smoke_status`, `medical_history`, `family_medical_history`, `sleep_pattern`, `edu_level`
- **결측치**: `medical_history`(43%), `family_medical_history`(50%), `edu_level`(20%), `mean_working`(34%)

## 2. EDA 주요 발견

- **타겟 분포**: 평균 0.482, 표준편차 0.288, skewness 0.058 — 거의 균등분포에 가까워 특정 구간에 편향되지 않은 문제
- **상관관계**: 모든 수치형 변수 중 `mean_working`만 유의미한 상관관계(|r| ≈ 0.18)를 보였고, 나머지는 0.03 미만으로 매우 약함
- **Train/Test 분포 검증**: KS-test(전체 변수 p > 0.05) + Adversarial Validation(AUC = 0.5231)로 covariate shift가 없음을 확인 → CV-Public 점수 차이의 원인은 분포 차이가 아님

## 3. 전처리 & 피처 엔지니어링

### 결측치 처리
직관과 달리 **결측치를 채우지 않고 그대로 두는 것**이 최빈값/중앙값 대체보다 일관되게 더 좋은 성능을 보였습니다 (CV MAE 0.1669 → 0.1685로 악화). LightGBM이 결측치를 위한 분기를 자동으로 학습해, "응답하지 않음" 자체를 신호로 활용하기 때문입니다. 예외적으로 `mean_working`만 중앙값 대체가 더 나아 해당 컬럼만 대체했습니다.

### 범주형 dtype 명시
`LabelEncoder`로 정수 인코딩만 하고 `category` dtype을 명시하지 않으면, LightGBM이 이를 순서형 수치처럼 취급합니다. `astype('category')`로 명시해 진짜 범주형 분기 알고리즘(Fisher 최적 그룹 분할)을 사용하도록 하여 CV MAE가 0.1669 → 0.1662로 개선되었습니다.

### 피처 엔지니어링
곱셈/비율 조합, 분위수 비닝, KMeans 클러스터링, 의학 공식(siMS) 기반 지표, 유전 프로그래밍(gplearn), 자동 피처엔지니어링(OpenFE) 등 30개 이상을 시도했으나, 대부분 베이스라인보다 낮은 성능을 보였습니다. 최종적으로 살아남은 것은 곱셈 기반 상호작용 피처 6개뿐입니다.

- **구성 A** (`gender` 제외): `bone_cholesterol`, `glucose_cholesterol`, `glucose_bone`, `bp_cholesterol`, `weight_bone`
- **구성 B** (`gender` 포함): `bmi`, `bmi_cholesterol`, `activity_edu`

## 4. 모델 선택 & 튜닝

8종의 모델을 CV MAE 기준으로 비교했습니다.

| 모델 | CV MAE |
|---|---|
| **LightGBM (최종 선택)** | **0.1641** |
| XGBoost | 0.1722 |
| CatBoost | 0.1745 |
| Linear Tree | 0.1836 |
| DART | 0.1905 |
| TabPFN | 0.1928 |
| HistGradientBoosting | 0.1985 |
| MLP | 0.2444 |

Optuna로 100회 이상 탐색해 얻은 최종 하이퍼파라미터:

```python
BASE_PARAMS = dict(
    num_leaves=154,
    learning_rate=0.02043155508249906,
    n_estimators=1807,
    min_child_samples=6,
    subsample=0.5653883014026677,
    subsample_freq=1,        # 핵심 수정: bagging 활성화
    colsample_bytree=0.6292825050574681,
    verbose=-1,
    n_jobs=-1
)
```

## 5. 기술적 진단 (핵심 발견)

### ① `subsample_freq` 누락 버그
LightGBM의 `subsample`(=`bagging_fraction`)은 `subsample_freq`(=`bagging_freq`)가 0이 아닐 때만 실제로 작동합니다. 기본값은 0(비활성화)이라, 이를 명시하지 않으면 `subsample` 값을 아무리 바꿔도 bagging이 적용되지 않습니다.

```python
m1 = LGBMRegressor(subsample=0.5, n_estimators=100)                          # subsample_freq 없음
m2 = LGBMRegressor(subsample=0.5, subsample_freq=1, n_estimators=100)
np.allclose(m1.predict(X), m2.predict(X))  # → False (실제 적용 차이 확인)
```

버그 수정 후 CV 자체는 큰 변화가 없었지만(0.1669 수준 유지), 모든 최종 모델에 정확히 반영해 재현성을 확보했습니다.

### ② 정수 인코딩만으로는 "진짜 범주형"으로 인식되지 않음
`gender`, `smoke_status` 등을 정수로만 인코딩하면 LightGBM이 순서가 있는 수치형으로 오인해 단순 크다/작다 분기만 수행합니다. `category` dtype 명시로 해결했습니다.

## 6. CV vs Public 불일치

3,000개의 적은 학습 데이터에서는 CV 점수의 표본 변동성이 커서, CV가 개선돼도 Public 점수는 오히려 나빠지는 경우가 반복 관찰되었습니다.

| 제출 구성 | Public Score | 비고 |
|---|---|---|
| ① gender 제외 + 5개 조합 피처 (최초) | 0.1721 | 최고 기록 |
| ② gender 포함 + 3개 조합 피처 | 0.1722 | |
| ③ ①에 5-seed 앙상블 추가 | 0.1729 | CV는 개선, Public은 악화 |
| ④ 5-seed + category dtype 추가 | 0.1730 | CV 0.1645로 최저였으나 Public 악화 |
| ⑤ 결측치 최빈값/중앙값 대체 | 0.1735 | |

이 관찰을 바탕으로 **단일 모델의 CV 최적화 대신, 서로 다른 합리적인 모델을 평균해 분산을 줄이는 전략**으로 전환했습니다.

## 7. 최종 모델 전략

서로 다른 관점(피처 구성)을 가진 두 모델을 각각 25-seed 앙상블(5-fold × 25)한 뒤 50:50으로 블렌딩했습니다.

- **구성 A**: gender 제외 + 5개 조합 피처
- **구성 B**: gender 포함 + bmi 계열 3개 피처
- 두 예측의 평균 절대 차이 0.031 → 서로 다른 정보를 일부 포착
- **최종 제출 점수: 0.1720**

## 8. 배운 점

1. **결측치는 노이즈가 아닌 신호일 수 있다** — 응답률이 낮은 변수일수록, 결측 자체가 채워 넣은 값보다 더 많은 정보를 담을 수 있습니다.
2. **적은 데이터에서는 CV를 과신하지 말 것** — 3,000개 규모에서는 CV의 작은 개선이 실제 성능 개선을 보장하지 않으므로 반복 검증이 필수입니다.
3. **다양성 기반 앙상블이 단일 최적화보다 안정적** — 신뢰할 수 없는 신호 위에서는, 서로 다른 합리적 모델을 평균하는 것이 더 견고한 선택입니다.
4. **라이브러리의 기본값을 검증하라** — `subsample_freq`, `category` dtype처럼 당연하다고 생각한 설정이 실제로는 다르게 동작할 수 있습니다.

### 시도했으나 효과가 없었던 것들
TabPFN, Boruta 피처 선택, gplearn 유전 프로그래밍, OpenFE 자동 피처 엔지니어링, quantile binning, KMeans 클러스터링, monotonic constraints 등.

## 파일 구성

```
.
├── README.md                  # 프로젝트 개요 및 의사결정 과정 (본 파일)
├── stress_score_final.ipynb   # 전체 분석 및 모델링 노트북
└── requirements.txt           # 의존 패키지 목록
```

## 실행 방법

```bash
pip install -r requirements.txt
```

노트북은 Google Colab 환경(`google.colab.drive`)을 기준으로 작성되어 있습니다. 로컬에서 실행하려면 `DATA_PATH`와 Colab 마운트 관련 셀을 본인 환경에 맞게 수정하세요.

---
*OZ 코딩스쿨 AI 헬스케어 4기 — 권순현*
