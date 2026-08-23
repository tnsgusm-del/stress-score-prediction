# 스트레스 점수 예측 모델 (Stress Score Prediction)

> AI 헬스케어 4기 해커톤 · LightGBM 기반 회귀 · Public MAE 0.1720

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-gray)](https://lightgbm.readthedocs.io/)
[![Result](https://img.shields.io/badge/Public%20MAE-0.1720-brightgreen)]()

---

## 프로젝트 개요

건강·생활습관 데이터로 0~1 범위의 `stress_score`를 예측하는 회귀 문제입니다. 일일 제출 3회 제한, 외부 데이터 사용 불가, 사전학습 모델 사용은 허용되는 조건에서 진행했습니다.

| 항목 | 내용 |
|---|---|
| 문제 유형 | 회귀 (Regression) |
| 평가지표 | MAE |
| 데이터 | Train 3,000행 / Test 3,000행 |
| 최종 성과 | Public MAE **0.1720** |
| 최종 모델 | LightGBM 구성 A + 구성 B, 각 25-seed 앙상블 후 블렌딩 |
| 담당 역할 | EDA, 피처 엔지니어링, 모델 튜닝, 앙상블 설계 |

- **피처 16개**: 수치형 9 (`age`, `height`, `weight`, `cholesterol`, 수축/이완 혈압, `glucose`, `bone_density`, `mean_working`) + 범주형 7 (`gender`, `activity`, `smoke_status`, `medical_history`, `family_medical_history`, `sleep_pattern`, `edu_level`)
- **결측치 비율**: `medical_history` 43%, `family_medical_history` 50%, `edu_level` 20%, `mean_working` 34%

---

## 실행 환경 (Requirements)

```
python >= 3.10
```

```bash
pip install -r requirements.txt
```

노트북은 Google Colab 환경(`google.colab.drive`)을 기준으로 작성했습니다. 로컬에서 실행하려면 `DATA_PATH`와 Colab 마운트 관련 셀을 환경에 맞게 고치면 됩니다.

---

## 재현성 (Reproducibility)

- **CV 구성**: 5-fold × 25-seed 앙상블 (구성 A/B 각각)
- **핵심 하이퍼파라미터**는 아래 "모델 선택 & 튜닝" 참고 — Optuna 100회 이상 탐색 결과
- **`subsample_freq` 명시 필수**: LightGBM은 `subsample_freq=0`(기본값)일 때 `subsample` 값을 지정해도 실제로 bagging이 적용되지 않음. 아래 코드로 직접 확인 가능:

```python
m1 = LGBMRegressor(subsample=0.5, n_estimators=100)                 # subsample_freq 없음 → bagging 미적용
m2 = LGBMRegressor(subsample=0.5, subsample_freq=1, n_estimators=100)
np.allclose(m1.predict(X), m2.predict(X))  # False — 실제로 다르게 동작함
```

---

## EDA 주요 발견

- **타겟 분포**: 평균 0.482, 표준편차 0.288, skewness 0.058 — 특정 구간에 치우치지 않은 균등에 가까운 분포
- **상관관계**: 수치형 변수 중 `mean_working`만 유의미(|r| ≈ 0.18), 나머지는 전부 0.03 미만으로 매우 약함
- **Train/Test 분포 검증**: KS-test(전체 변수 p > 0.05) + Adversarial Validation(AUC 0.5231) — covariate shift 없음을 확인. 즉 CV-Public 점수 차이가 분포 차이 때문은 아님

---

## 전처리 & 피처 엔지니어링

### 결측치는 채우지 않는 게 더 나았음
최빈값/중앙값으로 대체했더니 오히려 성능이 떨어졌습니다(CV MAE 0.1669 → 0.1685). LightGBM이 결측치 자체를 분기 조건으로 학습해, "응답하지 않음"이라는 사실 자체를 신호로 활용하기 때문입니다. 예외적으로 `mean_working`만 중앙값 대체가 더 나아 이 컬럼만 대체했습니다.

### 범주형은 dtype을 명시해야 함
`LabelEncoder`로 정수 인코딩만 하고 `category` dtype을 지정하지 않으면, LightGBM이 이를 순서 있는 수치형처럼 취급해 단순 크다/작다 분기만 합니다. `astype('category')`로 명시해 Fisher 최적 그룹 분할을 쓰도록 하니 CV MAE가 0.1669 → 0.1662로 개선됐습니다.

### 살아남은 피처는 6개뿐
곱셈/비율 조합, 분위수 비닝, KMeans 클러스터링, 의학 공식(siMS) 기반 지표, 유전 프로그래밍(gplearn), 자동 피처엔지니어링(OpenFE) 등 30개 이상을 시도했지만 대부분 베이스라인보다 낮았습니다. 최종적으로 곱셈 기반 상호작용 피처 6개만 남았습니다.

- **구성 A**(`gender` 제외): `bone_cholesterol`, `glucose_cholesterol`, `glucose_bone`, `bp_cholesterol`, `weight_bone`
- **구성 B**(`gender` 포함): `bmi`, `bmi_cholesterol`, `activity_edu`

---

## 모델 선택 & 튜닝

8종 모델을 CV MAE 기준으로 비교했습니다.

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
    subsample_freq=1,        # 핵심: 이게 없으면 subsample이 무시됨
    colsample_bytree=0.6292825050574681,
    verbose=-1,
    n_jobs=-1
)
```

---

## CV vs Public 불일치

3,000개의 적은 학습 데이터에서는 CV 점수의 표본 변동성이 커서, CV가 개선돼도 Public 점수는 오히려 나빠지는 경우가 반복됐습니다.

| 제출 구성 | Public Score | 비고 |
|---|---|---|
| ① gender 제외 + 5개 조합 피처 (최초) | 0.1721 | 최고 기록 |
| ② gender 포함 + 3개 조합 피처 | 0.1722 | — |
| ③ ①에 5-seed 앙상블 추가 | 0.1729 | CV는 개선, Public은 악화 |
| ④ 5-seed + category dtype 추가 | 0.1730 | CV 0.1645로 최저였으나 Public은 오히려 악화 |
| ⑤ 결측치 최빈값/중앙값 대체 | 0.1735 | — |

이 관찰을 바탕으로 단일 모델의 CV를 파고드는 대신, 서로 다른 합리적인 모델을 평균해 분산을 줄이는 쪽으로 전략을 바꿨습니다.

---

## 최종 모델 전략

서로 다른 피처 구성을 쓰는 두 모델을 각각 25-seed 앙상블(5-fold × 25)한 뒤 50:50으로 블렌딩했습니다.

- **구성 A**: gender 제외 + 5개 조합 피처
- **구성 B**: gender 포함 + bmi 계열 3개 피처
- 두 예측의 평균 절대 차이 0.031 — 서로 다른 정보를 일부 포착하고 있다는 뜻
- **최종 제출 점수: 0.1720**

---

## 배운 점

- 결측치는 노이즈가 아니라 신호일 수 있음 — 응답률이 낮은 변수일수록 결측 자체가 채운 값보다 더 많은 정보를 담을 때가 있음
- 적은 데이터에서는 CV를 과신하면 안 됨 — 3,000개 규모에서는 CV의 작은 개선이 실제 성능 개선을 보장하지 않아 반복 검증이 필요함
- 신뢰할 수 없는 신호 위에서는 다양성 기반 앙상블이 단일 최적화보다 안정적임
- 라이브러리 기본값은 검증해야 함 — `subsample_freq`, `category` dtype처럼 당연해 보이는 설정이 실제로는 다르게 동작할 수 있음

시도했지만 효과 없었던 것들: TabPFN, Boruta 피처 선택, gplearn 유전 프로그래밍, OpenFE 자동 피처 엔지니어링, quantile binning, KMeans 클러스터링, monotonic constraints

---

## 프로젝트 구조

```
.
├── README.md
├── stress_score_final.ipynb   # 전체 분석 및 모델링 노트북
└── requirements.txt
```

### 실행 방법

```bash
pip install -r requirements.txt
jupyter notebook stress_score_final.ipynb
```

---

## 작성자

권순현 · 오즈코딩스쿨 의료 AI 헬스케어 · 2026
