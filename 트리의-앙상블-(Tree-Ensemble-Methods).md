## 개요
앙상블은 더 좋은 예측 결과를 얻기 위해 여러 개의 모델을 훈련하는 머신러닝 알고리즘입니다. 특히 결정 트리 기반의 앙상블 방법들이 뛰어난 성능을 보입니다.

## 랜덤 포레스트 (Random Forest)

### 기본 개념
- 부트스트랩 샘플을 사용해 여러 개의 결정 트리를 훈련
- 각 노드에서 전체 특성 중 일부만 무작위로 선택하여 최적 분할 찾기
- 모든 트리의 예측을 평균내어 최종 예측 수행

### 부트스트랩 (Bootstrap)
- 훈련 세트에서 중복을 허용하여 동일한 크기로 샘플링
- 각 트리는 서로 다른 부트스트랩 샘플로 훈련

### 특성
- **n_estimators**: 트리의 개수 (기본값: 100)
- **max_features**: 각 노드에서 고려할 특성의 개수
- **bootstrap**: 부트스트랩 샘플 사용 여부

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_jobs=-1, random_state=42)
scores = cross_validate(rf, train_input, train_target, return_train_score=True, n_jobs=-1)
```

### OOB 점수 (Out-Of-Bag Score)
- 부트스트랩 샘플에 포함되지 않은 샘플들로 평가
- 검증 세트 없이도 모델 성능 평가 가능

```python
rf = RandomForestClassifier(oob_score=True, n_jobs=-1, random_state=42)
rf.fit(train_input, train_target)
print(rf.oob_score_)
```

## 엑스트라 트리 (Extra Trees)

### 특징
- 랜덤 포레스트와 유사하지만 더 많은 무작위성 도입
- 부트스트랩 샘플 대신 전체 훈련 세트 사용
- 노드를 분할할 때 최적의 임곗값을 찾지 않고 무작위로 선택

### 장점
- 더 빠른 훈련 속도
- 과대적합 위험 감소
- 더 많은 다양성으로 인한 일반화 성능 향상

```python
from sklearn.ensemble import ExtraTreesClassifier

et = ExtraTreesClassifier(n_jobs=-1, random_state=42)
scores = cross_validate(et, train_input, train_target, return_train_score=True, n_jobs=-1)
```

## 그레이디언트 부스팅 (Gradient Boosting)

### 기본 개념
- 이전 모델의 오차를 보정하는 새로운 모델을 순차적으로 추가
- 깊이가 얕은 결정 트리를 여러 개 연결
- 각 트리는 이전 트리의 잔차(residual)를 학습

### 주요 매개변수
- **n_estimators**: 트리의 개수
- **learning_rate**: 각 트리의 기여도를 조절하는 학습률
- **max_depth**: 각 트리의 최대 깊이 (기본값: 3)

```python
from sklearn.ensemble import GradientBoostingClassifier

gb = GradientBoostingClassifier(n_estimators=500, learning_rate=0.2, random_state=42)
scores = cross_validate(gb, train_input, train_target, return_train_score=True, n_jobs=-1)
```

### 특징
- 학습률과 트리 개수는 서로 상충 관계
- 학습률이 낮으면 더 많은 트리가 필요
- 순차적 훈련으로 인해 병렬 처리 어려움

## 히스토그램 기반 그레이디언트 부스팅

### 장점
- 정형 데이터를 다루는 머신러닝 알고리즘 중 가장 인기
- 안정적인 성능과 뛰어난 속도
- 입력에 누락된 특성이 있어도 전처리 없이 사용 가능

```python
from sklearn.ensemble import HistGradientBoostingClassifier

hgb = HistGradientBoostingClassifier(random_state=42)
scores = cross_validate(hgb, train_input, train_target, return_train_score=True, n_jobs=-1)
```

### 특성 중요도
- `permutation_importance()` 함수 사용 권장
- 특성을 하나씩 무작위로 섞어서 성능 변화 측정

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(hgb, train_input, train_target, 
                               n_repeats=10, random_state=42, n_jobs=-1)
print(result.importances_mean)
```

## XGBoost

### 특징
- 사이킷런 호환 API 제공
- GPU 지원으로 빠른 훈련 가능
- 다양한 고급 기능 제공

```python
from xgboost import XGBClassifier

xgb = XGBClassifier(tree_method='hist', random_state=42)
scores = cross_validate(xgb, train_input, train_target, return_train_score=True, n_jobs=-1)
```

## LightGBM

### 특징
- 마이크로소프트에서 개발
- 빠른 훈련 속도와 적은 메모리 사용량
- 범주형 특성을 자동으로 처리

```python
from lightgbm import LGBMClassifier

lgb = LGBMClassifier(random_state=42)
scores = cross_validate(lgb, train_input, train_target, return_train_score=True, n_jobs=-1)
```

## 앙상블 방법 비교

### 배깅 (Bagging) - 랜덤 포레스트, 엑스트라 트리
- 여러 모델을 독립적으로 훈련
- 예측 결과를 평균
- 과대적합 감소에 효과적

### 부스팅 (Boosting) - 그레이디언트 부스팅, XGBoost, LightGBM
- 순차적으로 모델을 훈련
- 이전 모델의 오차를 보정
- 높은 예측 성능

## 실제 사용 가이드

### 모델 선택 기준
1. **성능 우선**: XGBoost, LightGBM, 히스토그램 기반 부스팅
2. **해석 가능성**: 랜덤 포레스트
3. **빠른 훈련**: 엑스트라 트리
4. **안정성**: 랜덤 포레스트

### 하이퍼파라미터 튜닝
- 트리 개수부터 조정
- 학습률과 트리 깊이 함께 고려
- 교차 검증으로 최적값 탐색