## 개요
모델의 성능을 안정적으로 평가하고 최적의 하이퍼파라미터를 찾기 위한 핵심 기법들입니다.

## 검증 세트 (Validation Set)

### 필요성
- 테스트 세트는 최종 평가에만 사용해야 함
- 모델 튜닝 과정에서 테스트 세트를 사용하면 과대적합 위험
- 별도의 검증 세트가 필요

### 데이터 분할
```python
# 훈련 세트를 다시 훈련 세트와 검증 세트로 분할
sub_input, val_input, sub_target, val_target = train_test_split(
    train_input, train_target, test_size=0.2, random_state=42)
```

## 교차 검증 (Cross Validation)

### K-겹 교차 검증 (K-Fold Cross Validation)
- 훈련 세트를 k개의 폴드로 나눔
- k-1개 폴드로 훈련, 1개 폴드로 검증
- 모든 폴드가 한 번씩 검증 세트가 되도록 k번 반복

### 사이킷런에서의 교차 검증
```python
from sklearn.model_selection import cross_validate

scores = cross_validate(dt, train_input, train_target)
print(np.mean(scores['test_score']))
```

### 계층 k-겹 교차 검증 (Stratified K-Fold)
- 각 폴드에서 클래스 비율을 동일하게 유지
- 분류 문제에서 더 안정적인 결과

```python
from sklearn.model_selection import StratifiedKFold

splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = cross_validate(dt, train_input, train_target, cv=splitter)
```

## 하이퍼파라미터 튜닝

### 하이퍼파라미터란?
- 모델이 학습할 수 없는 매개변수
- 사용자가 직접 지정해야 하는 값
- 예: max_depth, min_impurity_decrease, learning_rate 등

### 그리드 서치 (Grid Search)
- 하이퍼파라미터 값들의 조합을 체계적으로 탐색
- 모든 조합에 대해 교차 검증 수행

```python
from sklearn.model_selection import GridSearchCV

params = {'min_impurity_decrease': [0.0001, 0.0002, 0.0003, 0.0004, 0.0005]}
gs = GridSearchCV(DecisionTreeClassifier(random_state=42), params, n_jobs=-1)
gs.fit(train_input, train_target)

print(gs.best_params_)
print(gs.best_estimator_)
```

### 복합 그리드 서치
```python
params = {
    'min_impurity_decrease': np.arange(0.0001, 0.001, 0.0001),
    'max_depth': range(5, 20, 1),
    'min_samples_split': range(2, 100, 10)
}
```

## 랜덤 서치 (Random Search)

### 그리드 서치의 한계
- 매개변수가 많아질수록 탐색 공간이 기하급수적으로 증가
- 모든 조합을 시도하기에는 시간이 오래 걸림

### 랜덤 서치의 장점
- 정해진 횟수만큼 랜덤하게 매개변수 조합을 선택
- 연속적인 매개변수도 탐색 가능
- 더 넓은 영역을 효율적으로 탐색

### 확률 분포 사용
```python
from scipy.stats import uniform, randint

params = {
    'min_impurity_decrease': uniform(0.0001, 0.001),  # 연속 균등 분포
    'max_depth': randint(20, 50),                     # 이산 균등 분포
    'min_samples_split': randint(2, 25),
    'min_samples_leaf': randint(1, 25),
}

from sklearn.model_selection import RandomizedSearchCV
gs = RandomizedSearchCV(DecisionTreeClassifier(random_state=42), params,
                        n_iter=100, n_jobs=-1, random_state=42)
```

## 모델 선택 과정

### 1단계: 교차 검증으로 모델 성능 평가
### 2단계: 그리드 서치로 하이퍼파라미터 튜닝
### 3단계: 최종 모델로 테스트 세트 평가

## 주의사항

### 데이터 누설 (Data Leakage)
- 검증 과정에서 테스트 세트 정보가 훈련에 사용되면 안 됨
- 교차 검증은 훈련 세트에서만 수행

### 과대적합
- 검증 세트에서도 과대적합이 발생할 수 있음
- 최종 평가는 반드시 테스트 세트에서 수행

## 실제 적용 팁

1. **적절한 폴드 수 선택**: 보통 5-10개 폴드 사용
2. **시간 고려**: 그리드 서치보다 랜덤 서치가 효율적일 수 있음
3. **매개변수 범위**: 너무 넓거나 좁지 않게 설정
4. **계층화**: 분류 문제에서는 StratifiedKFold 사용 권장