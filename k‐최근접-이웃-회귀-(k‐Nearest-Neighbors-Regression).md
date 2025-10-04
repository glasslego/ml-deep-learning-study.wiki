# k-최근접 이웃 회귀 (k-Nearest Neighbors Regression)

## 개요
- k-최근접 이웃 회귀는 분류 알고리즘인 k-NN을 회귀 문제에 적용한 것
- 연속적인 수치를 예측하는 데 사용
- 새로운 데이터의 값을 예측할 때 가장 가까운 k개 이웃의 값들을 평균하여 결과를 도출

## 핵심 개념

### 1. 회귀 vs 분류
**분류 (Classification)**:
- 불연속적인 클래스 레이블 예측
- 예: 스팸/정상, 고양이/개, A/B/C 등급
- 결과: 카테고리

**회귀 (Regression)**:
- 연속적인 수치 값 예측
- 예: 집값, 온도, 주가, 키, 몸무게
- 결과: 실수

### 2. k-NN 회귀의 동작 원리
1. 새로운 데이터 포인트가 주어짐
2. 훈련 데이터에서 가장 가까운 k개의 이웃을 찾음
3. k개 이웃의 타겟 값들의 **평균**을 계산
4. 평균값을 예측 결과로 반환

```python
# k=3인 경우 예시
이웃1의 값: 100
이웃2의 값: 120
이웃3의 값: 110
예측값 = (100 + 120 + 110) / 3 = 110
```

## 결정계수 (R²)

### 1. 정의
결정계수는 회귀 모델이 데이터의 변동을 얼마나 잘 설명하는지를 나타내는 지표입니다.

**공식**:
```
R² = 1 - (SSres / SStot)

SSres = Σ(y_actual - y_predicted)²  # 잔차제곱합
SStot = Σ(y_actual - y_mean)²       # 전체제곱합
```

### 2. 해석
- **R² = 1**: 완벽한 예측 (모든 점이 예측선 위에)
- **R² = 0**: 평균값으로 예측하는 것과 동일
- **R² < 0**: 평균값으로 예측하는 것보다 나쁨

```python
from sklearn.metrics import r2_score

# R² 계산
r2 = r2_score(y_true, y_pred)
print(f"결정계수: {r2:.4f}")

# 또는 모델의 score 메서드 사용
r2 = model.score(X_test, y_test)
```

### 3. 다른 회귀 평가 지표

**평균 절댓값 오차 (MAE)**:
```
MAE = (1/n) × Σ|y_actual - y_predicted|
```

**평균 제곱근 오차 (RMSE)**:
```
RMSE = √[(1/n) × Σ(y_actual - y_predicted)²]
```

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
```

## 과적합과 과소적합

### 1. 편향-분산 트레이드오프 (Bias-Variance Tradeoff)

**편향 (Bias)**:
- 모델이 실제 함수를 얼마나 정확하게 근사하는가
- 높은 편향 = 과소적합

**분산 (Variance)**:
- 훈련 데이터가 조금 바뀔 때 예측이 얼마나 달라지는가
- 높은 분산 = 과적합

### 2. k값에 따른 영향

**k가 작을 때 (k=1)**:
- 낮은 편향, 높은 분산
- 훈련 데이터에 민감하게 반응
- **과적합** 경향
- 예측 곡선이 매우 복잡하고 불규칙

**k가 클 때 (k=전체)**:
- 높은 편향, 낮은 분산
- 모든 데이터의 평균으로 예측
- **과소적합** 경향
- 예측 곡선이 매우 단순 (상수)

```python
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor

# k값에 따른 예측 곡선 비교
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
k_values = [1, 5, 10]

for i, k in enumerate(k_values):
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train, y_train)
    
    # 예측 곡선 그리기
    x_range = np.linspace(X.min(), X.max(), 100)
    y_pred = knn.predict(x_range.reshape(-1, 1))
    
    axes[i].scatter(X_train, y_train, alpha=0.6)
    axes[i].plot(x_range, y_pred, 'r-', linewidth=2)
    axes[i].set_title(f'k={k}')
    axes[i].set_xlabel('X')
    axes[i].set_ylabel('y')

plt.tight_layout()
plt.show()
```

### 3. 최적의 k값 찾기

**검증 곡선 (Validation Curve)**:
```python
from sklearn.model_selection import validation_curve

k_range = range(1, 21)
train_scores, val_scores = validation_curve(
    KNeighborsRegressor(), X, y,
    param_name='n_neighbors',
    param_range=k_range,
    cv=5, scoring='r2'
)

# 평균과 표준편차 계산
train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

# 시각화
plt.plot(k_range, train_mean, 'o-', label='Training Score')
plt.plot(k_range, val_mean, 'o-', label='Validation Score')
plt.fill_between(k_range, train_mean - train_std, train_mean + train_std, alpha=0.1)
plt.fill_between(k_range, val_mean - val_std, val_mean + val_std, alpha=0.1)
plt.xlabel('k (Number of Neighbors)')
plt.ylabel('R² Score')
plt.legend()
plt.show()

# 최적 k값
optimal_k = k_range[np.argmax(val_mean)]
print(f"최적 k값: {optimal_k}")
```

## 데이터 형태 변환 (Reshaping)

### 1. 1차원 데이터의 문제
```python
# 1차원 배열
X = np.array([1, 2, 3, 4, 5])
print(X.shape)  # (5,)

# Scikit-learn은 2차원 배열을 요구
# ValueError: Expected 2D array, got 1D array instead
```

### 2. reshape를 이용한 변환
```python
# 1차원을 2차원으로 변환
X_2d = X.reshape(-1, 1)  # (-1, 1): n행 1열
print(X_2d.shape)  # (5, 1)

# 또는
X_2d = X[:, np.newaxis]  # 새로운 축 추가
```

**reshape 매개변수**:
- `reshape(행, 열)`: 지정한 형태로 변환
- `reshape(-1, 1)`: n행 1열 (행 수는 자동 계산)
- `reshape(1, -1)`: 1행 n열 (열 수는 자동 계산)

### 3. 다차원 배열 변환
```python
# 3차원을 2차원으로
arr_3d = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print(arr_3d.shape)  # (2, 2, 2)

arr_2d = arr_3d.reshape(-1, 2)  # n행 2열로 변환
print(arr_2d.shape)  # (4, 2)
```

## k-NN 회귀 구현 예제

### 1. 기본 구현
```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# 데이터 준비 (1차원 → 2차원 변환 필요)
X = perch_length.reshape(-1, 1)  # 길이를 특성으로
y = perch_weight                 # 무게를 타겟으로

# 훈련-테스트 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 모델 훈련
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)

# 예측 및 평가
y_pred = knn.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R² Score: {r2:.4f}")
print(f"MAE: {mae:.4f}")
```

### 2. k값 최적화
```python
def find_optimal_k(X, y, k_range=range(1, 21)):
    """최적의 k값을 찾는 함수"""
    best_k = 1
    best_score = -np.inf
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    for k in k_range:
        knn = KNeighborsRegressor(n_neighbors=k)
        knn.fit(X_train, y_train)
        score = knn.score(X_test, y_test)
        
        if score > best_score:
            best_score = score
            best_k = k
    
    return best_k, best_score

optimal_k, best_score = find_optimal_k(X, y)
print(f"최적 k: {optimal_k}, 최고 점수: {best_score:.4f}")
```

### 3. 시각화
```python
def plot_regression_results(X, y, k=5):
    """k-NN 회귀 결과 시각화"""
    # 모델 훈련
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X, y)
    
    # 예측선 그리기 위한 구간 생성
    x_range = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_pred_range = knn.predict(x_range)
    
    # 시각화
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, alpha=0.6, label='Training Data')
    plt.plot(x_range, y_pred_range, 'r-', linewidth=2, label=f'k-NN (k={k})')
    plt.xlabel('Feature')
    plt.ylabel('Target')
    plt.title(f'k-NN Regression (k={k})')
    plt.legend()
    plt.show()

# 다양한 k값으로 시각화
for k in [1, 5, 20]:
    plot_regression_results(X, y, k)
```

## 고급 기법

### 1. 가중치 적용
```python
# 거리에 반비례하는 가중치 적용
knn_weighted = KNeighborsRegressor(
    n_neighbors=5,
    weights='distance'  # 'uniform', 'distance', 또는 함수
)
knn_weighted.fit(X_train, y_train)

# 사용자 정의 가중치 함수
def custom_weights(distances):
    """사용자 정의 가중치 함수"""
    return 1 / (1 + distances)  # 시그모이드 형태

knn_custom = KNeighborsRegressor(
    n_neighbors=5,
    weights=custom_weights
)
```

### 2. 다차원 회귀
```python
# 다중 특성을 사용한 회귀
X_multi = np.column_stack([feature1, feature2, feature3])
y = target

# 모델 훈련
knn_multi = KNeighborsRegressor(n_neighbors=5)
knn_multi.fit(X_multi, y)

# 예측
new_sample = [[25.0, 3.5, 150.0]]  # 3개 특성
prediction = knn_multi.predict(new_sample)
```

### 3. 교차 검증
```python
from sklearn.model_selection import cross_val_score

# 5-fold 교차 검증
cv_scores = cross_val_score(
    KNeighborsRegressor(n_neighbors=5),
    X, y, cv=5, scoring='r2'
)

print(f"CV R² scores: {cv_scores}")
print(f"Mean CV score: {cv_scores.mean():.4f}")
print(f"Std CV score: {cv_scores.std():.4f}")
```

## 성능 향상 방법

### 1. 피처 스케일링
```python
from sklearn.preprocessing import StandardScaler

# 다중 특성 데이터의 스케일링
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
score = knn.score(X_test_scaled, y_test)
```

### 2. 피처 선택
```python
from sklearn.feature_selection import SelectKBest, f_regression

# 가장 중요한 k개 피처 선택
selector = SelectKBest(score_func=f_regression, k=3)
X_selected = selector.fit_transform(X, y)

# 선택된 피처로 모델 훈련
knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_selected, y)
```

### 3. 차원 축소
```python
from sklearn.decomposition import PCA

# 주성분 분석으로 차원 축소
pca = PCA(n_components=0.95)  # 95% 분산 유지
X_reduced = pca.fit_transform(X)

knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_reduced, y)
```

## k-NN 회귀의 장단점

### 장점
1. **직관적**: 이해하기 쉬운 알고리즘
2. **비모수적**: 데이터 분포에 대한 가정 없음
3. **비선형**: 복잡한 비선형 관계도 모델링 가능
4. **지역적**: 국소적인 패턴을 잘 포착

### 단점
1. **계산 비용**: 모든 훈련 데이터와 거리 계산
2. **저장 공간**: 모든 훈련 데이터를 메모리에 보관
3. **차원의 저주**: 고차원에서 성능 저하
4. **경계 효과**: 훈련 영역을 벗어난 예측 불가

## 정리

k-NN 회귀는:
- **단순하면서도 효과적인** 회귀 알고리즘
- **k값 선택**이 성능에 결정적 영향
- **데이터 전처리**가 매우 중요 (특히 스케일링)
- **지역적 패턴**을 잘 학습하는 특성
- **계산 비용**과 **메모리 사용량**이 큰 단점

회귀 문제에서 k-NN은 복잡한 비선형 관계를 모델링할 수 있는 강력한 도구이지만, 적절한 k값 선택과 데이터 전처리가 성공의 열쇠입니다.