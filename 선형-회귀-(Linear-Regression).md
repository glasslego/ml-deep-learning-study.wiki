## 개요
- 선형 회귀는 가장 기본적이면서도 널리 사용되는 기계학습 알고리즘
- 독립변수와 종속변수 간의 선형 관계를 모델링
- 연속적인 수치를 예측하는 회귀 문제에서 기준점 역할을 하는 중요한 알고리즘

## 핵심 개념

### 1. 선형 회귀의 기본 형태

**단순 선형 회귀 (Simple Linear Regression)**:
```
y = wx + b
```
- y: 종속변수 (예측하려는 값)
- x: 독립변수 (입력 특성)
- w: 기울기 (가중치, weight)
- b: y절편 (편향, bias)

**다중 선형 회귀 (Multiple Linear Regression)**:
```
y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

### 2. 기하학적 해석
- **1차원**: 점들을 가장 잘 관통하는 **직선** 찾기
- **2차원**: 점들을 가장 잘 관통하는 **평면** 찾기
- **n차원**: 점들을 가장 잘 관통하는 **초평면** 찾기

### 3. 손실 함수 (Loss Function)

**평균 제곱 오차 (Mean Squared Error, MSE)**:
```
MSE = (1/n) × Σ(y_actual - y_predicted)²
```

**목적**: MSE를 최소화하는 w와 b를 찾기

## k-NN 회귀의 한계

### 1. 훈련 범위를 벗어난 예측
```python
# 농어 길이 데이터: 8.4cm ~ 44cm
# 50cm 농어의 무게를 예측하면?
knr = KNeighborsRegressor(n_neighbors=3)
knr.fit(train_input, train_target)

print(knr.predict([[50]]))  # [1033.33333333]
print(knr.predict([[100]]))  # [1033.33333333] (동일한 값!)
```

**문제점**:
- 훈련 데이터 범위를 벗어나면 **외삽(Extrapolation)** 불가
- 가장 큰 훈련 샘플들의 평균값으로 수렴
- 현실적으로 부정확한 예측 (100cm 농어와 50cm 농어가 같은 무게?)

### 2. k-NN의 본질적 한계
- **메모리 기반**: 모든 훈련 데이터를 저장
- **계산 비용**: 예측시마다 거리 계산
- **지역적 학습**: 전역적 패턴 학습 불가

## 선형 회귀의 동작 원리

### 1. 최소제곱법 (Least Squares Method)

**목적**: 잔차 제곱합을 최소화
```
RSS = Σ(y_i - (wx_i + b))²
```

**해석적 해 (Closed-form Solution)**:
```python
# 정규방정식 (Normal Equation)
# w = (X^T X)^(-1) X^T y

import numpy as np

def linear_regression_closed_form(X, y):
    # X에 절편항 추가
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    
    # 정규방정식으로 계수 계산
    coefficients = np.linalg.inv(X_with_intercept.T @ X_with_intercept) @ X_with_intercept.T @ y
    
    intercept = coefficients[0]
    coef = coefficients[1:]
    
    return coef, intercept
```

### 2. 경사하강법 (Gradient Descent)

**반복적 최적화**:
```python
def gradient_descent_linear_regression(X, y, learning_rate=0.01, max_iter=1000):
    n_samples, n_features = X.shape
    
    # 가중치 초기화
    w = np.zeros(n_features)
    b = 0
    
    for i in range(max_iter):
        # 예측값 계산
        y_pred = X @ w + b
        
        # 오차 계산
        error = y_pred - y
        
        # 그래디언트 계산
        dw = (1/n_samples) * X.T @ error
        db = (1/n_samples) * np.sum(error)
        
        # 파라미터 업데이트
        w -= learning_rate * dw
        b -= learning_rate * db
        
        # 손실 계산 (선택적)
        if i % 100 == 0:
            loss = np.mean(error**2)
            print(f"Iteration {i}: Loss = {loss:.4f}")
    
    return w, b
```

## Scikit-learn을 이용한 선형 회귀

### 1. 기본 사용법
```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 데이터 분할
train_input, test_input, train_target, test_target = train_test_split(
    perch_length.reshape(-1, 1), perch_weight, random_state=42
)

# 모델 훈련
lr = LinearRegression()
lr.fit(train_input, train_target)

# 예측
print(lr.predict([[50]]))  # [1241.83860323]

# 모델 파라미터
print(f"기울기 (coef_): {lr.coef_}")        # [39.01714496]
print(f"절편 (intercept_): {lr.intercept_}") # -709.0186449535477

# 성능 평가
train_score = lr.score(train_input, train_target)
test_score = lr.score(test_input, test_target)
print(f"훈련 R²: {train_score:.4f}")
print(f"테스트 R²: {test_score:.4f}")
```

### 2. 회귀 직선 시각화
```python
import matplotlib.pyplot as plt

# 훈련 데이터 시각화
plt.scatter(train_input, train_target, alpha=0.6, label='Training Data')

# 회귀 직선 그리기
x_range = np.linspace(15, 50, 100)
y_pred = lr.coef_[0] * x_range + lr.intercept_
plt.plot(x_range, y_pred, 'r-', linewidth=2, label='Linear Regression')

# 예측 포인트 표시
plt.scatter([50], [lr.predict([[50]])], color='red', s=100, marker='^', label='Prediction')

plt.xlabel('Length')
plt.ylabel('Weight')
plt.legend()
plt.show()
```

## 다항 회귀 (Polynomial Regression)

### 1. 비선형 관계 모델링

**문제**: 생선의 길이와 무게는 비선형 관계
- 길이가 2배 → 부피는 8배 (2³)
- 무게는 부피에 비례

**해결**: 다항식 특성 추가
```python
# 2차 다항식: y = w₁x² + w₂x + b
train_poly = np.column_stack((train_input**2, train_input))
test_poly = np.column_stack((test_input**2, test_input))

print(train_poly.shape)  # (42, 2) - 2차항과 1차항
```

### 2. 다항 회귀 모델 훈련
```python
# 다항 특성으로 선형 회귀 훈련
lr = LinearRegression()
lr.fit(train_poly, train_target)

# 예측
print(lr.predict([[50**2, 50]]))  # [1573.98423528]

# 계수 확인
print(f"계수: {lr.coef_}")        # [  1.01433211 -21.55792498]
print(f"절편: {lr.intercept_}")   # 116.0502107827827

# 수식: weight = 1.01 × length² - 21.6 × length + 116.05
```

### 3. 다항 회귀 곡선 시각화
```python
# 구간별 곡선 그리기
point = np.arange(15, 50)
plt.scatter(train_input, train_target, alpha=0.6)

# 다항 회귀 곡선
plt.plot(point, 1.01*point**2 - 21.6*point + 116.05, 'r-', linewidth=2)

# 50cm 예측점
plt.scatter([50], [1574], color='red', marker='^', s=100)
plt.xlabel('Length')
plt.ylabel('Weight')
plt.show()
```

### 4. 성능 비교
```python
# 1차 선형 회귀
lr_linear = LinearRegression()
lr_linear.fit(train_input, train_target)

# 2차 다항 회귀
lr_poly = LinearRegression()
lr_poly.fit(train_poly, train_target)

print("=== 1차 선형 회귀 ===")
print(f"훈련 R²: {lr_linear.score(train_input, train_target):.4f}")
print(f"테스트 R²: {lr_linear.score(test_input, test_target):.4f}")

print("=== 2차 다항 회귀 ===")
print(f"훈련 R²: {lr_poly.score(train_poly, train_target):.4f}")
print(f"테스트 R²: {lr_poly.score(test_poly, test_target):.4f}")
```

## 특성 공학 (Feature Engineering)

### 1. 다항 특성 생성
```python
from sklearn.preprocessing import PolynomialFeatures

# 3차 다항 특성 생성
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)

print("원본 특성:", X.shape)
print("다항 특성:", X_poly.shape)
print("특성 이름:", poly.get_feature_names_out())
```

### 2. 교호작용 항 (Interaction Terms)
```python
# x₁, x₂가 있을 때
# degree=2: [x₁, x₂, x₁², x₁x₂, x₂²]

X = np.array([[2, 3], [4, 5]])
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

print("원본:", X)
print("다항 특성:", X_poly)
# [[2, 3, 4, 6, 9],     # [x₁, x₂, x₁², x₁x₂, x₂²]
#  [4, 5, 16, 20, 25]]
```

### 3. 자동 특성 생성 파이프라인
```python
from sklearn.pipeline import Pipeline

# 특성 생성 + 회귀 파이프라인
poly_pipeline = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('linear', LinearRegression())
])

# 한 번에 훈련
poly_pipeline.fit(X_train, y_train)

# 한 번에 예측 (자동으로 특성 변환 적용)
y_pred = poly_pipeline.predict(X_test)
```

## 모델 해석

### 1. 계수의 의미
```python
# 단순 선형 회귀: y = 39.02x - 709.02
# 해석: 길이가 1cm 증가하면 무게가 39.02g 증가

# 2차 다항 회귀: y = 1.01x² - 21.6x + 116.05
# 해석: 
# - x²의 계수가 양수 → 위로 볼록한 포물선
# - 길이의 영향이 비선형적으로 증가
```

### 2. 통계적 유의성
```python
from scipy import stats

# 계수의 표준오차와 t-값 계산
def calculate_coefficient_stats(X, y, lr_model):
    n = len(y)
    p = X.shape[1] + 1  # 절편 포함
    
    # 예측값과 잔차
    y_pred = lr_model.predict(X)
    residuals = y - y_pred
    
    # 잔차 표준오차
    mse = np.sum(residuals**2) / (n - p)
    
    # 계수의 표준오차 (근사치)
    X_with_intercept = np.column_stack([np.ones(len(X)), X])
    try:
        cov_matrix = mse * np.linalg.inv(X_with_intercept.T @ X_with_intercept)
        std_errors = np.sqrt(np.diag(cov_matrix))
        
        # t-값 계산
        coefficients = np.concatenate([lr_model.intercept_.reshape(-1), lr_model.coef_])
        t_values = coefficients / std_errors
        
        # p-값 계산 (양측 검정)
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_values), n - p))
        
        return std_errors, t_values, p_values
    except:
        return None, None, None

# 사용 예시
std_err, t_val, p_val = calculate_coefficient_stats(train_input, train_target, lr)
```

## 잔차 분석 (Residual Analysis)

### 1. 잔차의 정의
```
잔차 = 실제값 - 예측값
residual = y_actual - y_predicted
```

### 2. 잔차 플롯
```python
# 예측값 vs 잔차 플롯
y_pred = lr.predict(test_input)
residuals = test_target - y_pred

plt.figure(figsize=(12, 4))

# 1. 예측값 vs 잔차
plt.subplot(1, 2, 1)
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted')

# 2. 잔차 히스토그램
plt.subplot(1, 2, 2)
plt.hist(residuals, bins=20, alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residual Distribution')

plt.tight_layout()
plt.show()
```

### 3. 잔차 분석을 통한 모델 진단

**좋은 모델의 잔차 패턴**:
- 잔차가 0 주위에 랜덤하게 분포
- 일정한 분산 (등분산성)
- 정규분포를 따름

**문제가 있는 패턴**:
- **곡선 패턴**: 비선형 관계 존재
- **깔때기 모양**: 이분산성 (분산이 일정하지 않음)
- **이상치**: 극단적인 잔차 값

## 모델 비교 및 선택

### 1. 성능 지표 비교
```python
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate_model(y_true, y_pred, model_name):
    """모델 성능 종합 평가"""
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    print(f"=== {model_name} ===")
    print(f"R² Score: {r2:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print()
    
    return {'R2': r2, 'MSE': mse, 'RMSE': rmse, 'MAE': mae}

# 모델별 평가
results = {}
results['Linear'] = evaluate_model(test_target, lr_linear.predict(test_input), "Linear Regression")
results['Polynomial'] = evaluate_model(test_target, lr_poly.predict(test_poly), "Polynomial Regression")
```

### 2. 교차 검증
```python
from sklearn.model_selection import cross_val_score

# 5-fold 교차 검증
cv_scores_linear = cross_val_score(LinearRegression(), train_input, train_target, cv=5, scoring='r2')
cv_scores_poly = cross_val_score(LinearRegression(), train_poly, train_target, cv=5, scoring='r2')

print(f"Linear CV R²: {cv_scores_linear.mean():.4f} (±{cv_scores_linear.std():.4f})")
print(f"Poly CV R²: {cv_scores_poly.mean():.4f} (±{cv_scores_poly.std():.4f})")
```

## 선형 회귀의 가정

### 1. 기본 가정들
1. **선형성**: X와 y 간의 선형 관계
2. **독립성**: 관측값들이 서로 독립
3. **등분산성**: 잔차의 분산이 일정
4. **정규성**: 잔차가 정규분포를 따름
5. **다중공선성 없음**: 독립변수들 간의 강한 상관관계 없음

### 2. 가정 검증
```python
import scipy.stats as stats

def check_assumptions(X, y, model):
    """선형 회귀 가정 검증"""
    y_pred = model.predict(X)
    residuals = y - y_pred
    
    # 1. 정규성 검정 (Shapiro-Wilk)
    stat, p_value = stats.shapiro(residuals)
    print(f"정규성 검정 p-value: {p_value:.4f}")
    if p_value > 0.05:
        print("잔차가 정규분포를 따름")
    else:
        print("잔차가 정규분포를 따르지 않음")
    
    # 2. 등분산성 시각화
    plt.scatter(y_pred, residuals)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title('Homoscedasticity Check')
    plt.show()
    
    return residuals

# 사용 예시
residuals = check_assumptions(test_input, test_target, lr)
```

## 정리

선형 회귀는:
- **가장 기본적이면서 중요한** 회귀 알고리즘
- **해석 가능성**이 뛰어나고 **계산 효율적**
- **외삽 능력**이 있어 훈련 범위 밖 예측 가능
- **다항 특성**으로 비선형 관계도 모델링 가능
- **통계적 기반**이 탄탄하여 추론에 유리

k-NN 회귀와 비교했을 때:
- **전역적 모델** vs 지역적 모델
- **메모리 효율적** vs 메모리 집약적
- **외삽 가능** vs 외삽 불가
- **선형 관계** vs 임의 관계

선형 회귀는 단순함에도 불구하고 많은 실제 문제에서 효과적인 해결책을 제공하며, 더 복잡한 모델의 성능 기준점 역할을 합니다.