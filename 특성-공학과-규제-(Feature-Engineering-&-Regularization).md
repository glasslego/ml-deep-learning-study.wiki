# 특성 공학과 규제 (Feature Engineering & Regularization)

## 개요
- **Feature Engineering**은 원시 데이터로부터 더 나은 특성을 생성하여 모델 성능을 향상시키는 과정
- **Regularization**는 과적합을 방지하여 모델의 일반화 성능을 개선하는 기법
- 두 기법 모두 효과적인 기계학습 모델 개발에 필수적

## 특성 공학 (Feature Engineering)

### 1. 특성 공학의 목적
- **모델 성능 향상**: 더 나은 특성으로 예측 정확도 개선
- **비선형 관계 포착**: 선형 모델로도 비선형 패턴 학습 가능
- **도메인 지식 활용**: 전문 지식을 모델에 반영
- **차원 확장**: 더 풍부한 표현 공간 제공

### 2. 다항 특성 (Polynomial Features)

**기본 개념**:
```python
# 원본 특성: [x₁, x₂]
# 2차 다항 특성: [x₁, x₂, x₁², x₁x₂, x₂²]
# 3차 다항 특성: [x₁, x₂, x₁², x₁x₂, x₂², x₁³, x₁²x₂, x₁x₂², x₂³]

from sklearn.preprocessing import PolynomialFeatures

# 2차 다항 특성 생성
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

print(f"원본 특성 수: {X.shape[1]}")
print(f"다항 특성 수: {X_poly.shape[1]}")
print(f"특성 이름: {poly.get_feature_names_out()}")
```

### 3. 특성 개수의 증가

**n개 특성, d차 다항식의 특성 개수**:
```
특성 개수 = C(n+d, d) = (n+d)! / (n! × d!)
```

**예시**:
- 3개 특성, 2차: C(5,2) = 10개
- 3개 특성, 5차: C(8,5) = 56개
- 10개 특성, 3차: C(13,3) = 286개

```python
import math

def polynomial_feature_count(n_features, degree):
    """다항 특성 개수 계산"""
    return math.comb(n_features + degree, degree) - 1  # bias 제외

# 예시
for n in [3, 5, 10]:
    for d in [2, 3, 5]:
        count = polynomial_feature_count(n, d)
        print(f"{n}개 특성, {d}차: {count}개")
```

### 4. 실제 데이터 적용

```python
import pandas as pd

# 농어 전체 데이터 (길이, 높이, 두께)
df = pd.read_csv('https://bit.ly/perch_csv_data')
perch_full = df.to_numpy()

print("농어 데이터 형태:", perch_full.shape)  # (56, 3)
print("특성:", ['길이', '높이', '두께'])

# 다항 특성 생성
poly = PolynomialFeatures(degree=2, include_bias=False)
perch_poly = poly.fit_transform(perch_full)

print("2차 다항 특성 수:", perch_poly.shape[1])  # 9개
print("특성 이름:", poly.get_feature_names_out())
# ['x0', 'x1', 'x2', 'x0^2', 'x0 x1', 'x0 x2', 'x1^2', 'x1 x2', 'x2^2']
```

## 사이킷런의 변환기 (Transformers)

### 1. 변환기의 특징
- **fit()**: 변환에 필요한 통계량 학습
- **transform()**: 실제 데이터 변환
- **fit_transform()**: fit()과 transform()을 한 번에

### 2. 변환기 사용법
```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

# 데이터 분할
train_input, test_input, train_target, test_target = train_test_split(
    perch_full, perch_weight, random_state=42
)

# 변환기 생성 및 학습
poly = PolynomialFeatures(degree=2, include_bias=False)
poly.fit(train_input)  # 훈련 데이터로 학습

# 변환 적용
train_poly = poly.transform(train_input)
test_poly = poly.transform(test_input)

# 또는 한 번에
train_poly = poly.fit_transform(train_input)
test_poly = poly.transform(test_input)  # fit은 한 번만!
```

### 3. include_bias 매개변수
```python
# bias 포함 (기본값 True)
poly_with_bias = PolynomialFeatures(degree=2, include_bias=True)
features_with_bias = poly_with_bias.fit_transform([[2, 3]])
print(features_with_bias)  # [[1. 2. 3. 4. 6. 9.]]

# bias 제외
poly_no_bias = PolynomialFeatures(degree=2, include_bias=False)
features_no_bias = poly_no_bias.fit_transform([[2, 3]])
print(features_no_bias)    # [[2. 3. 4. 6. 9.]]
```

## 다중 회귀 모델

### 1. 다중 회귀의 장점
```python
from sklearn.linear_model import LinearRegression

# 9개 특성을 사용한 다중 회귀
lr = LinearRegression()
lr.fit(train_poly, train_target)

print(f"훈련 R²: {lr.score(train_poly, train_target):.4f}")
print(f"테스트 R²: {lr.score(test_poly, test_target):.4f}")

# 특성별 계수 확인
feature_names = poly.get_feature_names_out()
coefficients = pd.DataFrame({
    'feature': feature_names,
    'coefficient': lr.coef_
})
print(coefficients.sort_values('coefficient', key=abs, ascending=False))
```

### 2. 고차 다항 특성의 문제
```python
# 5차 다항 특성 (과적합 유발)
poly5 = PolynomialFeatures(degree=5, include_bias=False)
train_poly5 = poly5.fit_transform(train_input)
test_poly5 = poly5.transform(test_input)

print(f"5차 특성 수: {train_poly5.shape[1]}")  # 55개

lr5 = LinearRegression()
lr5.fit(train_poly5, train_target)

print(f"5차 훈련 R²: {lr5.score(train_poly5, train_target):.4f}")  # ~1.0
print(f"5차 테스트 R²: {lr5.score(test_poly5, test_target):.4f}")  # 음수!
```

**과적합의 징후**:
- 훈련 점수 ≈ 1.0 (거의 완벽)
- 테스트 점수 << 훈련 점수 (큰 차이)
- 테스트 점수가 음수일 수도 있음

## 규제 (Regularization)

### 1. 규제의 필요성
**과적합의 원인**:
- 너무 많은 특성 (고차원)
- 복잡한 모델
- 충분하지 않은 데이터

**규제의 효과**:
- 모델 복잡도 제한
- 가중치 크기 억제
- 일반화 성능 향상

### 2. 표준화의 중요성

**문제**: 특성 스케일이 다르면 규제 효과가 불균등
```python
# 예시: [길이, 무게] = [30, 500]
# 길이의 제곱: 900, 무게의 제곱: 250,000
# 무게 관련 계수가 더 강하게 규제됨
```

**해결**: 표준화 적용
```python
from sklearn.preprocessing import StandardScaler

# 표준화
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train_poly)
test_scaled = scaler.transform(test_poly)

print(f"표준화 전 평균: {train_poly.mean(axis=0)[:3]}")
print(f"표준화 후 평균: {train_scaled.mean(axis=0)[:3]}")
print(f"표준화 후 표준편차: {train_scaled.std(axis=0)[:3]}")
```

## 릿지 회귀 (Ridge Regression)

### 1. L2 규제 (L2 Regularization)

**손실 함수**:
```
Loss = MSE + α × Σ(w_i²)
     = Σ(y_actual - y_predicted)² + α × ||w||²
```

**특징**:
- 가중치의 **제곱합**에 페널티
- 가중치를 0에 가깝게 만들지만 정확히 0으로 만들지는 않음
- **α (alpha)**: 규제 강도 조절 매개변수

### 2. 릿지 회귀 구현
```python
from sklearn.linear_model import Ridge

# 릿지 회귀 모델
ridge = Ridge(alpha=1.0)
ridge.fit(train_scaled, train_target)

print(f"릿지 훈련 R²: {ridge.score(train_scaled, train_target):.4f}")
print(f"릿지 테스트 R²: {ridge.score(test_scaled, test_target):.4f}")

# 일반 선형 회귀와 비교
lr = LinearRegression()
lr.fit(train_scaled, train_target)

print(f"선형 훈련 R²: {lr.score(train_scaled, train_target):.4f}")
print(f"선형 테스트 R²: {lr.score(test_scaled, test_target):.4f}")
```

### 3. 알파 값 튜닝
```python
import matplotlib.pyplot as plt
import numpy as np

# 다양한 알파 값 테스트
alpha_list = [0.001, 0.01, 0.1, 1, 10, 100]
train_scores = []
test_scores = []

for alpha in alpha_list:
    ridge = Ridge(alpha=alpha)
    ridge.fit(train_scaled, train_target)
    
    train_score = ridge.score(train_scaled, train_target)
    test_score = ridge.score(test_scaled, test_target)
    
    train_scores.append(train_score)
    test_scores.append(test_score)

# 시각화
plt.plot(np.log10(alpha_list), train_scores, 'o-', label='Train')
plt.plot(np.log10(alpha_list), test_scores, 'o-', label='Test')
plt.xlabel('log10(alpha)')
plt.ylabel('R² Score')
plt.legend()
plt.title('Ridge Regression: Alpha Tuning')
plt.show()

# 최적 알파 찾기
optimal_idx = np.argmax(test_scores)
optimal_alpha = alpha_list[optimal_idx]
print(f"최적 알파: {optimal_alpha}")
```

### 4. 알파 값의 영향

**α = 0**:
- 규제 없음 (일반 선형 회귀와 동일)
- 과적합 위험

**α 증가**:
- 규제 강도 증가
- 가중치 크기 감소
- 편향 증가, 분산 감소

**α → ∞**:
- 모든 가중치 → 0
- 평균값으로 예측 (과소적합)

## 라쏘 회귀 (Lasso Regression)

### 1. L1 규제 (L1 Regularization)

**손실 함수**:
```
Loss = MSE + α × Σ|w_i|
     = Σ(y_actual - y_predicted)² + α × ||w||₁
```

**특징**:
- 가중치의 **절댓값 합**에 페널티
- 일부 가중치를 **정확히 0**으로 만듦
- **자동 특성 선택** 효과

### 2. 라쏘 회귀 구현
```python
from sklearn.linear_model import Lasso

# 라쏘 회귀 모델
lasso = Lasso(alpha=1.0, max_iter=10000)  # 수렴을 위해 반복 횟수 증가
lasso.fit(train_scaled, train_target)

print(f"라쏘 훈련 R²: {lasso.score(train_scaled, train_target):.4f}")
print(f"라쏘 테스트 R²: {lasso.score(test_scaled, test_target):.4f}")

# 0인 계수 개수 확인
zero_coefs = np.sum(lasso.coef_ == 0)
total_coefs = len(lasso.coef_)
print(f"0인 계수: {zero_coefs}/{total_coefs}개")
```

### 3. 라쏘 알파 튜닝
```python
# 라쏘 알파 값 테스트
alpha_list = [0.001, 0.01, 0.1, 1, 10, 100]
train_scores = []
test_scores = []
zero_coef_counts = []

for alpha in alpha_list:
    lasso = Lasso(alpha=alpha, max_iter=10000)
    lasso.fit(train_scaled, train_target)
    
    train_scores.append(lasso.score(train_scaled, train_target))
    test_scores.append(lasso.score(test_scaled, test_target))
    zero_coef_counts.append(np.sum(lasso.coef_ == 0))

# 시각화
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

# 성능 곡선
ax1.plot(np.log10(alpha_list), train_scores, 'o-', label='Train')
ax1.plot(np.log10(alpha_list), test_scores, 'o-', label='Test')
ax1.set_xlabel('log10(alpha)')
ax1.set_ylabel('R² Score')
ax1.legend()
ax1.set_title('Lasso: Performance vs Alpha')

# 특성 선택 효과
ax2.plot(np.log10(alpha_list), zero_coef_counts, 'o-', color='red')
ax2.set_xlabel('log10(alpha)')
ax2.set_ylabel('Number of Zero Coefficients')
ax2.set_title('Lasso: Feature Selection Effect')

plt.tight_layout()
plt.show()
```

### 4. 특성 선택 분석
```python
# 최적 알파로 다시 훈련
optimal_alpha = 10
lasso = Lasso(alpha=optimal_alpha, max_iter=10000)
lasso.fit(train_scaled, train_target)

# 계수 분석
feature_names = poly.get_feature_names_out()
coefficients = pd.DataFrame({
    'feature': feature_names,
    'coefficient': lasso.coef_,
    'abs_coefficient': np.abs(lasso.coef_)
})

# 0이 아닌 계수만 출력
non_zero_coefs = coefficients[coefficients['coefficient'] != 0]
print("선택된 특성들:")
print(non_zero_coefs.sort_values('abs_coefficient', ascending=False))
```

## 릿지 vs 라쏘 비교

### 1. 수학적 차이점

**기하학적 해석**:
```
릿지: w₁² + w₂² ≤ t  (원형 제약)
라쏘: |w₁| + |w₂| ≤ t  (다이아몬드형 제약)
```

**해의 특성**:
- **릿지**: 부드러운 수축, 모든 계수 유지
- **라쏘**: 희소한 해, 일부 계수 정확히 0

### 2. 선택 기준

**릿지를 사용할 때**:
- 모든 특성이 어느 정도 중요하다고 생각될 때
- 다중공선성이 있는 특성들을 모두 유지하고 싶을 때
- 안정적인 예측 성능을 원할 때

**라쏘를 사용할 때**:
- 중요한 특성만 선택하고 싶을 때
- 모델 해석을 단순화하고 싶을 때
- 차원이 매우 높을 때

### 3. 성능 비교 함수
```python
def compare_regularization(X_train, X_test, y_train, y_test, alphas):
    """릿지와 라쏘 성능 비교"""
    results = []
    
    for alpha in alphas:
        # 릿지
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train, y_train)
        ridge_test_score = ridge.score(X_test, y_test)
        
        # 라쏘
        lasso = Lasso(alpha=alpha, max_iter=10000)
        lasso.fit(X_train, y_train)
        lasso_test_score = lasso.score(X_test, y_test)
        lasso_zero_coefs = np.sum(lasso.coef_ == 0)
        
        results.append({
            'alpha': alpha,
            'ridge_score': ridge_test_score,
            'lasso_score': lasso_test_score,
            'lasso_zero_coefs': lasso_zero_coefs
        })
    
    return pd.DataFrame(results)

# 비교 실행
alphas = [0.01, 0.1, 1, 10, 100]
comparison = compare_regularization(train_scaled, test_scaled, train_target, test_target, alphas)
print(comparison)
```

## 엘라스틱넷 (Elastic Net)

### 1. L1 + L2 규제

**손실 함수**:
```
Loss = MSE + α × ρ × Σ|w_i| + α × (1-ρ) × Σ(w_i²)
```
- **ρ (l1_ratio)**: L1과 L2 비율 조절 (0 ≤ ρ ≤ 1)
- ρ = 0: 순수 릿지
- ρ = 1: 순수 라쏘
- 0 < ρ < 1: 릿지와 라쏘의 조합

### 2. 엘라스틱넷 구현
```python
from sklearn.linear_model import ElasticNet

# 엘라스틱넷 모델
elastic = ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000)
elastic.fit(train_scaled, train_target)

print(f"엘라스틱넷 훈련 R²: {elastic.score(train_scaled, train_target):.4f}")
print(f"엘라스틱넷 테스트 R²: {elastic.score(test_scaled, test_target):.4f}")
print(f"0인 계수: {np.sum(elastic.coef_ == 0)}개")
```

## 실전 응용

### 1. 규제 강도 자동 선택
```python
from sklearn.model_selection import GridSearchCV

# 그리드 서치로 최적 하이퍼파라미터 찾기
param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1, 10, 100]
}

# 릿지
ridge_grid = GridSearchCV(Ridge(), param_grid, cv=5, scoring='r2')
ridge_grid.fit(train_scaled, train_target)

# 라쏘
lasso_grid = GridSearchCV(Lasso(max_iter=10000), param_grid, cv=5, scoring='r2')
lasso_grid.fit(train_scaled, train_target)

print(f"릿지 최적 알파: {ridge_grid.best_params_}")
print(f"릿지 최적 점수: {ridge_grid.best_score_:.4f}")
print(f"라쏘 최적 알파: {lasso_grid.best_params_}")
print(f"라쏘 최적 점수: {lasso_grid.best_score_:.4f}")
```

### 2. 파이프라인 구성
```python
from sklearn.pipeline import Pipeline

# 특성 생성 + 표준화 + 규제 파이프라인
ridge_pipeline = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler()),
    ('ridge', Ridge(alpha=0.1))
])

# 한 번에 훈련
ridge_pipeline.fit(train_input, train_target)

# 한 번에 예측
test_score = ridge_pipeline.score(test_input, test_target)
print(f"파이프라인 테스트 점수: {test_score:.4f}")
```

### 3. 학습 곡선 분석
```python
from sklearn.model_selection import learning_curve

def plot_learning_curve(model, X, y, title):
    """학습 곡선 그리기"""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, 
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5, scoring='r2'
    )
    
    plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', label='Training')
    plt.plot(train_sizes, val_scores.mean(axis=1), 'o-', label='Validation')
    plt.xlabel('Training Size')
    plt.ylabel('R² Score')
    plt.title(title)
    plt.legend()
    plt.show()

# 모델별 학습 곡선
plot_learning_curve(LinearRegression(), train_poly, train_target, "Linear Regression")
plot_learning_curve(Ridge(alpha=0.1), train_scaled, train_target, "Ridge Regression")
plot_learning_curve(Lasso(alpha=10), train_scaled, train_target, "Lasso Regression")
```

## 정리

특성 공학과 규제는:

### 특성 공학
- **다항 특성**으로 비선형 관계 포착 가능
- **특성 개수 급증** 주의 (차원의 저주)
- **도메인 지식** 활용이 중요
- **변환기 사용법** 숙지 필요

### 규제
- **과적합 방지**의 핵심 기법
- **릿지**: 계수 축소, 안정적 성능
- **라쏘**: 특성 선택, 해석 가능성
- **표준화** 필수 (공정한 규제를 위해)
- **하이퍼파라미터 튜닝** 중요

두 기법을 적절히 조합하면 복잡한 문제에서도 우수한 성능과 해석 가능성을 동시에 확보할 수 있습니다.