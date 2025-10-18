## 개요
- 로지스틱 회귀는 선형 회귀를 분류 문제에 적용한 알고리즘
- 시그모이드 함수를 사용하여 확률을 예측
- 이진 분류는 물론 다중 분류 문제에도 널리 사용되는 중요한 기계학습 알고리즘

## 분류 문제와 확률 예측

### 1. 회귀 vs 분류
**회귀**: 연속적인 수치 예측 (집값, 온도, 주가)
**분류**: 불연속적인 범주 예측 (스팸/정상, 질병/정상, 품종)

### 2. 확률적 접근의 필요성
단순히 클래스를 예측하는 것보다 **"얼마나 확신하는가?"**를 알고 싶은 경우:
- 의료 진단: 질병일 확률 90%
- 스팸 필터: 스팸일 확률 95%
- 신용 평가: 연체 확률 15%

### 3. k-NN에서의 확률 예측
```python
from sklearn.neighbors import KNeighborsClassifier

# k-NN 분류기의 확률 예측
kn = KNeighborsClassifier(n_neighbors=3)
kn.fit(train_data, train_target)

# 클래스별 확률 반환
probabilities = kn.predict_proba(test_sample)
print(kn.classes_)  # 클래스 순서
print(probabilities)  # 각 클래스에 대한 확률
```

**k-NN 확률 계산 방식**:
```
P(class_i) = (k개 이웃 중 class_i의 개수) / k
```

예: k=5일 때, 이웃이 [A, A, A, B, B] → P(A)=0.6, P(B)=0.4

### ✨ 핵심 아이디어: 시그모이드 함수 (Sigmoid Function)

- 로지스틱 회귀의 핵심 비밀은 **시그모이드 함수**에 있습니다. 
- 이 함수는 아무리 크거나 작은 숫자가 들어와도 출력을 항상 **0과 1 사이**로 "꾸욱" 눌러주는 마법 같은 역할

  * **수식**: $$\sigma(z) = \frac{1}{1 + e^{-z}}$$

      * 여기서 `z`는 선형 회귀에서 사용했던 `(가중치 * 입력값) + 편향` 공식의 결과입니다. 즉, 선형 회귀의 예측값을 시그모이드 함수에 넣어 확률로 바꾸는 거죠\!

  * **특징**:

      * **S자 모양**: 그래프가 부드러운 S자 곡선을 그립니다.
      * **확률 변환**: `z`값이 아주 크면 1에 가까워지고 (100% 확률), 아주 작으면 0에 가까워집니다 (0% 확률). `z`가 0이면 정확히 0.5 (50% 확률)가 됩니다.

결국 로지스틱 회귀는 \*\*"데이터를 가장 잘 설명하는 S자 곡선을 찾는 과정"\*\*이라고 할 수 있습니다.

## 시그모이드 함수 (Sigmoid Function)

### 1. 선형 회귀의 한계
선형 회귀를 분류에 직접 적용하면:
- 예측값이 0~1 범위를 벗어날 수 있음
- 확률로 해석하기 어려움
- 이상치에 매우 민감

### 2. 시그모이드 함수 정의
```
σ(z) = 1 / (1 + e^(-z))
```

**특징**:
- 입력: 실수 전체 (-∞ ~ +∞)
- 출력: 0과 1 사이 (확률로 해석 가능)
- S자 형태의 매끄러운 곡선
- z=0일 때 σ(z)=0.5

### 3. 시그모이드 함수 시각화
```python
import numpy as np
import matplotlib.pyplot as plt

z = np.arange(-5, 5, 0.1)
phi = 1 / (1 + np.exp(-z))

plt.figure(figsize=(10, 6))
plt.plot(z, phi, 'b-', linewidth=2)
plt.xlabel('z (Linear Combination)')
plt.ylabel('σ(z) (Probability)')
plt.title('Sigmoid Function')
plt.grid(True, alpha=0.3)
plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.7)
plt.axvline(x=0, color='r', linestyle='--', alpha=0.7)
plt.ylim(-0.1, 1.1)
plt.show()
```

**주요 특성**:
- z → +∞이면 σ(z) → 1
- z → -∞이면 σ(z) → 0
- z = 0이면 σ(z) = 0.5 (결정 경계)

## 로지스틱 회귀 수학

### 1. 로지스틱 회귀 모델
```
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
P(y=1|X) = σ(z) = 1 / (1 + e^(-z))
```

**해석**:
- z: 선형 결합 (로짓, logit)
- σ(z): 양성 클래스일 확률
- 1-σ(z): 음성 클래스일 확률

### 2. 결정 함수 (Decision Function)
```python
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()
lr.fit(X_train, y_train)

# 결정 함수 값 (로짓 값)
decision_scores = lr.decision_function(X_test)
print(decision_scores)

# 확률로 변환
probabilities = lr.predict_proba(X_test)
print(probabilities)
```

**관계**:
```python
from scipy.special import expit

# decision_function의 결과를 시그모이드로 변환하면 predict_proba와 동일
manual_probabilities = expit(decision_scores)
print(np.allclose(manual_probabilities, probabilities[:, 1]))  # True
```

### 3. 로짓 (Logit)과 오즈 (Odds)

#### 오즈 (Odds)

**오즈**는 어떤 사건이 **일어나지 않을 확률** 대비 **일어날 확률**의 **비율**입니다. "실패 대비 성공이 몇 배 더 가능성 있는가?"를 나타냅니다.

* **공식:**
```
Odds = P(성공) / P(실패) = P(y=1) / (1 - P(y=1))
```


* **예시:** 한 팀의 승리 확률이 75%($P=0.75$)라면, 패배 확률은 25%($1-P=0.25$)입니다.
```
Odds = 0.75 / 0.25 = 3
```
  이것은 "패배할 확률보다 승리할 확률이 **3배 높다**"는 의미입니다.

* **값의 범위:**
    * 확률 (Probability): $$[0, 1]$$
    * 오즈 (Odds): $$[0, \infty)$$

#### 로짓 (Logit)

**로짓**은 **오즈(Odds)에 자연로그(log)를 취한 값**입니다. **Log-odds**라고도 불립니다.

이 변환의 주된 목적은 오즈의 범위($$[0, \infty)$$)를 전체 실수 범위($$(-\infty, \infty)$$)로 확장하여 선형 모델에 적합하게 만들기 위함입니다.

* **공식:**
```
Logit(P) = log(Odds) = log(P / (1 - P)) = z
```

* **관계:**
    * 확률이 **0.5**이면, 오즈는 **1**이고, 로짓은 **0**이 됩니다.
    * 확률이 **0.5보다 크면**, 오즈는 **1보다 크고**, 로짓은 **0보다 큽니다**.
    * 확률이 **0.5보다 작으면**, 오즈는 **1보다 작고**, 로짓은 **0보다 작습니다**.

#### 역변환: 시그모이드 함수 (Sigmoid Function)

**시그모이드(Sigmoid) 함수**는 로짓 변환의 역변환입니다. 선형 모델의 예측 결과인 **로짓 값($$z$$)**을 다시 **0과 1 사이의 확률 값**으로 되돌려주는 역할을 합니다.

어떤 실수 값이든 입력받아 S자 형태의 곡선을 그리며 0과 1 사이의 값으로 출력합니다.

* **공식 (로짓 $$z$$로부터 확률 $$P$$ 구하기):**
```
P(y=1) = 1 / (1 + e^(-z))
```

### 요약

| 변환 단계      | 설명                               | 값의 범위              |
| :------------- | :--------------------------------- | :--------------------- |
| **확률 (P)** | 사건이 일어날 가능성               | $$[0, 1]$$             |
| **오즈 (Odds)** | 실패 대비 성공의 비율              | $$[0, \infty)$$        |
| **로짓 (Logit)** | 오즈에 로그를 취한 값 (선형화)     | $$(-\infty, \infty)$$    |
| **시그모이드** | 로짓을 다시 확률로 변환 (역변환) | $$[0, 1]$$

---

## 로지스틱 회귀 구현

### 1. 이진 분류
```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# 데이터 준비 (도미 vs 빙어)
bream_smelt_indexes = (train_target == 'Bream') | (train_target == 'Smelt')
train_bream_smelt = train_scaled[bream_smelt_indexes]
target_bream_smelt = train_target[bream_smelt_indexes]

# 로지스틱 회귀 모델
lr = LogisticRegression()
lr.fit(train_bream_smelt, target_bream_smelt)

# 예측
predictions = lr.predict(train_bream_smelt[:5])
print(predictions)

# 확률 예측
probabilities = lr.predict_proba(train_bream_smelt[:5])
print(probabilities)
```

### 2. 계수 해석
```python
print(f"계수 (coef_): {lr.coef_}")
print(f"절편 (intercept_): {lr.intercept_}")

# 계수의 의미
# coef_[0][i] > 0: i번째 특성이 양성 클래스 확률을 증가
# coef_[0][i] < 0: i번째 특성이 양성 클래스 확률을 감소
```

### 3. 결정 경계
로지스틱 회귀의 결정 경계는 P(y=1) = 0.5가 되는 지점:
```
z = w₁x₁ + w₂x₂ + b = 0
```

이는 **선형 결정 경계**입니다.

## 다중 분류 (Multi-class Classification)

### 1. One-vs-Rest (OvR) 전략
N개 클래스가 있을 때 N개의 이진 분류기를 훈련:
- 분류기 1: 클래스 1 vs 나머지
- 분류기 2: 클래스 2 vs 나머지
- ...
- 분류기 N: 클래스 N vs 나머지

**예측**: 각 분류기의 점수를 비교하여 가장 높은 점수를 가진 클래스 선택

### 2. 소프트맥스 함수 (Softmax Function)
다중 분류에서 확률을 계산하는 함수:
```
P(y=k|X) = exp(z_k) / Σ(exp(z_j)) for j=1 to K
```

**특징**:
- 모든 클래스 확률의 합이 1
- 시그모이드 함수의 다중 클래스 확장
- 가장 큰 z_k를 가진 클래스가 가장 높은 확률

### 3. 다중 분류 구현
```python
# 7개 어종 분류
lr_multi = LogisticRegression(C=20, max_iter=1000)
lr_multi.fit(train_scaled, train_target)

print(f"훈련 정확도: {lr_multi.score(train_scaled, train_target):.4f}")
print(f"테스트 정확도: {lr_multi.score(test_scaled, test_target):.4f}")

# 클래스와 계수 형태 확인
print(f"클래스: {lr_multi.classes_}")
print(f"계수 형태: {lr_multi.coef_.shape}")     # (7, 5) - 7개 클래스, 5개 특성
print(f"절편 형태: {lr_multi.intercept_.shape}") # (7,) - 7개 클래스
```

### 4. 다중 분류 확률 계산 검증
```python
from scipy.special import softmax

# decision_function으로 로짓 값 계산
decision = lr_multi.decision_function(test_scaled[:5])
print("Decision scores:")
print(decision)

# softmax로 확률 계산
manual_proba = softmax(decision, axis=1)
print("Manual probabilities:")
print(manual_proba)

# predict_proba와 비교
auto_proba = lr_multi.predict_proba(test_scaled[:5])
print("Auto probabilities:")
print(auto_proba)

print("Are they equal?", np.allclose(manual_proba, auto_proba))
```

## 하이퍼파라미터

### 1. C 매개변수 (Regularization)
```
C = 1 / α
```
- **C 값이 클수록**: 규제 약함 (과적합 위험)
- **C 값이 작을수록**: 규제 강함 (과소적합 위험)

### 2. C 값 튜닝
```python
from sklearn.model_selection import cross_val_score

C_values = [0.001, 0.01, 0.1, 1, 10, 100]
cv_scores = []

for C in C_values:
    lr = LogisticRegression(C=C, max_iter=1000)
    scores = cross_val_score(lr, train_scaled, train_target, cv=5)
    cv_scores.append(scores.mean())

# 시각화
plt.plot(C_values, cv_scores, 'o-')
plt.xscale('log')
plt.xlabel('C (Regularization Strength)')
plt.ylabel('Cross-Validation Score')
plt.title('Logistic Regression: C Parameter Tuning')
plt.show()

optimal_C = C_values[np.argmax(cv_scores)]
print(f"최적 C 값: {optimal_C}")
```

### 3. max_iter 매개변수
로지스틱 회귀는 반복 알고리즘 사용:
- **max_iter**: 최대 반복 횟수
- 수렴하지 않으면 경고 메시지 출력
- 복잡한 데이터셋에서는 값을 증가시켜야 함

```python
# 수렴 문제 해결
lr = LogisticRegression(C=20, max_iter=1000)  # 기본값: 100
```

## 로지스틱 회귀의 장점과 단점

### 장점
1. **확률 해석**: 예측에 대한 신뢰도 제공
2. **선형 결정 경계**: 빠른 예측, 적은 메모리
3. **정규화 지원**: 과적합 방지
4. **다중 분류 지원**: 자연스러운 확장
5. **해석 가능성**: 계수의 의미가 명확

### 단점
1. **선형 가정**: 비선형 관계 포착 어려움
2. **이상치 민감성**: 극단값에 영향받음
3. **피처 스케일링 필요**: 특성 간 스케일 차이에 민감
4. **완전 분리 문제**: 클래스가 완전히 분리되면 수렴 불가

## 고급 주제

### 1. 정규화된 로지스틱 회귀
```python
from sklearn.linear_model import LogisticRegression

# L1 정규화 (Lasso)
lr_l1 = LogisticRegression(penalty='l1', C=1.0, solver='liblinear')

# L2 정규화 (Ridge, 기본값)
lr_l2 = LogisticRegression(penalty='l2', C=1.0)

# ElasticNet
lr_elastic = LogisticRegression(penalty='elasticnet', l1_ratio=0.5, solver='saga')
```

### 2. 클래스 불균형 처리
```python
# 클래스 가중치 자동 조정
lr_balanced = LogisticRegression(class_weight='balanced')

# 수동 가중치 설정
lr_weighted = LogisticRegression(class_weight={0: 1, 1: 10})  # 클래스 1에 10배 가중치
```

### 3. 다양한 솔버 (Solver)
```python
# 솔버별 특징
solvers = ['liblinear', 'lbfgs', 'newton-cg', 'sag', 'saga']

# liblinear: 작은 데이터, L1 정규화 지원
# lbfgs: 다중 분류, L2만 지원 (기본값)
# newton-cg: 대용량 데이터, L2만 지원
# sag/saga: 대용량 데이터, 빠른 수렴

lr = LogisticRegression(solver='saga', penalty='elasticnet', l1_ratio=0.5)
```

## 실전 예제

### 1. 완전한 분류 파이프라인
```python
def logistic_regression_pipeline(X, y, test_size=0.2):
    """로지스틱 회귀 전체 파이프라인"""
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report, confusion_matrix
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )
    
    # 파이프라인 구성
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000))
    ])
    
    # 하이퍼파라미터 튜닝
    param_grid = {
        'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
        'classifier__penalty': ['l1', 'l2'],
        'classifier__solver': ['liblinear']  # L1과 L2 모두 지원
    }
    
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    
    # 최고 모델로 평가
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    
    print(f"최적 매개변수: {grid_search.best_params_}")
    print(f"교차검증 점수: {grid_search.best_score_:.4f}")
    print(f"테스트 정확도: {best_model.score(X_test, y_test):.4f}")
    print("\n분류 리포트:")
    print(classification_report(y_test, y_pred))
    
    return best_model

# 사용
best_model = logistic_regression_pipeline(fish_input, fish_target)
```

### 2. 결정 경계 시각화 (2D)
```python
def plot_decision_boundary_2d(X, y, model, title="Decision Boundary"):
    """2D 결정 경계 시각화"""
    if X.shape[1] != 2:
        raise ValueError("This function only works with 2D data")
    
    # 격자 생성
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # 예측
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict_proba(mesh_points)[:, 1]  # 양성 클래스 확률
    Z = Z.reshape(xx.shape)
    
    # 시각화
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap=plt.cm.RdYlBu)
    plt.colorbar(label='P(Class=1)')
    plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2, linestyles='--')
    
    # 데이터 포인트
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu, edgecolors='black')
    plt.colorbar(scatter, label='True Class')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.show()

# 2D 데이터 생성 및 시각화 예시
from sklearn.datasets import make_classification
X_2d, y_2d = make_classification(n_samples=200, n_features=2, n_redundant=0, 
                                n_informative=2, n_clusters_per_class=1, random_state=42)

lr_2d = LogisticRegression()
lr_2d.fit(X_2d, y_2d)
plot_decision_boundary_2d(X_2d, y_2d, lr_2d)
```

## 정리

로지스틱 회귀는:
- **확률 기반 분류**: 예측 신뢰도 제공
- **선형 결정 경계**: 빠르고 해석 가능
- **시그모이드 함수**: 확률 출력 보장
- **다중 분류 지원**: OvR 또는 소프트맥스 사용
- **정규화 지원**: 과적합 방지
- **스케일링 필수**: 표준화 필요

선형 회귀와의 차이점:
- **출력**: 확률 (0~1) vs 연속값
- **함수**: 시그모이드 vs 선형
- **손실함수**: 로그 손실 vs MSE
- **용도**: 분류 vs 회귀

로지스틱 회귀는 분류 문제의 기준점이 되는 중요한 알고리즘으로, 많은 실제 문제에서 우수한 성능을 보입니다.