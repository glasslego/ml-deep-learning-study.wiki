### 릿지(Ridge) & 라쏘(Lasso) 회귀: 모델을 단련시키는 규제(Regularization)

선형 회귀 모델을 만들었는데, 훈련 데이터에는 기가 막히게 잘 맞지만 새로운 데이터에는 형편없는 성능을 보이나요? 바로 **과적합(Overfitting)** 문제입니다. 모델이 훈련 데이터에 너무 익숙해져서, 데이터의 미세한 노이즈까지 학습해버린 경우죠.

**규제(Regularization)**는 이렇게 과적합된 모델에 **페널티**를 부여해서, 모델이 너무 복잡해지지 않도록 막아주는 기술입니다. 마치 선수가 특정 근육만 과하게 발달시키지 않도록 전반적인 균형을 잡아주는 트레이닝과 같아요. 여기서는 가장 대표적인 규제 기법인 **릿지(Ridge)**와 **라쏘(Lasso)**에 대해 알아보겠습니다.

---

### 릿지 회귀 (Ridge Regression)

릿지 회귀는 **L2 규제**를 사용하는 선형 회귀 모델입니다. 여기서 핵심은 모든 특성(feature)의 **가중치(계수) 제곱합**에 페널티를 부여하는 것입니다.

> **핵심 아이디어**: "가중치가 너무 커지지 않게 하자! 크면 벌점을 줄 거야."

- **수식**:
  기존 선형 회귀의 비용 함수(Cost Function)에 L2 페널티 항을 더합니다.
  $$\text{Cost Function} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2$$
  - $w_j$: 각 특성의 가중치
  - $\alpha$ (알파): **규제 강도**를 조절하는 하이퍼파라미터.
    - $\alpha = 0$ 이면 일반 선형 회귀와 동일합니다.
    - $\alpha$ 가 커질수록 페널티가 강해져서, 가중치들이 0에 가까워집니다.

**특징**:
- **전체적인 가중치 감소**: 릿지 회귀는 모든 가중치를 0에 가깝게 만들지만, 완전히 0으로 만들지는 않습니다.
- **다중공선성(Multicollinearity) 문제에 효과적**: 서로 상관관계가 높은 특성들이 있을 때 안정적인 성능을 보입니다.

**시각적 이해**:

알파($\alpha$) 값이 커질수록 각 특성의 계수(가중치)들이 점차 0을 향해 수렴하는 것을 볼 수 있습니다.

---

### 라쏘 회귀 (Lasso Regression)

라쏘 회귀는 **L1 규제**를 사용하며, 모든 특성 **가중치의 절대값 합**에 페널티를 부여합니다.

> **핵심 아이디어**: "불필요한 특성의 가중치는 아예 0으로 만들어 버리자!"

- **수식**:
  비용 함수에 L1 페널티 항을 더합니다.
  $$\text{Cost Function} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |w_j|$$
  - $|w_j|$: 각 특성 가중치의 절대값
  - $\alpha$: 규제 강도

**특징**:
- **특성 선택(Feature Selection)**: 라쏘 회귀는 중요하지 않은 특성의 가중치를 **완전히 0으로** 만들어 버립니다. 이는 모델에서 해당 특성을 제거하는 것과 같은 효과를 가져와 모델을 더 단순하고 해석하기 쉽게 만듭니다.
- **강력한 규제**: 모델의 복잡도를 효과적으로 줄일 수 있습니다.

**시각적 이해**:

알파($\alpha$) 값이 커짐에 따라 일부 특성의 계수가 정확히 0이 되는 것을 확인할 수 있습니다.

---

### 릿지 vs. 라쏘: 언제 무엇을 쓸까? 🤔

| 구분 | **릿지(Ridge)** | **라쏘(Lasso)** |
| :--- | :--- | :--- |
| **페널티 항** | L2 Norm ($w^2$) | L1 Norm ($|w|$) |
| **가중치 처리** | 0에 가깝게 줄임 | 0으로 만듦 |
| **주요 효과** | 전반적인 가중치 축소 | 특성 선택 (Feature Selection) |
| **적합한 경우** | 특성 대부분이 유용할 때, 다중공선성이 있을 때 | 불필요한 특성이 많다고 판단될 때 |

---

### Python 예시 코드 (Scikit-learn)

`scikit-learn` 라이브러리를 사용하면 릿지와 라쏘 회귀를 간단하게 구현할 수 있습니다. 보스턴 집값 데이터셋을 활용한 예시입니다.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_boston
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# 1. 데이터 로드 및 준비
# 보스턴 데이터셋은 현재 scikit-learn에서 사용이 권장되지 않아, 대체 데이터로 예시를 구성합니다.
# 예시: 캘리포니아 주택 가격 데이터셋 사용
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target

# 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 데이터 스케일링 (규제 모델에서는 스케일링이 중요합니다)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 2. 릿지 회귀 (Ridge Regression) 모델 훈련 및 평가
# alpha 값에 따라 모델의 성능이 달라집니다.
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)

mse_ridge = mean_squared_error(y_test, y_pred_ridge)
print(f"릿지 회귀 MSE: {mse_ridge:.4f}")
print("릿지 회귀 계수 (일부):", np.round(ridge.coef_[:5], 2))


# 3. 라쏘 회귀 (Lasso Regression) 모델 훈련 및 평가
# alpha 값을 조정하여 규제 강도를 설정합니다.
lasso = Lasso(alpha=0.1)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)

mse_lasso = mean_squared_error(y_test, y_pred_lasso)
print(f"\n라쏘 회귀 MSE: {mse_lasso:.4f}")
print("라쏘 회귀 계수 (일부):", np.round(lasso.coef_[:5], 2))

# 4. alpha 값 변화에 따른 계수 변화 시각화
alphas = [0.01, 0.1, 1, 10, 100]
coefs_ridge = []
coefs_lasso = []

for a in alphas:
    ridge = Ridge(alpha=a).fit(X_train_scaled, y_train)
    lasso = Lasso(alpha=a).fit(X_train_scaled, y_train)
    coefs_ridge.append(ridge.coef_)
    coefs_lasso.append(lasso.coef_)

plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.plot(alphas, coefs_ridge)
plt.xscale('log')
plt.xlabel('alpha')
plt.ylabel('Coefficients')
plt.title('Ridge Coefficients')

plt.subplot(122)
plt.plot(alphas, coefs_lasso)
plt.xscale('log')
plt.xlabel('alpha')
plt.ylabel('Coefficients')
plt.title('Lasso Coefficients')

plt.tight_layout()
plt.show()

# 라쏘 회귀에서 0이 된 계수의 수 확인
zero_coef_count = np.sum(lasso.coef_ == 0)
print(f"\n라쏘 회귀에서 0이 된 계수의 수: {zero_coef_count} / {len(lasso.coef_)}")