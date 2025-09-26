# 확률적 경사 하강법 (Stochastic Gradient Descent, SGD) 

**확률적 경사 하강법(SGD)**은 머신러닝 모델의 최적의 파라미터(가중치)를 찾는 **가장 기본적인 최적화 알고리즘** 중 하나입니다. 이 개념을 이해하려면 먼저 '경사 하강법'이 무엇인지 알아야 합니다.

---

## 1. 기본 개념: 경사 하강법 (Gradient Descent)

경사 하강법은 모델의 **비용 함수(Cost Function)** 값을 최소화시키는 파라미터를 찾는 방법입니다. 비용 함수는 '모델의 예측이 실제 정답과 얼마나 다른가'를 나타내는 지표로, 이 값이 작을수록 좋은 모델입니다.

* **비유**: 안개 낀 산 정상에서 가장 낮은 지점(계곡)을 찾아 내려간다고 상상해 보세요.
    1.  현재 위치에서 **가장 경사가 가파른 방향**을 찾습니다. (이 방향이 바로 **기울기(Gradient)**입니다.)
    2.  그 방향으로 **조금 한 걸음** 내려갑니다. (이 걸음의 크기를 **학습률(Learning Rate)**이라고 합니다.)
    3.  이 과정을 계속 반복하면 결국 가장 낮은 지점에 도달하게 됩니다.



이것이 바로 경사 하강법의 원리입니다.

---

## 2. 경사 하강법의 종류들: 왜 SGD가 필요할까?

문제는 "어떻게 경사를 계산할 것인가?" 입니다. 여기서 세 가지 방식으로 나뉩니다.

#### 가. 배치 경사 하강법 (Batch Gradient Descent)

* **방법**: **전체 훈련 데이터**를 다 사용해서 기울기를 딱 한 번 계산하고, 파라미터를 업데이트합니다.
* **비유**: 산을 내려가기 전에 **모든 방향을 다 둘러보고** 가장 좋은 방향을 딱 정해서 한 걸음 내려가는 신중한 탐험가.
* **장점**: 가장 정확한 방향으로 안정적으로 내려갑니다.
* **단점**: 데이터가 수백만 개라면, **한 걸음 떼는 데 시간이 너무 오래 걸립니다.** 메모리도 많이 필요하고요.

#### 나. 확률적 경사 하강법 (Stochastic Gradient Descent, SGD)

* **방법**: 전체 데이터가 아닌, **랜덤하게 뽑은 딱 하나의 데이터**만 사용해서 기울기를 계산하고 파라미터를 바로 업데이트합니다.
* **비유**: **일단 아무 방향이나 보고** 성큼성큼 빠르게 내려가는 급한 탐험가. 방향이 조금 틀릴 수 있어 비틀거리며 내려갑니다.
* **장점**: **매우 빠릅니다.** 데이터가 아무리 많아도 한 번에 하나씩만 처리하니까요.
* **단점**: 업데이트 방향이 불안정해서 **과정이 시끄럽고(noisy)**, 최저점을 지나쳐 갈 수도 있습니다.
* **특징**: 이 '비틀거림'이 오히려 **지역 최솟값(Local Minimum)**에 빠지지 않고 **전역 최솟값(Global Minimum)**을 찾는 데 도움이 되기도 합니다.

[Image comparing GD and SGD convergence paths]

#### 다. 미니배치 경사 하강법 (Mini-batch Gradient Descent)

* **방법**: **배치(Batch)**와 **확률적(Stochastic)** 방법의 절충안. 데이터를 **작은 묶음(mini-batch)**으로 나눠서, 그 묶음 단위로 기울기를 계산하고 업데이트합니다. (예: 6만 개 데이터를 32개씩 묶어서 처리)
* **비유**: **몇몇 방향만 빠르게 훑어보고** 적당히 좋은 방향으로 내려가는 실용적인 탐험가.
* **장점**: SGD보다 안정적이면서, 배치 경사 하강법보다 **훨씬 빠릅니다.**
* **결론**: **현대 딥러닝에서는 거의 모든 모델이 이 미니배치 방식을 사용합니다.** 사실상 표준이죠.

---

## 3. 비교 요약

| 구분 | 데이터 사용 방식 | 속도 | 안정성(수렴 과정) | 메모리 효율 |
| :--- | :--- | :--- | :--- | :--- |
| **배치 (Batch)** | 전체 데이터 (1 Epoch에 1번 업데이트) | 느림 | 안정적 | 낮음 |
| **확률적 (SGD)** | 1개의 데이터 (데이터마다 업데이트) | **빠름** | **불안정 (Noisy)** | **높음** |
| **미니배치 (Mini)**| 지정된 n개의 데이터 (n개마다 업데이트) | 빠름 | 비교적 안정적 | 높음 |

```python
# 1. 필요한 라이브러리 불러오기
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

# 2. 예제 데이터 생성
# y = 2x + 1 형태의 데이터에 약간의 노이즈(잡음)를 추가합니다.
np.random.seed(42) # 결과를 재현하기 위해 시드 고정
X = 2 * np.random.rand(100, 1)
y = 1 + 2 * X + np.random.randn(100, 1)

# 3. 데이터 전처리 (Feature Scaling)
# 경사 하강법은 피처 스케일에 민감하므로, 표준화 작업을 해주는 것이 성능에 좋습니다.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. SGD 회귀 모델 생성 및 훈련
# max_iter: 전체 데이터를 총 몇 번 반복 학습할지 (에포크 수)
# eta0: 학습률 (learning rate)
# tol: 지정된 값만큼 성능이 향상되지 않으면 훈련을 조기 종료
sgd_reg = SGDRegressor(max_iter=1000, tol=1e-3, eta0=0.01, random_state=42)
sgd_reg.fit(X_scaled, y.ravel()) # y.ravel()은 1차원 배열로 변환

# 5. 훈련 결과 확인
print("SGD가 찾은 모델 파라미터:")
print(f"가중치(Weight/slope): {scaler.inverse_transform(sgd_reg.coef_.reshape(-1, 1))[0][0]:.4f}")
print(f"편향(Bias/intercept): {sgd_reg.intercept_[0]:.4f}")

# 6. 결과 시각화
plt.figure(figsize=(10, 6))
plt.scatter(X, y, label='Original Data')
plt.plot(X, sgd_reg.predict(X_scaled), color='red', linewidth=3, label='SGD Regression Line')

plt.title('SGD Regressor Example')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()
```