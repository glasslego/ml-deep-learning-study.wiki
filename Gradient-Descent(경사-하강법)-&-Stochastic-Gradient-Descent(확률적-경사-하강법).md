## 🎯 Gradient Descent(경사 하강법)란?

머신러닝에서 **모델의 오차를 최소화**하는 최적의 파라미터를 찾는 최적화 알고리즘입니다.

### 🏔️ 쉬운 비유: 산에서 내려오기

안개 낀 산꼭대기에서 가장 빠르게 내려가는 방법:
1. 주변을 살펴보고 (기울기 계산)
2. 가장 가파른 내리막 방향으로 (gradient 방향)
3. 한 걸음씩 내려간다 (learning rate만큼 이동)
4. 계곡(최솟값)에 도착할 때까지 반복

### 📐 수식

```
θ_new = θ_old - α × ∇J(θ)
```

- **θ**: 파라미터 (가중치)
- **α**: 학습률 (learning rate, 보폭)
- **∇J(θ)**: 손실 함수의 그래디언트 (기울기)

---

## 📊 세 가지 종류

### 1️⃣ Batch Gradient Descent (배치 경사 하강법)

**전체 데이터셋**을 사용해서 한 번에 업데이트

**장점:**
- 안정적인 수렴
- 정확한 그래디언트 계산

**단점:**
- 느림 (데이터가 많으면 매우 느림)
- 메모리 많이 사용
- Local minimum에 빠질 수 있음

---

### 2️⃣ Stochastic Gradient Descent (SGD, 확률적 경사 하강법)

**한 번에 하나의 샘플**만 사용해서 업데이트

**장점:**
- 매우 빠름
- 메모리 효율적
- Local minimum 탈출 가능 (노이즈 덕분)
- 온라인 학습 가능

**단점:**
- 불안정한 수렴 (지그재그로 움직임)
- 노이즈가 많음
- 최적값 근처에서 진동

---

### 3️⃣ Mini-batch Gradient Descent (미니배치 경사 하강법)

**작은 배치(보통 32, 64, 128개)**를 사용 - **실무에서 가장 많이 사용!**

**장점:**
- Batch GD와 SGD의 장점 결합
- 적당히 빠르고 안정적
- GPU 병렬 처리 효율적
- 일반화 성능 좋음

**단점:**
- 배치 크기 하이퍼파라미터 선택 필요

---

## 💻 Python 코드 예시

```python
import numpy as np
import matplotlib.pyplot as plt

# 간단한 데이터 생성 (y = 2x + 1 + noise)
np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X + np.random.randn(100, 1)

# 1. Batch Gradient Descent
def batch_gradient_descent(X, y, learning_rate=0.01, iterations=1000):
    m = len(y)
    X_b = np.c_[np.ones((m, 1)), X]  # 절편 추가
    theta = np.random.randn(2, 1)     # 파라미터 초기화
    
    history = []
    
    for i in range(iterations):
        gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
        theta = theta - learning_rate * gradients
        
        # 손실 계산
        mse = np.mean((X_b.dot(theta) - y) ** 2)
        history.append(mse)
    
    return theta, history

# 2. Stochastic Gradient Descent (SGD)
def stochastic_gradient_descent(X, y, learning_rate=0.01, epochs=50):
    m = len(y)
    X_b = np.c_[np.ones((m, 1)), X]
    theta = np.random.randn(2, 1)
    
    history = []
    
    for epoch in range(epochs):
        for i in range(m):
            random_index = np.random.randint(m)
            xi = X_b[random_index:random_index+1]
            yi = y[random_index:random_index+1]
            
            gradients = 2 * xi.T.dot(xi.dot(theta) - yi)
            theta = theta - learning_rate * gradients
        
        # 에포크마다 손실 계산
        mse = np.mean((X_b.dot(theta) - y) ** 2)
        history.append(mse)
    
    return theta, history

# 3. Mini-batch Gradient Descent
def mini_batch_gradient_descent(X, y, learning_rate=0.01, epochs=50, batch_size=20):
    m = len(y)
    X_b = np.c_[np.ones((m, 1)), X]
    theta = np.random.randn(2, 1)
    
    history = []
    
    for epoch in range(epochs):
        shuffled_indices = np.random.permutation(m)
        X_b_shuffled = X_b[shuffled_indices]
        y_shuffled = y[shuffled_indices]
        
        for i in range(0, m, batch_size):
            xi = X_b_shuffled[i:i+batch_size]
            yi = y_shuffled[i:i+batch_size]
            
            gradients = 2/batch_size * xi.T.dot(xi.dot(theta) - yi)
            theta = theta - learning_rate * gradients
        
        # 에포크마다 손실 계산
        mse = np.mean((X_b.dot(theta) - y) ** 2)
        history.append(mse)
    
    return theta, history

# 실행 및 비교
theta_batch, history_batch = batch_gradient_descent(X, y, learning_rate=0.1, iterations=50)
theta_sgd, history_sgd = stochastic_gradient_descent(X, y, learning_rate=0.01, epochs=50)
theta_mini, history_mini = mini_batch_gradient_descent(X, y, learning_rate=0.1, epochs=50, batch_size=20)

print("=== 결과 비교 ===")
print(f"실제 값: θ0 = 4, θ1 = 3")
print(f"Batch GD:      θ0 = {theta_batch[0][0]:.4f}, θ1 = {theta_batch[1][0]:.4f}")
print(f"SGD:           θ0 = {theta_sgd[0][0]:.4f}, θ1 = {theta_sgd[1][0]:.4f}")
print(f"Mini-batch GD: θ0 = {theta_mini[0][0]:.4f}, θ1 = {theta_mini[1][0]:.4f}")

# 시각화
plt.figure(figsize=(12, 5))

# 손실 함수 비교
plt.subplot(1, 2, 1)
plt.plot(history_batch, label='Batch GD', linewidth=2)
plt.plot(history_sgd, label='SGD', alpha=0.7)
plt.plot(history_mini, label='Mini-batch GD', linewidth=2)
plt.xlabel('Iterations/Epochs')
plt.ylabel('MSE Loss')
plt.title('손실 함수 수렴 비교')
plt.legend()
plt.grid(True, alpha=0.3)

# 데이터와 예측선
plt.subplot(1, 2, 2)
plt.scatter(X, y, alpha=0.5, label='Data')
X_new = np.array([[0], [2]])
X_new_b = np.c_[np.ones((2, 1)), X_new]

plt.plot(X_new, X_new_b.dot(theta_batch), 'r-', linewidth=2, label='Batch GD')
plt.plot(X_new, X_new_b.dot(theta_sgd), 'g--', linewidth=2, label='SGD')
plt.plot(X_new, X_new_b.dot(theta_mini), 'b:', linewidth=3, label='Mini-batch GD')
plt.xlabel('X')
plt.ylabel('y')
plt.title('예측 결과 비교')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 🎓 실무 팁

### Learning Rate 선택
- **너무 크면**: 발산하거나 진동
- **너무 작으면**: 학습이 너무 느림
- **보통**: 0.001 ~ 0.1 사이에서 시작

### Batch Size 선택
- **작은 배치(8-32)**: 일반화 성능 좋음, 노이즈 많음
- **큰 배치(128-512)**: 안정적, 빠름, GPU 활용도 높음
- **실무**: 보통 32, 64, 128 사용

### PyTorch 예시
```python
import torch
import torch.nn as nn
import torch.optim as optim

model = nn.Linear(10, 1)
optimizer = optim.SGD(model.parameters(), lr=0.01)  # SGD
# optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam (개선된 버전)

for epoch in range(100):
    for batch_X, batch_y in dataloader:
        # Forward pass
        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)
        
        # Backward pass
        optimizer.zero_grad()  # 그래디언트 초기화
        loss.backward()        # 그래디언트 계산
        optimizer.step()       # 파라미터 업데이트
```

---

## 📌 요약 비교표

| 특징 | Batch GD | SGD | Mini-batch GD |
|------|----------|-----|---------------|
| **업데이트 빈도** | 1회/에포크 | m회/에포크 | m/batch_size회 |
| **속도** | 느림 | 빠름 | 중간 |
| **수렴 안정성** | 매우 안정 | 불안정 | 안정 |
| **메모리** | 많이 사용 | 적게 사용 | 중간 |
| **실무 사용** | 거의 안 씀 | 가끔 | ⭐ 가장 많이 |

---

## 🚀 더 발전된 최적화 알고리즘

실무에서는 기본 SGD보다 개선된 버전을 많이 사용합니다:

- **Momentum**: 관성을 추가해 진동 감소
- **AdaGrad**: 파라미터마다 다른 learning rate
- **RMSProp**: AdaGrad 개선
- **Adam**: 가장 많이 사용! (Momentum + RMSProp)
- **AdamW**: Adam + Weight Decay

---

## 📚 추가 학습 자료

### 추천 개념
1. **Loss Function (손실 함수)**: MSE, Cross-Entropy
2. **Backpropagation (역전파)**: 그래디언트 계산 방법
3. **Learning Rate Scheduling**: 학습률 동적 조정
4. **Regularization**: Overfitting 방지

### 실습 아이디어
- 다양한 learning rate로 실험해보기
- 배치 크기를 바꿔가며 학습 속도/안정성 비교
- Momentum, Adam 등 다른 옵티마이저 시도
