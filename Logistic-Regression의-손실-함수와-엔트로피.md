# Logistic Regression의 손실 함수와 엔트로피

## 🎯 Logistic Regression이란?

**분류(Classification) 문제**를 푸는 머신러닝 알고리즘입니다. 

### 예시
- 이메일이 스팸인지 아닌지 (2진 분류)
- 고양이/강아지/새 구분 (다중 분류)
- 질병 진단 (양성/음성)

---

## 📊 Linear Regression vs Logistic Regression

### Linear Regression (선형 회귀)
```
y = wx + b
```
- 출력: 연속적인 값 (-∞ ~ +∞)
- 예: 집값 예측, 온도 예측

### Logistic Regression (로지스틱 회귀)
```
y = sigmoid(wx + b)
```
- 출력: 확률 값 (0 ~ 1)
- 예: 스팸 여부, 합격 여부

---

## 🌊 Sigmoid 함수

Logistic Regression의 핵심!

### 수식
```
σ(z) = 1 / (1 + e^(-z))
```

### 특징
- 입력: 어떤 실수든 가능 (-∞ ~ +∞)
- 출력: 항상 0과 1 사이 (확률로 해석 가능)
- S자 모양의 부드러운 곡선

```python
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-10, 10, 100)
plt.figure(figsize=(10, 6))
plt.plot(z, sigmoid(z), linewidth=3, color='#667eea')
plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='결정 경계 (0.5)')
plt.axvline(x=0, color='gray', linestyle='--', alpha=0.3)
plt.xlabel('z (wx + b)', fontsize=12)
plt.ylabel('sigmoid(z)', fontsize=12)
plt.title('Sigmoid 함수', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
```

### 해석
- sigmoid(z) > 0.5 → 클래스 1로 예측
- sigmoid(z) < 0.5 → 클래스 0으로 예측

---

## ❓ 왜 MSE를 쓰면 안 될까?

Linear Regression에서는 **평균 제곱 오차(MSE)**를 사용했죠:

```
MSE = (1/m) Σ(y_pred - y_actual)²
```

### 문제점
Logistic Regression에 MSE를 사용하면:
1. **비볼록(non-convex)** 함수가 됨
2. Local minimum이 많이 생김
3. Gradient Descent가 최적해를 못 찾을 수 있음

**그래서 다른 손실 함수가 필요합니다!**

---

## 🔥 Cross-Entropy Loss (교차 엔트로피 손실)

Logistic Regression의 표준 손실 함수!

### Binary Cross-Entropy (이진 분류)

```
Loss = -(1/m) Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]
```

여기서:
- **y**: 실제 레이블 (0 또는 1)
- **ŷ**: 모델 예측 확률 (0~1 사이)
- **m**: 샘플 개수

### 직관적 이해

#### 케이스 1: 실제 y = 1 (긍정 클래스)
```
Loss = -log(ŷ)
```
- 모델이 ŷ = 1 (확신있게 맞춤) → Loss = 0 ✅
- 모델이 ŷ = 0.5 (애매) → Loss = 0.69 ⚠️
- 모델이 ŷ = 0.01 (완전 틀림) → Loss = 4.6 ❌

#### 케이스 2: 실제 y = 0 (부정 클래스)
```
Loss = -log(1-ŷ)
```
- 모델이 ŷ = 0 (확신있게 맞춤) → Loss = 0 ✅
- 모델이 ŷ = 0.5 (애매) → Loss = 0.69 ⚠️
- 모델이 ŷ = 0.99 (완전 틀림) → Loss = 4.6 ❌

---

## 📈 시각화로 이해하기

```python
import numpy as np
import matplotlib.pyplot as plt

# 예측 확률 범위
y_pred = np.linspace(0.01, 0.99, 100)

# y=1일 때 손실
loss_y1 = -np.log(y_pred)

# y=0일 때 손실
loss_y0 = -np.log(1 - y_pred)

plt.figure(figsize=(12, 5))

# y=1일 때
plt.subplot(1, 2, 1)
plt.plot(y_pred, loss_y1, linewidth=3, color='#e74c3c')
plt.xlabel('예측 확률 (ŷ)', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('실제 레이블 y = 1일 때', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.axvline(x=1.0, color='green', linestyle='--', alpha=0.5, label='완벽한 예측')
plt.legend()

# y=0일 때
plt.subplot(1, 2, 2)
plt.plot(y_pred, loss_y0, linewidth=3, color='#3498db')
plt.xlabel('예측 확률 (ŷ)', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.title('실제 레이블 y = 0일 때', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.axvline(x=0.0, color='green', linestyle='--', alpha=0.5, label='완벽한 예측')
plt.legend()

plt.tight_layout()
plt.show()
```

### 핵심 특징
- **잘못 예측할수록 손실이 급격히 증가** (지수적)
- **확신있게 틀리면 큰 벌점** 부여
- **볼록(convex) 함수**라 최적화가 쉬움

---

## 🧮 엔트로피(Entropy)란?

정보 이론에서 나온 개념으로, **불확실성의 척도**입니다.

### Shannon Entropy

```
H(p) = -Σ p(x) · log(p(x))
```

### 직관적 이해

#### 동전 던지기 예시

**공정한 동전** (앞면 50%, 뒷면 50%):
```
H = -(0.5·log(0.5) + 0.5·log(0.5)) = 1.0
```
→ 불확실성 최대! 🎲

**불공정한 동전** (앞면 90%, 뒷면 10%):
```
H = -(0.9·log(0.9) + 0.1·log(0.1)) = 0.47
```
→ 불확실성 낮음 (거의 앞면이 나올 거라 예상)

**완벽한 동전** (앞면 100%, 뒷면 0%):
```
H = -(1.0·log(1.0) + 0·log(0)) = 0
```
→ 불확실성 없음! 확실함 ✅

---

## 🔀 Cross-Entropy vs Entropy

### Entropy (엔트로피)
실제 분포의 불확실성
```
H(y) = -Σ y · log(y)
```

### Cross-Entropy (교차 엔트로피)
실제 분포와 예측 분포 사이의 차이
```
H(y, ŷ) = -Σ y · log(ŷ)
```

### 관계식
```
Cross-Entropy = Entropy + KL Divergence
H(y, ŷ) = H(y) + D_KL(y || ŷ)
```

- **H(y)**: 실제 분포의 엔트로피 (고정값)
- **D_KL**: 두 분포 사이의 차이

따라서 Cross-Entropy를 최소화하면 → KL Divergence를 최소화 → 예측 분포가 실제 분포에 가까워짐!

---

## 💻 Python 코드 구현

```python
import numpy as np
import matplotlib.pyplot as plt

# 1. Sigmoid 함수
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# 2. Binary Cross-Entropy Loss
def binary_cross_entropy(y_true, y_pred, epsilon=1e-15):
    """
    y_true: 실제 레이블 (0 or 1)
    y_pred: 예측 확률 (0~1)
    epsilon: log(0) 방지용
    """
    # 수치 안정성을 위해 clipping
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    loss = -np.mean(
        y_true * np.log(y_pred) + 
        (1 - y_true) * np.log(1 - y_pred)
    )
    return loss

# 3. Logistic Regression 구현
class LogisticRegression:
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.losses = []
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # 파라미터 초기화
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient Descent
        for i in range(self.iterations):
            # Forward pass
            linear_output = np.dot(X, self.weights) + self.bias
            y_pred = sigmoid(linear_output)
            
            # 손실 계산
            loss = binary_cross_entropy(y, y_pred)
            self.losses.append(loss)
            
            # Backward pass (그래디언트 계산)
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)
            
            # 파라미터 업데이트
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
    
    def predict_proba(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return sigmoid(linear_output)
    
    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

# 4. 실습 예제
# 데이터 생성 (2개 클래스)
np.random.seed(42)

# 클래스 0
X_class0 = np.random.randn(50, 2) + np.array([-2, -2])
y_class0 = np.zeros(50)

# 클래스 1
X_class1 = np.random.randn(50, 2) + np.array([2, 2])
y_class1 = np.ones(50)

# 합치기
X = np.vstack([X_class0, X_class1])
y = np.hstack([y_class0, y_class1])

# 학습
model = LogisticRegression(learning_rate=0.1, iterations=1000)
model.fit(X, y)

# 예측
y_pred = model.predict(X)
accuracy = np.mean(y_pred == y)

print(f"정확도: {accuracy * 100:.2f}%")
print(f"최종 손실: {model.losses[-1]:.4f}")

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 데이터와 결정 경계
ax1 = axes[0]
ax1.scatter(X[y==0][:, 0], X[y==0][:, 1], c='blue', label='클래스 0', alpha=0.6, s=50)
ax1.scatter(X[y==1][:, 0], X[y==1][:, 1], c='red', label='클래스 1', alpha=0.6, s=50)

# 결정 경계 그리기
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                     np.linspace(y_min, y_max, 100))
Z = model.predict_proba(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

ax1.contourf(xx, yy, Z, levels=[0, 0.5, 1], alpha=0.3, colors=['blue', 'red'])
ax1.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=2)
ax1.set_xlabel('특성 1', fontsize=12)
ax1.set_ylabel('특성 2', fontsize=12)
ax1.set_title('Logistic Regression 결정 경계', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 손실 함수 수렴
ax2 = axes[1]
ax2.plot(model.losses, linewidth=2, color='#667eea')
ax2.set_xlabel('Iteration', fontsize=12)
ax2.set_ylabel('Cross-Entropy Loss', fontsize=12)
ax2.set_title('학습 과정: 손실 함수 감소', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 5. 다양한 예측 확률에 대한 손실 계산
print("\n=== 손실 함수 예시 ===")
print("실제 레이블 = 1일 때:")
for pred in [0.01, 0.1, 0.5, 0.9, 0.99]:
    loss = binary_cross_entropy(np.array([1]), np.array([pred]))
    print(f"  예측 확률 = {pred:.2f} → Loss = {loss:.4f}")

print("\n실제 레이블 = 0일 때:")
for pred in [0.01, 0.1, 0.5, 0.9, 0.99]:
    loss = binary_cross_entropy(np.array([0]), np.array([pred]))
    print(f"  예측 확률 = {pred:.2f} → Loss = {loss:.4f}")
```

---

## 🎓 Multi-class Classification

### Softmax + Cross-Entropy

3개 이상의 클래스를 분류할 때:

```python
# Softmax 함수
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)

# Categorical Cross-Entropy
def categorical_cross_entropy(y_true, y_pred, epsilon=1e-15):
    """
    y_true: 원-핫 인코딩된 실제 레이블 [0,1,0]
    y_pred: 각 클래스의 예측 확률 [0.1, 0.7, 0.2]
    """
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    return loss
```

---

## 📌 핵심 정리

### 손실 함수 비교

| 특징 | MSE | Cross-Entropy |
|------|-----|---------------|
| **용도** | 회귀 | 분류 |
| **출력 범위** | (-∞, +∞) | [0, 1] |
| **최적화** | 볼록하지 않을 수 있음 | 볼록 함수 ✅ |
| **확률 해석** | 어려움 | 자연스러움 |

### 왜 Cross-Entropy를 쓸까?

1. **확률적 해석**: 예측을 확률로 해석 가능
2. **최적화 용이**: 볼록 함수라 gradient descent가 잘 작동
3. **정보 이론적 의미**: 두 분포의 차이를 측정
4. **그래디언트 특성**: Sigmoid의 기울기 소실 문제 완화

---

## 🚀 PyTorch/TensorFlow 예시

### PyTorch
```python
import torch
import torch.nn as nn

# Binary Cross-Entropy
criterion = nn.BCEWithLogitsLoss()  # Sigmoid + BCE (수치 안정성 up)

# 또는 따로
sigmoid = nn.Sigmoid()
bce_loss = nn.BCELoss()

# Multi-class
criterion = nn.CrossEntropyLoss()  # Softmax + CE 통합
```

### TensorFlow/Keras
```python
from tensorflow.keras.losses import BinaryCrossentropy, CategoricalCrossentropy

# Binary
loss = BinaryCrossentropy(from_logits=True)

# Multi-class
loss = CategoricalCrossentropy(from_logits=True)
```

---

## 💡 실무 팁

### 1. Logits vs Probabilities
- **Logits**: Sigmoid/Softmax 적용 전 값
- **Probabilities**: Sigmoid/Softmax 적용 후 값
- 수치 안정성을 위해 **logits을 직접 사용**하는 것이 좋음

### 2. Class Imbalance 처리
클래스 비율이 불균형할 때:
```python
# Weighted Cross-Entropy
weights = {0: 1.0, 1: 10.0}  # 소수 클래스에 높은 가중치
```

### 3. Label Smoothing
과적합 방지:
```python
# Hard label: [0, 1, 0]
# Soft label: [0.05, 0.9, 0.05]
```

---

## 📚 추가 학습 자료

### 이해해야 할 개념
1. **Maximum Likelihood Estimation (MLE)**: Cross-Entropy는 MLE와 동일
2. **KL Divergence**: 두 확률 분포의 차이
3. **Focal Loss**: Class imbalance를 위한 개선된 손실 함수

### 실습 아이디어
- 다양한 데이터셋에 Logistic Regression 적용
- Learning rate 변경하며 수렴 속도 비교
- Regularization (L1, L2) 추가해보기

### 다음 단계
- Neural Networks로 확장
- Multiclass Logistic Regression (Softmax Regression)
- Regularization 기법 (L1, L2, Dropout)

---

## 🔑 핵심 요약

1. **Logistic Regression = Linear Model + Sigmoid**
2. **Cross-Entropy Loss = 분류 문제의 표준 손실 함수**
3. **Entropy = 불확실성의 척도**
4. **Cross-Entropy 최소화 = 두 분포를 가깝게 만들기**
5. **실무에서는 BCEWithLogitsLoss나 CrossEntropyLoss 사용**

---

*작성: ML 입문자를 위한 Logistic Regression & Cross-Entropy 가이드*  
*마지막 수정: 2025년 10월*
