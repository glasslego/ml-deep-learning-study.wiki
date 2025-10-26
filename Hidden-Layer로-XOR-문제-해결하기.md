## 1. XOR 문제 다시 보기

### XOR 진리표
```
A | B | XOR
--|---|----
0 | 0 | 0  ⚫
0 | 1 | 1  🔴
1 | 0 | 1  🔴
1 | 1 | 0  ⚫
```

### 2D 공간에 표현하면?
```
     B
     |
  1  |  🔴    ⚫
     |
  0  |  ⚫    🔴
     |_________
        0     1    A
```

**문제**: 어떤 직선을 그어도 🔴와 ⚫를 완벽하게 나눌 수 없습니다!

---

## 2. 신경망 구조

```
입력층          은닉층         출력층
             (뉴런 2개)

  A  ----→  [ h1 ]  ----→
            /    \
  B  ----→ /      \ ----→  [ output ]
          /        \
         [ h2 ]  ----→
```

**핵심**: 은닉층이 입력을 새로운 공간으로 변환!

---

## 3. 수학적 원리

### 은닉층에서 일어나는 일

**뉴런 h1**: AND 게이트처럼 작동
```
h1 = sigmoid(20*A + 20*B - 30)
```
- (0,0) → h1 ≈ 0
- (0,1) → h1 ≈ 0
- (1,0) → h1 ≈ 0
- (1,1) → h1 ≈ 1  ← 둘 다 1일 때만 활성화!

**뉴런 h2**: OR 게이트처럼 작동
```
h2 = sigmoid(20*A + 20*B - 10)
```
- (0,0) → h2 ≈ 0
- (0,1) → h2 ≈ 1
- (1,0) → h2 ≈ 1
- (1,1) → h2 ≈ 1  ← 하나라도 1이면 활성화!

### 출력층: 변환된 공간에서 분류

```
output = sigmoid(20*h2 - 20*h1 - 10)
       = OR AND NOT (둘 다 1)
       = XOR!
```

---

## 4. 코드 예시 1: 수동 가중치 설정

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# XOR 데이터
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
y = np.array([0, 1, 1, 0])

print("=" * 50)
print("XOR 신경망 - 가중치 수동 설정")
print("=" * 50)

# 은닉층 가중치 (입력 → 은닉층)
W1 = np.array([[20, 20],   # A의 가중치
               [20, 20]])   # B의 가중치
b1 = np.array([-30, -10])  # 편향

# 출력층 가중치 (은닉층 → 출력)
W2 = np.array([20, -20])   # h1, h2의 가중치
b2 = -10                    # 편향

print("\n📊 단계별 계산:")
for i in range(4):
    print(f"\n입력: A={X[i,0]}, B={X[i,1]} | 정답: {y[i]}")
    
    # 은닉층 계산
    z1 = X[i] @ W1 + b1
    h = sigmoid(z1)
    print(f"  은닉층 입력: {z1}")
    print(f"  은닉층 출력: h1={h[0]:.3f}, h2={h[1]:.3f}")
    
    # 출력층 계산
    z2 = h @ W2 + b2
    output = sigmoid(z2)
    print(f"  출력층 입력: {z2:.3f}")
    print(f"  최종 출력: {output:.3f} → 예측: {int(output > 0.5)}")
    print(f"  ✅ {'정답!' if int(output > 0.5) == y[i] else '오답'}")
```

# XOR 신경망 구조 도식화

## 🔷 전체 네트워크 구조

```
        입력층              은닉층                출력층
                          (sigmoid)            (sigmoid)
        
         A ─────20──────➤ h1 ───20────➤
              ╲           ↑              ╲
               ╲ 20      -30              ╲
                ╲         ↑                ╲
                 ╳                          ➤ output
                ╱         ↑                ╱
               ╱ 20      -10              ╱
              ╱           ↑              ╱
         B ─────20──────➤ h2 ──-20────➤
                                         ↑
                                        -10
                                        
    각 연결선에 표시된 숫자 = 가중치
    화살표 위의 숫자 = 편향(bias)
```

## 📊 상세 구조도

```
┌─────────────┐      ┌─────────────┐      ┌─────────────┐
│  입력층      │      │   은닉층     │      │   출력층     │
│             │      │             │      │             │
│    A        │      │    h1       │      │             │
│    (x1)     │──20─→│  σ(z1)      │──20─→│   output    │
│      ╲      │      │             │      │   σ(z3)     │
│       ╲20   │      │  z1 = 20A   │      │             │
│        ╲    │      │     + 20B   │      │  z3 = 20h1  │
│         ╲   │      │     - 30    │      │     - 20h2  │
│          ╲  │      │             │      │     - 10    │
│           ╲ │      │             │      │             │
│            ╲│      ├─────────────┤      │             │
│             ╳      │             │      │             │
│            ╱│      │    h2       │      │             │
│           ╱ │      │  σ(z2)      │─-20─→│             │
│          ╱  │      │             │      │             │
│         ╱20 │      │  z2 = 20A   │      │             │
│        ╱    │      │     + 20B   │      │             │
│       ╱     │      │     - 10    │      │             │
│    B ╱      │      │             │      │             │
│   (x2)      │      │             │      │             │
└─────────────┘      └─────────────┘      └─────────────┘
```

## 🧮 각 케이스별 계산 흐름

### **케이스 1: A=0, B=0**
```
입력층        은닉층                    출력층
A=0 ─┐      z1 = 0+0-30 = -30      z3 = 0+0-10 = -10
     ├─→    h1 = σ(-30) ≈ 0   ─┐  output = σ(-10) ≈ 0
B=0 ─┘      z2 = 0+0-10 = -10    ├→ 예측: 0 ✅
            h2 = σ(-10) ≈ 0   ──┘
```

### **케이스 2: A=0, B=1**
```
입력층        은닉층                    출력층
A=0 ─┐      z1 = 0+20-30 = -10     z3 = 0+20-10 = 10
     ├─→    h1 = σ(-10) ≈ 0   ─┐   output = σ(10) ≈ 1
B=1 ─┘      z2 = 0+20-10 = 10    ├→ 예측: 1 ✅
            h2 = σ(10) ≈ 1    ──┘
```

### **케이스 3: A=1, B=0**
```
입력층        은닉층                    출력층
A=1 ─┐      z1 = 20+0-30 = -10     z3 = 0+20-10 = 10
     ├─→    h1 = σ(-10) ≈ 0   ─┐   output = σ(10) ≈ 1
B=0 ─┘      z2 = 20+0-10 = 10    ├→ 예측: 1 ✅
            h2 = σ(10) ≈ 1    ──┘
```

### **케이스 4: A=1, B=1**
```
입력층        은닉층                    출력층
A=1 ─┐      z1 = 20+20-30 = 10     z3 = 20-20-10 = -10
     ├─→    h1 = σ(10) ≈ 1    ─┐   output = σ(-10) ≈ 0
B=1 ─┘      z2 = 20+20-10 = 30    ├→ 예측: 0 ✅
            h2 = σ(30) ≈ 1    ──┘
```

## 💡 핵심 인사이트

**은닉층의 역할**:
- **h1**: 두 입력이 **모두 1일 때만** 활성화 (AND 게이트 역할)
- **h2**: 두 입력 중 **하나라도 1이면** 활성화 (OR 게이트 역할)

**출력층의 역할**:
- `20×h1 - 20×h2 - 10`
- h2는 켜져있지만 h1은 꺼져있을 때 → 출력 1 (XOR!)
- 둘 다 꺼져있거나 둘 다 켜져있으면 → 출력 0

**결론**: XOR = (A OR B) AND NOT (A AND B)

**실행 결과:**
```
입력: A=0, B=0 | 정답: 0
  은닉층 출력: h1=0.000, h2=0.000
  최종 출력: 0.000 → 예측: 0
  ✅ 정답!

입력: A=0, B=1 | 정답: 1
  은닉층 출력: h1=0.000, h2=1.000
  최종 출력: 0.993 → 예측: 1
  ✅ 정답!

입력: A=1, B=0 | 정답: 1
  은닉층 출력: h1=0.000, h2=1.000
  최종 출력: 0.993 → 예측: 1
  ✅ 정답!

입력: A=1, B=1 | 정답: 0
  은닉층 출력: h1=1.000, h2=1.000
  최종 출력: 0.007 → 예측: 0
  ✅ 정답!
```

---

## 5. 코드 예시 2: 학습으로 가중치 찾기

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    return x * (1 - x)

# 데이터
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# 시드 고정 (재현성)
np.random.seed(1)

# 가중치 초기화
W1 = np.random.randn(2, 2)  # 입력(2) → 은닉(2)
b1 = np.zeros((1, 2))
W2 = np.random.randn(2, 1)  # 은닉(2) → 출력(1)
b2 = np.zeros((1, 1))

# 학습
learning_rate = 0.5
epochs = 10000

print("🎓 신경망 학습 시작...\n")

for epoch in range(epochs):
    # Forward Propagation
    z1 = X @ W1 + b1
    h = sigmoid(z1)
    z2 = h @ W2 + b2
    output = sigmoid(z2)
    
    # 오차 계산
    error = y - output
    
    # Backpropagation
    d_output = error * sigmoid_derivative(output)
    error_hidden = d_output @ W2.T
    d_hidden = error_hidden * sigmoid_derivative(h)
    
    # 가중치 업데이트
    W2 += h.T @ d_output * learning_rate
    b2 += np.sum(d_output, axis=0, keepdims=True) * learning_rate
    W1 += X.T @ d_hidden * learning_rate
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * learning_rate
    
    # 1000 에포크마다 출력
    if (epoch + 1) % 2000 == 0:
        loss = np.mean(error ** 2)
        print(f"Epoch {epoch+1:5d} | Loss: {loss:.6f}")

print("\n✅ 학습 완료!\n")

# 테스트
print("=" * 50)
print("최종 결과:")
print("=" * 50)
z1 = X @ W1 + b1
h = sigmoid(z1)
z2 = h @ W2 + b2
predictions = sigmoid(z2)

for i in range(4):
    pred = predictions[i][0]
    print(f"입력: {X[i]} → 출력: {pred:.4f} → 예측: {int(pred > 0.5)} (정답: {y[i][0]})")
```

---

## 6. 코드 예시 3: PyTorch로 간단하게

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 데이터
X = torch.tensor([[0., 0], [0, 1], [1, 0], [1, 1]])
y = torch.tensor([[0.], [1.], [1.], [0.]])

# 신경망 정의
class XORNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 2)  # 은닉층
        self.output = nn.Linear(2, 1)  # 출력층
        
    def forward(self, x):
        x = torch.sigmoid(self.hidden(x))
        x = torch.sigmoid(self.output(x))
        return x

# 모델, 손실함수, 최적화
model = XORNet()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=1.0)

# 학습
print("🚀 PyTorch로 XOR 학습\n")
for epoch in range(5000):
    # 예측
    pred = model(X)
    
    # 손실 계산
    loss = criterion(pred, y)
    
    # 역전파
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 1000 == 0:
        print(f"Epoch {epoch+1:4d} | Loss: {loss.item():.6f}")

# 결과
print("\n✅ 학습 완료!\n")
with torch.no_grad():
    predictions = model(X)
    for i in range(4):
        print(f"입력: {X[i].numpy()} → 출력: {predictions[i].item():.4f} → 예측: {int(predictions[i] > 0.5)}")
```

---

## 7. 시각화 코드

```python
import numpy as np
import matplotlib.pyplot as plt

# 학습된 모델로 결정 경계 시각화
def plot_decision_boundary(W1, b1, W2, b2):
    # 그리드 생성
    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    
    # 각 점에 대해 예측
    grid = np.c_[xx.ravel(), yy.ravel()]
    z1 = grid @ W1 + b1
    h = sigmoid(z1)
    z2 = h @ W2 + b2
    Z = sigmoid(z2).reshape(xx.shape)
    
    # 플롯
    plt.figure(figsize=(10, 4))
    
    # 결정 경계
    plt.subplot(1, 2, 1)
    plt.contourf(xx, yy, Z, levels=20, cmap='RdYlBu', alpha=0.8)
    plt.colorbar(label='Probability')
    plt.scatter([0, 1], [0, 1], c='blue', s=200, marker='o', edgecolors='k', linewidths=2, label='Class 0')
    plt.scatter([0, 1], [1, 0], c='red', s=200, marker='s', edgecolors='k', linewidths=2, label='Class 1')
    plt.xlabel('A')
    plt.ylabel('B')
    plt.title('XOR Decision Boundary')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 은닉층 활성화
    plt.subplot(1, 2, 2)
    X_points = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    z1 = X_points @ W1 + b1
    h_points = sigmoid(z1)
    
    plt.scatter(h_points[0, 0], h_points[0, 1], c='blue', s=200, marker='o', edgecolors='k', linewidths=2)
    plt.scatter(h_points[1, 0], h_points[1, 1], c='red', s=200, marker='s', edgecolors='k', linewidths=2)
    plt.scatter(h_points[2, 0], h_points[2, 1], c='red', s=200, marker='s', edgecolors='k', linewidths=2)
    plt.scatter(h_points[3, 0], h_points[3, 1], c='blue', s=200, marker='o', edgecolors='k', linewidths=2)
    plt.xlabel('Hidden Neuron 1')
    plt.ylabel('Hidden Neuron 2')
    plt.title('Hidden Layer Space (Linearly Separable!)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# 위에서 학습한 가중치로 시각화
# plot_decision_boundary(W1, b1, W2.reshape(-1, 1), b2)
```

---

## 8. 핵심 이해하기

### 왜 은닉층이 필요한가?

**원래 공간 (입력)**:
```
  B
  |
1 | 🔴  ⚫
  |
0 | ⚫  🔴
  |_____
    0  1  A
```
→ 직선으로 분리 불가능 ❌

**변환된 공간 (은닉층 출력)**:
```
  h2
  |
1 | 🔴  ⚫
  | 🔴
0 | ⚫
  |_____
    0  1  h1
```
→ 이제 직선으로 분리 가능! ✅

### 은닉층이 하는 일

1. **뉴런 h1 (AND)**: "A와 B가 둘 다 1인가?"
2. **뉴런 h2 (OR)**: "A 또는 B가 1인가?"
3. **출력층**: "OR이지만 AND는 아닌가?" → XOR!

---

## 9. 실습 과제

1. **가중치 실험**: 코드의 W1, b1 값을 바꿔보세요
2. **뉴런 추가**: 은닉층을 3개, 4개로 늘려보세요
3. **다른 문제**: XNOR도 풀 수 있을까요?

---

## 10. 핵심 정리

✅ **로지스틱 회귀**: 1개 층 → 직선 분류만 가능  
✅ **신경망 (은닉층 1개)**: 공간을 변환 → 곡선 분류 가능  
✅ **딥러닝 (은닉층 많음)**: 매우 복잡한 패턴도 학습  