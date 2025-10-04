# Sigmoid와 Softmax 함수

## 1. Sigmoid 함수 (시그모이드)

### 수식

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

### 특징

- **입력**: 임의의 실수 ($-\infty$ ~ $+\infty$)
- **출력**: 0과 1 사이의 값 (0 < output < 1)
- **용도**: **이진 분류** (Binary Classification)
  - 예: 스팸 vs 정상 메일, 고양이 vs 개, 합격 vs 불합격

### 그래프 모양

```
   1 |           ________
     |         /
 0.5 |       /
     |      /
   0 | ____/
     |_________________
       -∞    0    +∞
```

### 해석 방법

- $\sigma(x) = 0.7$ → **70% 확률**로 양성(Positive) 클래스
- $\sigma(x) = 0.3$ → **30% 확률**로 양성 클래스 (= 70% 확률로 음성)

### 실제 예시

```python
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# 모델 출력값
z = 2.5  # 큰 양수
print(sigmoid(z))  # 0.924 → 92.4% 확률로 클래스 1

z = -3.0  # 큰 음수
print(sigmoid(z))  # 0.047 → 4.7% 확률로 클래스 1
```

---

## 2. Softmax 함수 (소프트맥스)

### 수식

$$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^{K} e^{x_j}}$$

여기서:
- $x_i$ : i번째 클래스의 점수 (logit)
- $K$ : 전체 클래스 개수

### 특징

- **입력**: K개의 실수 벡터
- **출력**: K개의 확률값 (모두 합하면 1)
- **용도**: **다중 분류** (Multi-class Classification)
  - 예: 꽃 종류 분류(3종), 숫자 인식(0~9), 과일 분류

### 핵심 특성

$$\sum_{i=1}^{K} \text{Softmax}(x_i) = 1$$

모든 출력의 합이 정확히 1이므로 **확률 분포**로 해석 가능!

### 실제 예시

```python
import numpy as np

def softmax(x):
    exp_x = np.exp(x - np.max(x))  # 수치 안정성을 위한 트릭
    return exp_x / np.sum(exp_x)

# 3개 클래스에 대한 모델 출력 (로짓)
logits = np.array([2.0, 1.0, 0.1])

probs = softmax(logits)
print(probs)
# [0.659, 0.242, 0.099]
# → 클래스 0: 65.9%, 클래스 1: 24.2%, 클래스 2: 9.9%
print(np.sum(probs))  # 1.0 (정확히 100%)
```

---

## 비교표

| 구분 | Sigmoid | Softmax |
|------|---------|---------|
| **출력 개수** | 1개 | K개 (클래스 수만큼) |
| **출력 범위** | (0, 1) | (0, 1) |
| **출력 합** | 해당 없음 | 정확히 1.0 |
| **사용 문제** | 이진 분류 | 다중 분류 |
| **예시** | 개 vs 고양이 | 개 vs 고양이 vs 새 |
| **손실 함수** | Binary Cross-Entropy | Categorical Cross-Entropy |

---

## 언제 무엇을 쓸까?

### Sigmoid를 사용하는 경우
- 2개 클래스만 있을 때
- "예/아니오" 형태의 문제
- 예: 질병 진단(양성/음성), 스팸 필터

```python
# 로지스틱 회귀 예시
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()  # 내부적으로 sigmoid 사용
```

### Softmax를 사용하는 경우
- 3개 이상의 클래스가 있을 때
- 상호 배타적인 카테고리 분류
- 예: 꽃 종류 분류, MNIST 숫자 인식, 감정 분석(긍정/중립/부정)

```python
# 신경망 마지막 층 예시
import tensorflow as tf
model.add(tf.keras.layers.Dense(10, activation='softmax'))  # 10개 클래스
```

---

## 왜 지수 함수($e^x$)를 사용할까?

1. **확률로 변환**: 음수 값도 양수로 만들어줌
2. **차이 강조**: 큰 값과 작은 값의 차이를 더 명확하게 함
3. **미분 가능**: 역전파(backpropagation)에 적합
4. **수학적 성질**: 로그와 함께 사용하면 계산이 깔끔해짐

---

## 실전 팁 💡

**Sigmoid**
- 출력이 0.5보다 크면 → 클래스 1로 예측
- 출력이 0.5보다 작으면 → 클래스 0으로 예측

**Softmax**
- 가장 큰 확률값을 가진 클래스를 최종 예측으로 선택
- `np.argmax(probs)` 사용

---