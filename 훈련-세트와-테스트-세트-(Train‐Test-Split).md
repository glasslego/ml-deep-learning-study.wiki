# 훈련 세트와 테스트 세트 (Train-Test Split)

## 개요
기계학습에서 모델의 성능을 정확하게 평가하기 위해서는 데이터를 적절히 분할해야 합니다. 훈련 세트와 테스트 세트로 나누는 것은 가장 기본적이면서도 중요한 개념입니다.

## 핵심 개념

### 1. 데이터 분할의 필요성
**문제점**: 전체 데이터로 훈련하고 같은 데이터로 평가하면?
- 모델이 훈련 데이터를 **암기**할 수 있음
- 실제 성능보다 **과대평가**된 결과
- **일반화 능력**을 정확히 측정할 수 없음

**해결책**: 데이터를 분할하여 사용
- **훈련 세트(Training Set)**: 모델 학습용
- **테스트 세트(Test Set)**: 모델 평가용

### 2. 일반화 (Generalization)
- **정의**: 학습되지 않은 새로운 데이터에 대한 예측 성능
- **목표**: 훈련 데이터뿐만 아니라 실제 환경에서도 잘 작동하는 모델
- **평가**: 테스트 세트로 일반화 성능 측정

## 데이터 분할 방법

### 1. 기본 분할
```python
# 순서대로 분할 (권장하지 않음)
train_data = data[:80]  # 처음 80%
test_data = data[80:]   # 나머지 20%
```

**문제점**:
- 데이터의 순서에 따른 편향 발생 가능
- 클래스 불균형 문제 (한쪽에 특정 클래스만 몰릴 수 있음)

### 2. 랜덤 분할
```python
import numpy as np

# 인덱스 무작위 섞기
np.random.seed(42)  # 재현 가능한 결과를 위한 시드 설정
indices = np.arange(len(data))
np.random.shuffle(indices)

# 분할
train_size = int(0.8 * len(data))
train_indices = indices[:train_size]
test_indices = indices[train_size:]
```

### 3. Scikit-learn을 이용한 분할
```python
from sklearn.model_selection import train_test_split

# 기본 사용법
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,      # 테스트 세트 비율 (20%)
    random_state=42,    # 재현 가능한 결과를 위한 시드
    shuffle=True        # 데이터 섞기 (기본값 True)
)
```

## NumPy 활용

### 1. NumPy 배열 생성과 조작
```python
import numpy as np

# 리스트를 NumPy 배열로 변환
data_list = [[1, 2], [3, 4], [5, 6]]
data_array = np.array(data_list)
print(data_array.shape)  # (3, 2)

# 배열 인덱싱
print(data_array[0])      # [1, 2]
print(data_array[:2])     # [[1, 2], [3, 4]]
print(data_array[1:])     # [[3, 4], [5, 6]]
```

### 2. 고급 인덱싱
```python
# 불린 인덱싱
mask = np.array([True, False, True])
selected = data_array[mask]  # 첫 번째와 세 번째 행 선택

# 정수 배열 인덱싱
indices = np.array([0, 2])
selected = data_array[indices]  # 같은 결과

# 다차원 인덱싱
print(data_array[:, 0])  # 모든 행의 첫 번째 열
print(data_array[1:, :]) # 두 번째 행부터 모든 열
```

### 3. 배열 연산
```python
# 배열 합치기
arr1 = np.array([1, 2, 3])
arr2 = np.array([4, 5, 6])
combined = np.concatenate([arr1, arr2])  # [1, 2, 3, 4, 5, 6]

# 2차원 배열 합치기
np.column_stack([arr1, arr2])  # 열 방향으로 합치기
np.row_stack([arr1, arr2])     # 행 방향으로 합치기
```

## 데이터 분할 시 주의사항

### 1. 층화 추출 (Stratified Sampling)
**문제**: 클래스 불균형 데이터에서 단순 랜덤 분할
```python
# 문제 상황
y = [0] * 100 + [1] * 10  # 클래스 0: 100개, 클래스 1: 10개
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1)
# 테스트 세트에 클래스 1이 없을 수 있음
```

**해결책**: 층화 추출 사용
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    stratify=y,        # 클래스 비율 유지
    random_state=42
)
```

### 2. 시계열 데이터
시계열 데이터는 시간 순서가 중요하므로 특별한 분할 방법이 필요합니다.

```python
# 시계열 데이터: 시간 순서 유지
train_size = int(0.8 * len(data))
train_data = data[:train_size]    # 과거 데이터로 훈련
test_data = data[train_size:]     # 미래 데이터로 테스트
```

### 3. 재현 가능성 (Reproducibility)
```python
# random_state 설정으로 동일한 결과 보장
np.random.seed(42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42
)
```

## 데이터 분할 비율

### 일반적인 분할 비율
- **80:20**: 가장 일반적 (훈련 80%, 테스트 20%)
- **70:30**: 데이터가 적을 때
- **90:10**: 데이터가 매우 많을 때

### 데이터 크기에 따른 전략
```python
data_size = len(X)

if data_size < 1000:
    test_size = 0.3      # 30% 테스트
elif data_size < 10000:
    test_size = 0.2      # 20% 테스트
else:
    test_size = 0.1      # 10% 테스트

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)
```

## 검증 세트 (Validation Set)

### 3-way 분할
```python
# 1단계: 훈련+검증 vs 테스트
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2단계: 훈련 vs 검증
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42  # 0.25 * 0.8 = 0.2
)
# 최종 비율: 훈련 60%, 검증 20%, 테스트 20%
```

### 각 세트의 역할
- **훈련 세트**: 모델 파라미터 학습
- **검증 세트**: 하이퍼파라미터 튜닝, 모델 선택
- **테스트 세트**: 최종 성능 평가 (한 번만 사용)

## 과적합 (Overfitting) 검증

### 훈련 점수 vs 테스트 점수
```python
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier()
knn.fit(X_train, y_train)

train_score = knn.score(X_train, y_train)
test_score = knn.score(X_test, y_test)

print(f"훈련 점수: {train_score:.4f}")
print(f"테스트 점수: {test_score:.4f}")

# 과적합 판단
if train_score - test_score > 0.05:
    print("과적합 가능성 있음")
```

### 학습 곡선 (Learning Curve)
```python
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    KNeighborsClassifier(), X, y, 
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5
)

plt.plot(train_sizes, train_scores.mean(axis=1), label='훈련 점수')
plt.plot(train_sizes, val_scores.mean(axis=1), label='검증 점수')
plt.legend()
plt.show()
```

## 실전 예제

### 완전한 데이터 분할 파이프라인
```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

def create_ml_pipeline(X, y):
    """완전한 ML 파이프라인"""
    
    # 1. 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    # 2. 전처리
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. 모델 훈련
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)
    
    # 4. 평가
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"훈련 정확도: {train_score:.4f}")
    print(f"테스트 정확도: {test_score:.4f}")
    
    # 5. 상세 평가
    y_pred = model.predict(X_test_scaled)
    print("\n분류 리포트:")
    print(classification_report(y_test, y_pred))
    
    return model, scaler

# 사용 예시
model, scaler = create_ml_pipeline(X, y)
```

## 일반적인 실수와 해결책

### 1. 데이터 누수 (Data Leakage)
**잘못된 예시**:
```python
# 전체 데이터에 전처리 적용 (잘못됨)
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test = train_test_split(X_scaled, test_size=0.2)
```

**올바른 예시**:
```python
# 분할 후 전처리 적용 (올바름)
X_train, X_test = train_test_split(X, test_size=0.2)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # fit은 훈련 데이터에만
```

### 2. 테스트 세트 남용
- 테스트 세트는 **최종 평가에만** 사용
- 모델 선택이나 하이퍼파라미터 튜닝에는 검증 세트 사용
- 테스트 세트를 반복 사용하면 **과적합** 발생

## 정리

훈련-테스트 분할은:
- **모델의 일반화 성능**을 정확히 평가하기 위한 필수 과정
- **과적합을 방지**하고 실제 성능을 추정하는 방법
- **층화 추출**로 클래스 불균형 문제 해결
- **재현 가능성**을 위해 시드 설정 필요
- **데이터 누수 방지**를 위한 올바른 전처리 순서 중요

적절한 데이터 분할은 신뢰할 수 있는 기계학습 모델 개발의 첫걸음입니다.