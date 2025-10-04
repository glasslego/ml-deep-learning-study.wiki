## 개요
- 데이터 전처리는 원시 데이터를 기계학습 알고리즘에 적합한 형태로 변환하는 과정입니다. 
- 대부분의 기계학습 프로젝트에서 가장 중요하면서도 시간이 많이 소요되는 단계입니다.

## 데이터 전처리의 중요성

### 1. 알고리즘 성능에 미치는 영향
- **거리 기반 알고리즘**: k-NN, k-means 등은 스케일에 매우 민감
- **그래디언트 기반 알고리즘**: 경사하강법 수렴 속도에 영향
- **트리 기반 알고리즘**: 상대적으로 스케일에 덜 민감

### 2. 데이터 품질 향상
- **일관성**: 모든 피처가 동일한 스케일
- **정확성**: 이상치와 노이즈 제거
- **완성도**: 결측값 처리

## NumPy를 이용한 데이터 조작

### 1. 기본 배열 생성
```python
import numpy as np

# 1차원 배열
arr1d = np.array([1, 2, 3, 4, 5])
print(arr1d.shape)  # (5,)

# 2차원 배열
arr2d = np.array([[1, 2], [3, 4], [5, 6]])
print(arr2d.shape)  # (3, 2)

# 특수 배열
zeros = np.zeros(5)           # [0. 0. 0. 0. 0.]
ones = np.ones(3)             # [1. 1. 1.]
arange = np.arange(0, 10, 2)  # [0 2 4 6 8]
```

### 2. 배열 결합
```python
# column_stack: 열 방향으로 결합
length = np.array([25.4, 26.3, 26.5])
weight = np.array([242.0, 290.0, 340.0])
data = np.column_stack((length, weight))
# [[25.4, 242.0], [26.3, 290.0], [26.5, 340.0]]

# concatenate: 기본 결합
target = np.concatenate((np.ones(35), np.zeros(14)))
# 35개의 1과 14개의 0을 결합
```

### 3. 고급 인덱싱
```python
# 불린 인덱싱
mask = arr > 5
filtered = arr[mask]

# 팬시 인덱싱
indices = [0, 2, 4]
selected = arr[indices]

# 슬라이싱
subset = arr[1:4]    # 인덱스 1, 2, 3
subset = arr[::2]    # 2씩 건너뛰며 선택
```

## 스케일링 (Scaling)

### 1. 스케일링이 필요한 이유

**문제 상황**:
```python
# 생선 데이터 예시
length = [25.4, 26.3, 26.5]     # 20-40 범위
weight = [242.0, 290.0, 340.0]  # 200-400 범위

# 새로운 데이터
new_sample = [25, 150]

# 거리 계산 시 weight가 압도적 영향
# distance = √[(25-25.4)² + (150-242)²] = √[0.16 + 8464] ≈ 92
```

**결과**: weight 피처가 거리 계산을 지배하여 length 피처가 무시됨

### 2. 표준화 (Standardization)

**공식**:
```
z = (x - μ) / σ
```
- μ: 평균 (mean)
- σ: 표준편차 (standard deviation)

**특징**:
- 평균 0, 표준편차 1로 변환
- 정규분포를 가정
- 이상치에 민감

```python
# 수동 구현
mean = np.mean(data, axis=0)
std = np.std(data, axis=0)
data_standardized = (data - mean) / std

# Scikit-learn 사용
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)
```

### 3. 정규화 (Normalization)

**Min-Max 정규화**:
```
x_norm = (x - x_min) / (x_max - x_min)
```

**특징**:
- 0과 1 사이로 변환
- 이상치에 매우 민감
- 최솟값과 최댓값이 명확할 때 유용

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
data_normalized = scaler.fit_transform(data)
```

### 4. 로버스트 스케일링

**공식**:
```
x_robust = (x - median) / IQR
```
- IQR: 사분위수 범위 (Q3 - Q1)

**특징**:
- 중앙값과 사분위수 사용
- 이상치에 강함

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
data_robust = scaler.fit_transform(data)
```

## 전처리 파이프라인

### 1. 올바른 전처리 순서
```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# 1. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. 스케일러 훈련 (훈련 데이터만 사용)
scaler = StandardScaler()
scaler.fit(X_train)

# 3. 변환 적용
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. 모델 훈련
model = KNeighborsClassifier()
model.fit(X_train_scaled, y_train)

# 5. 평가
test_score = model.score(X_test_scaled, y_test)
```

**중요**: `fit()`은 훈련 데이터에만, `transform()`은 모든 데이터에 적용

### 2. 데이터 누수 방지
```python
# 잘못된 방법 (데이터 누수)
X_scaled = StandardScaler().fit_transform(X)  # 전체 데이터 사용
X_train, X_test = train_test_split(X_scaled, test_size=0.2)

# 올바른 방법
X_train, X_test = train_test_split(X, test_size=0.2)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)    # fit + transform
X_test_scaled = scaler.transform(X_test)          # transform만
```

## 거리 기반 알고리즘에서의 스케일링 효과

### 1. k-NN에서 스케일링 전후 비교
```python
# 스케일링 전
knn_raw = KNeighborsClassifier()
knn_raw.fit(X_train, y_train)
score_raw = knn_raw.score(X_test, y_test)

# 스케일링 후
knn_scaled = KNeighborsClassifier()
knn_scaled.fit(X_train_scaled, y_train)
score_scaled = knn_scaled.score(X_test_scaled, y_test)

print(f"스케일링 전: {score_raw:.4f}")
print(f"스케일링 후: {score_scaled:.4f}")
```

### 2. 최근접 이웃 분석
```python
# 스케일링 전후 최근접 이웃 비교
distances_raw, indices_raw = knn_raw.kneighbors([[25, 150]])
distances_scaled, indices_scaled = knn_scaled.kneighbors(
    scaler.transform([[25, 150]])
)

print("스케일링 전 거리:", distances_raw)
print("스케일링 후 거리:", distances_scaled)
```

## 다양한 전처리 기법

### 1. 이상치 처리
```python
# Z-score 방법
def remove_outliers_zscore(data, threshold=3):
    z_scores = np.abs((data - data.mean()) / data.std())
    return data[z_scores < threshold]

# IQR 방법
def remove_outliers_iqr(data):
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[(data >= lower_bound) & (data <= upper_bound)]
```

### 2. 결측값 처리
```python
from sklearn.impute import SimpleImputer

# 평균값으로 대체
imputer_mean = SimpleImputer(strategy='mean')
X_imputed = imputer_mean.fit_transform(X)

# 중앙값으로 대체
imputer_median = SimpleImputer(strategy='median')
X_imputed = imputer_median.fit_transform(X)

# 최빈값으로 대체
imputer_mode = SimpleImputer(strategy='most_frequent')
X_imputed = imputer_mode.fit_transform(X)
```

### 3. 범주형 데이터 인코딩
```python
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# 라벨 인코딩
le = LabelEncoder()
y_encoded = le.fit_transform(y_categorical)

# 원-핫 인코딩
ohe = OneHotEncoder(sparse=False)
X_onehot = ohe.fit_transform(X_categorical)
```

## 전처리 자동화

### 1. Pipeline 사용
```python
from sklearn.pipeline import Pipeline

# 전처리 + 모델을 하나의 파이프라인으로
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', KNeighborsClassifier())
])

# 한 번에 훈련
pipeline.fit(X_train, y_train)

# 한 번에 예측 (자동으로 전처리 적용)
y_pred = pipeline.predict(X_test)
```

### 2. ColumnTransformer 사용
```python
from sklearn.compose import ColumnTransformer

# 각 열에 다른 전처리 적용
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['numerical_col1', 'numerical_col2']),
        ('cat', OneHotEncoder(), ['categorical_col1']),
    ]
)

# 전체 파이프라인
full_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', KNeighborsClassifier())
])
```

## 시각화를 통한 전처리 효과 확인

### 1. 스케일링 전후 분포 비교
```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 스케일링 전
axes[0].scatter(X_train[:, 0], X_train[:, 1])
axes[0].set_title('스케일링 전')
axes[0].set_xlabel('Feature 1')
axes[0].set_ylabel('Feature 2')

# 스케일링 후
axes[1].scatter(X_train_scaled[:, 0], X_train_scaled[:, 1])
axes[1].set_title('스케일링 후')
axes[1].set_xlabel('Feature 1 (scaled)')
axes[1].set_ylabel('Feature 2 (scaled)')

plt.tight_layout()
plt.show()
```

### 2. 결정 경계 시각화
```python
def plot_decision_boundary(model, X, y, scaler=None):
    if scaler:
        X = scaler.transform(X)
    
    # 격자 생성
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # 예측
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 시각화
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y)
    plt.show()
```

## 전처리 체크리스트

### 1. 데이터 탐색
- [ ] 데이터 타입 확인 (`df.dtypes`)
- [ ] 결측값 확인 (`df.isnull().sum()`)
- [ ] 기술 통계 확인 (`df.describe()`)
- [ ] 분포 시각화 (`histogram`, `boxplot`)

### 2. 데이터 정제
- [ ] 결측값 처리
- [ ] 이상치 탐지 및 처리
- [ ] 중복값 제거
- [ ] 데이터 타입 변환

### 3. 피처 변환
- [ ] 스케일링/정규화
- [ ] 범주형 데이터 인코딩
- [ ] 파생 피처 생성
- [ ] 차원 축소 (필요시)

### 4. 검증
- [ ] 분할 순서 확인 (분할 → 전처리)
- [ ] 데이터 누수 방지
- [ ] 전처리 전후 성능 비교

## 전처리 함수 템플릿

```python
def preprocess_data(X_train, X_test, method='standard'):
    """
    데이터 전처리 함수
    
    Parameters:
    -----------
    X_train : array-like
        훈련 데이터
    X_test : array-like
        테스트 데이터
    method : str
        전처리 방법 ('standard', 'minmax', 'robust')
    
    Returns:
    --------
    X_train_scaled : array
        전처리된 훈련 데이터
    X_test_scaled : array
        전처리된 테스트 데이터
    scaler : object
        전처리 객체
    """
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError("Unknown scaling method")
    
    # 훈련 데이터로 스케일러 학습
    scaler.fit(X_train)
    
    # 변환 적용
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler

# 사용 예시
X_train_scaled, X_test_scaled, scaler = preprocess_data(
    X_train, X_test, method='standard'
)
```

## 정리

데이터 전처리는:
- **모델 성능**에 결정적인 영향을 미치는 핵심 단계
- **거리 기반 알고리즘**에서 특히 중요
- **올바른 순서**(분할 → 전처리)가 데이터 누수 방지에 필수
- **도메인 지식**과 **시각화**를 통한 검증이 중요

효과적인 전처리를 통해 모델의 성능을 크게 향상시킬 수 있으며, 이는 성공적인 기계학습 프로젝트의 기반이 됩니다.