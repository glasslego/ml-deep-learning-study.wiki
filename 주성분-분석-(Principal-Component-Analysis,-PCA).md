## 개요
주성분 분석(PCA)은 데이터의 차원을 줄이는 대표적인 차원 축소 기법입니다. 원본 데이터의 분산을 가장 잘 보존하는 새로운 축(주성분)을 찾아 데이터를 변환합니다.

## 차원 축소의 필요성

### 차원의 저주 (Curse of Dimensionality)
- 특성이 늘어날수록 필요한 데이터 양이 기하급수적 증가
- 고차원에서는 모든 샘플이 비슷한 거리를 가짐
- 계산 복잡도 증가

### 차원 축소의 장점
- **저장 공간 절약**: 데이터 크기 감소
- **계산 시간 단축**: 알고리즘 실행 속도 향상
- **시각화 가능**: 2D/3D로 변환하여 시각화
- **노이즈 제거**: 중요하지 않은 특성 제거

## PCA의 작동 원리

### 주성분 (Principal Component)
1. **첫 번째 주성분**: 데이터 분산이 가장 큰 방향
2. **두 번째 주성분**: 첫 번째와 수직이면서 분산이 큰 방향
3. **n번째 주성분**: 이전 주성분들과 모두 수직인 방향

### 수학적 원리
- 공분산 행렬의 고유벡터(eigenvector)가 주성분
- 고유값(eigenvalue)이 해당 방향의 분산
- 고유값이 큰 순서대로 주성분 정렬

## 사이킷런에서의 PCA

### PCA 클래스 사용
```python
from sklearn.decomposition import PCA

pca = PCA(n_components=50)
pca.fit(fruits_2d)
```

### 주요 매개변수
- **n_components**: 주성분 개수
  - 정수: 주성분 개수 직접 지정
  - 실수: 유지할 분산 비율 (0.0~1.0)
  - None: 모든 주성분 유지

### 변환과 역변환
```python
# 차원 축소
fruits_pca = pca.transform(fruits_2d)

# 원본 차원으로 복원
fruits_inverse = pca.inverse_transform(fruits_pca)
```

## 주성분의 해석

### Components 속성
```python
print(pca.components_.shape)  # (n_components, n_features)
```
- 각 주성분이 원본 특성의 선형 결합
- 시각화하면 각 주성분이 포착하는 패턴 확인 가능

### 설명된 분산 (Explained Variance)
```python
print(pca.explained_variance_ratio_)
```
- 각 주성분이 설명하는 분산의 비율
- 누적 합으로 전체 설명 분산 계산

## 적절한 차원 수 선택

### 설명된 분산 비율 기준
```python
# 전체 분산의 95% 유지
pca = PCA(n_components=0.95)
```

### 엘보우 방법
- 주성분 개수에 따른 설명된 분산 그래프
- 기울기가 급격히 완만해지는 지점 선택

### 도메인 지식 활용
- 문제에 따라 적절한 차원 수 결정
- 시각화 목적이면 2~3차원

## 원본 데이터 재구성

### 정보 손실
- 차원 축소 시 일부 정보 손실 불가피
- 중요하지 않은 정보(노이즈) 제거 효과

### 재구성 품질 평가
```python
# 재구성 오차 계산
reconstruction_error = np.mean((fruits_2d - fruits_inverse)**2)
```

## 다른 알고리즘과의 결합

### 전처리로 활용
```python
# 로지스틱 회귀와 결합
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression()
scores = cross_validate(lr, fruits_pca, target)
```

### 성능 향상 효과
- **속도 향상**: 특성 수 감소로 학습 시간 단축
- **메모리 절약**: 저장 공간 요구량 감소
- **일반화 성능**: 노이즈 제거로 과적합 방지

### 군집화와 결합
```python
# K-평균과 PCA 결합
km = KMeans(n_clusters=3, random_state=42)
km.fit(fruits_pca)
```

## PCA의 장단점

### 장점
- 차원 축소 효과가 확실함
- 계산이 빠르고 안정적
- 노이즈 제거 효과
- 다른 알고리즘과 쉽게 결합

### 단점
- 주성분의 해석이 어려움
- 선형 변환만 가능
- 모든 원본 특성이 필요
- 이상치에 민감

## 다른 차원 축소 기법

### 선형 기법
- **LDA (Linear Discriminant Analysis)**: 지도 학습 기반
- **ICA (Independent Component Analysis)**: 독립 성분 분석

### 비선형 기법
- **t-SNE**: 시각화에 특화
- **UMAP**: t-SNE의 개선된 버전
- **오토인코더**: 신경망 기반

## 실제 적용 팁

### 데이터 전처리
```python
# PCA 전 표준화 권장
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)
pca = PCA(n_components=10)
data_pca = pca.fit_transform(data_scaled)
```

### 시각화 활용
```python
# 2D 시각화
pca_2d = PCA(n_components=2)
data_2d = pca_2d.fit_transform(data)
plt.scatter(data_2d[:, 0], data_2d[:, 1], c=labels)
```

### 성능 모니터링
- 원본 성능과 PCA 적용 후 성능 비교
- 차원 수에 따른 성능 변화 추적
- 계산 시간과 성능의 트레이드오프 고려