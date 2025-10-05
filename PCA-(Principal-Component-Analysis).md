## 🎯 PCA란?

**주성분 분석(PCA)**은 고차원 데이터를 저차원으로 축소하는 차원 축소(Dimensionality Reduction) 기법

### 쉽게 말하면
- 100개의 특성을 가진 데이터 → 2~3개의 핵심 특성으로 압축
- 중요한 정보는 최대한 보존하면서 차원을 줄임
- 데이터 시각화, 노이즈 제거, 계산 속도 향상에 활용

---

## 🤔 왜 PCA가 필요할까?

### 문제 상황
1. **차원의 저주**: 특성이 너무 많으면 모델 성능 저하
2. **시각화 어려움**: 4차원 이상은 그래프로 그리기 불가능
3. **계산 비용**: 특성이 많을수록 학습 시간 증가
4. **다중공선성**: 서로 상관관계 높은 특성들이 많음

### PCA의 해결책
- 100차원 데이터 → 2차원으로 축소하여 시각화
- 상관관계 높은 특성들을 하나로 합침
- 노이즈 제거로 모델 성능 향상

---

## 📊 PCA의 핵심 아이디어

### 1. 분산이 최대인 방향 찾기

데이터가 가장 많이 퍼져있는 방향 = 가장 중요한 정보

```
원본 데이터: 2D
┌─────────────────┐
│    ●  ●         │
│  ●      ●       │  → PCA는 이 방향을 찾음! ↗
│●          ●     │
│  ●      ●       │
│    ●  ●         │
└─────────────────┘
```

### 2. 주성분(Principal Component)

- **제1주성분 (PC1)**: 분산이 가장 큰 방향
- **제2주성분 (PC2)**: PC1과 직교하면서 그 다음으로 분산이 큰 방향
- **제3주성분 (PC3)**: PC1, PC2와 직교하면서 그 다음으로 분산이 큰 방향
- ...

---

## 🔢 PCA 작동 원리

### 단계별 과정

1. **데이터 표준화**
   - 각 특성의 평균을 0, 분산을 1로 조정
   - 특성들의 스케일이 다르면 영향을 받기 때문

2. **공분산 행렬 계산**
   - 특성들 간의 상관관계를 계산

3. **고유값과 고유벡터 계산**
   - 고유벡터 = 주성분의 방향
   - 고유값 = 그 방향의 분산 (중요도)

4. **주성분 선택**
   - 고유값이 큰 순서대로 주성분 선택
   - 예: 상위 2개만 선택 → 2차원으로 축소

5. **데이터 변환**
   - 원본 데이터를 새로운 주성분 축으로 투영

---

## 💻 Python 코드 예시

### 1. 기본 PCA 구현

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'  # Mac
plt.rcParams['axes.unicode_minus'] = False

# ========== 데이터 로드 ==========
# Iris 데이터셋: 4개 특성 (꽃받침 길이/너비, 꽃잎 길이/너비)
iris = load_iris()
X = iris.data  # (150, 4) - 150개 샘플, 4개 특성
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

print("원본 데이터 형태:", X.shape)
print("특성 이름:", feature_names)
print("\n첫 5개 샘플:")
print(X[:5])

# ========== 1. 데이터 표준화 ==========
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n표준화 후 평균:", X_scaled.mean(axis=0))
print("표준화 후 표준편차:", X_scaled.std(axis=0))

# ========== 2. PCA 적용 (4D → 2D) ==========
pca = PCA(n_components=2)  # 2개 주성분으로 축소
X_pca = pca.fit_transform(X_scaled)

print("\n" + "="*50)
print("PCA 결과")
print("="*50)
print("변환 후 데이터 형태:", X_pca.shape)
print("\n각 주성분의 설명 분산 비율:")
for i, var in enumerate(pca.explained_variance_ratio_):
    print(f"  PC{i+1}: {var:.4f} ({var*100:.2f}%)")

print(f"\n누적 설명 분산: {pca.explained_variance_ratio_.sum():.4f} ({pca.explained_variance_ratio_.sum()*100:.2f}%)")

# ========== 3. 시각화 ==========
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 원본 데이터 (2개 특성만 선택)
ax1 = axes[0]
colors = ['red', 'green', 'blue']
for i, color in enumerate(colors):
    mask = y == i
    ax1.scatter(X[mask, 0], X[mask, 1], 
               c=color, label=target_names[i], 
               alpha=0.6, s=50)
ax1.set_xlabel(feature_names[0], fontsize=11)
ax1.set_ylabel(feature_names[1], fontsize=11)
ax1.set_title('원본 데이터 (2개 특성만 시각화)', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# PCA 변환 데이터
ax2 = axes[1]
for i, color in enumerate(colors):
    mask = y == i
    ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], 
               c=color, label=target_names[i], 
               alpha=0.6, s=50)
ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=11)
ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=11)
ax2.set_title('PCA 변환 데이터 (4D → 2D)', fontsize=13, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ========== 4. 주성분 해석 ==========
print("\n" + "="*50)
print("주성분 구성 요소 (Component Loadings)")
print("="*50)
print("각 주성분이 원본 특성들을 얼마나 사용하는지:\n")

components_df = np.abs(pca.components_)
for i in range(2):
    print(f"PC{i+1}:")
    for j, feature in enumerate(feature_names):
        print(f"  {feature}: {pca.components_[i, j]:+.3f}")
    print()
```

---

### 2. 설명 분산 비율로 최적 주성분 개수 찾기

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# 모든 주성분 계산
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_scaled)

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 개별 설명 분산
ax1 = axes[0]
ax1.bar(range(1, len(pca_full.explained_variance_ratio_) + 1),
        pca_full.explained_variance_ratio_,
        color='#667eea', alpha=0.8)
ax1.set_xlabel('주성분', fontsize=12)
ax1.set_ylabel('설명 분산 비율', fontsize=12)
ax1.set_title('각 주성분의 설명 분산', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3, axis='y')

# 누적 설명 분산
ax2 = axes[1]
cumsum = np.cumsum(pca_full.explained_variance_ratio_)
ax2.plot(range(1, len(cumsum) + 1), cumsum, 
         'o-', linewidth=2, markersize=8, color='#667eea')
ax2.axhline(y=0.95, color='red', linestyle='--', 
            alpha=0.7, label='95% 분산')
ax2.set_xlabel('주성분 개수', fontsize=12)
ax2.set_ylabel('누적 설명 분산 비율', fontsize=12)
ax2.set_title('누적 설명 분산', fontsize=13, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("누적 설명 분산:")
for i, var in enumerate(cumsum):
    print(f"  PC1~PC{i+1}: {var:.4f} ({var*100:.2f}%)")
```

---

### 3. 직접 PCA 구현 (수학 이해용)

```python
import numpy as np

class MyPCA:
    """PCA를 직접 구현한 클래스"""
    
    def __init__(self, n_components):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ratio_ = None
    
    def fit(self, X):
        # 1. 평균 중심화
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # 2. 공분산 행렬 계산
        n_samples = X.shape[0]
        cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)
        
        # 3. 고유값, 고유벡터 계산
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        
        # 4. 고유값 기준 내림차순 정렬
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # 5. 상위 n_components개 선택
        self.components_ = eigenvectors[:, :self.n_components].T
        
        # 6. 설명 분산 비율 계산
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = eigenvalues[:self.n_components] / total_variance
        
        return self
    
    def transform(self, X):
        # 평균 중심화 후 주성분으로 투영
        X_centered = X - self.mean_
        return X_centered @ self.components_.T
    
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

# 사용 예시
my_pca = MyPCA(n_components=2)
X_my_pca = my_pca.fit_transform(X_scaled)

print("직접 구현한 PCA 결과:")
print("변환 후 형태:", X_my_pca.shape)
print("설명 분산 비율:", my_pca.explained_variance_ratio_)

# sklearn과 비교 (부호는 다를 수 있음, 절댓값은 같아야 함)
print("\nsklearn PCA와 비교:")
print("차이:", np.abs(np.abs(X_my_pca) - np.abs(X_pca)).max())
```

---

### 4. 실전 예제: 이미지 압축

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.decomposition import PCA

# 한글 폰트 설정
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# 얼굴 이미지 데이터 로드 (64x64 픽셀 = 4096 차원)
faces = fetch_olivetti_faces()
X_faces = faces.data  # (400, 4096)

print("원본 이미지 형태:", X_faces.shape)
print("픽셀 개수:", X_faces.shape[1])

# 다양한 주성분 개수로 PCA 적용
n_components_list = [10, 50, 100, 200]

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

# 원본 이미지
axes[0, 0].imshow(X_faces[0].reshape(64, 64), cmap='gray')
axes[0, 0].set_title('원본\n(4096 차원)', fontsize=10)
axes[0, 0].axis('off')

axes[1, 0].imshow(X_faces[1].reshape(64, 64), cmap='gray')
axes[1, 0].set_title('원본\n(4096 차원)', fontsize=10)
axes[1, 0].axis('off')

# 다양한 주성분 개수로 복원
for idx, n_comp in enumerate(n_components_list, 1):
    pca = PCA(n_components=n_comp)
    X_compressed = pca.fit_transform(X_faces)
    X_reconstructed = pca.inverse_transform(X_compressed)
    
    compression_ratio = (1 - n_comp / X_faces.shape[1]) * 100
    
    # 첫 번째 이미지
    axes[0, idx].imshow(X_reconstructed[0].reshape(64, 64), cmap='gray')
    axes[0, idx].set_title(f'{n_comp}개 주성분\n({compression_ratio:.1f}% 압축)', fontsize=10)
    axes[0, idx].axis('off')
    
    # 두 번째 이미지
    axes[1, idx].imshow(X_reconstructed[1].reshape(64, 64), cmap='gray')
    axes[1, idx].set_title(f'{n_comp}개 주성분\n({compression_ratio:.1f}% 압축)', fontsize=10)
    axes[1, idx].axis('off')

plt.tight_layout()
plt.show()

# 압축률과 품질
print("\n압축 결과:")
for n_comp in n_components_list:
    pca = PCA(n_components=n_comp)
    pca.fit(X_faces)
    variance_retained = pca.explained_variance_ratio_.sum()
    compression_ratio = (1 - n_comp / X_faces.shape[1]) * 100
    print(f"{n_comp}개 주성분: {compression_ratio:.1f}% 압축, {variance_retained*100:.1f}% 정보 보존")
```

---

### 5. PCA 활용: 차원 축소 후 머신러닝

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import time

# 손글씨 숫자 데이터 (64 차원)
digits = load_digits()
X = digits.data  # (1797, 64)
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("원본 데이터 형태:", X.shape)
print()

# 다양한 주성분 개수로 실험
results = []

for n_comp in [5, 10, 20, 30, 40, 64]:
    if n_comp < 64:
        # PCA 적용
        pca = PCA(n_components=n_comp)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)
        variance = pca.explained_variance_ratio_.sum()
    else:
        # PCA 없이 원본 사용
        X_train_pca = X_train
        X_test_pca = X_test
        variance = 1.0
    
    # 모델 학습 및 평가
    start_time = time.time()
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_pca, y_train)
    train_time = time.time() - start_time
    
    y_pred = clf.predict(X_test_pca)
    accuracy = accuracy_score(y_test, y_pred)
    
    results.append({
        'n_components': n_comp,
        'variance': variance,
        'accuracy': accuracy,
        'train_time': train_time
    })
    
    print(f"주성분 {n_comp:2d}개: "
          f"정확도 {accuracy:.4f}, "
          f"분산 {variance*100:5.1f}%, "
          f"학습시간 {train_time:.3f}초")

# 결과 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

n_comps = [r['n_components'] for r in results]
accuracies = [r['accuracy'] for r in results]
times = [r['train_time'] for r in results]

ax1 = axes[0]
ax1.plot(n_comps, accuracies, 'o-', linewidth=2, markersize=8, color='#667eea')
ax1.set_xlabel('주성분 개수', fontsize=12)
ax1.set_ylabel('정확도', fontsize=12)
ax1.set_title('주성분 개수 vs 정확도', fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.plot(n_comps, times, 'o-', linewidth=2, markersize=8, color='#e74c3c')
ax2.set_xlabel('주성분 개수', fontsize=12)
ax2.set_ylabel('학습 시간 (초)', fontsize=12)
ax2.set_title('주성분 개수 vs 학습 시간', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```

---

## 📌 PCA 핵심 정리

### 장점
✅ 차원 축소로 계산 비용 감소  
✅ 시각화 가능 (2D, 3D로 축소)  
✅ 노이즈 제거  
✅ 다중공선성 제거  
✅ 과적합 방지  

### 단점
❌ 해석 어려움 (주성분의 의미가 명확하지 않음)  
❌ 선형 관계만 고려 (비선형 패턴 놓침)  
❌ 이상치에 민감  
❌ 정보 손실 발생  

---

## 🎓 실무 가이드

### 1. 언제 PCA를 사용할까?

**사용하면 좋은 경우:**
- 특성이 매우 많을 때 (수백~수천 개)
- 특성들 간 상관관계가 높을 때
- 데이터 시각화가 필요할 때
- 계산 속도를 높이고 싶을 때

**사용하지 않는 게 좋은 경우:**
- 특성이 이미 적을 때 (10개 미만)
- 특성의 해석이 중요할 때
- 비선형 관계가 중요할 때

### 2. 주성분 개수 선택 기준

```python
# 방법 1: 분산 기준 (보통 95% 사용)
pca = PCA(n_components=0.95)  # 95% 분산 보존

# 방법 2: 고정 개수
pca = PCA(n_components=2)  # 시각화용

# 방법 3: Scree Plot 보고 결정
# 고유값이 급격히 감소하는 지점 (Elbow)
```

### 3. 전처리 필수!

```python
from sklearn.preprocessing import StandardScaler

# PCA 전에 반드시 표준화!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
```

---

## 🚀 고급 변형

### t-SNE (비선형 차원 축소)
```python
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)
# 시각화에 특화, 학습 데이터에만 적용 가능
```

### Kernel PCA (비선형 PCA)
```python
from sklearn.decomposition import KernelPCA

kpca = KernelPCA(n_components=2, kernel='rbf')
X_kpca = kpca.fit_transform(X_scaled)
# 비선형 패턴 포착 가능
```

---

## 💡 실전 팁

1. **항상 표준화 먼저**: `StandardScaler()` 사용
2. **95% 분산 유지**: 일반적인 기준
3. **시각화는 2~3차원**: 사람이 이해 가능
4. **학습/테스트 분리 후 PCA**: 데이터 누수 방지
5. **원본 특성 중요시**: PCA 사용 신중히 결정
