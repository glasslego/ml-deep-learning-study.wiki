## 개요
- 확률적 경사 하강법(SGD)은 대용량 데이터를 효율적으로 처리할 수 있는 최적화 알고리즘
- 전체 데이터 대신 일부 샘플을 사용하여 모델을 점진적으로 학습하는 방법으로, 온라인 학습과 대용량 데이터 처리에 특히 유용

## 경사 하강법의 종류

### 1. 배치 경사 하강법 (Batch Gradient Descent)
**전체 데이터를 사용하여 그래디언트 계산**

```python
# 의사코드
for epoch in range(max_epochs):
    gradient = compute_gradient(all_training_data)
    weights = weights - learning_rate * gradient
```

**장점**:
- 정확한 그래디언트 계산
- 안정적인 수렴

**단점**:
- 대용량 데이터에서 메모리 부족
- 느린 학습 속도
- 지역 최소값에 빠지기 쉬움

### 2. 확률적 경사 하강법 (Stochastic Gradient Descent)
**한 번에 하나의 샘플만 사용하여 그래디언트 계산**

```python
# 의사코드
for epoch in range(max_epochs):
    for sample in training_data:
        gradient = compute_gradient(single_sample)
        weights = weights - learning_rate * gradient
```

**장점**:
- 메모리 효율적
- 빠른 학습 (즉시 업데이트)
- 지역 최소값 탈출 가능 (노이즈 효과)
- 온라인 학습 가능

**단점**:
- 불안정한 수렴 (진동)
- 부정확한 그래디언트

### 3. 미니배치 경사 하강법 (Mini-batch Gradient Descent)
**일정 개수의 샘플(배치)을 사용하여 그래디언트 계산**

```python
# 의사코드
for epoch in range(max_epochs):
    for batch in create_batches(training_data, batch_size):
        gradient = compute_gradient(batch)
        weights = weights - learning_rate * gradient
```

**장점**:
- 배치와 SGD의 장점 결합
- 안정적이면서도 효율적
- GPU 병렬 처리에 적합

## SGDClassifier 사용법

### 1. 기본 사용법
```python
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

# 데이터 준비
ss = StandardScaler()
train_scaled = ss.fit_transform(train_input)
test_scaled = ss.transform(test_input)

# SGD 분류기
sgd = SGDClassifier(loss='log_loss', max_iter=10, random_state=42)
sgd.fit(train_scaled, train_target)

print(f"훈련 정확도: {sgd.score(train_scaled, train_target):.4f}")
print(f"테스트 정확도: {sgd.score(test_scaled, test_target):.4f}")
```

### 2. 주요 매개변수

**loss**: 손실 함수 선택
- `'hinge'`: SVM (서포트 벡터 머신)
- `'log_loss'`: 로지스틱 회귀 (추천)
- `'squared_hinge'`: 제곱 힌지 손실
- `'perceptron'`: 퍼셉트론

**max_iter**: 최대 반복 횟수
- 에포크(epoch) 수를 의미
- 1 에포크 = 전체 훈련 세트를 한 번 훑는 것

**tol**: 조기 종료 허용 오차
- 손실 개선이 이 값보다 작으면 조기 종료
- None으로 설정하면 조기 종료 비활성화

## 점진적 학습 (Incremental Learning)

### 1. partial_fit 메서드
기존 모델에 새로운 데이터를 추가 학습:

```python
# 초기 학습
sgd = SGDClassifier(loss='log_loss', random_state=42)
sgd.fit(train_scaled, train_target)

# 추가 학습 (1 에포크)
sgd.partial_fit(train_scaled, train_target)

print(f"추가 학습 후 성능: {sgd.score(test_scaled, test_target):.4f}")
```

### 2. 온라인 학습 시뮬레이션
```python
import numpy as np

# 클래스 미리 지정 (다중 분류를 위해 필요)
classes = np.unique(train_target)

sgd = SGDClassifier(loss='log_loss', random_state=42)
train_scores = []
test_scores = []

# 300 에포크 동안 점진적 학습
for epoch in range(300):
    sgd.partial_fit(train_scaled, train_target, classes=classes)
    
    # 매 에포크마다 성능 기록
    train_scores.append(sgd.score(train_scaled, train_target))
    test_scores.append(sgd.score(test_scaled, test_target))

# 학습 곡선 시각화
import matplotlib.pyplot as plt

plt.plot(train_scores, label='Train')
plt.plot(test_scores, label='Test')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('SGD Learning Curve')
plt.legend()
plt.show()
```

## 에포크와 과적합/과소적합

### 1. 에포크의 의미
**1 에포크 = 전체 훈련 데이터를 한 번 모두 사용한 학습**

```python
# 데이터가 1000개, 배치 크기가 100이라면
# 1 에포크 = 10번의 배치 업데이트
```

### 2. 에포크 수에 따른 학습 패턴

**초기 단계** (적은 에포크):
- 훈련/검증 성능 모두 낮음
- **과소적합** 상태
- 더 많은 학습 필요

**최적 단계** (적절한 에포크):
- 훈련/검증 성능 모두 높음
- 일반화 성능 최고
- **조기 종료** 지점

**후기 단계** (많은 에포크):
- 훈련 성능은 높지만 검증 성능 하락
- **과적합** 상태
- 학습 중단 필요

### 3. 최적 에포크 찾기
```python
from sklearn.model_selection import validation_curve

# 에포크 수에 따른 성능 변화
param_range = [10, 50, 100, 200, 500, 1000]
train_scores, test_scores = validation_curve(
    SGDClassifier(loss='log_loss', random_state=42),
    train_scaled, train_target,
    param_name='max_iter',
    param_range=param_range,
    cv=5, scoring='accuracy'
)

# 최적 에포크
optimal_epochs = param_range[np.argmax(test_scores.mean(axis=1))]
print(f"최적 에포크: {optimal_epochs}")

# 시각화
plt.plot(param_range, train_scores.mean(axis=1), 'o-', label='Train')
plt.plot(param_range, test_scores.mean(axis=1), 'o-', label='Validation')
plt.fill_between(param_range, 
                 test_scores.mean(axis=1) - test_scores.std(axis=1),
                 test_scores.mean(axis=1) + test_scores.std(axis=1),
                 alpha=0.2)
plt.xlabel('Max Iterations (Epochs)')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Validation Curve for SGD')
plt.show()
```

## 학습률 (Learning Rate) 조정

### 1. 학습률의 영향
```python
# 다양한 학습률 테스트
learning_rates = [0.001, 0.01, 0.1, 1.0, 10.0]
results = {}

for lr in learning_rates:
    sgd = SGDClassifier(loss='log_loss', learning_rate='constant', 
                        eta0=lr, max_iter=100, random_state=42)
    sgd.fit(train_scaled, train_target)
    
    train_score = sgd.score(train_scaled, train_target)
    test_score = sgd.score(test_scaled, test_target)
    
    results[lr] = {'train': train_score, 'test': test_score}
    print(f"Learning Rate {lr}: Train={train_score:.4f}, Test={test_score:.4f}")
```

### 2. 적응적 학습률
```python
# 학습률 스케줄링 옵션
sgd_adaptive = SGDClassifier(
    loss='log_loss',
    learning_rate='adaptive',  # 성능이 개선되지 않으면 학습률 감소
    eta0=0.1,                  # 초기 학습률
    max_iter=1000,
    random_state=42
)
```

**learning_rate 옵션**:
- `'constant'`: 고정 학습률
- `'optimal'`: 자동 최적화 (기본값)
- `'invscaling'`: 시간에 따라 감소
- `'adaptive'`: 성능에 따라 적응적 감소

## 다양한 손실 함수

### 1. 로지스틱 회귀 (log_loss)
```python
# 로지스틱 회귀와 동일한 결과
sgd_log = SGDClassifier(loss='log_loss', max_iter=1000, tol=None, random_state=42)
sgd_log.fit(train_scaled, train_target)

print(f"SGD 로그 손실: {sgd_log.score(test_scaled, test_target):.4f}")

# 비교를 위한 로지스틱 회귀
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=1000)
lr.fit(train_scaled, train_target)

print(f"로지스틱 회귀: {lr.score(test_scaled, test_target):.4f}")
```

### 2. SVM (hinge)
```python
# 서포트 벡터 머신
sgd_svm = SGDClassifier(loss='hinge', max_iter=1000, tol=None, random_state=42)
sgd_svm.fit(train_scaled, train_target)

print(f"SGD SVM: {sgd_svm.score(test_scaled, test_target):.4f}")

# 비교를 위한 LinearSVC
from sklearn.svm import LinearSVC
svc = LinearSVC(max_iter=1000)
svc.fit(train_scaled, train_target)

print(f"LinearSVC: {svc.score(test_scaled, test_target):.4f}")
```

### 3. 손실 함수별 특성

**Hinge Loss** (SVM):
- 마진을 최대화
- 서포트 벡터만 영향
- 아웃라이어에 강함

**Log Loss** (로지스틱 회귀):
- 확률적 출력
- 모든 샘플이 영향
- 확률 해석 가능

**Squared Hinge**:
- Hinge의 제곱 버전
- 더 부드러운 손실 함수

## SGD 회귀 (SGDRegressor)

### 1. 회귀 문제에 SGD 적용
```python
from sklearn.linear_model import SGDRegressor
from sklearn.datasets import make_regression

# 회귀 데이터 생성
X_reg, y_reg = make_regression(n_samples=1000, n_features=5, noise=0.1, random_state=42)

# SGD 회귀
sgd_reg = SGDRegressor(loss='squared_error', max_iter=1000, random_state=42)
sgd_reg.fit(X_reg, y_reg)

print(f"SGD 회귀 R²: {sgd_reg.score(X_reg, y_reg):.4f}")
```

### 2. 회귀용 손실 함수
- `'squared_error'`: 선형 회귀 (기본값)
- `'huber'`: Huber 손실 (이상치에 강함)
- `'epsilon_insensitive'`: SVR 손실
- `'squared_epsilon_insensitive'`: SVR 제곱 손실

## 조기 종료 (Early Stopping)

### 1. 검증 기반 조기 종료
```python
from sklearn.model_selection import train_test_split

# 훈련 세트를 다시 분할 (검증 세트 생성)
X_sub_train, X_val, y_sub_train, y_val = train_test_split(
    train_scaled, train_target, test_size=0.2, random_state=42
)

# 조기 종료 설정
sgd_early = SGDClassifier(
    loss='log_loss',
    max_iter=1000,
    tol=1e-3,                    # 개선 임계값
    n_iter_no_change=10,         # 개선되지 않는 에포크 수
    validation_fraction=0.1,     # 검증 비율
    early_stopping=True,         # 조기 종료 활성화
    random_state=42
)

sgd_early.fit(X_sub_train, y_sub_train)
print(f"조기 종료 에포크: {sgd_early.n_iter_}")
```

### 2. 수동 조기 종료 구현
```python
def manual_early_stopping(X_train, X_val, y_train, y_val, patience=10):
    """수동 조기 종료 구현"""
    sgd = SGDClassifier(loss='log_loss', random_state=42)
    
    best_score = 0
    patience_counter = 0
    epoch = 0
    
    classes = np.unique(y_train)
    
    while patience_counter < patience and epoch < 1000:
        sgd.partial_fit(X_train, y_train, classes=classes)
        val_score = sgd.score(X_val, y_val)
        
        if val_score > best_score:
            best_score = val_score
            patience_counter = 0
        else:
            patience_counter += 1
        
        epoch += 1
        
        if epoch % 50 == 0:
            print(f"Epoch {epoch}: Val Score = {val_score:.4f}")
    
    print(f"최종 에포크: {epoch}, 최고 점수: {best_score:.4f}")
    return sgd

model = manual_early_stopping(X_sub_train, X_val, y_sub_train, y_val)
```

## 실전 응용

### 1. 대용량 데이터 처리
```python
def process_large_dataset_simulation():
    """대용량 데이터 시뮬레이션"""
    from sklearn.datasets import make_classification
    
    # 대용량 데이터 생성 (100만 샘플)
    print("대용량 데이터 생성 중...")
    X_large, y_large = make_classification(
        n_samples=1000000, n_features=20, n_informative=10,
        n_redundant=10, n_classes=2, random_state=42
    )
    
    # 표준화
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_large[:1000])  # 샘플로 스케일러 학습
    
    # SGD로 점진적 학습
    sgd = SGDClassifier(loss='log_loss', random_state=42)
    
    batch_size = 1000
    for i in range(0, len(X_large), batch_size):
        batch_X = X_large[i:i+batch_size]
        batch_y = y_large[i:i+batch_size]
        
        # 배치별 표준화
        batch_X_scaled = scaler.transform(batch_X)
        
        # 점진적 학습
        if i == 0:
            sgd.fit(batch_X_scaled, batch_y)
        else:
            sgd.partial_fit(batch_X_scaled, batch_y)
        
        if i % 10000 == 0:
            print(f"처리된 샘플: {i + batch_size}")
    
    return sgd

# 주의: 메모리 사용량이 클 수 있음
# large_model = process_large_dataset_simulation()
```

### 2. 온라인 학습 파이프라인
```python
class OnlineLearner:
    """온라인 학습 클래스"""
    
    def __init__(self, loss='log_loss'):
        self.scaler = StandardScaler()
        self.model = SGDClassifier(loss=loss, random_state=42)
        self.is_fitted = False
        self.classes = None
    
    def partial_fit(self, X, y):
        """새로운 데이터로 점진적 학습"""
        if not self.is_fitted:
            # 첫 번째 배치: 전체 초기화
            X_scaled = self.scaler.fit_transform(X)
            self.classes = np.unique(y)
            self.model.fit(X_scaled, y)
            self.is_fitted = True
        else:
            # 이후 배치: 점진적 업데이트
            X_scaled = self.scaler.transform(X)
            self.model.partial_fit(X_scaled, y, classes=self.classes)
    
    def predict(self, X):
        """예측"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def score(self, X, y):
        """정확도 계산"""
        X_scaled = self.scaler.transform(X)
        return self.model.score(X_scaled, y)

# 사용 예시
online_learner = OnlineLearner()

# 첫 번째 배치
online_learner.partial_fit(train_input[:100], train_target[:100])
print(f"첫 배치 후 성능: {online_learner.score(test_input, test_target):.4f}")

# 두 번째 배치
online_learner.partial_fit(train_input[100:200], train_target[100:200])
print(f"둘째 배치 후 성능: {online_learner.score(test_input, test_target):.4f}")
```

## 하이퍼파라미터 튜닝

### 1. 그리드 서치
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'loss': ['log_loss', 'hinge'],
    'alpha': [0.0001, 0.001, 0.01, 0.1],
    'max_iter': [100, 500, 1000],
    'learning_rate': ['constant', 'optimal', 'adaptive']
}

sgd_grid = GridSearchCV(
    SGDClassifier(random_state=42),
    param_grid, cv=5, scoring='accuracy'
)

sgd_grid.fit(train_scaled, train_target)

print(f"최적 매개변수: {sgd_grid.best_params_}")
print(f"최고 점수: {sgd_grid.best_score_:.4f}")
```

### 2. 랜덤 서치
```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint

param_distributions = {
    'alpha': uniform(0.0001, 0.01),
    'max_iter': randint(100, 2000),
    'eta0': uniform(0.01, 1.0)
}

sgd_random = RandomizedSearchCV(
    SGDClassifier(loss='log_loss', random_state=42),
    param_distributions, n_iter=50, cv=5, scoring='accuracy', random_state=42
)

sgd_random.fit(train_scaled, train_target)
print(f"랜덤 서치 최적 점수: {sgd_random.best_score_:.4f}")
```

## 정리

확률적 경사 하강법은:

### 장점
- **메모리 효율성**: 대용량 데이터 처리 가능
- **온라인 학습**: 실시간으로 새로운 데이터 학습
- **빠른 수렴**: 즉시 업데이트로 빠른 학습
- **지역 최소값 탈출**: 노이즈로 인한 탈출 효과
- **확장성**: 데이터 크기에 관계없이 사용 가능

### 단점
- **불안정한 수렴**: 진동하면서 수렴
- **하이퍼파라미터 민감**: 학습률 등 조정 필요
- **스케일링 필수**: 피처 스케일링 중요
- **조기 종료 필요**: 과적합 방지 위한 주의

### 사용 권장 상황
- **대용량 데이터**: 메모리에 올릴 수 없는 데이터
- **온라인 학습**: 지속적으로 들어오는 새 데이터
- **실시간 시스템**: 빠른 학습과 예측이 필요한 경우
- **프로토타이핑**: 빠른 실험과 검증이 필요할 때

SGD는 현대 기계학습에서 핵심적인 역할을 하는 최적화 알고리즘으로, 딥러닝을 비롯한 많은 분야에서 활용됩니다.