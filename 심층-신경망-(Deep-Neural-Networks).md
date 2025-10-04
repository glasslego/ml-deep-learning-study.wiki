## 개요
심층 신경망은 여러 개의 은닉층을 가진 인공 신경망입니다. 단일 층보다 복잡한 패턴을 학습할 수 있으며, 딥러닝의 핵심이 되는 구조입니다.

## 다층 신경망 구성

### 2층 신경망 만들기
```python
dense1 = keras.layers.Dense(100, activation='sigmoid', input_shape=(784,))
dense2 = keras.layers.Dense(10, activation='softmax')

model = keras.Sequential([dense1, dense2])
```

### 층 구조 이해
- **입력층**: 원본 데이터를 받는 층
- **은닉층**: 중간 처리를 담당하는 층
- **출력층**: 최종 예측을 출력하는 층

### 매개변수 계산
```python
model.summary()
```
- Dense(100): (784 + 1) × 100 = 78,500개
- Dense(10): (100 + 1) × 10 = 1,010개
- 총 79,510개 매개변수

## 다양한 모델 구성 방법

### 방법 1: 리스트로 층 전달
```python
model = keras.Sequential([
    keras.layers.Dense(100, activation='sigmoid', input_shape=(784,), name='hidden'),
    keras.layers.Dense(10, activation='softmax', name='output')
], name='패션 MNIST 모델')
```

### 방법 2: add() 메서드 사용
```python
model = keras.Sequential()
model.add(keras.layers.Dense(100, activation='sigmoid', input_shape=(784,)))
model.add(keras.layers.Dense(10, activation='softmax'))
```

### 방법 3: Flatten 층 활용
```python
model = keras.Sequential()
model.add(keras.layers.Flatten(input_shape=(28, 28)))
model.add(keras.layers.Dense(100, activation='relu'))
model.add(keras.layers.Dense(10, activation='softmax'))
```

## 활성화 함수

### 시그모이드 (Sigmoid)
- 출력 범위: 0~1
- 그래디언트 소실 문제
- 이진 분류 출력층에 사용

### ReLU (Rectified Linear Unit)
```python
# ReLU 함수: max(0, x)
model.add(keras.layers.Dense(100, activation='relu'))
```

#### ReLU의 장점
- **그래디언트 소실 문제 완화**
- **계산이 빠름**
- **희소성**: 음수 입력을 0으로 만듦
- **실제 뉴런과 유사**

#### ReLU의 단점
- **죽은 ReLU 문제**: 뉴런이 항상 0 출력
- **출력이 무제한 증가 가능**

### 기타 활성화 함수
- **Leaky ReLU**: 음수에서도 작은 기울기
- **ELU**: 지수 선형 유닛
- **Swish**: x × sigmoid(x)

## Flatten 층

### 목적
- 다차원 입력을 1차원으로 변환
- 합성곱 층에서 밀집층으로 전환 시 사용

### 사용법
```python
model.add(keras.layers.Flatten(input_shape=(28, 28)))
# (28, 28) → (784,)
```

### 매개변수
- Flatten 층은 학습 가능한 매개변수 없음
- 단순히 차원 변환만 수행

## 옵티마이저 (Optimizer)

### 확률적 경사 하강법 (SGD)
```python
model.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```

### SGD 옵션
```python
sgd = keras.optimizers.SGD(learning_rate=0.1, momentum=0.9, nesterov=True)
model.compile(optimizer=sgd, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```

### 적응적 학습률 알고리즘

#### Adagrad
```python
adagrad = keras.optimizers.Adagrad()
```
- 매개변수별로 학습률 조정
- 자주 업데이트되는 매개변수의 학습률 감소

#### RMSprop
```python
rmsprop = keras.optimizers.RMSprop()
```
- Adagrad의 개선 버전
- 이동 평균으로 학습률 조정

#### Adam
```python
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```
- **가장 인기 있는 옵티마이저**
- 모멘텀과 RMSprop의 장점 결합
- 대부분의 상황에서 좋은 성능

## 모델 훈련과 평가

### 훈련
```python
model.fit(train_scaled, train_target, epochs=5)
```

### 성능 비교
- **단일 층**: 약 84.6% 정확도
- **2층 신경망 (시그모이드)**: 약 87% 정확도
- **2층 신경망 (ReLU + Adam)**: 약 87.3% 정확도

### 성능 향상 요인
- **은닉층 추가**: 더 복잡한 패턴 학습
- **ReLU 활성화**: 그래디언트 소실 문제 완화
- **Adam 옵티마이저**: 효율적인 학습

## 깊은 신경망의 장점

### 표현 능력
- 더 복잡한 함수 근사 가능
- 계층적 특성 학습
- 추상화 수준별 특성 추출

### 특성 학습
- 저수준 특성에서 고수준 특성으로
- 자동 특성 엔지니어링
- 도메인 지식 없이도 좋은 특성 발견

## 깊은 신경망의 문제점

### 그래디언트 소실
- 층이 깊어질수록 그래디언트 소실
- ReLU와 적절한 초기화로 완화

### 과적합
- 매개변수 수 증가로 과적합 위험
- 정규화 기법 필요

### 학습 시간
- 계산량 증가
- GPU 사용 권장

## 실전 팁

### 모델 구조 설계
1. **작은 모델부터 시작**
2. **점진적으로 복잡도 증가**
3. **검증 성능 모니터링**

### 하이퍼파라미터 선택
- **은닉층 크기**: 입력층과 출력층 사이
- **학습률**: Adam의 기본값(0.001)부터 시작
- **배치 크기**: 32, 64, 128 등

### 성능 개선 전략
```python
# 모델 구조 예시
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

## 활성화 함수 선택 가이드

### 은닉층
- **ReLU**: 기본 선택
- **Leaky ReLU**: 죽은 ReLU 문제 해결
- **ELU**: 음수에서 부드러운 곡선

### 출력층
- **Softmax**: 다중 클래스 분류
- **Sigmoid**: 이진 분류
- **Linear**: 회귀 문제

## 다음 단계

### 정규화 기법
- 드롭아웃
- 배치 정규화
- 조기 종료

### 고급 아키텍처
- 잔차 연결 (ResNet)
- 주의 메커니즘
- 트랜스포머

### 특화된 신경망
- CNN: 이미지 처리
- RNN/LSTM: 시계열 데이터
- GAN: 생성 모델