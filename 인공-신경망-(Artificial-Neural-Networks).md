## 개요
인공 신경망은 생물학적 뉴런의 작동 방식을 모방한 머신러닝 알고리즘입니다. 딥러닝의 기초가 되는 모델로, 복잡한 패턴을 학습할 수 있는 강력한 도구입니다.

## 패션 MNIST 데이터셋

### 데이터셋 특성
- **훈련 세트**: 60,000개 이미지 (28×28 픽셀)
- **테스트 세트**: 10,000개 이미지
- **클래스**: 10개 패션 아이템
  - 0: T-shirt/top, 1: Trouser, 2: Pullover, 3: Dress, 4: Coat
  - 5: Sandal, 6: Shirt, 7: Sneaker, 8: Bag, 9: Ankle boot

### 데이터 전처리
```python
# 픽셀값 정규화 (0~1 범위)
train_scaled = train_input / 255.0

# 2차원 배열로 변환
train_scaled = train_scaled.reshape(-1, 28*28)
```

## 로지스틱 회귀와의 비교

### 로지스틱 회귀 성능
```python
from sklearn.linear_model import SGDClassifier

sc = SGDClassifier(loss='log_loss', max_iter=5, random_state=42)
scores = cross_validate(sc, train_scaled, train_target)
# 정확도: 약 82%
```

### 한계점
- 선형 결정 경계만 학습 가능
- 복잡한 패턴 인식에 한계
- 특성 간의 상호작용 학습 어려움

## 인공 신경망의 구조

### 퍼셉트론 (Perceptron)
- 가장 간단한 인공 신경망
- 선형 분류만 가능
- XOR 문제 해결 불가

### 다층 퍼셉트론 (Multi-Layer Perceptron)
- 여러 층을 쌓은 신경망
- 비선형 문제 해결 가능
- 은닉층을 통한 특성 변환

### 뉴런의 구조
1. **입력**: 이전 층의 출력 또는 원본 데이터
2. **가중치**: 각 입력의 중요도
3. **편향**: 뉴런의 활성화 임계값 조정
4. **활성화 함수**: 출력값 결정

## 텐서플로와 케라스

### 텐서플로 (TensorFlow)
- 구글에서 개발한 딥러닝 프레임워크
- 자동 미분과 GPU 가속 지원
- 대규모 프로덕션 환경에 적합

### 케라스 (Keras)
- 고수준 딥러닝 API
- 사용자 친화적인 인터페이스
- 텐서플로에 통합됨

### 기본 사용법
```python
import tensorflow as tf
from tensorflow import keras

# 랜덤 시드 설정 (재현 가능한 결과)
tf.keras.utils.set_random_seed(42)
```

## 밀집층 (Dense Layer)

### 완전 연결층
```python
dense = keras.layers.Dense(10, activation='softmax', input_shape=(784,))
```

### 주요 매개변수
- **units**: 뉴런(노드) 개수
- **activation**: 활성화 함수
- **input_shape**: 입력 데이터 크기 (첫 번째 층에만 필요)

### 활성화 함수
- **softmax**: 다중 클래스 분류의 출력층
- **sigmoid**: 이진 분류
- **relu**: 은닉층에서 주로 사용
- **tanh**: 시그모이드의 개선 버전

## 모델 구성과 컴파일

### Sequential 모델
```python
model = keras.Sequential([dense])
```

### 모델 컴파일
```python
model.compile(loss='sparse_categorical_crossentropy', metrics=['accuracy'])
```

### 손실 함수
- **sparse_categorical_crossentropy**: 정수 형태의 타겟
- **categorical_crossentropy**: 원-핫 인코딩된 타겟
- **binary_crossentropy**: 이진 분류

## 모델 훈련과 평가

### 훈련
```python
model.fit(train_scaled, train_target, epochs=5)
```

### 평가
```python
model.evaluate(val_scaled, val_target)
```

### 에포크 (Epoch)
- 전체 훈련 데이터를 한 번 학습하는 단위
- 여러 에포크를 통해 점진적 학습

## 인공 신경망의 장점

### 비선형 문제 해결
- 복잡한 패턴 학습 가능
- 특성 간의 상호작용 자동 학습
- 다양한 데이터 타입 처리 가능

### 확장성
- 층과 뉴런 수를 조정하여 모델 복잡도 제어
- 다양한 아키텍처 구성 가능
- 대용량 데이터 처리 가능

### 자동 특성 학습
- 수동 특성 엔지니어링 필요성 감소
- 원본 데이터로부터 유용한 특성 자동 추출

## 주의사항

### 과적합 위험
- 매개변수가 많아 과적합되기 쉬움
- 정규화 기법 필요
- 검증 세트로 성능 모니터링

### 계산 복잡도
- 훈련 시간이 오래 걸림
- GPU 가속 권장
- 메모리 사용량 고려

### 하이퍼파라미터 조정
- 학습률, 배치 크기, 에포크 수 등
- 격자 탐색이나 베이지안 최적화 활용

## 실제 적용 팁

### 데이터 전처리
```python
# 정규화
train_scaled = train_input / 255.0

# 훈련/검증 세트 분할
train_scaled, val_scaled, train_target, val_target = train_test_split(
    train_scaled, train_target, test_size=0.2, random_state=42)
```

### 모델 설계
- 작은 모델부터 시작
- 점진적으로 복잡도 증가
- 검증 손실 모니터링

### 성능 향상 전략
- 더 많은 데이터 수집
- 데이터 증강 기법 적용
- 앙상블 방법 사용
- 전이 학습 활용

## 다양한 신경망 유형

### 순환 신경망 (RNN)
- 시계열 데이터 처리
- 자연어 처리에 적합

### 합성곱 신경망 (CNN)
- 이미지 처리에 특화
- 공간적 패턴 인식

### 트랜스포머
- 주의 메커니즘 기반
- 자연어 처리의 최신 기법

## 성능 개선 방향

### 깊은 신경망
- 여러 은닉층 추가
- 더 복잡한 패턴 학습

### 정규화 기법
- 드롭아웃
- 배치 정규화
- 가중치 감쇠

### 최적화 알고리즘
- Adam
- RMSprop
- 학습률 스케줄링