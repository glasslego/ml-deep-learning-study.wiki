## 개요
합성곱 신경망(CNN)은 이미지 처리에 특화된 딥러닝 모델입니다. 공간적 패턴을 효과적으로 인식할 수 있어 컴퓨터 비전 분야에서 혁신적인 성과를 보여주고 있습니다.

## 합성곱 층 (Convolutional Layer)

### 기본 개념
- **필터(커널)**: 작은 크기의 가중치 행렬
- **합성곱 연산**: 필터를 이미지 위에서 슬라이딩하며 특성 맵 생성
- **특성 맵**: 합성곱 연산의 결과

### 주요 매개변수
```python
keras.layers.Conv2D(32, kernel_size=3, activation='relu', padding='same')
```
- **filters**: 필터(커널) 개수
- **kernel_size**: 필터 크기 (3x3, 5x5 등)
- **strides**: 필터 이동 간격 (기본값: 1)
- **padding**: 경계 처리 방법
  - 'valid': 패딩 없음
  - 'same': 출력 크기를 입력과 동일하게 유지
- **activation**: 활성화 함수

### 합성곱 연산의 장점
- **지역적 연결**: 인접한 픽셀 간의 관계 학습
- **매개변수 공유**: 같은 필터를 전체 이미지에 적용
- **평행 이동 불변성**: 객체의 위치와 무관하게 인식

## 풀링 층 (Pooling Layer)

### 최대 풀링 (Max Pooling)
```python
keras.layers.MaxPooling2D(2)
```
- **다운샘플링**: 특성 맵 크기 축소
- **최댓값 선택**: 지정된 영역에서 가장 큰 값 선택
- **평행 이동 불변성 향상**: 작은 이동에 강건함

### 풀링의 효과
- **차원 축소**: 계산량과 메모리 사용량 감소
- **과적합 방지**: 노이즈 제거 효과
- **수용 영역 확대**: 더 넓은 영역의 정보 통합

## CNN 모델 구성

### 기본 구조
```python
model = keras.Sequential()

# 첫 번째 합성곱 블록
model.add(keras.layers.Conv2D(32, kernel_size=3, activation='relu',
                              padding='same', input_shape=(28,28,1)))
model.add(keras.layers.MaxPooling2D(2))

# 두 번째 합성곱 블록
model.add(keras.layers.Conv2D(64, kernel_size=3, activation='relu', padding='same'))
model.add(keras.layers.MaxPooling2D(2))

# 완전 연결 층
model.add(keras.layers.Flatten())
model.add(keras.layers.Dense(100, activation='relu'))
model.add(keras.layers.Dropout(0.4))
model.add(keras.layers.Dense(10, activation='softmax'))
```

### 입력 데이터 형태
```python
# 4차원 배열: (샘플 수, 높이, 너비, 채널 수)
train_scaled = train_input.reshape(-1, 28, 28, 1) / 255.0
```
- **채널**: 컬러 이미지는 3개(RGB), 흑백 이미지는 1개

## 모델 구조 분석

### 층별 출력 크기
```python
model.summary()
```
- Conv2D(32): (None, 28, 28, 32)
- MaxPooling2D: (None, 14, 14, 32)
- Conv2D(64): (None, 14, 14, 64)
- MaxPooling2D: (None, 7, 7, 64)
- Flatten: (None, 3136)
- Dense(100): (None, 100)
- Dense(10): (None, 10)

### 매개변수 수
- **첫 번째 Conv2D**: (3×3×1 + 1) × 32 = 320개
- **두 번째 Conv2D**: (3×3×32 + 1) × 64 = 18,496개
- **Dense(100)**: (3136 + 1) × 100 = 313,700개

## 모델 시각화

### 구조 시각화
```python
keras.utils.plot_model(model, show_shapes=True)
```
- 층별 연결 관계 표시
- 출력 크기 정보 포함

### 특성 맵 시각화
- 각 필터가 감지하는 패턴 확인
- 층이 깊어질수록 복잡한 패턴 학습

## 훈련과 성능 평가

### 모델 컴파일과 훈련
```python
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

checkpoint_cb = keras.callbacks.ModelCheckpoint('best-cnn-model.keras',
                                                save_best_only=True)
early_stopping_cb = keras.callbacks.EarlyStopping(patience=2,
                                                  restore_best_weights=True)

history = model.fit(train_scaled, train_target, epochs=20,
                    validation_data=(val_scaled, val_target),
                    callbacks=[checkpoint_cb, early_stopping_cb])
```

### 성능 결과
- **CNN**: 약 92% 정확도
- **완전 연결 신경망**: 약 87% 정확도
- **5% 향상**: 이미지의 공간적 구조 활용 효과

### 예측 분석
```python
preds = model.predict(val_scaled[0:1])
classes = ['티셔츠', '바지', '스웨터', '드레스', '코트',
           '샌달', '셔츠', '스니커즈', '가방', '앵클 부츠']
print(classes[np.argmax(preds)])
```

## CNN의 핵심 개념

### 특성 계층 구조
- **낮은 층**: 가장자리, 모서리 등 기본 특성
- **중간 층**: 텍스처, 패턴 등 중간 수준 특성
- **높은 층**: 객체의 부분, 전체 형태 등 고수준 특성

### 수용 영역 (Receptive Field)
- 출력 뉴런이 영향을 받는 입력 영역
- 층이 깊어질수록 수용 영역 확대
- 더 넓은 맥락 정보 활용 가능

### 평행 이동 불변성
- 객체의 위치가 바뀌어도 동일하게 인식
- 합성곱과 풀링 연산의 특성

## 고급 CNN 기법

### 배치 정규화
```python
model.add(keras.layers.BatchNormalization())
```
- 각 층의 입력 정규화
- 학습 안정성과 속도 향상

### 잔차 연결 (Residual Connection)
- 입력을 출력에 직접 더함
- 그래디언트 소실 문제 완화
- 매우 깊은 네트워크 훈련 가능

### 어텐션 메커니즘
- 중요한 영역에 집중
- 모델의 해석가능성 향상

## 데이터 증강 (Data Augmentation)

### 이미지 변환
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)
```
- **회전**: 다양한 각도의 이미지
- **이동**: 객체 위치 변화
- **뒤집기**: 좌우 반전
- **확대/축소**: 크기 변화

### 효과
- 훈련 데이터 다양성 증가
- 과적합 방지
- 일반화 성능 향상

## 전이 학습 (Transfer Learning)

### 사전 훈련된 모델 활용
```python
base_model = keras.applications.VGG16(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
```
- **ImageNet**: 대규모 이미지 데이터셋
- **특성 추출기**: 하위 층 고정
- **파인 튜닝**: 상위 층만 재훈련

### 장점
- 적은 데이터로도 좋은 성능
- 훈련 시간 단축
- 일반적인 시각적 특성 활용

## 실전 적용 팁

### 모델 설계 원칙
1. **작은 필터 사용**: 3×3 필터 선호
2. **점진적 채널 증가**: 32 → 64 → 128
3. **정규화 적용**: 드롭아웃, 배치 정규화
4. **적절한 깊이**: 과적합과 성능의 균형

### 하이퍼파라미터 튜닝
- **필터 개수**: 32, 64, 128, 256
- **커널 크기**: 3×3, 5×5
- **드롭아웃 비율**: 0.2~0.5
- **학습률**: Adam 기본값부터 시작

### 성능 최적화
- GPU 사용 권장
- 혼합 정밀도 훈련
- 모델 경량화 기법 적용

## 다양한 CNN 아키텍처

### LeNet-5
- 최초의 성공적인 CNN
- 손글씨 인식에 사용

### AlexNet
- ImageNet 경진대회 우승
- ReLU와 드롭아웃 도입

### VGG
- 3×3 필터만 사용
- 깊은 네트워크의 효과 입증

### ResNet
- 잔차 연결 도입
- 매우 깊은 네트워크 (152층)

### EfficientNet
- 모델 크기와 성능의 최적 균형
- Neural Architecture Search 활용