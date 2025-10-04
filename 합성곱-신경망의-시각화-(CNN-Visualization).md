## 개요
합성곱 신경망의 내부 동작을 이해하기 위해서는 학습된 필터(가중치)와 특성 맵(feature map)을 시각화하는 것이 중요합니다. 이를 통해 모델이 어떤 패턴을 학습했는지 파악할 수 있습니다.

## 가중치 시각화

### 훈련된 모델 로드
```python
model = keras.models.load_model('best-cnn-model.keras')
```

### 모델 구조 확인
```python
model.layers
# [Conv2D, MaxPooling2D, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Dense]
```

### 첫 번째 합성곱 층의 가중치
```python
conv = model.layers[0]
print(conv.weights[0].shape, conv.weights[1].shape)
# (3, 3, 1, 32) (32,)
```
- **(3, 3, 1, 32)**: 3×3 커널, 1개 입력 채널, 32개 필터
- **(32,)**: 32개 편향(bias)

### 가중치 분포 분석
```python
conv_weights = conv.weights[0].numpy()
print(conv_weights.mean(), conv_weights.std())
# 평균과 표준편차로 가중치 분포 확인
```

### 가중치 히스토그램
```python
plt.hist(conv_weights.reshape(-1, 1))
plt.xlabel('weight')
plt.ylabel('count')
plt.show()
```

## 필터 시각화

### 3×3 필터 시각화
```python
fig, axs = plt.subplots(2, 16, figsize=(15,2))

for i in range(2):
    for j in range(16):
        axs[i, j].imshow(conv_weights[:,:,0,i*16 + j], vmin=-0.5, vmax=0.5)
        axs[i, j].axis('off')
plt.show()
```

### 훈련된 필터 vs 초기화된 필터

#### 훈련된 필터의 특징
- **명확한 패턴**: 가장자리, 질감 등의 구체적 패턴
- **다양한 방향**: 수직, 수평, 대각선 방향의 필터
- **특화된 기능**: 각 필터가 서로 다른 특성 감지

#### 초기화된 필터 (훈련 전)
```python
no_training_model = keras.Sequential()
no_training_model.add(keras.layers.Conv2D(32, kernel_size=3, activation='relu',
                                          padding='same', input_shape=(28,28,1)))

no_training_weights = no_training_model.layers[0].weights[0].numpy()
```
- **무작위 패턴**: 특별한 의미 없는 랜덤한 값들
- **유사한 분포**: 모든 필터가 비슷한 분포를 가짐

## 함수형 API를 통한 중간 출력 접근

### 중간 층 출력 모델 생성
```python
conv_acti = keras.Model(model.inputs, model.layers[0].output)
```

### 함수형 API의 장점
- **유연한 모델 구조**: 복잡한 연결 구조 구현 가능
- **중간 출력 접근**: 임의의 층에서 출력값 추출
- **다중 입력/출력**: 여러 입력과 출력을 가진 모델

### Sequential vs Functional API
```python
# Sequential API
model = keras.Sequential([layer1, layer2, layer3])

# Functional API
input_layer = keras.Input(shape=(28, 28, 1))
x = layer1(input_layer)
x = layer2(x)
output = layer3(x)
model = keras.Model(inputs=input_layer, outputs=output)
```

## 특성 맵 시각화

### 첫 번째 합성곱 층의 특성 맵
```python
inputs = train_input[0:1].reshape(-1, 28, 28, 1)/255.0
feature_maps = conv_acti.predict(inputs)
print(feature_maps.shape)  # (1, 28, 28, 32)
```

### 특성 맵 시각화
```python
fig, axs = plt.subplots(4, 8, figsize=(15,8))

for i in range(4):
    for j in range(8):
        axs[i, j].imshow(feature_maps[0,:,:,i*8 + j])
        axs[i, j].axis('off')
plt.show()
```

### 특성 맵 해석
- **각 필터의 반응**: 어떤 패턴에 강하게 반응하는지 확인
- **활성화 패턴**: 밝은 영역이 필터가 감지한 특성
- **공간적 위치**: 특성이 이미지의 어느 부분에 있는지 표시

## 두 번째 합성곱 층 분석

### 더 깊은 층의 특성 맵
```python
conv2_acti = keras.Model(model.inputs, model.layers[2].output)
feature_maps = conv2_acti.predict(train_input[0:1].reshape(-1, 28, 28, 1)/255.0)
print(feature_maps.shape)  # (1, 14, 14, 64)
```

### 계층적 특성 학습
- **첫 번째 층**: 가장자리, 모서리 등 기본 특성
- **두 번째 층**: 조합된 패턴, 더 복잡한 특성
- **깊은 층**: 객체의 부분, 전체적 형태

### 특성 맵 크기 변화
- **합성곱**: 공간 크기 유지 (padding='same')
- **풀링**: 공간 크기 절반으로 감소
- **필터 수 증가**: 더 다양한 특성 추출

## 시각화를 통한 모델 이해

### 학습된 특성 분석
1. **저수준 특성**: 선, 모서리, 곡선
2. **중수준 특성**: 패턴, 질감, 형태
3. **고수준 특성**: 객체 부분, 전체 형태

### 필터의 전문화
- **방향성 필터**: 특정 방향의 가장자리 감지
- **질감 필터**: 특정 패턴이나 질감 감지
- **대비 필터**: 밝기 차이 감지

### 계층적 표현 학습
```
입력 이미지 → 가장자리 → 패턴 → 부분 → 객체
```

## 고급 시각화 기법

### 그래디언트 기반 시각화

#### Grad-CAM
- 클래스 활성화 맵 생성
- 예측에 중요한 영역 강조
- 모델의 판단 근거 시각화

#### 가이드 백프로퍼게이션
- 특정 뉴런의 활성화에 기여하는 입력 영역
- 더 정밀한 특성 위치 파악

### 필터 최적화
```python
# 특정 필터를 최대한 활성화하는 입력 생성
def generate_pattern(layer_name, filter_index):
    # 그래디언트 상승법으로 패턴 생성
    pass
```

### t-SNE를 이용한 특성 공간 시각화
- 고차원 특성 벡터를 2D로 투영
- 유사한 특성끼리 군집 형성 확인

## 모델 해석가능성

### 설명 가능한 AI (XAI)
- **LIME**: 국소적 해석
- **SHAP**: 전역적 특성 중요도
- **Integrated Gradients**: 입력-출력 기여도

### 시각화의 중요성
- **모델 신뢰성**: 올바른 특성을 학습했는지 확인
- **편향 감지**: 의도하지 않은 패턴 학습 탐지
- **성능 개선**: 모델의 약점 파악

## 실전 활용 팁

### 모델 디버깅
1. **이상한 필터 발견**: 무의미한 패턴 학습 확인
2. **데드 필터**: 항상 0을 출력하는 필터 탐지
3. **중복 필터**: 유사한 기능의 필터들 식별

### 하이퍼파라미터 조정
- 필터 시각화로 적절한 필터 수 결정
- 특성 맵 크기로 풀링 전략 최적화
- 활성화 패턴으로 학습률 조정

### 데이터 품질 확인
```python
# 잘못 분류된 샘플의 특성 맵 분석
wrong_predictions = model.predict(problematic_samples)
wrong_features = conv_acti.predict(problematic_samples)
```

## 시각화 도구와 라이브러리

### TensorBoard
```python
# 가중치와 특성 맵을 TensorBoard에 로깅
tf.summary.image('filters', conv_weights_reshaped)
tf.summary.histogram('weights', conv_weights)
```

### Grad-CAM 구현
```python
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # 그래디언트 기반 클래스 활성화 맵 생성
    pass
```

### 기타 도구
- **Netron**: 모델 구조 시각화
- **TensorSpace**: 3D 모델 구조 시각화
- **Captum**: PyTorch 모델 해석 도구

## 주의사항

### 해석의 한계
- 시각화는 모델의 일부분만 보여줌
- 주관적 해석 가능성
- 복잡한 상호작용 표현의 어려움

### 계산 비용
- 고해상도 시각화는 메모리 집약적
- 실시간 시각화의 성능 고려
- 배치 처리로 효율성 향상

### 모델별 차이
- 아키텍처에 따른 시각화 방법 차이
- 활성화 함수의 영향 고려
- 정규화 기법의 시각화 영향