## 개요
LSTM(Long Short-Term Memory)과 GRU(Gated Recurrent Unit)는 기본 RNN의 그래디언트 소실 문제를 해결하기 위해 개발된 고급 순환 신경망입니다. 게이트 메커니즘을 통해 장기 의존성을 효과적으로 학습할 수 있습니다.

## 기본 RNN의 한계

### 그래디언트 소실 문제
- **장기 의존성 학습 어려움**: 긴 시퀀스에서 초기 정보 손실
- **그래디언트 소실**: 역전파 시 그래디언트가 0에 가까워짐
- **단기 기억**: 최근 정보에만 의존하는 경향

### 그래디언트 폭발
- 반대로 그래디언트가 너무 커지는 경우
- 학습 불안정성 야기
- 그래디언트 클리핑으로 해결

## LSTM (Long Short-Term Memory)

### LSTM의 핵심 아이디어
- **셀 상태**: 장기 기억을 위한 별도의 상태
- **게이트 메커니즘**: 정보의 흐름을 제어
- **선택적 기억**: 중요한 정보는 유지, 불필요한 정보는 삭제

### LSTM의 3가지 게이트

#### 1. 망각 게이트 (Forget Gate)
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
```
- 이전 셀 상태에서 버릴 정보 결정
- 0에 가까우면 정보 삭제, 1에 가까우면 정보 유지

#### 2. 입력 게이트 (Input Gate)
```
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)
```
- 새로운 정보 중 저장할 정보 결정
- 후보 값들 생성 후 입력 게이트로 필터링

#### 3. 출력 게이트 (Output Gate)
```
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
h_t = o_t * tanh(C_t)
```
- 셀 상태의 어떤 부분을 출력할지 결정
- 은닉 상태 생성

### 셀 상태 업데이트
```
C_t = f_t * C_{t-1} + i_t * C̃_t
```
- 이전 정보와 새로운 정보의 조합
- 선택적 기억과 망각

## 케라스에서 LSTM 사용

### LSTM 층 추가
```python
model = keras.Sequential()
model.add(keras.layers.Embedding(500, 16, input_shape=(100,)))
model.add(keras.layers.LSTM(8))
model.add(keras.layers.Dense(1, activation='sigmoid'))
```

### LSTM 매개변수 수
- **LSTM(8)**: 4 × (16 × 8 + 8 × 8 + 8) = 800개
- 기본 RNN보다 4배 많은 매개변수

### LSTM 훈련
```python
rmsprop = keras.optimizers.RMSprop(learning_rate=1e-4)
model.compile(optimizer=rmsprop, loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(train_seq, train_target, epochs=100, batch_size=64,
                    validation_data=(val_seq, val_target),
                    callbacks=[checkpoint_cb, early_stopping_cb])
```

## 드롭아웃 (Dropout) 적용

### 순환층에서의 드롭아웃
```python
model.add(keras.layers.LSTM(8, dropout=0.3))
```

### 두 종류의 드롭아웃
- **dropout**: 입력에 대한 드롭아웃
- **recurrent_dropout**: 순환 연결에 대한 드롭아웃

### 드롭아웃 효과
- 과적합 방지
- 일반화 성능 향상
- 훈련 속도는 약간 느려짐

## 다층 순환 신경망

### 2층 LSTM 구성
```python
model = keras.Sequential()
model.add(keras.layers.Embedding(500, 16, input_shape=(100,)))
model.add(keras.layers.LSTM(8, dropout=0.3, return_sequences=True))
model.add(keras.layers.LSTM(8, dropout=0.3))
model.add(keras.layers.Dense(1, activation='sigmoid'))
```

### return_sequences 매개변수
- **True**: 모든 시점의 출력 반환
- **False**: 마지막 시점의 출력만 반환
- 다층 구조에서는 중간층에 True 설정 필요

### 다층 구조의 장점
- 더 복잡한 패턴 학습
- 계층적 특성 추출
- 성능 향상 (단, 과적합 위험)

## GRU (Gated Recurrent Unit)

### GRU의 특징
- **LSTM의 간소화 버전**
- **2개의 게이트**: 리셋 게이트, 업데이트 게이트
- **더 적은 매개변수**: LSTM보다 빠른 학습

### GRU의 게이트

#### 리셋 게이트 (Reset Gate)
```
r_t = σ(W_r · [h_{t-1}, x_t])
```
- 이전 은닉 상태를 얼마나 무시할지 결정

#### 업데이트 게이트 (Update Gate)
```
z_t = σ(W_z · [h_{t-1}, x_t])
```
- 이전 상태와 새로운 상태의 비율 결정

### GRU 상태 업데이트
```
h̃_t = tanh(W · [r_t * h_{t-1}, x_t])
h_t = (1 - z_t) * h_{t-1} + z_t * h̃_t
```

### 케라스에서 GRU 사용
```python
model = keras.Sequential()
model.add(keras.layers.Embedding(500, 16, input_shape=(100,)))
model.add(keras.layers.GRU(8))
model.add(keras.layers.Dense(1, activation='sigmoid'))
```

### GRU 매개변수 수
- **GRU(8)**: 3 × (16 × 8 + 8 × 8 + 8) = 624개
- LSTM보다 적은 매개변수

## LSTM vs GRU vs SimpleRNN 비교

### 성능 비교
- **LSTM**: 가장 강력하지만 느림
- **GRU**: LSTM과 비슷한 성능, 더 빠름
- **SimpleRNN**: 가장 빠르지만 장기 의존성 학습 어려움

### 매개변수 수 비교 (은닉 크기 8)
- **SimpleRNN**: 200개
- **GRU**: 624개
- **LSTM**: 800개

### 선택 기준
1. **데이터 크기**: 작은 데이터면 SimpleRNN
2. **시퀀스 길이**: 긴 시퀀스면 LSTM/GRU
3. **계산 자원**: 제한적이면 GRU
4. **성능 우선**: LSTM

## 양방향 순환 신경망

### 양방향 처리
```python
model.add(keras.layers.Bidirectional(keras.layers.LSTM(8)))
```

### 장점
- **완전한 맥락 정보**: 앞뒤 모든 정보 활용
- **더 나은 표현**: 풍부한 특성 추출
- **성능 향상**: 단방향보다 우수한 결과

### 단점
- **실시간 처리 불가**: 전체 시퀀스 필요
- **계산량 증가**: 2배의 연산
- **메모리 사용량 증가**: 2배의 매개변수

## 실전 활용 팁

### 하이퍼파라미터 튜닝
```python
# 다양한 설정 실험
configs = [
    {'cell': 'LSTM', 'units': 32, 'dropout': 0.2},
    {'cell': 'GRU', 'units': 64, 'dropout': 0.3},
    {'cell': 'LSTM', 'units': 16, 'dropout': 0.4, 'layers': 2}
]
```

### 학습률 조정
- 순환 신경망은 일반적으로 낮은 학습률 선호
- Adam 옵티마이저의 기본값(0.001)보다 낮게 시작
- 학습률 스케줄링 활용

### 배치 크기 최적화
- 순환 신경망은 상대적으로 작은 배치 크기 선호
- 32, 64 정도가 적절
- 메모리 제약 고려

## 고급 기법

### 어텐션 메커니즘
```python
# Self-attention 적용
attention_layer = keras.layers.MultiHeadAttention(
    num_heads=8, key_dim=64
)
```

### 잔차 연결
```python
# Skip connection 추가
x = keras.layers.LSTM(64, return_sequences=True)(inputs)
output = keras.layers.Add()([x, inputs])
```

### 레이어 정규화
```python
# 각 시점마다 정규화
model.add(keras.layers.LayerNormalization())
```

## 성능 최적화

### 효율적인 훈련
1. **그래디언트 클리핑**: 그래디언트 폭발 방지
2. **배치 정규화**: 각 층의 입력 정규화
3. **학습률 스케줄링**: 점진적 학습률 감소

### 메모리 최적화
```python
# 메모리 효율적인 설정
model.add(keras.layers.LSTM(64, implementation=2))
# implementation=2: CuDNN 최적화 사용
```

### GPU 가속
- CuDNN 라이브러리 활용
- 배치 크기 최적화
- 혼합 정밀도 훈련

## 시계열 예측 응용

### 다대다 예측
```python
# 시퀀스 전체 예측
model.add(keras.layers.LSTM(50, return_sequences=True))
model.add(keras.layers.TimeDistributed(keras.layers.Dense(1)))
```

### 다대일 예측
```python
# 마지막 값만 예측
model.add(keras.layers.LSTM(50))
model.add(keras.layers.Dense(1))
```

### 인코더-디코더 구조
```python
# 시퀀스 투 시퀀스 모델
encoder = keras.layers.LSTM(64, return_state=True)
decoder = keras.layers.LSTM(64, return_sequences=True)
```

## 최신 동향

### 트랜스포머 아키텍처
- Self-attention 메커니즘
- 병렬 처리 가능
- BERT, GPT 등의 기반

### 사전 훈련된 모델
- 대규모 언어 모델 활용
- Transfer Learning 적용
- Fine-tuning 기법

### 경량화 기법
- 모델 압축
- 지식 증류
- 양자화 기법

## 디버깅과 문제 해결

### 일반적인 문제들
1. **그래디언트 소실**: 더 간단한 모델로 시작
2. **과적합**: 드롭아웃, 정규화 적용
3. **느린 수렴**: 학습률 조정, 배치 크기 변경
4. **메모리 부족**: 시퀀스 길이나 배치 크기 감소

### 성능 진단
```python
# 학습 곡선 분석
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['train', 'validation'])

# 그래디언트 노름 모니터링
for layer in model.layers:
    if hasattr(layer, 'kernel'):
        grad_norm = tf.norm(tf.gradients(loss, layer.kernel))
```