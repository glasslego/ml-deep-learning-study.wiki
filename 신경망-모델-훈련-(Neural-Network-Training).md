## 개요
신경망 모델의 성공적인 훈련을 위해서는 손실 곡선 모니터링, 과적합 방지, 모델 저장 등 다양한 기법들이 필요합니다.

## 손실 곡선 (Loss Curve)

### 훈련 손실 추적
```python
history = model.fit(train_scaled, train_target, epochs=5, verbose=0)
print(history.history.keys())  # ['accuracy', 'loss']
```

### 손실 곡선 시각화
```python
import matplotlib.pyplot as plt

plt.plot(history.history['loss'])
plt.xlabel('epoch')
plt.ylabel('loss')
plt.show()
```

### 손실 곡선 해석
- **감소하는 손실**: 모델이 학습하고 있음
- **평평해지는 손실**: 수렴에 가까워짐
- **진동하는 손실**: 학습률이 너무 높을 수 있음

## 검증 손실 (Validation Loss)

### 검증 데이터 사용
```python
history = model.fit(train_scaled, train_target, epochs=20, verbose=0,
                    validation_data=(val_scaled, val_target))
```

### 검증 손실의 중요성
- **과적합 탐지**: 훈련 손실은 감소하지만 검증 손실이 증가
- **일반화 성능 평가**: 새로운 데이터에 대한 성능 예측
- **조기 종료 기준**: 검증 손실이 증가하기 시작하는 지점

### 손실 곡선 비교
```python
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend(['train', 'val'])
plt.show()
```

## 과적합과 그 해결책

### 과적합 징후
- 훈련 손실은 계속 감소
- 검증 손실은 증가 시작
- 훈련 정확도 > 검증 정확도

### 옵티마이저 개선
```python
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
```
- **Adam 옵티마이저**: 적응적 학습률로 더 안정적 학습
- **모멘텀**: 이전 그래디언트 정보 활용

## 드롭아웃 (Dropout)

### 드롭아웃 개념
- **무작위 뉴런 제거**: 훈련 중 일부 뉴런을 0으로 설정
- **과적합 방지**: 뉴런 간 의존성 감소
- **앙상블 효과**: 여러 네트워크를 동시에 훈련하는 효과

### 드롭아웃 적용
```python
model = model_fn(keras.layers.Dropout(0.3))
```

### 드롭아웃 매개변수
- **rate**: 제거할 뉴런의 비율 (0.0~1.0)
- 일반적으로 0.2~0.5 사용
- 너무 높으면 과소적합 위험

### 드롭아웃 동작 방식
- **훈련 시**: 지정된 비율만큼 뉴런 제거
- **예측 시**: 모든 뉴런 사용 (자동 스케일링)

## 모델 저장과 복원

### 전체 모델 저장
```python
model.save('model-whole.keras')
```
- 모델 구조와 가중치 모두 저장
- .keras 형식 권장 (TensorFlow 2.12+)

### 가중치만 저장
```python
model.save_weights('model.weights.h5')
```
- 모델 구조는 별도로 재구성 필요
- 저장 공간 절약

### 모델 복원
```python
# 전체 모델 로드
model = keras.models.load_model('model-whole.keras')

# 가중치만 로드
model = model_fn(keras.layers.Dropout(0.3))
model.load_weights('model.weights.h5')
```

## 콜백 (Callbacks)

### ModelCheckpoint
```python
checkpoint_cb = keras.callbacks.ModelCheckpoint('best-model.keras',
                                                save_best_only=True)
```
- **자동 모델 저장**: 최고 성능 모델만 저장
- **monitor**: 모니터링할 지표 (기본: val_loss)
- **save_best_only**: 최고 성능 모델만 저장

### EarlyStopping
```python
early_stopping_cb = keras.callbacks.EarlyStopping(patience=2,
                                                  restore_best_weights=True)
```
- **조기 종료**: 성능 개선이 없으면 훈련 중단
- **patience**: 성능 개선 없이 기다릴 에포크 수
- **restore_best_weights**: 최고 성능 가중치로 복원

### 콜백 사용
```python
history = model.fit(train_scaled, train_target, epochs=20, verbose=0,
                    validation_data=(val_scaled, val_target),
                    callbacks=[checkpoint_cb, early_stopping_cb])
```

## 훈련 모니터링

### History 객체
```python
print(history.history.keys())
# ['loss', 'accuracy', 'val_loss', 'val_accuracy']
```

### 조기 종료 확인
```python
print(early_stopping_cb.stopped_epoch)
# 16 (17번째 에포크에서 중단)
```

### 최종 평가
```python
model.evaluate(val_scaled, val_target)
```

## 실전 훈련 전략

### 1단계: 기본 모델 구성
```python
def model_fn(a_layer=None):
    model = keras.Sequential()
    model.add(keras.layers.Flatten(input_shape=(28, 28)))
    model.add(keras.layers.Dense(100, activation='relu'))
    if a_layer:
        model.add(a_layer)
    model.add(keras.layers.Dense(10, activation='softmax'))
    return model
```

### 2단계: 콜백 설정
```python
checkpoint_cb = keras.callbacks.ModelCheckpoint('best-model.keras',
                                                save_best_only=True)
early_stopping_cb = keras.callbacks.EarlyStopping(patience=2,
                                                  restore_best_weights=True)
```

### 3단계: 모델 훈련
```python
model = model_fn(keras.layers.Dropout(0.3))
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

history = model.fit(train_scaled, train_target, epochs=20,
                    validation_data=(val_scaled, val_target),
                    callbacks=[checkpoint_cb, early_stopping_cb])
```

## 성능 최적화 팁

### 하이퍼파라미터 튜닝
- **학습률**: 0.001, 0.01, 0.1 시도
- **배치 크기**: 32, 64, 128
- **은닉층 크기**: 50, 100, 200

### 데이터 증강
- 회전, 이동, 확대/축소
- 노이즈 추가
- 색상 변환

### 정규화 기법 조합
```python
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation='softmax')
])
```

## 학습률 스케줄링

### ReduceLROnPlateau
```python
reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2,
                                              patience=5, min_lr=0.001)
```

### CosineAnnealingScheduler
- 코사인 함수를 따라 학습률 조정
- 주기적으로 학습률 증가/감소

## 고급 기법

### 배치 정규화
```python
model.add(keras.layers.BatchNormalization())
```
- 각 층의 입력을 정규화
- 내부 공변량 이동 감소

### 그래디언트 클리핑
```python
optimizer = keras.optimizers.Adam(clipnorm=1.0)
```
- 그래디언트 폭발 방지
- 안정적인 학습

### 가중치 감쇠
```python
model.add(keras.layers.Dense(100, activation='relu',
                            kernel_regularizer=keras.regularizers.l2(0.01)))
```

## 디버깅과 문제 해결

### 학습이 안 되는 경우
- 학습률 조정 (보통 낮춤)
- 배치 크기 변경
- 모델 구조 단순화

### 과적합 문제
- 드롭아웃 비율 증가
- 정규화 강도 증가
- 더 많은 데이터 수집

### 수렴 속도 개선
- Adam 옵티마이저 사용
- 배치 정규화 적용
- 학습률 스케줄링