## 개요
순환 신경망(RNN)은 시퀀스 데이터를 처리하는데 특화된 신경망입니다. 자연어 처리, 시계열 예측, 음성 인식 등 순서가 중요한 데이터에서 강력한 성능을 보입니다.

## IMDB 리뷰 데이터셋

### 데이터셋 특성
- **훈련 세트**: 25,000개 영화 리뷰
- **테스트 세트**: 25,000개 영화 리뷰
- **클래스**: 긍정(1), 부정(0) 이진 분류
- **어휘 크기**: 제한 가능 (예: 상위 500개 단어)

### 데이터 로드
```python
from tensorflow.keras.datasets import imdb

(train_input, train_target), (test_input, test_target) = imdb.load_data(num_words=500)
```

### 데이터 형태
```python
print(train_input.shape)  # (25000,)
print(len(train_input[0]))  # 218 (첫 번째 리뷰의 단어 수)
```
- **가변 길이**: 각 리뷰마다 다른 단어 수
- **정수 인코딩**: 각 단어가 정수로 표현
- **빈도순 인덱싱**: 자주 나오는 단어일수록 작은 번호

### 텍스트 길이 분석
```python
lengths = np.array([len(x) for x in train_input])
print(np.mean(lengths), np.median(lengths))  # 평균 239, 중간값 178
```

## 시퀀스 데이터 전처리

### 패딩 (Padding)
```python
from tensorflow.keras.preprocessing.sequence import pad_sequences

train_seq = pad_sequences(train_input, maxlen=100)
```

### 패딩 방법
- **짧은 시퀀스**: 앞쪽에 0으로 채움 (기본값)
- **긴 시퀀스**: 뒤쪽을 잘라냄
- **maxlen**: 최대 시퀀스 길이 지정

### 패딩 결과
```python
print(train_seq.shape)  # (20000, 100)
print(train_seq[0])     # [10  4 20 ... 158] (길이 100으로 통일)
```

## 원-핫 인코딩

### 원-핫 인코딩 개념
- 각 단어를 어휘 크기만큼의 벡터로 표현
- 해당 단어 위치만 1, 나머지는 0
- 희소(sparse) 표현 방식

### 케라스에서의 원-핫 인코딩
```python
train_oh = keras.utils.to_categorical(train_seq)
print(train_oh.shape)  # (20000, 100, 500)
```

### 메모리 사용량
- **(샘플 수, 시퀀스 길이, 어휘 크기)**
- 20,000 × 100 × 500 = 10억 개 원소
- 대부분이 0인 희소 행렬

## 순환 신경망 (RNN)

### RNN의 기본 개념
- **순환 구조**: 이전 시점의 정보를 현재 시점에서 활용
- **시간적 의존성**: 단어의 순서와 맥락 고려
- **가변 길이 처리**: 다양한 길이의 시퀀스 처리 가능

### SimpleRNN 층
```python
model = keras.Sequential()
model.add(keras.layers.SimpleRNN(8, input_shape=(100, 500)))
model.add(keras.layers.Dense(1, activation='sigmoid'))
```

### RNN 셀의 동작
1. **입력**: 현재 시점의 단어 벡터
2. **은닉 상태**: 이전 시점의 정보
3. **출력**: 현재 시점의 은닉 상태
4. **순환**: 다음 시점으로 은닉 상태 전달

### 매개변수 수 계산
- **입력 가중치**: (입력 크기 × 은닉 크기) = 500 × 8 = 4,000
- **순환 가중치**: (은닉 크기 × 은닉 크기) = 8 × 8 = 64
- **편향**: 8개
- **총합**: 4,000 + 64 + 8 = 4,072개

## 단어 임베딩 (Word Embedding)

### 원-핫 인코딩의 한계
- **차원의 저주**: 어휘 크기만큼의 고차원 벡터
- **메모리 비효율**: 대부분이 0인 희소 벡터
- **의미 부재**: 단어 간 유사성 표현 불가

### 임베딩의 장점
- **조밀한 표현**: 고정된 크기의 실수 벡터
- **의미 학습**: 유사한 단어는 유사한 벡터
- **메모리 효율**: 크기 절약

### Embedding 층
```python
model = keras.Sequential()
model.add(keras.layers.Embedding(500, 16, input_shape=(100,)))
model.add(keras.layers.SimpleRNN(8))
model.add(keras.layers.Dense(1, activation='sigmoid'))
```

### 임베딩 매개변수
- **input_dim**: 어휘 크기 (500)
- **output_dim**: 임베딩 벡터 크기 (16)
- **input_length**: 입력 시퀀스 길이 (100)

## 모델 훈련과 성능

### 컴파일과 훈련
```python
rmsprop = keras.optimizers.RMSprop(learning_rate=1e-4)
model.compile(optimizer=rmsprop, loss='binary_crossentropy', metrics=['accuracy'])

checkpoint_cb = keras.callbacks.ModelCheckpoint('best-embedding-model.keras',
                                                save_best_only=True)
early_stopping_cb = keras.callbacks.EarlyStopping(patience=3,
                                                  restore_best_weights=True)

history = model.fit(train_seq, train_target, epochs=100, batch_size=64,
                    validation_data=(val_seq, val_target),
                    callbacks=[checkpoint_cb, early_stopping_cb])
```

### 성능 비교
- **원-핫 인코딩 + SimpleRNN**: 메모리 부족으로 훈련 어려움
- **임베딩 + SimpleRNN**: 약 73% 정확도
- **임베딩의 효율성**: 메모리 사용량 대폭 감소

## RNN의 장단점

### 장점
- **순서 정보 활용**: 단어의 순서와 맥락 고려
- **가변 길이 처리**: 다양한 길이의 텍스트 처리
- **파라미터 공유**: 시점마다 같은 가중치 사용

### 단점
- **그래디언트 소실**: 긴 시퀀스에서 정보 손실
- **순차 처리**: 병렬 처리 어려움
- **장기 의존성**: 멀리 떨어진 정보 연결 어려움

## 임베딩 벡터의 특성

### 학습된 임베딩
- **유사성**: 비슷한 의미의 단어들이 가까운 벡터
- **관계성**: 단어 간 관계가 벡터 연산으로 표현
- **차원 축소**: 고차원 원-핫에서 저차원 실수 벡터로

### 임베딩 시각화
```python
# t-SNE나 PCA로 임베딩 벡터 시각화
embedding_weights = model.layers[0].get_weights()[0]
# 2D 공간에 단어들의 위치 표시
```

## 시퀀스 투 시퀀스 vs 시퀀스 투 원

### 시퀀스 투 원 (Sequence-to-One)
```python
# return_sequences=False (기본값)
model.add(keras.layers.SimpleRNN(8))
# 마지막 시점의 출력만 반환
```

### 시퀀스 투 시퀀스 (Sequence-to-Sequence)
```python
# return_sequences=True
model.add(keras.layers.SimpleRNN(8, return_sequences=True))
# 모든 시점의 출력 반환
```

### 용도별 선택
- **분류/회귀**: 시퀀스 투 원
- **언어 모델**: 시퀀스 투 시퀀스
- **기계 번역**: 인코더-디코더 구조

## 실전 적용 팁

### 데이터 전처리
```python
# 적절한 시퀀스 길이 선택
plt.hist(lengths)  # 길이 분포 확인
maxlen = int(np.percentile(lengths, 95))  # 95% 백분위수
```

### 하이퍼파라미터 튜닝
- **임베딩 차원**: 16, 32, 64, 128
- **RNN 은닉 크기**: 8, 16, 32, 64
- **시퀀스 길이**: 50, 100, 200
- **어휘 크기**: 1000, 5000, 10000

### 성능 개선 전략
1. **더 많은 데이터**: 텍스트 데이터 증가
2. **전처리 개선**: 토큰화, 정규화
3. **사전 훈련된 임베딩**: Word2Vec, GloVe 활용
4. **앙상블**: 여러 모델 조합

## 자연어 처리의 고급 기법

### 사전 훈련된 임베딩
```python
# Word2Vec, GloVe 등 활용
embedding_matrix = load_pretrained_embeddings()
model.add(keras.layers.Embedding(vocab_size, embedding_dim,
                                 weights=[embedding_matrix],
                                 trainable=False))
```

### 양방향 RNN
```python
model.add(keras.layers.Bidirectional(keras.layers.SimpleRNN(8)))
```
- 순방향과 역방향 정보 모두 활용
- 더 풍부한 맥락 정보 추출

### 어텐션 메커니즘
- 중요한 부분에 더 많은 집중
- 긴 시퀀스에서도 정보 유지
- 트랜스포머의 핵심 구성 요소

## 다양한 NLP 태스크

### 감정 분석
- 긍정/부정 분류
- 다중 클래스 감정 분류
- 감정 강도 예측

### 텍스트 분류
- 스팸 메일 분류
- 뉴스 카테고리 분류
- 문서 주제 분류

### 시퀀스 레이블링
- 개체명 인식 (NER)
- 품사 태깅 (POS)
- 의미역 결정

### 언어 모델링
- 다음 단어 예측
- 텍스트 생성
- 문장 완성

## 평가와 해석

### 평가 지표
- **정확도**: 올바른 예측 비율
- **정밀도/재현율**: 클래스별 성능
- **F1 점수**: 균형잡힌 평가
- **혼동 행렬**: 상세한 오류 분석

### 모델 해석
```python
# 중요한 단어 식별
attention_weights = model.get_attention_weights(text)
# 예측에 기여하는 단어들 시각화
```

### 오류 분석
- 잘못 분류된 샘플 분석
- 모델이 놓치는 패턴 발견
- 데이터 품질 문제 식별