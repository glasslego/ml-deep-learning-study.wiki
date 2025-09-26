# K-최근접 이웃(K-NN) 알고리즘 

---

## K-NN이란 무엇일까요? 🤔

> "가까이 있는 것을 보고 나를 판단한다!"

K-NN은 **'유유상종(類類相從)'**이라는 사자성어와 딱 들어맞는 알고리즘입니다. 새로운 데이터가 어떤 그룹에 속할지 궁금할 때, 그 데이터와 **가장 가까운 K개의 데이터**를 보고 다수결로 그룹을 정해주는 방식이죠.

* **분류(Classification)**: 주변의 K개 데이터 중 가장 많은 클래스(범주)로 새로운 데이터를 분류합니다. (예: 주변에 A 그룹이 3개, B 그룹이 2개 있다면 A 그룹으로 분류)
* **회귀(Regression)**: 주변 K개 데이터의 수치 값들의 **평균**을 구해 새로운 데이터의 값을 예측합니다. (예: 주변 집값 K개의 평균으로 새 집값 예측)

---

## K-NN의 핵심 특징 ✨

1.  **비모수적(Non-parametric) 모델**: 데이터가 특정 분포(예: 정규분포)를 따를 것이라고 가정하지 않아요. 그래서 복잡하고 비선형적인 데이터에도 유연하게 적용할 수 있습니다.

2.  **게으른 학습(Lazy Learning)**: 대부분의 알고리즘은 훈련 단계에서 모델을 열심히 만듭니다. 하지만 K-NN은 훈련 데이터를 그냥 **저장만** 해둬요. 그러다 예측 요청이 들어오면 그때서야 저장된 데이터들과 거리를 계산하며 일을 시작합니다. 그래서 '게으르다'고 표현하죠.

3.  **거리 기반(Distance-based) 모델**: 데이터 간의 '거리'가 가장 중요한 척도입니다. 주로 **유클리드 거리**를 많이 사용하며, 데이터의 특성에 따라 맨하탄 거리 등을 사용하기도 합니다.
    * **유클리드 거리**: 두 점 사이의 직선거리를 의미합니다. ($d = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}$)

---

## K-NN의 장점과 단점

| 장점 👍 | 단점 👎 |
| :--- | :--- |
| **구현이 매우 간단하고 직관적**입니다. | **게으른 학습** 때문에 예측 시점의 계산량이 많아 **속도가 느립니다.** |
| 복잡한 **비선형 데이터**에도 잘 작동합니다. | 데이터가 많아질수록 **메모리 사용량이 커집니다.** (모든 데이터를 저장해야 함) |
| 훈련 데이터의 분포에 대한 **가정이 필요 없습니다.** | **차원의 저주(Curse of Dimensionality)**에 민감합니다. (피처가 너무 많으면 성능 저하) |
| | 이상치(Noise) 데이터에 민감하게 반응할 수 있습니다. |

---

## 꼭 알아야 할 하이퍼파라미터 튜닝

K-NN의 성능은 아래 두 하이퍼파라미터에 크게 좌우됩니다.

1.  **K 값 (이웃의 수)**
    * `K`가 너무 작으면: 이상치 하나에 예측이 크게 흔들릴 수 있습니다 (과대적합).
    * `K`가 너무 크면: 너무 넓은 범위의 데이터를 참고하여 경계가 불분명해집니다 (과소적합).
    * **Tip!** 보통 `K`는 **홀수**로 설정합니다. 다수결 투표 시 동점이 나오는 상황을 피하기 위해서죠.

2.  **거리 측정 방식 (Metric)**
    * **유클리드(Euclidean)**: 가장 일반적인 직선거리 (p=2)
    * **맨하탄(Manhattan)**: 격자 형태의 블록을 따라 이동하는 거리 (p=1)

---

## Python으로 K-NN 구현하기 (feat. Scikit-learn) 🐍

백문이 불여일견! 파이썬의 대표적인 머신러닝 라이브러리 `scikit-learn`을 사용해 붓꽃(Iris) 품종을 분류하는 K-NN 모델을 만들어 보겠습니다.

```python
# 1. 필요한 라이브러리 불러오기
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

# 2. 데이터 준비
# 붓꽃(Iris) 데이터셋을 불러옵니다.
iris = load_iris()
X = iris.data  # 데이터의 특징(꽃받침 길이/너비, 꽃잎 길이/너비)
y = iris.target # 데이터의 정답(붓꽃의 품종)

# 3. 훈련 데이터와 테스트 데이터 분할
# 데이터를 훈련용(80%)과 테스트용(20%)으로 나눕니다.
# random_state는 재현성을 위해 설정합니다. (같은 결과를 보기 위함)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. K-NN 모델 생성 및 훈련
# 이웃의 개수(K)를 5로 설정하여 모델을 만듭니다.
knn = KNeighborsClassifier(n_neighbors=5)

# 훈련 데이터를 사용하여 모델을 학습시킵니다. (K-NN은 사실상 데이터를 저장만 합니다)
knn.fit(X_train, y_train)

# 5. 모델 예측 및 평가
# 테스트 데이터로 어떤 품종인지 예측해봅니다.
y_pred = knn.predict(X_test)

# 실제 정답(y_test)과 모델의 예측(y_pred)을 비교하여 정확도를 계산합니다.
accuracy = accuracy_score(y_test, y_pred)
print(f"모델의 예측 정확도: {accuracy:.4f}")

# 6. 새로운 데이터 예측해보기
# 새로운 꽃 데이터를 만들어 품종을 예측해봅시다.
# [꽃받침 길이, 꽃받침 너비, 꽃잎 길이, 꽃잎 너비]
new_flower = np.array([[5.0, 3.0, 1.5, 0.2]])
prediction = knn.predict(new_flower)

print(f"새로운 꽃 데이터의 예측 품종: {iris.target_names[prediction][0]}")