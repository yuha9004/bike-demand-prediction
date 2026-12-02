import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import pandas as pd
import os

print("=" * 50)
print("공공자전거 대여량 데이터 분석 시작")
print("=" * 50)

# 1. 데이터 파일 위치 확인
file_path = "data/hour.csv"

if not os.path.exists(file_path):
    print("데이터 파일을 찾을 수 없습니다.")
    print("data 폴더 안에 hour.csv가 있는지 확인하세요.")
    exit()

# 2. CSV 데이터 불러오기
data = pd.read_csv(file_path)

print("\n[1] 데이터 불러오기 성공!")

# 3. 데이터의 크기 확인
print("\n[2] 데이터 크기")
print("행과 열의 개수:", data.shape)

# 4. 데이터의 앞부분 확인
print("\n[3] 데이터 앞부분 5개")
print(data.head())

# 5. 데이터의 전체 정보 확인
print("\n[4] 데이터 정보")
data.info()

# 6. 비어 있는 데이터 확인
print("\n[5] 결측치 확인")
print(data.isnull().sum())

# 7. 중복 데이터 확인
print("\n[6] 중복 데이터 개수")
print(data.duplicated().sum())

# 8. 자전거 대여량 통계 확인
print("\n[7] 자전거 대여량 통계")
print(data["cnt"].describe())

print("\n" + "=" * 50)
print("데이터 분석 기초 확인 완료!")
print("=" * 50)

# =====================================
# 10. 머신러닝 모델 학습
# =====================================

print("\n===== 머신러닝 모델 학습 시작 =====")

# 1. 예측에 사용할 데이터 선택
features = [
    "season", "yr", "mnth", "hr",
    "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp",
    "hum", "windspeed"
]

# 2. 입력 데이터와 정답 데이터 분리
X = data[features]
y = data["cnt"]

# casual, registered는 cnt를 구성하는 값이므로
# 예측 입력에서 제외하여 데이터 누출 방지

# 3. 학습용 데이터와 테스트용 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("학습 데이터:", X_train.shape)
print("테스트 데이터:", X_test.shape)

# 4. 두 가지 회귀 모델 준비
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
}

# 5. 모델 학습 및 성능 비교
best_model = None
best_score = -float("inf")
best_name = ""

for name, model in models.items():

    print("\n모델 학습:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("R2 점수:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

# 6. 가장 성능이 좋은 모델 저장
joblib.dump(
    {"model": best_model, "features": features},
    "model.joblib"
)

print("\n===== 학습 완료 =====")
print("선택된 모델:", best_name)
print("최종 R2 점수:", round(best_score, 4))
print("모델 저장 완료: model.joblib")
  