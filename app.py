
import joblib
import pandas as pd
import math

# 학습된 모델 불러오기
saved = joblib.load("model.joblib")
model = saved["model"]
features = saved["features"]

print("=" * 50)
print("공공자전거 대여량 예측 시스템")
print("=" * 50)


# 사용자 입력 받기
def get_user_data():

    print("\n[기본 정보 입력]")

    year = int(input("연도 (2011 또는 2012): "))
    month = int(input("월 (1~12): "))
    hour = int(input("시간 (0~23): "))
    weekday = int(input("요일 (일요일 0 ~ 토요일 6): "))

    holiday = int(input("공휴일인가요? (0: 아니오, 1: 예): "))
    workingday = int(input("근무일인가요? (0: 아니오, 1: 예): "))

    print("\n[날씨 정보 입력]")
    print("1. 맑음 또는 약간 흐림")
    print("2. 안개 또는 흐림")
    print("3. 가벼운 비 또는 눈")
    print("4. 심한 비 또는 눈")

    weather = int(input("날씨 번호 (1~4): "))

    temp = float(input("기온 (섭씨): "))
    atemp = float(input("체감온도 (섭씨): "))
    hum = float(input("습도 (0~100%): "))
    windspeed = float(input("풍속 (km/h): "))

    # 데이터셋의 계절 구분
    season = (month - 1) // 3 + 1

    # 데이터셋에 맞는 숫자로 변환
    values = {
        "season": season,
        "yr": year - 2011,
        "mnth": month,
        "hr": hour,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weather,
        "temp": temp / 41,
        "atemp": atemp / 50,
        "hum": hum / 100,
        "windspeed": windspeed / 67
    }

    return pd.DataFrame([values], columns=features)


# 예측 기능
def predict_bikes(input_data):

    result = model.predict(input_data)[0]

    return max(0, round(result))


# 기능 1: 자전거 대여량 예측
def feature1():

    print("\n[기능 1] 자전거 대여량 예측")

    data = get_user_data()
    result = predict_bikes(data)

    print("\n예상 자전거 대여량:", result, "대")


# 기능 2: 날씨별 대여량 비교
def feature2():

    print("\n[기능 2] 날씨별 자전거 대여량 비교")

    data = get_user_data()

    weather_names = {
        1: "맑음",
        2: "안개 또는 흐림",
        3: "가벼운 비 또는 눈",
        4: "심한 비 또는 눈"
    }

    for weather in range(1, 5):

        data.loc[0, "weathersit"] = weather

        result = predict_bikes(data)

        print(weather_names[weather], ":", result, "대")


# 기능 3: 필요한 자전거 수량 추천
def feature3():

    print("\n[기능 3] 자전거 운영 수량 추천")

    data = get_user_data()

    predicted = predict_bikes(data)

    # 예상 대여량보다 15% 여유 있게 준비
    recommended = math.ceil(predicted * 1.15)

    print("\n예상 대여량:", predicted, "대")
    print("권장 준비 자전거:", recommended, "대")
    print("추가 확보 수량:", recommended - predicted, "대")

    print("\n※ 15%는 운영을 위한 예비 수량 기준입니다.")


# 메인 메뉴
while True:

    print("\n" + "=" * 50)
    print("원하는 기능을 선택하세요.")
    print("=" * 50)

    print("1. 자전거 대여량 예측")
    print("2. 날씨별 대여량 비교")
    print("3. 자전거 운영 수량 추천")
    print("0. 프로그램 종료")

    choice = input("\n메뉴 번호: ")

    if choice == "1":
        feature1()

    elif choice == "2":
        feature2()

    elif choice == "3":
        feature3()

    elif choice == "0":
        print("프로그램을 종료합니다.")
        break

    else:
        print("잘못된 번호입니다. 다시 선택해 주세요.")
  