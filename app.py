import os
from datetime import datetime, timedelta
import joblib
import pandas as pd

MODEL_PATH = "models/shelf_life_model.joblib"

FOOD_CATEGORIES = [
    "육류(소/돼지)", "가금류(닭/오리)", "수산물/어패류", "유제품(우유/요거트)",
    "잎채소류", "과일류", "달걀/난류", "반찬/조리식품"
]
STORAGE_LOCATIONS = ["신선실(일반선반)", "야채칸", "냉장고 문쪽", "김치냉장고/특선실"]
PACKAGING_TYPES = ["진공포장", "밀폐용기", "원래포장(비닐/팩)", "포장없음(노출)"]


def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[오류] 모델 파일({MODEL_PATH})이 존재하지 않습니다.")
        print("먼저 'python train_model.py'를 실행하여 모델을 학습 및 저장해 주세요.")
        exit(1)
    return joblib.load(MODEL_PATH)


def select_option(prompt, options):
    print(f"\n{prompt}")
    for idx, opt in enumerate(options, 1):
        print(f"  {idx}. {opt}")
    while True:
        try:
            choice = int(input("번호 선택: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
        except ValueError:
            pass
        print("올바른 번호를 입력해 주세요.")


def get_float_input(prompt, min_val, max_val):
    while True:
        try:
            val = float(input(f"{prompt} ({min_val}~{max_val}): "))
            if min_val <= val <= max_val:
                return val
        except ValueError:
            pass
        print(f"{min_val}에서 {max_val} 사이의 숫자를 입력해 주세요.")


def get_user_food_input():
    print("\n" + "=" * 50)
    print(" [식품 및 현재 냉장 보관 정보 입력]")
    print("=" * 50)
    cat = select_option("1. 식품 종류를 선택하세요:", FOOD_CATEGORIES)
    loc = select_option("2. 냉장고 내 보관 위치를 선택하세요:", STORAGE_LOCATIONS)
    pkg = select_option("3. 포장 상태를 선택하세요:", PACKAGING_TYPES)

    opened_str = select_option("4. 개봉 여부를 선택하세요:", ["미개봉", "개봉함"])
    is_opened = 0 if opened_str == "미개봉" else 1

    temp = get_float_input("5. 현재 보관 구역 온도(°C)를 입력하세요", -5.0, 15.0)
    hum = get_float_input("6. 현재 보관 구역 습도(%)를 입력하세요", 30.0, 100.0)
    elapsed = get_float_input("7. 구매/조리 후 경과 일수(일)를 입력하세요", 0.0, 30.0)

    return pd.DataFrame([{
        "food_category": cat,
        "storage_location": loc,
        "packaging_type": pkg,
        "is_opened": is_opened,
        "temperature_c": temp,
        "humidity_pct": hum,
        "days_elapsed": elapsed,
    }])


# [세부 기능 1] 잔여 보관 기한 및 예상 만료일 예측
def feature_1_predict_shelf_life(model, input_df):
    pred_days = max(0.0, float(model.predict(input_df)[0]))
    expiry_date = datetime.now() + timedelta(days=pred_days)

    print("\n" + "-" * 50)
    print(" [기능 1 결과] 냉장 식품 잔여 보관 기한 예측")
    print("-" * 50)
    print(f"• 대상 식품   : {input_df['food_category'].iloc[0]} ({'개봉' if input_df['is_opened'].iloc[0] else '미개봉'})")
    print(f"• 현재 환경   : {input_df['storage_location'].iloc[0]} / {input_df['packaging_type'].iloc[0]} ({input_df['temperature_c'].iloc[0]}°C)")
    print(f"• 예측 잔여일 : 약 {pred_days:.1f}일 남음")
    print(f"• 권장 소비기한: {expiry_date.strftime('%Y년 %m월 %d일')}까지")
    return pred_days


# [세부 기능 2] 최적 보관 조건 변경 시 기한 연장 시뮬레이션
def feature_2_simulate_optimal_storage(model, input_df, current_pred):
    opt_df = input_df.copy()
    cat = opt_df["food_category"].iloc[0]

    # 최적 조건 설정: 채소/과일은 야채칸(3.5°C, 88%), 그 외는 특선실/신선실(0.5°C, 80%) + 밀폐용기
    if cat in ["잎채소류", "과일류"]:
        opt_df["storage_location"] = "야채칸"
        opt_df["temperature_c"] = 3.5
        opt_df["humidity_pct"] = 88.0
    else:
        opt_df["storage_location"] = "김치냉장고/특선실"
        opt_df["temperature_c"] = 0.5
        opt_df["humidity_pct"] = 80.0

    if opt_df["packaging_type"].iloc[0] in ["원래포장(비닐/팩)", "포장없음(노출)"]:
        opt_df["packaging_type"] = "밀폐용기"

    opt_pred = max(0.0, float(model.predict(opt_df)[0]))
    diff = opt_pred - current_pred

    print("\n" + "-" * 50)
    print(" [기능 2 결과] 최적 보관 조건 시뮬레이션")
    print("-" * 50)
    print(f"• 추천 위치   : {opt_df['storage_location'].iloc[0]} (권장 온도 {opt_df['temperature_c'].iloc[0]}°C)")
    print(f"• 추천 포장   : {opt_df['packaging_type'].iloc[0]}")
    print(f"• 변경 시 잔여일: 약 {opt_pred:.1f}일")
    if diff > 0.2:
        print(f"-> 보관 환경 개선 시 약 +{diff:.1f}일 더 신선하게 보관 가능합니다!")
    else:
        print("-> 현재 이미 최적에 가까운 환경에서 보관 중입니다.")


# [세부 기능 3] 신선도 위험 등급 진단 및 식재료 소비 행동 가이드
def feature_3_freshness_action_guide(pred_days, input_df):
    cat = input_df["food_category"].iloc[0]

    print("\n" + "-" * 50)
    print(" [기능 3 결과] 신선도 위험 등급 및 소비 가이드")
    print("-" * 50)
    if pred_days <= 0.5:
        grade = "🔴 [위험 / 폐기 검토]"
        guide = "변질 가능성이 매우 높습니다. 냄새와 색상을 반드시 확인하고 이상 시 즉시 폐기하세요."
    elif pred_days <= 2.0:
        grade = "🟠 [긴급 소비 권장]"
        guide = f"48시간 이내 섭취를 권장합니다. 오늘/내일 식단에서 '{cat}' 활용 요리를 우선 배치하세요."
    elif pred_days <= 5.0:
        grade = "🟡 [주의 / 계획 소비]"
        guide = "신선도가 서서히 저하되는 구간입니다. 소분하여 냉동 보관하거나 주간 식단에 포함하세요."
    else:
        grade = "🟢 [안전 / 양호]"
        guide = "신선 상태가 양호합니다. 현재 온도와 밀폐 상태를 유지해 주세요."

    print(f"• 신선도 등급 : {grade}")
    print(f"• 행동 가이드 : {guide}")


def main():
    model = load_trained_model()
    print("==================================================")
    print("   냉장고 식품 보관 기한 예측 서비스 (FreshGuard AI)  ")
    print("==================================================")

    current_df = None
    current_pred = None

    while True:
        print("\n[메인 메뉴]")
        print("  1. 식품 정보 입력 및 잔여 보관 기한 예측 (기능 1)")
        print("  2. 최적 보관 환경 변경 시 기한 연장 시뮬레이션 (기능 2)")
        print("  3. 신선도 위험 등급 및 식재료 소비 가이드 조회 (기능 3)")
        print("  4. 전체 통합 분석 실행 (기능 1 + 2 + 3 한 번에 보기)")
        print("  0. 프로그램 종료")

        choice = input("\n실행할 메뉴 번호를 입력하세요: ").strip()

        if choice == "0":
            print("프로그램을 종료합니다. 건강한 식생활 되세요!")
            break
        elif choice == "1":
            current_df = get_user_food_input()
            current_pred = feature_1_predict_shelf_life(model, current_df)
        elif choice == "2":
            if current_df is None:
                current_df = get_user_food_input()
                current_pred = max(0.0, float(model.predict(current_df)[0]))
            feature_2_simulate_optimal_storage(model, current_df, current_pred)
        elif choice == "3":
            if current_df is None:
                current_df = get_user_food_input()
                current_pred = max(0.0, float(model.predict(current_df)[0]))
            feature_3_freshness_action_guide(current_pred, current_df)
        elif choice == "4":
            current_df = get_user_food_input()
            current_pred = feature_1_predict_shelf_life(model, current_df)
            feature_2_simulate_optimal_storage(model, current_df, current_pred)
            feature_3_freshness_action_guide(current_pred, current_df)
        else:
            print("잘못된 입력입니다. 0~4 사이의 번호를 선택하세요.")


if __name__ == "__main__":
    main()