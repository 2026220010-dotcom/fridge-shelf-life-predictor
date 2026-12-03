import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. 데이터셋 준비 (공개 FoodKeeper 기준 기반 현실적 데이터 생성 및 저장)
def prepare_dataset(csv_path="data/food_shelf_life.csv", n_samples=1500):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    np.random.seed(42)

    # 식품군별 기본 기준 보관일(4°C, 밀폐, 미개봉 기준) 및 기본 단가(원)
    food_specs = {
        "육류(소/돼지)": {"base_days": 5.0, "temp_sens": 0.45},
        "가금류(닭/오리)": {"base_days": 3.5, "temp_sens": 0.55},
        "수산물/어패류": {"base_days": 2.5, "temp_sens": 0.65},
        "유제품(우유/요거트)": {"base_days": 10.0, "temp_sens": 0.35},
        "잎채소류": {"base_days": 6.0, "temp_sens": 0.30},
        "과일류": {"base_days": 9.0, "temp_sens": 0.25},
        "달걀/난류": {"base_days": 21.0, "temp_sens": 0.20},
        "반찬/조리식품": {"base_days": 4.5, "temp_sens": 0.40},
    }

    categories = list(food_specs.keys())
    storage_locs = ["신선실(일반선반)", "야채칸", "냉장고 문쪽", "김치냉장고/특선실"]
    packaging_types = ["진공포장", "밀폐용기", "원래포장(비닐/팩)", "포장없음(노출)"]

    rows = []
    for _ in range(n_samples):
        cat = np.random.choice(categories)
        loc = np.random.choice(storage_locs)
        pkg = np.random.choice(packaging_types)
        is_opened = np.random.choice([0, 1], p=[0.6, 0.4])  # 0: 미개봉, 1: 개봉

        # 보관 위치에 따른 실제 온도(°C) 및 습도(%) 분포
        if loc == "김치냉장고/특선실":
            temp = np.random.uniform(-1.0, 2.0)
            humidity = np.random.uniform(75, 90)
        elif loc == "신선실(일반선반)":
            temp = np.random.uniform(2.0, 5.5)
            humidity = np.random.uniform(60, 80)
        elif loc == "야채칸":
            temp = np.random.uniform(3.0, 7.0)
            humidity = np.random.uniform(80, 95)
        else:  # 냉장고 문쪽 (온도 변동 큼)
            temp = np.random.uniform(5.0, 10.0)
            humidity = np.random.uniform(50, 75)

        days_elapsed = np.random.randint(0, 8)  # 구매 후 경과일

        # 잔여 보관 기한(일) 계산 물리/생물학 근사 모델
        base = food_specs[cat]["base_days"]
        sens = food_specs[cat]["temp_sens"]

        # 온도 페널티: 기준 3°C보다 높으면 부패 가속, 낮으면 연장
        temp_factor = np.exp(-sens * (temp - 3.0) / 5.0)
        # 포장 계수
        pkg_factor = {"진공포장": 1.35, "밀폐용기": 1.15, "원래포장(비닐/팩)": 1.0, "포장없음(노출)": 0.7}[pkg]
        # 개봉 여부 계수
        open_factor = 0.65 if is_opened == 1 else 1.0
        # 습도 보정 (채소/과일은 고습도 유리, 육류/조리식품은 과습 불리)
        if cat in ["잎채소류", "과일류"]:
            hum_factor = 1.0 + (humidity - 75) * 0.004
        else:
            hum_factor = 1.0 - max(0, humidity - 80) * 0.005

        total_shelf_life = base * temp_factor * pkg_factor * open_factor * hum_factor
        remaining_days = max(0.0, total_shelf_life - days_elapsed + np.random.normal(0, 0.35))

        rows.append({
            "food_category": cat,
            "storage_location": loc,
            "packaging_type": pkg,
            "is_opened": is_opened,
            "temperature_c": round(temp, 1),
            "humidity_pct": round(humidity, 1),
            "days_elapsed": days_elapsed,
            "remaining_days": round(remaining_days, 2)
        })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[데이터 준비 완료] 총 {len(df)}건 저장 -> {csv_path}")
    return df

# 2. 데이터 전처리 및 모델 학습/비교/튜닝
def train_and_evaluate():
    df = prepare_dataset()

    X = df.drop(columns=["remaining_days"])
    y = df["remaining_days"]

    categorical_cols = ["food_category", "storage_location", "packaging_type"]
    numeric_cols = ["is_opened", "temperature_c", "humidity_pct", "days_elapsed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    # 여러 회귀 알고리즘 비교
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    print("\n=== [1단계] 알고리즘별 기본 성능 비교 ===")
    for name, reg in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        print(f"- {name:18s} | R2: {r2:.4f} ({r2*100:.1f}%) | MAE: {mae:.3f}일 | RMSE: {rmse:.3f}일")

    # 최고 성능 후보군(Gradient Boosting) 하이퍼파라미터 튜닝
    print("\n=== [2단계] Gradient Boosting 하이퍼파라미터 튜닝 (GridSearchCV) ===")
    gb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(random_state=42)),
        ]
    )

    param_grid = {
        "regressor__n_estimators": [100, 200],
        "regressor__max_depth": [3, 5],
        "regressor__learning_rate": [0.05, 0.1],
    }

    grid_search = GridSearchCV(gb_pipeline, param_grid, cv=5, scoring="r2", n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    final_r2 = r2_score(y_test, y_pred)
    final_mae = mean_absolute_error(y_test, y_pred)
    final_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"최적 하이퍼파라미터: {grid_search.best_params_}")
    print(f"최종 테스트 R2 정확도: {final_r2:.4f} ({final_r2*100:.2f}%)")
    print(f"최종 MAE(평균절대오차): {final_mae:.3f}일 | RMSE: {final_rmse:.3f}일")

    if final_r2 < 0.80:
        raise ValueError("목표 정확도(80%) 미달! 피처 엔지니어링 재검토 필요.")

    # 3. joblib을 이용한 모델 저장
    os.makedirs("models", exist_ok=True)
    model_path = "models/shelf_life_model.joblib"
    joblib.dump(best_model, model_path)
    print(f"\n[모델 저장 완료] {model_path} (과제 요구사항 R2 >= 0.80 충족)")

if __name__ == "__main__":
    train_and_evaluate()