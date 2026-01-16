import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# ================= LOAD DATA =================
DATA_PATH = "../data/data.json"

nutrient_cols = [
    "energy_kcal",
    "protein_g",
    "carbohydrate_g",
    "fat_g",
    "fiber_g",
    "sodium_mg"
]

data = pd.read_json(DATA_PATH)

scaler = MinMaxScaler()
data_scaled = data.copy()
data_scaled[nutrient_cols] = scaler.fit_transform(data[nutrient_cols])


# ================= BMI =================
def calculate_bmi(weight, height_cm):
    height_m = height_cm / 100
    bmi = weight / (height_m ** 2)

    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"

    return round(bmi, 2), category


def nutrition_target_by_bmi(category):
    targets = {
        "Underweight": [0.8, 0.8, 0.7, 0.6, 0.4, 0.3],
        "Normal": [0.6, 0.6, 0.6, 0.5, 0.6, 0.4],
        "Overweight": [0.4, 0.7, 0.4, 0.3, 0.8, 0.3],
        "Obese": [0.3, 0.8, 0.3, 0.2, 0.9, 0.2],
    }
    return dict(zip(nutrient_cols, targets[category]))


# ================= FILTER =================
def filter_food_by_meal(data, meal):
    if meal == "Pagi":
        return data[data["carbohydrate_g"] > data["protein_g"]]
    elif meal == "Siang":
        return data
    elif meal == "Malam":
        return data[
            (data["protein_g"] >= data["carbohydrate_g"]) &
            (data["energy_kcal"] < data["energy_kcal"].median())
        ]


# ================= RECOMMENDER =================
def recommend_top_foods(data_scaled, target_profile, top_n=5):
    target_vector = np.array(list(target_profile.values())).reshape(1, -1)
    food_vectors = data_scaled[nutrient_cols].values

    similarity = cosine_similarity(food_vectors, target_vector)

    result = data.loc[data_scaled.index].copy()
    result["similarity"] = similarity

    return result.sort_values("similarity", ascending=False).head(top_n)


# ================= CALORIE =================
def daily_calorie_need(category):
    return {
        "Underweight": 2500,
        "Normal": 2100,
        "Overweight": 1800,
        "Obese": 1500
    }[category]


def meal_distribution(total_calorie):
    return {
        "Pagi": total_calorie * 0.30,
        "Siang": total_calorie * 0.40,
        "Malam": total_calorie * 0.30
    }


def calorie_per_gram(energy_kcal):
    return energy_kcal / 100 if energy_kcal > 0 else 0


# ================= MEAL PACKAGE =================
def build_distinct_meal_packages(data_scaled, target, meal_plan, num_packages=3):
    packages = []
    used_foods = set()

    for _ in range(num_packages):
        package = {}

        for meal, cal in meal_plan.items():
            filtered_scaled = filter_food_by_meal(data_scaled, meal)

            candidates = recommend_top_foods(
                filtered_scaled,
                target,
                top_n=10
            )

            chosen = None
            for _, row in candidates.iterrows():
                if row["name"] not in used_foods:
                    chosen = row
                    used_foods.add(row["name"])
                    break

            if chosen is None:
                continue

            kcal_per_g = calorie_per_gram(chosen["energy_kcal"])
            gram = round(cal / kcal_per_g, 1) if kcal_per_g > 0 else 0

            package[meal] = {
                "name": chosen["name"],
                "grams": gram,
                "calories": round(cal, 1)
            }

        packages.append(package)

    return packages
