from django.shortcuts import render
from .utils import (
    data_scaled,
    calculate_bmi,
    nutrition_target_by_bmi,
    recommend_top_foods,
    daily_calorie_need,
    meal_distribution,
    build_distinct_meal_packages
)

def index(request):
    context = {}

    if request.method == "POST":
        weight = float(request.POST.get("weight"))
        height = float(request.POST.get("height"))

        bmi, category = calculate_bmi(weight, height)
        target = nutrition_target_by_bmi(category)

        top_foods = recommend_top_foods(data_scaled, target, 5)
        daily_cal = daily_calorie_need(category)
        meal_plan = meal_distribution(daily_cal)

        packages = build_distinct_meal_packages(
            data_scaled,
            target,
            meal_plan,
            3
        )

        context = {
            "bmi": bmi,
            "category": category,
            "top_foods": top_foods.to_dict(orient="records"),
            "packages": packages
        }

    return render(request, "index.html", context)
