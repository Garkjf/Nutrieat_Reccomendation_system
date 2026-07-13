from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import traceback
from model import recommend

app = Flask(__name__)
CORS(app)

# 1. LOAD DATASET
df = pd.DataFrame()

try:
    raw_df = pd.read_csv("recipe.csv")

    rename_map = {
        "name": "food",
        "calories": "Caloric Value",
        "protein_g": "Protein",
        "fat_g": "Fat",
        "carbohydrates_g": "Carbohydrates",
        "sugars_g": "Sugars",
        "calcium_mg": "Calcium",
        "prep": "prep_time",
        "cook": "cook_time",
        "total": "total_time"
    }

    df = raw_df.rename(columns=rename_map).copy()

    required_columns = [
        "food", "Caloric Value", "Protein", "Fat",
        "Carbohydrates", "Sugars", "Calcium",
        "ingredients", "directions", "rating", "url",
        "prep_time", "cook_time", "total_time", "category", "yield"
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in recipe.csv: {missing}")

    df = df[required_columns].copy()
    df["food"] = df["food"].astype(str).str.strip()

    numeric_cols = ["Caloric Value", "Protein", "Fat", "Carbohydrates", "Sugars", "Calcium", "rating"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for col in ["ingredients", "directions", "url", "prep_time", "cook_time", "total_time", "category", "yield"]:
        df[col] = df[col].fillna("").astype(str)

    df = df[df["food"] != ""].drop_duplicates(subset="food").reset_index(drop=True)

    print("--- [SUCCESS] recipe.csv loaded successfully! ---")

except Exception as e:
    print(f"--- [ERROR] Failed to load recipe.csv: {e} ---")


# 2. HEALTH CHECK
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "online",
        "engine": "NutriEat AI",
        "model": "hybrid_recipe_model",
        "dataset": "recipe.csv",
        "dataset_size": int(len(df)) if not df.empty else 0
    })


# 3. FEATURED RECIPES
@app.route("/get_featured", methods=["GET"])
def get_featured():
    try:
        if df.empty:
            return jsonify({"error": "Dataset not loaded"}), 500

        sample_size = min(8, len(df))
        picks = df.sample(sample_size)

        results = []
        for _, row in picks.iterrows():
            results.append({
                "name": str(row["food"]),
                "food": str(row["food"]),
                "calories": float(row["Caloric Value"]),
                "protein": float(row["Protein"]),
                "fat": float(row["Fat"]),
                "carbs": float(row["Carbohydrates"]),
                "sugar": float(row["Sugars"]),
                "calcium": float(row["Calcium"]),
                "rating": float(row["rating"]),
                "ingredients": str(row["ingredients"]),
                "directions": str(row["directions"]),
                "total_time": str(row["total_time"]),
                "prep_time": str(row["prep_time"]),
                "cook_time": str(row["cook_time"]),
                "url": str(row["url"]),
                "category": str(row["category"]),
                "yield": str(row["yield"])
            })

        return jsonify(results)

    except Exception as e:
        print(f"Featured Error: {e}")
        print(traceback.format_exc())
        return jsonify({"error": "Failed to fetch featured recipes"}), 500

# 4. SEARCH DATASET
@app.route("/search_dataset", methods=["GET"])
def search():
    try:
        if df.empty:
            return jsonify([])

        query = request.args.get("q", "").strip().lower()
        if not query:
            return jsonify([])

        matches = df[
            df["food"].str.contains(query, case=False, na=False) |
            df["ingredients"].str.contains(query, case=False, na=False) |
            df["category"].str.contains(query, case=False, na=False)
        ].head(10)

        results = []
        for _, row in matches.iterrows():
            results.append({
                "name": str(row["food"]),
                "food": str(row["food"]),
                "calories": float(row["Caloric Value"]),
                "protein": float(row["Protein"]),
                "fat": float(row["Fat"]),
                "carbs": float(row["Carbohydrates"]),
                "sugar": float(row["Sugars"]),
                "calcium": float(row["Calcium"]),
                "rating": float(row["rating"]),
                "ingredients": str(row["ingredients"]),
                "directions": str(row["directions"]),
                "total_time": str(row["total_time"]),
                "url": str(row["url"]),
                "category": str(row["category"])
            })

        return jsonify(results)

    except Exception as e:
        print(f"Search Error: {e}")
        print(traceback.format_exc())
        return jsonify({"error": "Search failed"}), 500

# 5. RECOMMENDATION
@app.route("/recommend", methods=["GET"])
def get_recommendation():
    print("\n--- [NEW REQUEST] Incoming Recommendation ---")
    print(f"Params received: {request.args.to_dict(flat=False)}")

    try:
        user_id = request.args.get("user_id", "default_user")
        last_food = request.args.get("food", "")
        goal = request.args.get("goal", "General Health")

        allergens = request.args.getlist("allergens")
        if not allergens:
            allergens_raw = request.args.get("allergens", "")
            if allergens_raw:
                allergens = [a.strip() for a in allergens_raw.split(",") if a.strip()]

        survey_data = {
            "goal": goal,
            "intensity": request.args.get("intensity", "Steady"),
            "diet_type": request.args.get("diet_type", "Everything"),
            "is_halal": request.args.get("is_halal", "No Preference"),
            "base": request.args.get("base", "Everything"),
            "nutrition_focus": request.args.get("nutrition_focus", ""),
            "meal_size": request.args.get("meal_size", ""),
            "allergens": allergens
        }

        results = recommend(user_id, last_food, goal, survey_data)

        if isinstance(results, dict) and "error" in results:
            return jsonify(results), 500

        print(f"--- [SUCCESS] Recommendations generated: {len(results)} items ---")
        return jsonify(results)

    except Exception as e:
        print("--- [CRITICAL ERROR] AI Model Failed ---")
        print(traceback.format_exc())
        return jsonify({
            "error": "AI Processing Failed",
            "details": str(e)
        }), 500

# 6. GET ALL RECIPES
@app.route("/get_all_recipes", methods=["GET"])
def get_all_recipes():
    try:
        if df.empty:
            return jsonify([])

        samples = df.sample(n=min(20, len(df)))
        results = []

        for _, row in samples.iterrows():
            results.append({
                "food": str(row["food"]),
                "ingredients": str(row["ingredients"]),
                "directions": str(row["directions"]),
                "total_time": str(row["total_time"]),
                "prep_time": str(row["prep_time"]),
                "cook_time": str(row["cook_time"]),
                "url": str(row["url"]),
                "rating": float(row["rating"]),
                "calories": float(row["Caloric Value"]),
                "protein": float(row["Protein"]),
                "fat": float(row["Fat"]),
                "carbs": float(row["Carbohydrates"]),
                "sugar": float(row["Sugars"]),
                "calcium": float(row["Calcium"]),
                "category": str(row["category"]),
                "yield": str(row["yield"])
            })

        return jsonify(results)

    except Exception as e:
        print(f"Recipe Error: {e}")
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)