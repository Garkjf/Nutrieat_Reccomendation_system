import pandas as pd
import numpy as np
import firebase_admin
from firebase_admin import credentials, firestore
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
import re

# 1. INITIALIZE FIREBASE
if not firebase_admin._apps:
    cred = credentials.Certificate("firebase_credentials.json")
    firebase_admin.initialize_app(cred)

db = firestore.client()

# 2. LOAD DATASET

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

missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns in recipe.csv: {missing}")

df = df[required_columns].copy()

df["food"] = df["food"].astype(str).str.strip()
text_cols = ["ingredients", "directions", "url", "prep_time", "cook_time", "total_time", "category", "yield"]
for col in text_cols:
    df[col] = df[col].fillna("").astype(str)

numeric_cols = ["Caloric Value", "Protein", "Fat", "Carbohydrates", "Sugars", "Calcium", "rating"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

df = df[df["food"] != ""].drop_duplicates(subset=["food"]).reset_index(drop=True)

features = [
    "Caloric Value", "Protein", "Fat",
    "Carbohydrates", "Sugars", "Calcium"
]

def build_pattern(words):
    escaped = [re.escape(str(w).strip().lower()) for w in words if str(w).strip()]
    return r"\b(?:%s)\b" % "|".join(escaped)

def augment_dataset(df):
    df = df.copy()

    text_parts = []

    for col in ["food", "ingredients", "category"]:
        if col in df.columns:
            text_parts.append(df[col].fillna("").astype(str).str.lower().str.strip())

    if text_parts:
        text = text_parts[0]
        for part in text_parts[1:]:
            text = text + " " + part
    else:
        text = pd.Series([""] * len(df), index=df.index)

    haram_items = [
        "pork", "bacon", "ham", "lard", "pepperoni", "salami",
        "wine", "beer", "rum", "brandy", "whisky", "vodka", "alcohol",
        "gelatin", "gelatine", "mirin", "marsala"
    ]

    land_meat = [
        "chicken", "mutton", "lamb", "beef", "veal", "turkey", "duck",
        "meat", "meatball", "sausage", "burger", "hot dog", "bolognese"
    ]

    seafood = [
        "fish", "prawn", "prawns", "shrimp", "crab", "lobster",
        "tuna", "salmon", "sardine", "anchovy", "mackerel", "seafood"
    ]

    animal_byproducts = [
        "egg", "eggs", "milk", "cheese", "cream", "butter", "ghee",
        "yogurt", "yoghurt", "custard", "ice cream", "mayo",
        "mayonnaise", "honey"
    ]

    dairy_items = [
        "milk", "cheese", "cream", "butter", "ghee",
        "yogurt", "yoghurt", "custard", "mayo", "mayonnaise"
    ]
    egg_items = ["egg", "eggs", "omelette", "omelet"]
    gluten_items = [
        "wheat", "bread", "bun", "cake", "biscuit", "cookie",
        "pasta", "spaghetti", "noodle", "naan", "flour"
    ]
    nut_items = ["peanut", "almond", "cashew", "walnut", "pistachio", "hazelnut", "nut"]
    soy_items = ["soy", "soya", "soybean", "tofu"]
    shellfish_items = ["prawn", "prawns", "shrimp", "crab", "lobster"]
    fish_items = ["fish", "tuna", "salmon", "sardine", "anchovy", "mackerel"]

    has_haram = text.str.contains(build_pattern(haram_items), regex=True, na=False)
    has_seafood = text.str.contains(build_pattern(seafood), regex=True, na=False)
    has_land_meat = text.str.contains(build_pattern(land_meat), regex=True, na=False)
    has_byproducts = text.str.contains(build_pattern(animal_byproducts), regex=True, na=False)

    df["is_halal"] = ~has_haram
    df["is_seafood"] = has_seafood
    df["has_land_meat"] = has_land_meat
    df["has_byproducts"] = has_byproducts

    df["is_pescatarian"] = ~df["has_land_meat"]
    df["is_vegetarian"] = ~(df["has_land_meat"] | df["is_seafood"])
    df["is_vegan"] = ~(df["has_land_meat"] | df["is_seafood"] | df["has_byproducts"])

    df["has_dairy"] = text.str.contains(build_pattern(dairy_items), regex=True, na=False)
    df["has_egg"] = text.str.contains(build_pattern(egg_items), regex=True, na=False)
    df["has_gluten"] = text.str.contains(build_pattern(gluten_items), regex=True, na=False)
    df["has_nuts"] = text.str.contains(build_pattern(nut_items), regex=True, na=False)
    df["has_soy"] = text.str.contains(build_pattern(soy_items), regex=True, na=False)
    df["has_shellfish"] = text.str.contains(build_pattern(shellfish_items), regex=True, na=False)
    df["has_fish"] = text.str.contains(build_pattern(fish_items), regex=True, na=False)


    df["is_keto"] = (
        (df["Carbohydrates"] <= 12) &
        (df["Sugars"] <= 6) &
        (df["Fat"] >= np.maximum(df["Protein"] * 0.5, 3))
    )

    df["is_low_sugar"] = df["Sugars"] <= df["Sugars"].quantile(0.35)
    df["is_low_carb"] = df["Carbohydrates"] <= df["Carbohydrates"].quantile(0.35)
    df["is_calcium_rich"] = df["Calcium"] >= df["Calcium"].quantile(0.65)
    df["is_high_protein"] = df["Protein"] >= df["Protein"].quantile(0.65)
    df["is_light_meal"] = df["Caloric Value"] <= df["Caloric Value"].quantile(0.40)
    df["is_filling_meal"] = df["Caloric Value"] >= df["Caloric Value"].quantile(0.60)

    return df

df = augment_dataset(df)

scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(df[features])
df_scaled = pd.DataFrame(scaled_values, columns=features, index=df.index)
df_scaled["food"] = df["food"].values

# 3. FIRESTORE USER HISTORY
def get_real_user_matrix(dataset_foods):
    """Fetches real user history from Firestore to find community preferences."""
    users_ref = db.collection('users').stream()
    data = []

    for user in users_ref:
        user_id = user.id
        foods_ref = db.collection('users').document(user_id).collection('food_entries').stream()

        user_foods = {}
        for food in foods_ref:
            food_dict = food.to_dict()
            food_name = food_dict.get('name')
            if food_name:
                user_foods[food_name] = user_foods.get(food_name, 0) + 1

        if user_foods:
            user_foods['user_id'] = user_id
            data.append(user_foods)

    if not data:
        return pd.DataFrame(columns=dataset_foods)

    matrix_df = pd.DataFrame(data).set_index('user_id').fillna(0)

    # Fast reindex instead of inserting columns one by one
    matrix_df = matrix_df.reindex(columns=dataset_foods, fill_value=0)

    return matrix_df.copy()

# 4. GOAL LOGIC
def get_goal_weights(goal, intensity="Steady"):
    weights = {feat: 1.0 for feat in features}
    intensity_map = {"Maintenance": 0.5, "Steady": 1.0, "Aggressive": 1.5}
    i_val = intensity_map.get(intensity, 1.0)

    if goal == "Weight Loss":
        weights.update({
            "Caloric Value": 1.0 / (1.0 + i_val * 2),
            "Sugars": 1.0 / (1.0 + i_val * 5),
            "Protein": 1.0 + (i_val * 0.8),
            "Fat": 0.8,
            "Carbohydrates": 1.0 - (i_val * 0.2)
        })
    elif goal == "Muscle Gain":
        weights.update({
            "Protein": 1.5 + (i_val * 1.0),
            "Caloric Value": 1.2 + (i_val * 0.3),
            "Carbohydrates": 1.2
        })
    elif goal == "Keto":
        weights.update({
            "Fat": 2.5 * i_val,
            "Carbohydrates": 0.1,
            "Sugars": 0.0
        })

    return weights

def build_user_target_vector(goal, nutrition_focus=None, meal_size=None):
    target = {
        "Caloric Value": float(df_scaled["Caloric Value"].mean()),
        "Protein": float(df_scaled["Protein"].mean()),
        "Fat": float(df_scaled["Fat"].mean()),
        "Carbohydrates": float(df_scaled["Carbohydrates"].mean()),
        "Sugars": float(df_scaled["Sugars"].mean()),
        "Calcium": float(df_scaled["Calcium"].mean())
    }

    if goal == "Weight Loss":
        target["Caloric Value"] = float(df_scaled["Caloric Value"].quantile(0.25))
        target["Sugars"] = float(df_scaled["Sugars"].quantile(0.20))
        target["Protein"] = float(df_scaled["Protein"].quantile(0.70))
    elif goal == "Muscle Gain":
        target["Protein"] = float(df_scaled["Protein"].quantile(0.85))
        target["Caloric Value"] = float(df_scaled["Caloric Value"].quantile(0.70))
        target["Carbohydrates"] = float(df_scaled["Carbohydrates"].quantile(0.65))
    elif goal == "Keto":
        target["Fat"] = float(df_scaled["Fat"].quantile(0.85))
        target["Carbohydrates"] = float(df_scaled["Carbohydrates"].quantile(0.10))
        target["Sugars"] = float(df_scaled["Sugars"].quantile(0.10))

    if nutrition_focus == "Low Sugar":
        target["Sugars"] = float(df_scaled["Sugars"].quantile(0.10))
    elif nutrition_focus == "Low Carb":
        target["Carbohydrates"] = float(df_scaled["Carbohydrates"].quantile(0.10))
    elif nutrition_focus == "Calcium Rich":
        target["Calcium"] = float(df_scaled["Calcium"].quantile(0.85))
    elif nutrition_focus == "High Protein":
        target["Protein"] = float(df_scaled["Protein"].quantile(0.85))

    if meal_size == "Light":
        target["Caloric Value"] = float(df_scaled["Caloric Value"].quantile(0.20))
    elif meal_size == "Filling":
        target["Caloric Value"] = float(df_scaled["Caloric Value"].quantile(0.80))

    return np.array([
        target["Caloric Value"],
        target["Protein"],
        target["Fat"],
        target["Carbohydrates"],
        target["Sugars"],
        target["Calcium"]
    ]).reshape(1, -1)

def get_content_scores(target_food, weights_dict, filtered_scaled_df, user_target_vector=None):
    w_vec = np.array([weights_dict.get(f, 1.0) for f in features])

    model_knn = NearestNeighbors(metric="cosine", algorithm="brute")
    model_knn.fit(filtered_scaled_df[features])

    if user_target_vector is not None:
        target_profile = user_target_vector
    elif target_food in df["food"].values:
        target_idx = df[df["food"] == target_food].index[0]
        target_profile = df_scaled.loc[target_idx, features].values.reshape(1, -1)
    else:
        target_profile = build_user_target_vector(goal="General Health")

    _, indices = model_knn.kneighbors(target_profile, n_neighbors=min(20, len(filtered_scaled_df)))
    neighbor_df = filtered_scaled_df.iloc[indices.flatten()]

    weighted_data = neighbor_df[features].values * w_vec
    weighted_target = target_profile * w_vec

    sim_scores = cosine_similarity(weighted_target, weighted_data).flatten()
    return dict(zip(neighbor_df["food"], sim_scores))

def get_history_scores(user_id, filtered_foods):
    try:
        user_matrix = get_real_user_matrix(df["food"].tolist())

        if user_matrix.empty or user_id not in user_matrix.index:
            return {food: 0.0 for food in filtered_foods}

        model_users = NearestNeighbors(metric="cosine", algorithm="brute")
        model_users.fit(user_matrix.values)

        user_vector = user_matrix.loc[user_id].values.reshape(1, -1)
        n_neighbors = min(5, len(user_matrix))
        _, indices = model_users.kneighbors(user_vector, n_neighbors=n_neighbors)

        neighbor_ids = [user_matrix.index[i] for i in indices.flatten() if user_matrix.index[i] != user_id]
        similar_users = user_matrix.loc[neighbor_ids] if neighbor_ids else pd.DataFrame(columns=user_matrix.columns)

        food_scores = {}
        for food in filtered_foods:
            if food in similar_users.columns and not similar_users.empty:
                food_scores[food] = float(similar_users[food].sum())
            else:
                food_scores[food] = 0.0

        max_score = max(food_scores.values()) if food_scores else 0.0
        if max_score > 0:
            food_scores = {k: v / max_score for k, v in food_scores.items()}

        return food_scores

    except Exception as e:
        print(f"HISTORY SCORE ERROR: {e}")
        return {food: 0.0 for food in filtered_foods}

def generate_reason(row, survey_data):
    reasons = []
    goal = survey_data.get("goal")

    if goal == "Muscle Gain" and row["Protein"] >= 20:
        reasons.append("High protein for muscle support")
    elif goal == "Weight Loss" and row["Caloric Value"] <= 400:
        reasons.append("Lower calorie option")
    elif goal == "Keto" and row["Carbohydrates"] <= 12:
        reasons.append("Lower carb for keto preference")

    if row["is_halal"] and survey_data.get("is_halal") == "Halal Only":
        reasons.append("Matches halal filter")
    if survey_data.get("nutrition_focus") == "High Protein" and row["Protein"] >= df["Protein"].quantile(0.65):
        reasons.append("High protein choice")
    if survey_data.get("nutrition_focus") == "Calcium Rich" and row["Calcium"] >= df["Calcium"].quantile(0.65):
        reasons.append("Good calcium source")

    return " • ".join(reasons) if reasons else "Good nutritional match"

# 5. MAIN RECOMMENDER
def hybrid_recommendation(user_id, last_food, goal, survey_data, alpha=0.6, top_n=5):
    f_df = df.copy()

    diet_type = survey_data.get("diet_type", "Everything")
    base_pref = survey_data.get("base", "Everything")
    is_halal = survey_data.get("is_halal", "No Preference")
    nutrition_focus = survey_data.get("nutrition_focus")
    meal_size = survey_data.get("meal_size")
    allergies = survey_data.get("allergens", [])

    if nutrition_focus == "Low Sugar":
        f_df = f_df[f_df["Sugars"] <= f_df["Sugars"].quantile(0.4)]
    elif nutrition_focus == "Low Carb":
        f_df = f_df[f_df["Carbohydrates"] <= f_df["Carbohydrates"].quantile(0.4)]
    elif nutrition_focus == "Calcium Rich":
        f_df = f_df[f_df["Calcium"] >= f_df["Calcium"].quantile(0.6)]
    elif nutrition_focus == "High Protein":
        f_df = f_df[f_df["Protein"] >= f_df["Protein"].quantile(0.6)]

    if meal_size == "Light":
        f_df = f_df[f_df["Caloric Value"] <= f_df["Caloric Value"].quantile(0.4)]
    elif meal_size == "Filling":
        f_df = f_df[f_df["Caloric Value"] >= f_df["Caloric Value"].quantile(0.6)]

    if diet_type == "Vegan":
        f_df = f_df[f_df["is_vegan"] == True]
    elif diet_type == "Vegetarian":
        f_df = f_df[f_df["is_vegetarian"] == True]
    elif diet_type == "Pescatarian":
        f_df = f_df[f_df["is_pescatarian"] == True]

    if base_pref == "Plant-based":
        f_df = f_df[f_df["is_vegan"] == True]
    elif base_pref and base_pref != "Everything":
        mask = (
            f_df["food"].str.contains(base_pref, case=False, na=False) |
            f_df["ingredients"].str.contains(base_pref, case=False, na=False) |
            f_df["category"].str.contains(base_pref, case=False, na=False)
        )
        if mask.any():
            f_df = f_df[mask]

    if is_halal == "Halal Only":
        f_df = f_df[f_df["is_halal"] == True]

    if "Dairy" in allergies:
        f_df = f_df[f_df["has_dairy"] == False]
    if "Egg" in allergies:
        f_df = f_df[f_df["has_egg"] == False]
    if "Gluten" in allergies:
        f_df = f_df[f_df["has_gluten"] == False]
    if "Nuts" in allergies:
        f_df = f_df[f_df["has_nuts"] == False]
    if "Soy" in allergies:
        f_df = f_df[f_df["has_soy"] == False]
    if "Fish" in allergies:
        f_df = f_df[f_df["has_fish"] == False]
    if "Shellfish" in allergies:
        f_df = f_df[f_df["has_shellfish"] == False]

    if f_df.empty:
        return []

    f_scaled = df_scaled.loc[f_df.index]
    intensity = survey_data.get("intensity", "Steady")
    weights = get_goal_weights(goal, intensity)

    user_target_vector = build_user_target_vector(
        goal=goal,
        nutrition_focus=nutrition_focus,
        meal_size=meal_size
    )

    content_scores = get_content_scores(
        last_food,
        weights,
        f_scaled,
        user_target_vector=user_target_vector
    )

    history_scores = get_history_scores(user_id, f_df["food"].tolist())

    results = []
    for food in f_df["food"]:
        c_val = content_scores.get(food, 0.0)
        h_val = history_scores.get(food, 0.0)
        c_val = 0.0 if np.isnan(c_val) else float(c_val)
        h_val = 0.0 if np.isnan(h_val) else float(h_val)
        c_val_clean = 0.0 if np.isnan(c_val) else float(c_val)
        final_score = (alpha * c_val) + ((1 - alpha) * h_val)
        

        row = f_df[f_df["food"] == food].iloc[0]
        results.append({
            "food": food,
            "final_score": final_score,
            "survey_score": c_val_clean,
            "calories": float(row["Caloric Value"]),
            "protein": float(row["Protein"]),
            "fat": float(row["Fat"]),
            "carbs": float(row["Carbohydrates"]),
            "sugar": float(row["Sugars"]),
            "calcium": float(row["Calcium"]),
            "ingredients": row["ingredients"],
            "directions": row["directions"],
            "total_time": row["total_time"],
            "prep_time": row["prep_time"],
            "cook_time": row["cook_time"],
            "rating": float(row["rating"]),
            "url": row["url"],
            "category": row["category"],
            "yield": row["yield"],
            "reason": generate_reason(row, survey_data)
        })

    sorted_results = sorted(results, key=lambda x: x["final_score"], reverse=True)[:top_n]
    return sorted_results

def recommend(user_id, last_food, goal, survey_data):
    try:
        return hybrid_recommendation(user_id, last_food, goal, survey_data)
    except Exception as e:
        print(f"RECOMMENDATION ERROR: {e}")
        return {"error": str(e)}