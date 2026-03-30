import pickle
from pathlib import Path
from datetime import datetime

import pandas as pd
from flask import Flask, jsonify, render_template, request
from joblib import load

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
WATER_UNIT = "L/m2/day"

potato_model = pickle.load(open(BASE_DIR / "potato_model.pkl", "rb"))
columns = pickle.load(open(BASE_DIR / "crop_columns.pkl", "rb"))
transformer = load(filename=BASE_DIR / "potato_transformer.joblib")
raw_df = pd.read_csv(BASE_DIR / "selected_crops_temp.csv")
PREDICTION_HISTORY = []
MAX_HISTORY = 500

IRRIGATION_KNOWLEDGE = [
    {
        "title": "Critical potato growth windows",
        "guidance": "Tuber initiation and tuber bulking are the most water-sensitive stages; avoid moisture stress in these windows.",
        "source": "FAO Crop Water Information - Potato",
    },
    {
        "title": "Avoid midday irrigation",
        "guidance": "Irrigate in early morning or late evening to reduce evaporation loss and leaf wetness duration.",
        "source": "FAO Irrigation and Drainage Paper 56 (crop evapotranspiration principles)",
    },
    {
        "title": "Irrigation depth management",
        "guidance": "Use frequent light-to-moderate irrigation on light soils; less frequent but deeper irrigation on heavier soils.",
        "source": "General agronomy extension recommendations for potato irrigation scheduling",
    },
    {
        "title": "Field operations timing",
        "guidance": "Weeding and earthing-up are often done around 20-30 DAS and 35-45 DAS; maintain adequate moisture after these operations.",
        "source": "Standard potato production packages of practice",
    },
]


def growth_stage_from_das(days_after_sowing):
    das = int(days_after_sowing)

    if das < 0:
        das = 0

    if das <= 20:
        return {
            "stage": "Emergence",
            "window": "0-20 DAS",
            "focus": "Establish uniform sprouting and root anchoring.",
            "operations": "First light weeding can start near 18-22 DAS depending on weed pressure.",
        }
    if das <= 40:
        return {
            "stage": "Vegetative growth",
            "window": "21-40 DAS",
            "focus": "Build canopy and stolon development.",
            "operations": "First earthing-up commonly around 30-35 DAS; maintain moist but non-waterlogged soil.",
        }
    if das <= 70:
        return {
            "stage": "Tuber initiation and bulking",
            "window": "41-70 DAS",
            "focus": "Most critical water phase for tuber number and size.",
            "operations": "Second earthing-up often near 45-55 DAS if required.",
        }
    return {
        "stage": "Maturation",
        "window": "71+ DAS",
        "focus": "Protect tuber skin quality and avoid over-irrigation.",
        "operations": "Reduce irrigation near final harvest window to support skin set.",
    }


def recommend_irrigation(predicted_water, weather_condition, temp_max, days_after_sowing):
    weather = str(weather_condition).strip().upper()
    temp_max = float(temp_max)
    stage_info = growth_stage_from_das(days_after_sowing)

    if weather == "RAINY":
        rainy_plan = {
            "priority": "Low",
            "timing": "Delay irrigation and reassess after rainfall.",
            "frequency": "Only if soil moisture drops below target.",
            "action": "Skip routine irrigation today.",
            "interval_days": 0,
        }
        rainy_plan["stage_guidance"] = stage_info
        rainy_plan["post_operation_note"] = "After weeding/earthing-up, resume only after checking topsoil moisture."
        return rainy_plan

    if predicted_water < 2.5:
        plan = {
            "priority": "Low",
            "timing": "Early morning (5:30 AM - 8:00 AM)",
            "frequency": "Every 3 days",
            "action": "Light irrigation to maintain root-zone moisture.",
            "interval_days": 3,
        }
    elif predicted_water < 7.5:
        plan = {
            "priority": "Medium",
            "timing": "Early morning preferred; evening if heat is high.",
            "frequency": "Every 2 days",
            "action": "Moderate irrigation with uniform field coverage.",
            "interval_days": 2,
        }
    else:
        plan = {
            "priority": "High",
            "timing": "Split irrigation: morning + late evening.",
            "frequency": "Daily",
            "action": "High-demand condition; use split doses to reduce loss.",
            "interval_days": 1,
        }

    if temp_max >= 35:
        plan["heat_advisory"] = "High evapotranspiration expected. Prefer split irrigation cycles."
    else:
        plan["heat_advisory"] = "Temperature stress is moderate. Standard schedule is suitable."

    plan["stage_guidance"] = stage_info
    plan["post_operation_note"] = (
        "If earthing-up or weeding was done today, apply the next irrigation in "
        f"{max(plan['interval_days'] - 1, 0)}-{plan['interval_days']} day(s) based on soil moisture checks."
    )
    plan["next_irrigation_days"] = plan["interval_days"]

    return plan


def predict_water(data_dict):
    record = {}
    for col in columns:
        record[col] = data_dict.get(col)

    record["TEMP_MIN"] = float(record["TEMP_MIN"])
    record["TEMP_MAX"] = float(record["TEMP_MAX"])
    days_after_sowing = int(float(data_dict.get("DAYS_AFTER_SOWING", 45)))

    model_df = pd.DataFrame([record], columns=columns)
    transformed_df = transformer.transform(model_df)
    prediction = float(potato_model.predict(transformed_df)[0])
    prediction = round(prediction, 2)

    profile_mask = (
        (raw_df["SOIL TYPE"] == record["SOIL TYPE"])
        & (raw_df["REGION"] == record["REGION"])
        & (raw_df["WEATHER CONDITION"] == record["WEATHER CONDITION"])
    )
    profile_df = raw_df.loc[profile_mask].copy()
    profile_mean = None
    if not profile_df.empty:
        profile_df["WATER REQUIREMENT"] = pd.to_numeric(profile_df["WATER REQUIREMENT"], errors="coerce")
        profile_mean = round(float(profile_df["WATER REQUIREMENT"].mean()), 2)

    profile_delta = None
    if profile_mean is not None:
        profile_delta = round(prediction - profile_mean, 2)

    recommendation = recommend_irrigation(
        predicted_water=prediction,
        weather_condition=record["WEATHER CONDITION"],
        temp_max=record["TEMP_MAX"],
        days_after_sowing=days_after_sowing,
    )

    return {
        "water_requirement": prediction,
        "water_unit": WATER_UNIT,
        "irrigation_plan": recommendation,
        "days_after_sowing": days_after_sowing,
        "knowledge_references": IRRIGATION_KNOWLEDGE,
        "model_diagnostics": {
            "profile_mean": profile_mean,
            "profile_delta": profile_delta,
            "profile_context": "Delta against historical mean of same soil-region-weather profile.",
        },
        "input": record,
    }


def append_prediction_history(result):
    entry = {
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "SOIL TYPE": result["input"]["SOIL TYPE"],
        "REGION": result["input"]["REGION"],
        "WEATHER CONDITION": result["input"]["WEATHER CONDITION"],
        "TEMP_MIN": float(result["input"]["TEMP_MIN"]),
        "TEMP_MAX": float(result["input"]["TEMP_MAX"]),
        "TEMP_MEAN": round((float(result["input"]["TEMP_MIN"]) + float(result["input"]["TEMP_MAX"])) / 2, 2),
        "DAYS_AFTER_SOWING": int(result["days_after_sowing"]),
        "PREDICTED_WATER": float(result["water_requirement"]),
        "PRIORITY": result["irrigation_plan"]["priority"],
    }
    PREDICTION_HISTORY.append(entry)
    if len(PREDICTION_HISTORY) > MAX_HISTORY:
        del PREDICTION_HISTORY[:-MAX_HISTORY]


def build_session_eda_payload(history):
    if not history:
        return {
            "ok": True,
            "empty": True,
            "unit": WATER_UNIT,
            "message": "No predictions yet. Run the model from the home page to generate live EDA.",
            "records": [],
        }

    df = pd.DataFrame(history)

    def grouped_avg(col):
        grouped = (
            df.groupby(col, as_index=False)["PREDICTED_WATER"]
            .mean()
            .sort_values("PREDICTED_WATER", ascending=False)
        )
        grouped["PREDICTED_WATER"] = grouped["PREDICTED_WATER"].round(2)
        return grouped.to_dict(orient="records")

    def grouped_count(col):
        return df[col].value_counts().to_dict()

    corr = (
        df[["TEMP_MIN", "TEMP_MAX", "TEMP_MEAN", "DAYS_AFTER_SOWING", "PREDICTED_WATER"]]
        .corr(numeric_only=True)
        .round(3)
        .fillna(0)
    )

    return {
        "ok": True,
        "empty": False,
        "unit": WATER_UNIT,
        "summary": {
            "runs": int(len(df)),
            "mean": round(float(df["PREDICTED_WATER"].mean()), 2),
            "min": round(float(df["PREDICTED_WATER"].min()), 2),
            "max": round(float(df["PREDICTED_WATER"].max()), 2),
            "std": round(float(df["PREDICTED_WATER"].std(ddof=0)), 2),
        },
        "avg_by_weather": grouped_avg("WEATHER CONDITION"),
        "avg_by_region": grouped_avg("REGION"),
        "avg_by_soil": grouped_avg("SOIL TYPE"),
        "avg_by_priority": grouped_avg("PRIORITY"),
        "counts": {
            "weather": grouped_count("WEATHER CONDITION"),
            "region": grouped_count("REGION"),
            "soil": grouped_count("SOIL TYPE"),
            "priority": grouped_count("PRIORITY"),
        },
        "correlation": {
            "index": corr.index.tolist(),
            "columns": corr.columns.tolist(),
            "values": corr.values.tolist(),
        },
        "records": df.to_dict(orient="records"),
    }


def build_eda_payload(df):
    eda_df = df.copy()
    eda_df["TEMP_MIN"] = pd.to_numeric(eda_df["TEMP_MIN"], errors="coerce")
    eda_df["TEMP_MAX"] = pd.to_numeric(eda_df["TEMP_MAX"], errors="coerce")
    eda_df["WATER REQUIREMENT"] = pd.to_numeric(eda_df["WATER REQUIREMENT"], errors="coerce")
    eda_df["TEMP_MEAN"] = (eda_df["TEMP_MIN"] + eda_df["TEMP_MAX"]) / 2
    eda_df["TEMP_RANGE"] = eda_df["TEMP_MAX"] - eda_df["TEMP_MIN"]

    temp_bins = [0, 15, 25, 35, 55]
    temp_labels = ["Cold (0-15)", "Mild (15-25)", "Warm (25-35)", "Hot (35-55)"]
    eda_df["TEMP_BAND"] = pd.cut(eda_df["TEMP_MEAN"], bins=temp_bins, labels=temp_labels, include_lowest=True)

    def grouped_avg(column_name):
        grouped = (
            eda_df.groupby(column_name, as_index=False)["WATER REQUIREMENT"]
            .mean()
            .sort_values("WATER REQUIREMENT", ascending=False)
        )
        grouped["WATER REQUIREMENT"] = grouped["WATER REQUIREMENT"].round(2)
        return grouped.to_dict(orient="records")

    region_weather = (
        eda_df.pivot_table(
            values="WATER REQUIREMENT",
            index="REGION",
            columns="WEATHER CONDITION",
            aggfunc="mean",
        )
        .round(2)
        .fillna(0)
    )

    corr = (
        eda_df[["TEMP_MIN", "TEMP_MAX", "TEMP_MEAN", "WATER REQUIREMENT"]]
        .corr(numeric_only=True)
        .round(3)
        .fillna(0)
    )

    records = eda_df[
        [
            "SOIL TYPE",
            "REGION",
            "WEATHER CONDITION",
            "TEMP_MIN",
            "TEMP_MAX",
            "TEMP_MEAN",
            "TEMP_RANGE",
            "TEMP_BAND",
            "WATER REQUIREMENT",
        ]
    ].to_dict(orient="records")

    quantiles = eda_df["WATER REQUIREMENT"].quantile([0.25, 0.5, 0.75]).to_dict()
    q1 = float(quantiles[0.25])
    q3 = float(quantiles[0.75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_count = int(
        ((eda_df["WATER REQUIREMENT"] < lower_bound) | (eda_df["WATER REQUIREMENT"] > upper_bound)).sum()
    )

    return {
        "unit": WATER_UNIT,
        "shape": {
            "rows": int(eda_df.shape[0]),
            "columns": int(eda_df.shape[1]),
        },
        "missing_values": {k: int(v) for k, v in eda_df.isna().sum().to_dict().items()},
        "water_summary": {
            "mean": round(float(eda_df["WATER REQUIREMENT"].mean()), 2),
            "median": round(float(eda_df["WATER REQUIREMENT"].median()), 2),
            "min": round(float(eda_df["WATER REQUIREMENT"].min()), 2),
            "max": round(float(eda_df["WATER REQUIREMENT"].max()), 2),
            "std": round(float(eda_df["WATER REQUIREMENT"].std()), 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "outlier_count": outlier_count,
        },
        "avg_by_soil": grouped_avg("SOIL TYPE"),
        "avg_by_region": grouped_avg("REGION"),
        "avg_by_weather": grouped_avg("WEATHER CONDITION"),
        "avg_by_temp_band": grouped_avg("TEMP_BAND"),
        "counts": {
            "soil": eda_df["SOIL TYPE"].value_counts().to_dict(),
            "region": eda_df["REGION"].value_counts().to_dict(),
            "weather": eda_df["WEATHER CONDITION"].value_counts().to_dict(),
        },
        "region_weather_matrix": {
            "index": region_weather.index.tolist(),
            "columns": region_weather.columns.tolist(),
            "values": region_weather.values.tolist(),
        },
        "correlation": {
            "index": corr.index.tolist(),
            "columns": corr.columns.tolist(),
            "values": corr.values.tolist(),
        },
        "irrigation_knowledge": IRRIGATION_KNOWLEDGE,
        "records": records,
    }


EDA_PAYLOAD = build_eda_payload(raw_df)


@app.route("/")
def home():
    return render_template("home.html", water_unit=WATER_UNIT)


@app.route("/prediction-eda")
def prediction_eda_page():
    return render_template("prediction_eda.html", water_unit=WATER_UNIT)


@app.route("/api/eda", methods=["GET"])
def api_eda():
    return jsonify(EDA_PAYLOAD)


@app.route("/api/session-eda", methods=["GET"])
def api_session_eda():
    return jsonify(build_session_eda_payload(PREDICTION_HISTORY))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    data = payload.get("data", payload)

    try:
        result = predict_water(data)
        append_prediction_history(result)
        return jsonify({"ok": True, "result": result})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/predict_api", methods=["POST"])
def predict_api_legacy():
    payload = request.get_json(silent=True) or {}
    data = payload.get("data", payload)

    try:
        result = predict_water(data)
        append_prediction_history(result)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/predict", methods=["POST"])
def predict_form():
    form_data = {
        "SOIL TYPE": request.form.get("SOIL TYPE"),
        "REGION": request.form.get("REGION"),
        "WEATHER CONDITION": request.form.get("WEATHER CONDITION"),
        "TEMP_MIN": request.form.get("TEMP_MIN"),
        "TEMP_MAX": request.form.get("TEMP_MAX"),
    }

    try:
        result = predict_water(form_data)
        msg = f"Water Required: {result['water_requirement']} {result['water_unit']}"
    except Exception as exc:
        msg = f"Prediction failed: {exc}"

    return render_template("home.html", prediction_text=msg, water_unit=WATER_UNIT)


if __name__ == "__main__":
    app.run(debug=True)