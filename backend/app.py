"""
MDR-TB Risk Predictor — Flask API Backend
Deploy on Render (render.com)

Author: Dr. Silas Joy Agbesi, MBChB
Akim Oda Government Hospital, Eastern Region, Ghana

Endpoints:
  POST /predict  — Takes patient data JSON, returns prediction + contributions
  GET  /health   — Health check
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json

app = Flask(__name__)
CORS(app)

# ══════════════════════════════════════════════════════════════
# REAL MODEL WEIGHTS — Logistic Regression
# Scenario A: MDR-TB (TEST_SENSI=6) vs Drug-Sensitive (TEST_SENSI=1)
# Trained on SINAN-TB, n=5,384, AUC=0.5939
# ══════════════════════════════════════════════════════════════

WEIGHTS = {
    "intercept": 0.920166,
    "age": -0.007196,
    "sex_Male": -0.103291,
    "hiv_status_Positive": 0.102854,
    "treatment_history_Re_entry": -0.468195,
    "treatment_history_Relapse": -0.246961,
    "smear_result_Positive": -0.224924,
    "diabetes_Yes": -0.000342,
    "alcohol_use_Yes": -0.130349,
    "smoking_Yes": 0.034250,
    "illicit_drugs_Yes": -0.057343,
    "tb_form_Extrapulmonary": 0.338808,
    "tb_form_Pulmonary": -0.108822,
    "chest_xray_Other": -0.481198,
    "chest_xray_Suspicious": -0.134058,
    "culture_result_Positive": -0.326195,
}

AGE_MEAN = 39.1038
AGE_STD = 15.0728

FEATURE_LABELS = {
    "chest_xray_Other": "Other X-ray",
    "treatment_history_Re_entry": "Re-entry Case",
    "tb_form_Extrapulmonary": "Extrapulmonary TB",
    "culture_result_Positive": "Culture Positive",
    "treatment_history_Relapse": "Relapse",
    "smear_result_Positive": "Smear Positive",
    "chest_xray_Suspicious": "Suspicious X-ray",
    "alcohol_use_Yes": "Alcohol Use",
    "tb_form_Pulmonary": "Pulmonary TB",
    "sex_Male": "Male Sex",
    "hiv_status_Positive": "HIV Positive",
    "illicit_drugs_Yes": "Illicit Drug Use",
    "smoking_Yes": "Smoking",
    "diabetes_Yes": "Diabetes",
    "age": "Age",
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": "Logistic Regression",
        "dataset": "SINAN-TB (MDR-TB vs Sensitive, n=5,384)",
        "auc": 0.5939,
        "version": "2.0",
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        # Required fields
        age = data.get("age")
        sex = data.get("sex", "")
        hiv = data.get("hiv_status", "")
        treatment = data.get("treatment_history", "")

        if age is None or not sex or not hiv or not treatment:
            return jsonify({
                "error": "Missing required fields: age, sex, hiv_status, treatment_history"
            }), 400

        # Compute log-odds
        logit = WEIGHTS["intercept"]
        contributions = {}

        # Age (standardised)
        age_std = (float(age) - AGE_MEAN) / AGE_STD
        age_contrib = WEIGHTS["age"] * age_std
        logit += age_contrib
        contributions["age"] = round(age_contrib, 4)

        # Binary/categorical features
        feature_map = {
            "sex_Male": sex == "Male",
            "hiv_status_Positive": hiv == "Positive",
            "treatment_history_Re_entry": treatment == "Re_entry",
            "treatment_history_Relapse": treatment == "Relapse",
            "smear_result_Positive": data.get("smear_result") == "Positive",
            "diabetes_Yes": data.get("diabetes") == "Yes",
            "alcohol_use_Yes": data.get("alcohol_use") == "Yes",
            "smoking_Yes": data.get("smoking") == "Yes",
            "illicit_drugs_Yes": data.get("illicit_drugs") == "Yes",
            "tb_form_Pulmonary": data.get("tb_form") == "Pulmonary",
            "tb_form_Extrapulmonary": data.get("tb_form") == "Extrapulmonary",
            "chest_xray_Suspicious": data.get("chest_xray") == "Suspicious",
            "chest_xray_Other": data.get("chest_xray") == "Other",
            "culture_result_Positive": data.get("culture_result") == "Positive",
        }

        for feat, active in feature_map.items():
            if active:
                logit += WEIGHTS[feat]
                contributions[feat] = round(WEIGHTS[feat], 4)

        prob = float(sigmoid(logit))

        # Risk category
        if prob >= 0.7:
            risk = "HIGH"
        elif prob >= 0.5:
            risk = "MODERATE"
        else:
            risk = "LOW"

        # Sort contributions by magnitude
        sorted_contributions = sorted(
            contributions.items(), key=lambda x: abs(x[1]), reverse=True
        )
        labeled_contributions = [
            {
                "feature": FEATURE_LABELS.get(k, k),
                "feature_key": k,
                "contribution": v,
            }
            for k, v in sorted_contributions
        ]

        return jsonify({
            "probability": round(prob, 4),
            "percentage": round(prob * 100, 1),
            "risk_category": risk,
            "prediction": "MDR-TB" if prob >= 0.5 else "Drug-Sensitive",
            "contributions": labeled_contributions,
            "model": "Logistic Regression",
            "auc": 0.5939,
            "disclaimer": "For research and educational purposes only. Not a diagnostic device.",
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
