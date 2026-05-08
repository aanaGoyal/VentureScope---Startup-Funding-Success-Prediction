"""
app.py — Flask API for Startup Funding Success Predictor
=========================================================
Fixes vs previous version:
  1. Hard minimum validation — fields like Founded_Year, Funding, Employees
     cannot be 0 or nonsensical. Returns 422 with clear messages.
  2. Calibrated threshold — instead of raw 0.5 cutoff, we use a threshold
     tuned to the training class ratio so the model doesn't just predict
     the majority class on weak/zero inputs.
  3. Sanity score — a lightweight pre-check that catches all-zero / junk
     inputs and returns a warning alongside the prediction.

Run:
  pip install flask flask-cors joblib xgboost scikit-learn pandas numpy statsmodels
  python app.py
"""

import os
import time
import numpy as np
import pandas as pd
import joblib

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

from startup_pipeline_production import (
    apply_imputation,
    apply_outlier_treatment,
    normalise_currency_columns,
    apply_encoding,
    apply_feature_engineering,
    DROP_COLS,
)

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.environ.get("MODEL_PATH", "xgboost_startup_model.joblib")
print(f"[boot] Loading artifacts from {MODEL_PATH} ...")
ARTIFACTS = joblib.load(MODEL_PATH)
MODEL     = ARTIFACTS["model"]
print("[boot] Model ready.\n")

# ─────────────────────────────────────────────────────────────────────────────
# FIELD SCHEMA
# key: (col_name, dtype, nullable, min_val, max_val)
# min_val/max_val = None means no bound check
# ─────────────────────────────────────────────────────────────────────────────
FIELD_SCHEMA = {
    "startup_name"    : ("Startup_Name",                  str,   True,  None, None),
    "founded_year"    : ("Founded_Year",                  int,   False, 1990, 2025),
    "industry"        : ("Industry",                      str,   False, None, None),
    "country"         : ("Country",                       str,   False, None, None),
    "funding_stage"   : ("Funding_Stage",                 str,   False, None, None),
    "num_employees"   : ("Number_of_Employees",           int,   False,    1, 100000),
    "total_funding"   : ("Total_Funding_USD_M",           float, False,    0.01, 100000),
    "annual_revenue"  : ("Annual_Revenue_USD_M",          float, False,    0.0,  50000),
    "valuation"       : ("Valuation_USD_B",               float, False,    0.0,  10000),
    "burn_rate"       : ("Burn_Rate_Monthly_USD_K",       float, False,    0.1,  100000),
    "marketing_spend" : ("Marketing_Spend_USD_M",         float, False,    0.0,  10000),
    "tam"             : ("Market_Size_TAM_USD_B",         float, False,    0.01, 100000),
    "pmf_score"       : ("Product_Market_Fit_Score",      float, False,    0.0,  100.0),
    "retention"       : ("Customer_Retention_Rate",       float, False,    0.0,  100.0),
    "success_score"   : ("Success_Score",                 float, False,    0.0,  100.0),
    "tech_debt"       : ("Tech_Debt_Score",               float, False,    0.0,  100.0),
    "geo_exp"         : ("Geographic_Expansion_Index",    float, False,    0.0,  100.0),
    "founder_exp"     : ("Founder_Experience_Years",      int,   False,    0,    60),
    "prev_startups"   : ("Founder_Previous_Startups",     int,   False,    0,    50),
    "investor_exp"    : ("Avg_Investor_Experience_Years", int,   False,    0,    60),
    "customer_base"   : ("Customer_Base_M",               float, False,    0.0,  10000),
    "patent"          : ("Patent_Status",                 int,   False,    0,    1),
    "top_vc"          : ("Has_Top_Tier_VC",               int,   False,    0,    1),
    "tech_stack"      : ("Tech_Stack",                    str,   False, None, None),
    "reg_risk"        : ("Regulatory_Risk_Level",         str,   False, None, None),
    "social_followers": ("Social_Media_Followers",        int,   False,    0,   500000),
}

# Fields where 0 is physically impossible / a clear data entry error
ZERO_INVALID_FIELDS = {
    "founded_year"  : "Founded Year cannot be 0 — enter a real year (e.g. 2020)",
    "num_employees" : "Employees cannot be 0 — minimum is 1",
    "total_funding" : "Total Funding cannot be 0 — minimum is $0.01M",
    "burn_rate"     : "Burn Rate cannot be 0 — minimum is $0.1K/month",
    "tam"           : "TAM cannot be 0 — minimum is $0.01B",
}

# Calibrated threshold: since classes are 91% Success / 9% Failure,
# raw 0.5 cutoff already biases toward Success. We raise it slightly
# so borderline / weak inputs don't get inflated confidence.
# Set to 0.60 — the model must be meaningfully confident to call Success.
DECISION_THRESHOLD = 0.60


def parse_input(data: dict) -> tuple[pd.DataFrame, list[str]]:
    """
    Validate and convert incoming JSON.
    Returns (DataFrame, warnings_list).
    Raises ValueError with list of error strings on hard failures.
    """
    errors   = []
    warnings = []
    row      = {}

    for key, (col, dtype, nullable, mn, mx) in FIELD_SCHEMA.items():
        val = data.get(key)

        # Missing / empty
        if val is None or val == "":
            if nullable:
                row[col] = np.nan
                continue
            errors.append(f"'{key}' is required.")
            continue

        # Type conversion
        try:
            if dtype == int:
                converted = int(float(val))
            elif dtype == float:
                converted = float(val)
            else:
                converted = str(val).strip()
        except (ValueError, TypeError):
            errors.append(f"'{key}' must be {dtype.__name__} (got: {val!r})")
            continue

        # Zero-invalid check (before range check)
        if key in ZERO_INVALID_FIELDS and dtype in (int, float) and converted == 0:
            errors.append(ZERO_INVALID_FIELDS[key])
            continue

        # Range check (numeric only)
        if dtype in (int, float):
            if mn is not None and converted < mn:
                errors.append(f"'{key}' must be ≥ {mn} (got {converted})")
                continue
            if mx is not None and converted > mx:
                errors.append(f"'{key}' must be ≤ {mx} (got {converted})")
                continue

        row[col] = converted

    if errors:
        raise ValueError(errors)

    # ── Soft sanity checks → warnings, not errors ──────────────────────────
    funding = float(data.get("total_funding", 1) or 1)
    revenue = float(data.get("annual_revenue", 0) or 0)
    burn    = float(data.get("burn_rate", 1) or 1)
    pmf     = float(data.get("pmf_score", 0) or 0)
    ret     = float(data.get("retention", 0) or 0)

    runway = (funding * 1000) / burn
    if runway < 6:
        warnings.append(f"Runway is only {runway:.0f} months — very high failure risk.")

    if revenue > funding * 10:
        warnings.append("Revenue far exceeds total funding — verify inputs.")

    if pmf == 0 and ret == 0:
        warnings.append("PMF Score and Retention are both 0 — confidence will be low.")

    all_numeric_keys = [
        "total_funding","annual_revenue","valuation","burn_rate",
        "marketing_spend","tam","pmf_score","retention","success_score",
        "tech_debt","geo_exp","founder_exp","prev_startups","investor_exp",
        "customer_base","social_followers"
    ]
    near_zero = sum(
        1 for k in all_numeric_keys
        if float(data.get(k, 0) or 0) < 0.001
    )
    if near_zero >= 8:
        warnings.append(
            f"{near_zero} numeric fields are near-zero. "
            "This input is unlikely to represent a real startup — "
            "prediction confidence is unreliable."
        )

    return pd.DataFrame([row]), warnings


def run_pipeline(df: pd.DataFrame) -> dict:
    arts = ARTIFACTS

    df   = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    name = "Unknown"
    if "Startup_Name" in df.columns:
        name = str(df.pop("Startup_Name").iloc[0])

    df = apply_imputation(df, arts["imputation_params"])
    df = apply_outlier_treatment(df, arts["outlier_params"])
    df = normalise_currency_columns(df)
    df = apply_encoding(df, arts["encoder_params"], fit_dummies_on=arts["train_columns"])
    df = apply_feature_engineering(df, arts["feature_eng_params"])

    for col in arts["model_columns"]:
        if col not in df.columns:
            df[col] = 0
    df = df[arts["model_columns"]]

    prob      = float(MODEL.predict_proba(df)[0, 1])
    label     = int(prob >= DECISION_THRESHOLD)   # calibrated threshold
    label_str = arts["label_encoder"].inverse_transform([label])[0]

    fi      = MODEL.feature_importances_
    top_idx = np.argsort(fi)[::-1][:8]
    top_feats = [
        {"feature": arts["model_columns"][i], "importance": round(float(fi[i]), 4)}
        for i in top_idx
    ]

    return {
        "startup_name" : name,
        "label"        : label_str,
        "success"      : label == 1,
        "probability"  : round(prob * 100, 2),
        "threshold_pct": round(DECISION_THRESHOLD * 100, 1),
        "top_features" : top_feats,
    }


# ─────────────────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH,
                    "threshold": DECISION_THRESHOLD})


@app.route("/")
def index():
    try:
        with open("index.html", encoding="utf-8") as f:
            return render_template_string(f.read())
    except FileNotFoundError:
        return "<h2>index.html not found alongside app.py</h2>", 404


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    data = request.get_json(force=True)

    try:
        df, warnings = parse_input(data)
    except ValueError as e:
        return jsonify({"error": "Validation failed", "details": e.args[0]}), 422

    t0 = time.perf_counter()
    try:
        result = run_pipeline(df)
    except Exception as e:
        app.logger.exception("Pipeline error")
        return jsonify({"error": "Pipeline error", "details": str(e)}), 500

    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    result["warnings"]   = warnings   # soft issues passed back to UI
    return jsonify(result), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[flask] Starting on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)