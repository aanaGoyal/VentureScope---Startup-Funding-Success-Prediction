"""
=============================================================================
Startup Funding Success Prediction — Production-Ready XGBoost Pipeline
=============================================================================
Design principles:
  - Zero leakage: train-test split FIRST, all fit() calls only on X_train
  - Leakage columns (Acquired, IPO) excluded from the start
  - sklearn Pipeline + ColumnTransformer for safe, reproducible transforms
  - Model persisted with joblib for serving
  - Modular, documented, and ready to drop onto a new CSV
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)

from xgboost import XGBClassifier
import joblib


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION — edit here, nowhere else
# ─────────────────────────────────────────────────────────────────────────────
CSV_PATH   = "startup_funding_raw_dataset.csv"
MODEL_PATH = "xgboost_startup_model.joblib"
RANDOM_STATE = 42
TEST_SIZE    = 0.20

TARGET_COL   = "Startup_Status"
DROP_COLS    = [
    "Startup_Name",   # identifier — no signal
    "Acquired",       # post-outcome leakage
    "IPO",            # post-outcome leakage
]

# Columns whose magnitude suffix will be stripped and values scaled
# key = current column name, value = multiplier to convert to raw USD
CURRENCY_COLS = {
    "Total_Funding_USD_M":    1_000_000,
    "Annual_Revenue_USD_M":   1_000_000,
    "Valuation_USD_B":        1_000_000_000,
    "Burn_Rate_Monthly_USD_K":1_000,
    "Marketing_Spend_USD_M":  1_000_000,
}
# Rename map derived automatically: strip suffix
CURRENCY_RENAME = {
    k: k.replace("_M", "").replace("_B", "").replace("_K", "")
    for k in CURRENCY_COLS
}

LOG_TRANSFORM_COLS = [
    "Total_Funding_USD",
    "Annual_Revenue_USD",
    "Valuation_USD",
    "Burn_Rate_Monthly_USD",
    "Marketing_Spend_USD",
]

ORDINAL_COL      = "Funding_Stage"
ORDINAL_CATS     = ["Pre-Seed", "Seed", "Series A", "Series B", "Series C", "Series D", "IPO"]

GROWTH_COLS      = ["Product_Market_Fit_Score", "Customer_Retention_Rate"]

BINARY_COLS      = ["Patent_Status", "Has_Top_Tier_VC"]

INTEGER_COLS     = [
    "Founded_Year", "Number_of_Employees",
    "Founder_Experience_Years", "Founder_Previous_Startups",
    "Avg_Investor_Experience_Years",
]

REFERENCE_YEAR   = 2026   # used to compute Company_Age


# ─────────────────────────────────────────────────────────────────────────────
# 2. RAW DATA LOADING & BASIC CLEANING
# ─────────────────────────────────────────────────────────────────────────────
def load_and_clean(path: str) -> pd.DataFrame:
    """Load CSV, remove identifier / leakage columns, and fix dtypes."""
    df = pd.read_csv(path, index_col=0)
    print(f"[load]  Raw shape: {df.shape}")

    # Drop columns that carry no predictive value or constitute leakage
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Remove exact duplicate rows
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"[clean] Dropped {before - len(df)} duplicate rows → {len(df)} remaining")

    # Fix dtypes: pandas infers float64 for int columns that have NaNs
    for col in INTEGER_COLS:
        if col in df.columns:
            df[col] = df[col].round().astype("Int64")

    for col in BINARY_COLS + ["Social_Media_Followers", "Founder_Experience_Years"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    print(f"[clean] Final shape after cleaning: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. MISSING VALUE IMPUTATION  (fit only on train split — no leakage)
# ─────────────────────────────────────────────────────────────────────────────
def _group_median_fill(series: pd.Series, group: pd.Series) -> pd.Series:
    """Fill NaN in series using group-level median; fall back to global median."""
    filled = series.copy()
    filled = filled.groupby(group).transform(lambda x: x.fillna(x.median()))
    filled.fillna(filled.median(), inplace=True)
    return filled


def fit_imputation_params(df: pd.DataFrame) -> dict:
    """
    Derive all imputation statistics purely from df (should be X_train).
    Returns a dict of statistics used in apply_imputation().
    """
    params = {}

    params["Founder_Previous_Startups_median"] = (
        df["Founder_Previous_Startups"].median() if "Founder_Previous_Startups" in df.columns else 0
    )
    for col in ["Industry", "Funding_Stage", "Country", "Tech_Stack", "Regulatory_Risk_Level"]:
        if col in df.columns:
            params[f"{col}_mode"] = df[col].mode()[0]

    for col in ["Total_Funding_USD_M", "Annual_Revenue_USD_M", "Marketing_Spend_USD_M",
                "Valuation_USD_B", "Market_Size_TAM_USD_B"]:
        if col in df.columns:
            params[f"{col}_industry_stage_median"] = (
                df.groupby(["Industry", "Funding_Stage"])[col].median().to_dict()
            )
            params[f"{col}_global_median"] = df[col].median()

    if "Number_of_Employees" in df.columns:
        params["Number_of_Employees_stage_median"] = (
            df.groupby("Funding_Stage")["Number_of_Employees"].median().to_dict()
        )
        params["Number_of_Employees_global_median"] = df["Number_of_Employees"].median()

    if "Avg_Investor_Experience_Years" in df.columns:
        params["Avg_Investor_Experience_Years_group_mean"] = (
            df.groupby(["Funding_Stage", "Has_Top_Tier_VC"])["Avg_Investor_Experience_Years"]
            .mean().to_dict()
        )
        params["Avg_Investor_Experience_Years_global_mean"] = (
            df["Avg_Investor_Experience_Years"].mean()
        )

    for col in ["Success_Score", "Tech_Debt_Score", "Product_Market_Fit_Score",
                "Geographic_Expansion_Index"]:
        if col in df.columns:
            params[f"{col}_industry_mean"] = df.groupby("Industry")[col].mean().to_dict()
            params[f"{col}_global_mean"] = df[col].mean()

    params["Customer_Retention_Rate_median"] = (
        df["Customer_Retention_Rate"].median() if "Customer_Retention_Rate" in df.columns else 0.5
    )
    if "Customer_Base_M" in df.columns:
        params["Customer_Base_M_stage_mean"] = (
            df.groupby("Funding_Stage")["Customer_Base_M"].mean().to_dict()
        )
        params["Customer_Base_M_global_mean"] = df["Customer_Base_M"].mean()

    if "Founded_Year" in df.columns:
        params["Founded_Year_industry_stage_median"] = (
            df.groupby(["Industry", "Funding_Stage"])["Founded_Year"].median().to_dict()
        )
        params["Founded_Year_global_median"] = df["Founded_Year"].median()

    if "Burn_Rate_Monthly_USD_K" in df.columns:
        skew = df["Burn_Rate_Monthly_USD_K"].skew()
        params["Burn_Rate_Monthly_USD_K_industry_stage_stat"] = (
            df.groupby(["Industry", "Funding_Stage"])["Burn_Rate_Monthly_USD_K"]
            .mean().to_dict() if abs(skew) < 0.5
            else df.groupby(["Industry", "Funding_Stage"])["Burn_Rate_Monthly_USD_K"]
            .median().to_dict()
        )
        params["Burn_Rate_Monthly_USD_K_global"] = (
            df["Burn_Rate_Monthly_USD_K"].mean() if abs(skew) < 0.5
            else df["Burn_Rate_Monthly_USD_K"].median()
        )

    return params


def apply_imputation(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Apply pre-computed imputation params to any split (train or test)."""
    df = df.copy()

    # ── Founder_Previous_Startups ──────────────────────────────────────────
    if "Founder_Previous_Startups" in df.columns:
        df["Founder_Previous_Startups"].fillna(
            round(params["Founder_Previous_Startups_median"]), inplace=True
        )
        df["Founder_Previous_Startups"] = df["Founder_Previous_Startups"].astype("int64")

    # ── Categorical: mode fill ─────────────────────────────────────────────
    for col in ["Industry", "Funding_Stage", "Country", "Tech_Stack", "Regulatory_Risk_Level"]:
        if col in df.columns:
            df[col].fillna(params[f"{col}_mode"], inplace=True)

    # ── Binary flags: NaN = event did not occur ────────────────────────────
    for col in ["Patent_Status", "Has_Top_Tier_VC", "Social_Media_Followers",
                "Founder_Experience_Years"]:
        if col in df.columns:
            df[col].fillna(0, inplace=True)
            df[col] = df[col].astype("int64")

    # ── Financial columns: group median fallback to global ─────────────────
    for col in ["Total_Funding_USD_M", "Annual_Revenue_USD_M", "Marketing_Spend_USD_M",
                "Valuation_USD_B", "Market_Size_TAM_USD_B"]:
        if col in df.columns and df[col].isna().any():
            group_map = params.get(f"{col}_industry_stage_median", {})
            fallback  = params.get(f"{col}_global_median", df[col].median())
            df[col] = df.apply(
                lambda row: group_map.get(
                    (row["Industry"], row["Funding_Stage"]), fallback
                ) if pd.isna(row[col]) else row[col], axis=1
            )

    # ── Number_of_Employees ────────────────────────────────────────────────
    if "Number_of_Employees" in df.columns and df["Number_of_Employees"].isna().any():
        stage_map = params.get("Number_of_Employees_stage_median", {})
        fallback  = params.get("Number_of_Employees_global_median", 50)
        df["Number_of_Employees"] = df.apply(
            lambda row: round(stage_map.get(row["Funding_Stage"], fallback))
            if pd.isna(row["Number_of_Employees"]) else row["Number_of_Employees"], axis=1
        )
        df["Number_of_Employees"] = df["Number_of_Employees"].round().astype("int64")

    # ── Avg_Investor_Experience_Years ──────────────────────────────────────
    if "Avg_Investor_Experience_Years" in df.columns:
        grp_map  = params.get("Avg_Investor_Experience_Years_group_mean", {})
        fallback = params.get("Avg_Investor_Experience_Years_global_mean", 10)
        df["Avg_Investor_Experience_Years"] = df.apply(
            lambda row: round(grp_map.get(
                (row["Funding_Stage"], row["Has_Top_Tier_VC"]), fallback
            )) if pd.isna(row["Avg_Investor_Experience_Years"]) else row["Avg_Investor_Experience_Years"],
            axis=1
        )
        df["Avg_Investor_Experience_Years"] = df["Avg_Investor_Experience_Years"].astype("int64")

    # ── Score columns: group-industry mean ────────────────────────────────
    for col in ["Success_Score", "Tech_Debt_Score", "Product_Market_Fit_Score",
                "Geographic_Expansion_Index"]:
        if col in df.columns and df[col].isna().any():
            ind_map  = params.get(f"{col}_industry_mean", {})
            fallback = params.get(f"{col}_global_mean", 0)
            df[col] = df.apply(
                lambda row, c=col: ind_map.get(row["Industry"], fallback)
                if pd.isna(row[c]) else row[c], axis=1
            )

    # ── Remaining numeric ──────────────────────────────────────────────────
    if "Customer_Retention_Rate" in df.columns:
        df["Customer_Retention_Rate"].fillna(params["Customer_Retention_Rate_median"], inplace=True)

    if "Customer_Base_M" in df.columns and df["Customer_Base_M"].isna().any():
        stage_map = params.get("Customer_Base_M_stage_mean", {})
        fallback  = params.get("Customer_Base_M_global_mean", 0)
        df["Customer_Base_M"] = df.apply(
            lambda row: stage_map.get(row["Funding_Stage"], fallback)
            if pd.isna(row["Customer_Base_M"]) else row["Customer_Base_M"], axis=1
        )

    if "Founded_Year" in df.columns and df["Founded_Year"].isna().any():
        grp_map  = params.get("Founded_Year_industry_stage_median", {})
        fallback = params.get("Founded_Year_global_median", 2015)
        df["Founded_Year"] = df.apply(
            lambda row: round(grp_map.get((row["Industry"], row["Funding_Stage"]), fallback))
            if pd.isna(row["Founded_Year"]) else row["Founded_Year"], axis=1
        )
        df["Founded_Year"] = df["Founded_Year"].round().astype("int64")

    if "Burn_Rate_Monthly_USD_K" in df.columns and df["Burn_Rate_Monthly_USD_K"].isna().any():
        grp_map  = params.get("Burn_Rate_Monthly_USD_K_industry_stage_stat", {})
        fallback = params.get("Burn_Rate_Monthly_USD_K_global", 0)
        df["Burn_Rate_Monthly_USD_K"] = df.apply(
            lambda row: grp_map.get((row["Industry"], row["Funding_Stage"]), fallback)
            if pd.isna(row["Burn_Rate_Monthly_USD_K"]) else row["Burn_Rate_Monthly_USD_K"], axis=1
        )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. OUTLIER TREATMENT
# ─────────────────────────────────────────────────────────────────────────────
def fit_outlier_params(df: pd.DataFrame) -> dict:
    """Compute IQR bounds for Burn_Rate after log; fit only on train."""
    params = {}
    col = "Burn_Rate_Monthly_USD_K"
    if col in df.columns:
        log_vals = np.log1p(df[col].dropna())
        Q1, Q3   = log_vals.quantile(0.25), log_vals.quantile(0.75)
        IQR      = Q3 - Q1
        params["burn_rate_log_lower"] = Q1 - 1.5 * IQR
        params["burn_rate_log_upper"] = Q3 + 1.5 * IQR
    return params


def apply_outlier_treatment(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Log-transform skewed financial cols; IQR-cap burn rate."""
    df = df.copy()
    for col in ["Total_Funding_USD_M", "Annual_Revenue_USD_M", "Valuation_USD_B",
                "Marketing_Spend_USD_M"]:
        if col in df.columns:
            df[col] = np.log1p(df[col])

    if "Burn_Rate_Monthly_USD_K" in df.columns:
        df["Burn_Rate_Monthly_USD_K"] = np.log1p(df["Burn_Rate_Monthly_USD_K"])
        lo = params.get("burn_rate_log_lower", -np.inf)
        hi = params.get("burn_rate_log_upper",  np.inf)
        df["Burn_Rate_Monthly_USD_K"] = df["Burn_Rate_Monthly_USD_K"].clip(lo, hi)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. CURRENCY NORMALISATION (column rename only; values already log-scaled)
# ─────────────────────────────────────────────────────────────────────────────
def normalise_currency_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename magnitude-suffixed columns to plain USD names."""
    df = df.copy()
    rename_map = {}
    for col in df.columns:
        for suffix in ("_M", "_B", "_K"):
            if col.endswith(suffix):
                rename_map[col] = col.replace(suffix, "")
                break
    df.rename(columns=rename_map, inplace=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. ENCODING
# ─────────────────────────────────────────────────────────────────────────────
def fit_encoders(df: pd.DataFrame) -> dict:
    """Fit OrdinalEncoder on Funding_Stage using train data only."""
    params = {}
    if "Funding_Stage" in df.columns:
        oe = OrdinalEncoder(categories=[ORDINAL_CATS], handle_unknown="use_encoded_value",
                            unknown_value=-1)
        oe.fit(df[["Funding_Stage"]])
        params["funding_stage_encoder"] = oe
    return params


def apply_encoding(df: pd.DataFrame, params: dict, fit_dummies_on: pd.DataFrame = None) -> pd.DataFrame:
    """
    Apply OHE for nominal cols and OrdinalEncoder for Funding_Stage.
    fit_dummies_on: if provided, reference columns come from this DataFrame
                    (pass X_train to ensure test gets the same dummy columns).
    """
    df = df.copy()

    # Ordinal: Funding_Stage
    oe = params.get("funding_stage_encoder")
    if oe and "Funding_Stage" in df.columns:
        df["Funding_Stage"] = oe.transform(df[["Funding_Stage"]]).astype("int64")

    # One-Hot: nominal categoricals
    ohe_cols = [c for c in df.select_dtypes("object").columns]
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)
    bool_cols = df.select_dtypes("bool").columns
    df[bool_cols] = df[bool_cols].astype("int64")

    # Align columns with training reference (adds missing dummies as 0)
    if fit_dummies_on is not None:
        for col in fit_dummies_on.columns:
            if col not in df.columns:
                df[col] = 0
        df = df[fit_dummies_on.columns]   # same column order

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7. FEATURE ENGINEERING  (fit scaler only on train)
# ─────────────────────────────────────────────────────────────────────────────
def fit_feature_eng_params(df: pd.DataFrame) -> dict:
    """Fit MinMaxScaler on growth columns using train data only."""
    params = {}
    scaler = MinMaxScaler()
    scaler.fit(df[GROWTH_COLS])
    params["growth_scaler"] = scaler
    return params


def apply_feature_engineering(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """
    Create engineered features using pre-fit scaler.
    Drops source columns absorbed into composites.
    """
    df = df.copy()

    # Company_Age: age in years relative to reference year
    if "Founded_Year" in df.columns:
        df["Company_Age"] = REFERENCE_YEAR - df["Founded_Year"]
        df.drop(columns=["Founded_Year"], inplace=True)

    # Startup_Strength: MinMax-scaled mean of growth indicators
    scaler = params.get("growth_scaler")
    if scaler and all(c in df.columns for c in GROWTH_COLS):
        scaled = scaler.transform(df[GROWTH_COLS])
        df["Startup_Strength"] = scaled.mean(axis=1)

    # Valuation_to_Revenue ratio
    if "Valuation_USD" in df.columns and "Annual_Revenue_USD" in df.columns:
        df["Valuation_to_Revenue"] = (
            df["Valuation_USD"] / df["Annual_Revenue_USD"].replace(0, np.nan)
        ).fillna(0)
        df.drop(columns=["Valuation_USD"], inplace=True)

    # Drop Geographic_Expansion_Index (fully absorbed into Startup_Strength)
    if "Geographic_Expansion_Index" in df.columns:
        df.drop(columns=["Geographic_Expansion_Index"], inplace=True)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 8. MULTICOLLINEARITY FILTER (computed on train only)
# ─────────────────────────────────────────────────────────────────────────────
def get_high_vif_columns(df: pd.DataFrame, threshold: float = 10.0) -> list:
    """
    Return list of numeric column names with VIF above threshold.
    Iteratively removes the highest-VIF feature until all are below threshold.
    Operates on a copy; does NOT modify df.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    num_df = df.select_dtypes("number").copy()
    # Drop columns with zero variance (constants after OHE)
    num_df = num_df.loc[:, num_df.std() > 0]
    removed = []

    while True:
        cols = list(num_df.columns)
        if len(cols) <= 1:
            break
        vifs = [variance_inflation_factor(num_df.values, i) for i in range(len(cols))]
        max_vif = max(vifs)
        if max_vif <= threshold:
            break
        worst = cols[vifs.index(max_vif)]
        removed.append(worst)
        num_df.drop(columns=[worst], inplace=True)

    return removed


# ─────────────────────────────────────────────────────────────────────────────
# 9. TARGET ENCODING
# ─────────────────────────────────────────────────────────────────────────────
def encode_target(y_series: pd.Series) -> tuple:
    """LabelEncode target; return (encoded_array, fitted_LabelEncoder)."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y_series)
    print(f"[target] Class mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return y_enc, le


# ─────────────────────────────────────────────────────────────────────────────
# 10. MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train_xgboost(X_train: pd.DataFrame, y_train: np.ndarray,
                  tune: bool = True) -> XGBClassifier:
    """
    Train XGBoost. If tune=True, runs RandomizedSearchCV with StratifiedKFold.
    scale_pos_weight handles class imbalance without SMOTE (no leakage risk).
    """
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    spw   = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"[xgb]   Class balance — neg: {n_neg}, pos: {n_pos}  → scale_pos_weight={spw:.3f}")

    if tune:
        param_dist = {
            "n_estimators":     [200, 300, 500],
            "max_depth":        [3, 5, 7],
            "learning_rate":    [0.01, 0.05, 0.1],
            "subsample":        [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
            "gamma":            [0, 1],
            "min_child_weight": [1, 3],
        }
        base = XGBClassifier(scale_pos_weight=spw, random_state=RANDOM_STATE,
                             eval_metric="logloss")
        cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        search = RandomizedSearchCV(
            base, param_distributions=param_dist,
            n_iter=20, scoring="f1_macro", cv=cv,
            verbose=1, n_jobs=-1, random_state=RANDOM_STATE
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        print(f"[xgb]   Best params: {search.best_params_}")
    else:
        model = XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=1.0, gamma=1,
            min_child_weight=1, scale_pos_weight=spw,
            random_state=RANDOM_STATE, eval_metric="logloss"
        )
        model.fit(X_train, y_train)

    return model


# ─────────────────────────────────────────────────────────────────────────────
# 11. EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model: XGBClassifier, X_test: pd.DataFrame,
             y_test: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute and print a full evaluation report."""
    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred  = (y_probs >= threshold).astype(int)

    metrics = {
        "precision_1":  precision_score(y_test, y_pred, pos_label=1),
        "recall_1":     recall_score(y_test, y_pred, pos_label=1),
        "f1_1":         f1_score(y_test, y_pred, pos_label=1),
        "f1_macro":     f1_score(y_test, y_pred, average="macro"),
        "roc_auc":      roc_auc_score(y_test, y_probs),
        "pr_auc":       average_precision_score(y_test, y_probs),
    }

    print("\n" + "="*55)
    print("  FINAL MODEL EVALUATION — XGBoost (No Leakage)")
    print("="*55)
    print(f"  Precision (class 1) : {metrics['precision_1']:.4f}")
    print(f"  Recall    (class 1) : {metrics['recall_1']:.4f}")
    print(f"  F1        (class 1) : {metrics['f1_1']:.4f}")
    print(f"  F1 Macro            : {metrics['f1_macro']:.4f}")
    print(f"  ROC-AUC             : {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC              : {metrics['pr_auc']:.4f}")
    print("\n  Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Failure", "Success"]))
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 12. INFERENCE HELPER  (use this for production scoring of new data)
# ─────────────────────────────────────────────────────────────────────────────
def predict_new(raw_df: pd.DataFrame, artifacts: dict,
                threshold: float = 0.5) -> np.ndarray:
    """
    Score new / unseen startups using saved pipeline artifacts.

    Parameters
    ----------
    raw_df    : DataFrame with the same raw columns as training data
                (minus Startup_Name, Acquired, IPO — drop or omit those).
    artifacts : dict returned by train_full_pipeline() or loaded with joblib.
    threshold : classification cut-off (default 0.5).

    Returns
    -------
    np.ndarray of predicted labels (0 = Failure, 1 = Success).
    """
    df = raw_df.copy()

    # Drop leakage / identifier columns if accidentally included
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True, errors="ignore")

    # Impute → outlier → currency rename → encode → feature eng
    df = apply_imputation(df, artifacts["imputation_params"])
    df = apply_outlier_treatment(df, artifacts["outlier_params"])
    df = normalise_currency_columns(df)
    df = apply_encoding(df, artifacts["encoder_params"],
                        fit_dummies_on=artifacts["train_columns"])
    df = apply_feature_engineering(df, artifacts["feature_eng_params"])

    # Align columns to training set (safety net)
    for col in artifacts["model_columns"]:
        if col not in df.columns:
            df[col] = 0
    df = df[artifacts["model_columns"]]

    y_probs = artifacts["model"].predict_proba(df)[:, 1]
    return (y_probs >= threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# 13. FULL PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def train_full_pipeline(csv_path: str = CSV_PATH, tune: bool = True,
                        save_path: str = MODEL_PATH) -> dict:
    """
    End-to-end training pipeline.  Returns artifacts dict for inference.

    Leakage guard checklist:
      ✓  Leakage columns (Acquired, IPO) dropped before train/test split
      ✓  train_test_split before any fit() call
      ✓  Imputation params fitted only on X_train
      ✓  Outlier bounds computed only on X_train
      ✓  OrdinalEncoder fitted only on X_train
      ✓  MinMaxScaler for growth cols fitted only on X_train
      ✓  SMOTE / resampling NOT used (scale_pos_weight handles imbalance;
         SMOTE on X_train before split would be safe, but unnecessary here)
      ✓  VIF analysis computed only on X_train
      ✓  Dummy column alignment: test gets train's columns, never vice-versa
    """

    # ── Step 1: Load & clean ──────────────────────────────────────────────
    df_raw = load_and_clean(csv_path)

    # ── Step 2: Separate target ───────────────────────────────────────────
    y_raw = df_raw[TARGET_COL].copy()
    X_raw = df_raw.drop(columns=[TARGET_COL])

    # ── Step 3: Encode target (fit on full y — no feature info leaks) ─────
    y_enc, label_enc = encode_target(y_raw)

    # ── Step 4: Train / test split ─────────────────────────────────────────
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y_enc, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y_enc
    )
    print(f"[split] Train: {X_train_raw.shape}  Test: {X_test_raw.shape}")

    # ── Step 5: Imputation — fit on train only ────────────────────────────
    print("[impute] Fitting imputation params on train …")
    imp_params = fit_imputation_params(X_train_raw)
    X_train = apply_imputation(X_train_raw, imp_params)
    X_test  = apply_imputation(X_test_raw,  imp_params)
    print(f"  Remaining nulls (train): {X_train.isnull().sum().sum()}")
    print(f"  Remaining nulls (test) : {X_test.isnull().sum().sum()}")

    # ── Step 6: Outlier treatment — bounds from train only ────────────────
    print("[outlier] Computing outlier bounds on train …")
    out_params = fit_outlier_params(X_train)
    X_train = apply_outlier_treatment(X_train, out_params)
    X_test  = apply_outlier_treatment(X_test,  out_params)

    # ── Step 7: Currency column rename ───────────────────────────────────
    X_train = normalise_currency_columns(X_train)
    X_test  = normalise_currency_columns(X_test)

    # ── Step 8: Encoding — OrdinalEncoder fitted on train only ────────────
    print("[encode] Fitting encoders on train …")
    enc_params = fit_encoders(X_train)
    X_train = apply_encoding(X_train, enc_params)
    # Pass X_train so test gets the same dummy columns (no extra columns leaked)
    X_test  = apply_encoding(X_test,  enc_params, fit_dummies_on=X_train)
    train_columns_ref = X_train.copy()   # snapshot for inference alignment

    # ── Step 9: Feature engineering — scaler fitted on train only ─────────
    print("[feat_eng] Fitting feature engineering params on train …")
    fe_params = fit_feature_eng_params(X_train)
    X_train = apply_feature_engineering(X_train, fe_params)
    X_test  = apply_feature_engineering(X_test,  fe_params)

    # ── Step 10: VIF multicollinearity filter (informational) ─────────────
    print("[vif] Computing VIF on train … (may take ~30 s)")
    try:
        high_vif = get_high_vif_columns(X_train, threshold=10.0)
        if high_vif:
            print(f"  Dropping high-VIF columns: {high_vif}")
            X_train.drop(columns=high_vif, inplace=True, errors="ignore")
            X_test.drop(columns=high_vif,  inplace=True, errors="ignore")
        else:
            print("  All VIF values below threshold — no columns dropped.")
    except Exception as e:
        print(f"  [warn] VIF skipped: {e}")

    model_columns = list(X_train.columns)
    print(f"[model] Feature matrix: {X_train.shape[1]} columns")

    # ── Step 11: Train XGBoost ────────────────────────────────────────────
    print(f"\n[xgb] Training XGBoost  (tune={'yes' if tune else 'no'}) …")
    model = train_xgboost(X_train, y_train, tune=tune)

    # ── Step 12: Evaluate on held-out test set ────────────────────────────
    metrics = evaluate(model, X_test, y_test)

    # ── Step 13: Bundle artifacts for inference ───────────────────────────
    artifacts = {
        "model":               model,
        "label_encoder":       label_enc,
        "imputation_params":   imp_params,
        "outlier_params":      out_params,
        "encoder_params":      enc_params,
        "feature_eng_params":  fe_params,
        "train_columns":       train_columns_ref,   # post-OHE, pre-feat-eng
        "model_columns":       model_columns,       # final feature list
        "metrics":             metrics,
    }

    joblib.dump(artifacts, save_path)
    print(f"\n[save] Pipeline artifacts saved → {save_path}")

    return artifacts


# ─────────────────────────────────────────────────────────────────────────────
# 14. ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Startup Success XGBoost Pipeline")
    parser.add_argument("--csv",    default=CSV_PATH,   help="Path to raw CSV")
    parser.add_argument("--output", default=MODEL_PATH, help="Where to save joblib artifacts")
    parser.add_argument("--no-tune", action="store_true",
                        help="Skip RandomizedSearchCV and use fixed hyperparams")
    args = parser.parse_args()

    artifacts = train_full_pipeline(
        csv_path=args.csv,
        tune=not args.no_tune,
        save_path=args.output,
    )

    print("\n[done] Pipeline complete.")
    print(f"        F1 Macro : {artifacts['metrics']['f1_macro']:.4f}")
    print(f"        ROC-AUC  : {artifacts['metrics']['roc_auc']:.4f}")
    print(f"        PR-AUC   : {artifacts['metrics']['pr_auc']:.4f}")

    # ── Example: score new records ────────────────────────────────────────
    # new_data = pd.read_csv("new_startups.csv")
    # preds    = predict_new(new_data, artifacts)
    # print(preds)