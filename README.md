# 🚀 VentureScope — Startup Funding Success Prediction

A leakage-aware machine learning system for predicting whether a startup is likely to secure funding using pre-investment business signals.

The project focuses on realistic evaluation, imbalance-aware modeling, and production-oriented ML practices.

---

## 📌 Problem Statement

Can startup funding success be predicted using only early-stage signals such as:

- financial metrics
- founder experience
- market opportunity
- product traction
- operational indicators

without leaking future outcome information?

---

## 📊 Dataset

- ~5,000 startup records
- 29 startup-related features
- Financial, founder, market, and traction signals

### 🎯 Target Variable

| Variable | Meaning |
|---|---|
| `Startup_Status` | Funded (1) / Not Funded (0) |

---

# 🧾 Feature Definitions

| Feature | Description |
|---|---|
| `Startup_Name` | Startup identifier |
| `Country` | Geographic location of startup |
| `Industry` | Startup sector/category |
| `Founded_Year` | Year the startup was founded |
| `Funding_Stage` | Startup funding stage (Seed, Series A, etc.) |
| `Total_Funding_USD_M` | Total funding raised (in millions USD) |
| `Annual_Revenue_USD_M` | Annual revenue generated |
| `Valuation_USD_B` | Startup valuation (in billions USD) |
| `Burn_Rate_Monthly_USD_K` | Monthly operational spending |
| `Marketing_Spend_USD_M` | Marketing investment |
| `Number_of_Employees` | Total employees in the startup |
| `Founder_Experience_Years` | Founder industry/startup experience |
| `Founder_Previous_Startups` | Number of startups previously founded |
| `Customer_Base_M` | Customer base size (in millions) |
| `Customer_Retention_Rate` | Percentage of retained customers |
| `Social_Media_Followers` | Brand/social media reach |
| `Geographic_Expansion_Index` | Expansion across regions/markets |
| `Tech_Stack` | Technologies used by the startup |
| `Tech_Debt_Score` | Technical debt/risk score |
| `Product_Market_Fit_Score` | Product-market fit strength |
| `Market_Size_TAM_USD_B` | Total addressable market size |
| `Regulatory_Risk_Level` | Regulatory/compliance risk |
| `Avg_Investor_Experience_Years` | Average investor experience |
| `Has_Top_Tier_VC` | Presence of top-tier VC backing |
| `Success_Score` | Composite startup growth indicator |
| `IPO` | Indicates whether startup went public |
| `Acquired` | Indicates whether startup was acquired |

---

## 🚨 Leakage Handling

To ensure realistic predictions, post-outcome features were removed from training.

### Removed Features

- `IPO`
- `Acquired`

### Carefully Evaluated

- `Success_Score` (possible representation leakage)

---

## ⚙️ Feature Engineering

Engineered features used in the final pipeline:

| Engineered Feature | Purpose |
|---|---|
| `Company_Age` | Startup maturity indicator |
| `Startup_Strength` | Combined growth & traction score |
| `Valuation_to_Revenue` | Valuation efficiency ratio |

### Startup Strength Calculation

Combined:
- Product Market Fit Score
- Customer Retention Rate
- Geographic Expansion Index

---

## 🧹 Preprocessing

- Missing value handling
- Outlier treatment
- Label Encoding + One-Hot Encoding
- Feature scaling
- Imbalance-aware training

---

## 🤖 Models Evaluated

| Model | ROC-AUC | PR-AUC | Verdict |
|---|---|---|---|
| Logistic Regression | 0.983 | 0.998 | Strong baseline |
| Random Forest | 0.988 | 0.999 | Strong ensemble |
| XGBoost (Leakage) | 0.991 | 0.999 | Invalid |
| **XGBoost (No Leakage)** | **0.982** | **0.998** | ✅ Final Model |

---

## 📈 Final Model Performance

| Metric | Score |
|---|---|
| F1 Score | 0.985 |
| F1 Macro | 0.991 |
| ROC-AUC | 0.982 |
| PR-AUC | 0.998 |

---

## 📊 Visualizations

### Class Distribution

![Class Distribution](images/class_distribution.png)

### Model Comparison

![Model Comparison](images/model_comparison.png)

### ROC Curves

![ROC Curves](images/roc_curve_all_models.png)

### Final Confusion Matrix

![Confusion Matrix](images/final_confusion_matrix.png)

---

## 🏗️ Production Pipeline

The final inference pipeline includes:

- preprocessing
- feature engineering
- encoding
- scaling
- XGBoost prediction pipeline

---

## 📂 Important Files

| File | Purpose |
|---|---|
| `Startup_Funding_Success_Prediction_All_Preprocessing_And_Models.ipynb` | Full experimentation notebook |
| `startup_pipeline_production.py` | Final production pipeline |
| `xgboost_startup_model.joblib` | Saved trained model |
| `app.py` | Local prediction application |
| `requirements.txt` | Project dependencies |

---

## ▶️ Run Locally

### 1. Clone Repository

```bash
git clone <https://github.com/aanaGoyal/VentureScope---Startup-Funding-Success-Prediction.git>
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Application

```bash
python app.py
```

---

## 🔑 Key Learnings

- Leakage can heavily inflate ML metrics
- PR-AUC is critical for imbalanced datasets
- Simpler models remain highly competitive
- Feature engineering improves business realism

---

## 🔮 Future Improvements

- SHAP explainability
- Probability calibration
- Ensemble methods
- Survival analysis

---

## 👨‍💻 Author

**Aana Goyal**