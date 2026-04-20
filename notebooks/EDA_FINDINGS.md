# EDA Findings — Telco Customer Churn

**Project:** Customer Churn Prediction
**Dataset:** IBM Telco Customer Churn (raw/telco_churn.csv)
**Date:** 2026-04-20

---

## Dataset Overview

| Property | Value |
|---|---|
| Total Rows | 7,043 |
| Total Columns | 21 |
| Target Column | Churn (Yes / No) |

---

## 1. Class Imbalance

The target variable is significantly imbalanced.

| Churn | Count | Proportion |
|---|---|---|
| No | ~5,174 | ~73.5% |
| Yes | ~1,869 | ~26.5% |

**Imbalance Ratio (No / Yes):** ~2.8 : 1

**Implications:**

- Use **stratified train/test splitting** to preserve class proportions in all partitions.
- Use **ROC-AUC** as the primary evaluation metric — accuracy is misleading on imbalanced data.
- Consider class weights (`class_weight='balanced'`) or SMOTE during model training.

---

## 2. Data Quality — TotalCharges

The `TotalCharges` column contains **whitespace-only string values** that must be cleaned before modeling.

| Issue | Detail |
|---|---|
| Whitespace rows | ~11 rows have `TotalCharges = ' '` (blank string) |
| Fix | Convert using `pd.to_numeric(errors='coerce')`, then drop rows with NaN |
| Rows dropped | ~11 (~0.16% of dataset — minimal impact) |

---

## 3. Feature Correlation with Churn

Features most correlated with churn (by absolute correlation coefficient):

| Rank | Feature | Direction | Notes |
|---|---|---|---|
| 1 | **Tenure** | Negative | Shorter tenure → higher churn |
| 2 | **MonthlyCharges** | Positive | Higher monthly charge → higher churn |
| 3 | **Contract type** | Categorical | Month-to-month contracts have highest churn |
| 4 | **TechSupport** | Categorical | Customers without tech support churn more |
| 5 | **OnlineSecurity** | Categorical | Customers without online security churn more |

> **Note:** `TotalCharges` is highly collinear with `tenure` (derived: tenure × MonthlyCharges ≈ TotalCharges). Include only one of the three related features to avoid multicollinearity.

---

## 4. Contract Type and Churn Rate

Month-to-month contract customers churn at a substantially higher rate than annual contract customers.

| Contract Type | Approximate Churn Rate |
|---|---|
| Month-to-Month | ~42% |
| One Year | ~11% |
| Two Year | ~3% |

The stark contrast makes contract type one of the most predictive single features.

---

## Implications for Modeling

### Feature Engineering

- **Encode contract type** as ordinal or one-hot with awareness of its high predictive power.
- **Bin tenure** into cohorts (0–12 months, 12–24 months, 24+ months) to capture non-linearity.
- **Create interaction features** between tenure and MonthlyCharges.
- **Flag customers without TechSupport or OnlineSecurity** as binary features.

### Preprocessing

- Drop or carefully handle the ~11 rows with invalid `TotalCharges`.
- Use `pd.to_numeric(errors='coerce')` to safely convert `TotalCharges`.
- One-hot encode categorical features with few categories; use ordinal encoding for `Contract`.

### Modeling Strategy

- **Stratified K-Fold cross-validation** to ensure consistent class distribution across folds.
- **Primary metric: ROC-AUC** (also track F1-score, precision, recall for minority class).
- Test tree-based models first (XGBoost, LightGBM, Random Forest) — they handle mixed numeric/categorical data well and are robust to outliers.
- Consider **class weights** or **SMOTE** if the model under-predicts the minority class.

### Business Context

- Early-stage customers (low tenure) are the highest-risk segment — interventions should target onboarding.
- Month-to-month customers are the highest-risk contract segment — conversion campaigns to annual contracts could reduce churn.
- Customers declining TechSupport and OnlineSecurity may be disengaged — proactive outreach could improve retention.
