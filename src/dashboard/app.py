"""
Streamlit dashboard for the Customer Churn Prediction project.

Pages:
    1. Home — API status, model metrics, best parameters.
    2. Single Customer Prediction — form + POST /predict.
    3. Batch Prediction — CSV upload + POST /predict/batch.
    4. Model Insights — SHAP plots and business findings.
"""

import json
import os
from dataclasses import asdict
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Cached API helpers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=30)
def get_health() -> dict[str, Any] | None:
    """Call GET /health and return JSON, or None on failure."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


@st.cache_data(ttl=30)
def get_model_metrics() -> dict[str, Any] | None:
    """Call GET /model-metrics and return JSON, or None on failure."""
    try:
        r = requests.get(f"{API_BASE_URL}/model-metrics", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# CustomerInput schema (matches FastAPI schema)
# ---------------------------------------------------------------------------

GENDER_OPTIONS = ["Male", "Female"]
PARTNER_OPTIONS = ["Yes", "No"]
DEPENDENTS_OPTIONS = ["Yes", "No"]
PHONE_SERVICE_OPTIONS = ["Yes", "No"]
MULTIPLE_LINES_OPTIONS = ["Yes", "No", "No phone service"]
INTERNET_SERVICE_OPTIONS = ["DSL", "Fiber optic", "No"]
ONLINE_SECURITY_OPTIONS = ["Yes", "No", "No internet service"]
ONLINE_BACKUP_OPTIONS = ["Yes", "No", "No internet service"]
DEVICE_PROTECTION_OPTIONS = ["Yes", "No", "No internet service"]
TECH_SUPPORT_OPTIONS = ["Yes", "No", "No internet service"]
STREAMING_TV_OPTIONS = ["Yes", "No", "No internet service"]
STREAMING_MOVIES_OPTIONS = ["Yes", "No", "No internet service"]
CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]
PAPERLESS_BILLING_OPTIONS = ["Yes", "No"]
PAYMENT_METHOD_OPTIONS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


def make_customer_input(form_data: dict) -> dict:
    """Convert sidebar form data to CustomerInput dict for the API."""
    return {
        "gender": form_data["gender"],
        "SeniorCitizen": 1 if form_data["senior_citizen"] == "Yes" else 0,
        "Partner": form_data["partner"],
        "Dependents": form_data["dependents"],
        "tenure": int(form_data["tenure"]),
        "PhoneService": form_data["phone_service"],
        "MultipleLines": form_data["multiple_lines"],
        "InternetService": form_data["internet_service"],
        "OnlineSecurity": form_data["online_security"],
        "OnlineBackup": form_data["online_backup"],
        "DeviceProtection": form_data["device_protection"],
        "TechSupport": form_data["tech_support"],
        "StreamingTV": form_data["streaming_tv"],
        "StreamingMovies": form_data["streaming_movies"],
        "Contract": form_data["contract"],
        "PaperlessBilling": form_data["paperless_billing"],
        "PaymentMethod": form_data["payment_method"],
        "MonthlyCharges": float(form_data["monthly_charges"]),
        "TotalCharges": float(form_data["total_charges"]),
    }


def csv_row_to_customer_input(row: dict) -> dict:
    """
    Convert a raw CSV row dict to a CustomerInput dict.

    - Drops forbidden columns: customerID, Churn.
    - Coerces TotalCharges to float (handles whitespace strings).
    - Ensures SeniorCitizen is int 0/1.
    """
    FORBIDDEN = {"customerID", "Churn"}

    cleaned = {k: v for k, v in row.items() if k not in FORBIDDEN}

    # TotalCharges may be a whitespace string — coerce safely
    tc = cleaned.get("TotalCharges", "")
    try:
        cleaned["TotalCharges"] = float(tc)
    except (ValueError, TypeError):
        cleaned["TotalCharges"] = 0.0

    cleaned["SeniorCitizen"] = int(cleaned.get("SeniorCitizen", 0))
    cleaned["tenure"] = int(cleaned.get("tenure", 0))
    cleaned["MonthlyCharges"] = float(cleaned.get("MonthlyCharges", 0.0))

    return cleaned


def risk_tier(probability: float) -> tuple[str, str]:
    """Return (tier_label, color) given a churn probability 0-1."""
    if probability >= 0.7:
        return "High", "red"
    if probability >= 0.4:
        return "Medium", "orange"
    return "Low", "green"


def risk_recommendation(tier: str) -> str:
    if tier == "High":
        return "Immediately contact with retention offer"
    if tier == "Medium":
        return "Schedule proactive outreach within 30 days"
    return "Continue standard engagement"


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Churn AI", layout="wide", page_icon="📊")

st.markdown(
    """
    <style>
    .metric-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 2px 2px 8px rgba(0,0,0,0.07);
        background: #ffffff;
        text-align: center;
    }
    .metric-label { font-size: 0.85rem; color: #666; font-weight: 600; }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a3c5e; }
    .footer { text-align: center; color: #aaa; font-size: 0.8rem; margin-top: 40px; }
    .high-risk { color: #e74c3c; font-weight: 700; }
    .medium-risk { color: #f39c12; font-weight: 700; }
    .low-risk { color: #27ae60; font-weight: 700; }
    .info-box {
        background: #eaf4fb;
        border-left: 4px solid #3498db;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.9rem;
        color: #2c3e50;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("📊 Churn AI")
st.sidebar.markdown("Navigate between dashboard sections below.\n")

pages = [
    "🏠 Home",
    "🔍 Single Customer Prediction",
    "📊 Batch Prediction",
    "📈 Model Insights",
]
page = st.sidebar.radio("Go to", pages, label_visibility="collapsed")

# ---------------------------------------------------------------------------
# PAGE 1 — Home
# ---------------------------------------------------------------------------

if page == "🏠 Home":
    st.title("Customer Churn Prediction Dashboard")
    st.markdown(
        "**AI-powered churn risk scoring with explainable predictions**"
    )

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    with st.spinner("Checking API..."):
        health = get_health()
        metrics = get_model_metrics()

    if health is None:
        status_label = "🔴 Offline"
        status_color = "🔴"
    else:
        status_label = "🟢 Healthy"
        status_color = "🟢"

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="API Status",
            value=status_label,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        version = health.get("model_version", "—") if health else "—"
        st.metric(label="Model Version", value=version)

    with col3:
        roc_auc = "—"
        if metrics:
            roc_auc = f"{metrics.get('roc_auc', 0):.4f}"
        st.metric(label="ROC-AUC Score", value=roc_auc)

    with col4:
        total = "—"
        if health:
            total = health.get("total_predictions", "—")
        st.metric(label="Total Predictions Served", value=total)

    st.markdown("---")

    # Info box
    st.markdown(
        """
        <div class="info-box">
        This dashboard connects to a live FastAPI model serving endpoint.
        Use it to score individual customers or batch-upload CSV files to
        identify at-risk accounts. Each prediction includes SHAP-based
        explanations to help your team take targeted retention actions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Model performance table
    st.subheader("Model Performance Metrics")
    if metrics:
        df_metrics = pd.DataFrame(
            [
                {
                    "Model Name": "XGBoost (Tuned)",
                    "ROC-AUC": f"{metrics.get('roc_auc', 0):.4f}",
                    "F1 Score": f"{metrics.get('f1', 0):.4f}",
                    "Precision": f"{metrics.get('precision', 0):.4f}",
                    "Recall": f"{metrics.get('recall', 0):.4f}",
                }
            ]
        )
        st.dataframe(
            df_metrics.style.set_properties(**{"text-align": "center"}),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("⚠️ Could not load model metrics — is the API running?")

    # Best params table
    st.markdown("---")
    st.subheader("Best Hyperparameters (Optuna)")
    try:
        with open("data/processed/best_params.json") as f:
            best_params = json.load(f)
        df_params = pd.DataFrame(
            [{"Parameter": k, "Value": v} for k, v in best_params.items()]
        )
        st.dataframe(df_params, use_container_width=True, hide_index=True)
    except Exception:
        st.info("No best_params.json found. Run tuning first.")

    st.markdown('<div class="footer">Built with FastAPI + XGBoost + SHAP + Streamlit</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE 2 — Single Customer Prediction
# ---------------------------------------------------------------------------

elif page == "🔍 Single Customer Prediction":
    st.title("Predict Churn Risk for a Single Customer")

    health = get_health()
    api_online = health is not None

    if not api_online:
        st.error("🔴 API is offline — prediction is disabled. Start the FastAPI server and refresh.")
        st.stop()

    with st.sidebar:
        st.markdown("### Customer Information")
        st.markdown("Fill in all fields and click **Predict**.")

        gender = st.selectbox("Gender", GENDER_OPTIONS)
        senior_citizen = st.radio("Senior Citizen", ["No", "Yes"], horizontal=True)
        partner = st.selectbox("Partner", PARTNER_OPTIONS)
        dependents = st.selectbox("Dependents", DEPENDENTS_OPTIONS)

        st.markdown("---")
        st.markdown("### Service Details")
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", PHONE_SERVICE_OPTIONS)
        multiple_lines = st.selectbox("Multiple Lines", MULTIPLE_LINES_OPTIONS)
        internet_service = st.selectbox("Internet Service", INTERNET_SERVICE_OPTIONS)
        online_security = st.selectbox("Online Security", ONLINE_SECURITY_OPTIONS)
        online_backup = st.selectbox("Online Backup", ONLINE_BACKUP_OPTIONS)
        device_protection = st.selectbox("Device Protection", DEVICE_PROTECTION_OPTIONS)
        tech_support = st.selectbox("Tech Support", TECH_SUPPORT_OPTIONS)
        streaming_tv = st.selectbox("Streaming TV", STREAMING_TV_OPTIONS)
        streaming_movies = st.selectbox("Streaming Movies", STREAMING_MOVIES_OPTIONS)

        st.markdown("---")
        st.markdown("### Billing")
        contract = st.selectbox("Contract Type", CONTRACT_OPTIONS)
        paperless_billing = st.selectbox("Paperless Billing", PAPERLESS_BILLING_OPTIONS)
        payment_method = st.selectbox("Payment Method", PAYMENT_METHOD_OPTIONS)
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 1000.0, 70.0, 0.1)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 500.0, 0.1)

        form_data = {
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure": tenure,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "contract": contract,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
        }

    st.markdown("---")
    predict_clicked = st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True)

    if predict_clicked:
        with st.spinner("Analyzing..."):
            try:
                customer = make_customer_input(form_data)
                resp = requests.post(
                    f"{API_BASE_URL}/predict",
                    json=customer,
                    timeout=15,
                )
                resp.raise_for_status()
                result = resp.json()
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

        prob = result.get("churn_probability", 0.0)
        tier, tier_color = risk_tier(prob)
        pct = f"{prob * 100:.1f}%"
        pred = result.get("churn_prediction", "Unknown")

        st.markdown("---")
        res_col1, res_col2, res_col3 = st.columns([1, 1, 1])

        with res_col1:
            color_map = {"red": "🔴 High Risk", "orange": "🟠 Medium Risk", "green": "🟢 Low Risk"}
            st.metric(label="Churn Probability", value=pct)
            if tier == "High":
                st.error(color_map[tier_color])
            elif tier == "Medium":
                st.warning(color_map[tier_color])
            else:
                st.success(color_map[tier_color])

        with res_col2:
            st.markdown("#### Churn Prediction")
            pred_icon = "⚠️ YES — Customer at risk" if pred == "Yes" else "✅ NO — Customer likely to stay"
            st.markdown(f"**{pred_icon}**")
            st.markdown(f"**Risk Tier:** {tier}")

        with res_col3:
            st.markdown("#### Recommended Action")
            st.info(f"📋 *{risk_recommendation(tier)}*")

        st.markdown("---")

        # SHAP reasons
        shap_values = result.get("shap_values", [])
        feature_names = result.get("feature_names", [])

        if shap_values and feature_names:
            combined = list(zip(feature_names, shap_values))
            top_positive = sorted(combined, key=lambda x: x[1], reverse=True)[:5]
            top_negative = sorted(combined, key=lambda x: x[1])[:3]
            top3 = top_positive[:3]

            st.subheader("Top 3 Factors Driving This Prediction")

            fig, ax = plt.subplots(figsize=(10, 4))
            names = [x[0] for x in top3]
            vals = [x[1] for x in top3]
            colors = ["#e74c3c" if v > 0 else "#3498db" for v in vals]
            ax.barh(names, vals, color=colors)
            ax.axvline(0, color="black", linewidth=0.5)
            ax.set_xlabel("SHAP Value (Red=↑ Churn Risk, Blue=↓ Churn Risk)")
            ax.set_title("Top 3 SHAP Feature Contributions")
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("SHAP explanations not available in this response.")

        st.markdown("---")
        st.markdown(
            f"""
            <div class="info-box">
            <strong>Business Recommendation:</strong> {risk_recommendation(tier)}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 3 — Batch Prediction
# ---------------------------------------------------------------------------

elif page == "📊 Batch Prediction":
    st.title("Batch Churn Risk Scoring")

    health = get_health()
    if health is None:
        st.error("🔴 API is offline — batch prediction disabled.")
        st.stop()

    uploaded = st.file_uploader(
        "Upload a CSV file with customer records",
        type=["csv"],
        help="CSV must contain one row per customer with all required fields matching the API schema.",
    )

    if uploaded:
        try:
            df_raw = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()

        st.success(f"Loaded {len(df_raw)} customer records")
        st.markdown("**Preview (first 5 rows):**")
        st.dataframe(df_raw.head(), use_container_width=True, hide_index=True)

        score_clicked = st.button("🚀 Score All Customers", type="primary", use_container_width=True)

        if score_clicked:
            # API enforces a max of 100 customers per request; chunk larger uploads.
            CHUNK_SIZE = 100
            records = [csv_row_to_customer_input(row) for row in df_raw.to_dict(orient="records")]
            total    = len(records)

            predictions: list[dict] = []
            progress = st.progress(0.0, text=f"Scoring 0 / {total} customers...")

            try:
                for start in range(0, total, CHUNK_SIZE):
                    chunk = records[start : start + CHUNK_SIZE]
                    resp = requests.post(
                        f"{API_BASE_URL}/predict/batch",
                        json=chunk,
                        timeout=120,
                    )
                    resp.raise_for_status()
                    predictions.extend(resp.json())

                    scored = min(start + CHUNK_SIZE, total)
                    progress.progress(scored / total, text=f"Scoring {scored} / {total} customers...")
            except Exception as e:
                progress.empty()
                st.error(f"Batch prediction failed: {e}")
                st.stop()

            progress.empty()

            if not predictions:
                st.warning("No predictions returned.")
                st.stop()

            df_results = pd.DataFrame(predictions)

            # Summary metrics
            high_count = sum(1 for p in predictions if p.get("risk_tier") == "High")
            medium_count = sum(1 for p in predictions if p.get("risk_tier") == "Medium")
            low_count = sum(1 for p in predictions if p.get("risk_tier") == "Low")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Customers", len(predictions))
            m2.metric("🔴 High Risk", high_count)
            m3.metric("🟠 Medium Risk", medium_count)
            m4.metric("🟢 Low Risk", low_count)

            st.markdown("---")

            # Pie chart
            st.subheader("Risk Tier Distribution")
            tier_counts = {"High": high_count, "Medium": medium_count, "Low": low_count}
            fig, ax = plt.subplots()
            colors_pie = ["#e74c3c", "#f39c12", "#27ae60"]
            wedges, texts, autotexts = ax.pie(
                tier_counts.values(),
                labels=tier_counts.keys(),
                autopct="%1.1f%%",
                colors=colors_pie,
                startangle=90,
            )
            ax.set_title("Churn Risk Distribution")
            plt.tight_layout()
            st.pyplot(fig)

            st.markdown("---")

            # Results table with color coding
            st.subheader("Full Results")
            def color_risk_tier(val):
                if val == "High":
                    return "background-color: #fdecea; color: #c0392b"
                if val == "Medium":
                    return "background-color: #fef9e7; color: #f39c12"
                if val == "Low":
                    return "background-color: #eafaf1; color: #27ae60"
                return ""

            st.dataframe(
                df_results.style.applymap(color_risk_tier, subset=["risk_tier"]),
                use_container_width=True,
                hide_index=True,
            )

            # Download
            csv_str = df_results.to_csv(index=False)
            st.download_button(
                "📥 Download Results CSV",
                data=csv_str,
                file_name="churn_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.info("Click **🚀 Score All Customers** to run batch prediction.")
    else:
        st.info("Upload a CSV file above to get started.")


# ---------------------------------------------------------------------------
# PAGE 4 — Model Insights
# ---------------------------------------------------------------------------

elif page == "📈 Model Insights":
    st.title("Model Explainability & Performance Insights")

    st.markdown("---")
    st.subheader("1. SHAP Global Explanations")

    try:
        st.image(
            "notebooks/shap_feature_importance.png",
            caption="Feature Importance: Bars show the mean |SHAP value| — higher bars contribute more to churn predictions on average.",
            use_container_width=True,
        )
    except Exception:
        st.warning("shap_feature_importance.png not found in notebooks/.")

    try:
        st.image(
            "notebooks/shap_summary_beeswarm.png",
            caption="SHAP Summary (Beeswarm): Each dot is one customer. Red = high feature value, Blue = low. Position on X-axis = impact on model output (right = increases churn probability).",
            use_container_width=True,
        )
    except Exception:
        st.warning("shap_summary_beeswarm.png not found in notebooks/.")

    st.markdown("---")
    st.subheader("2. SHAP Local Explanations")

    idx = st.selectbox("Select Customer Index", [0, 5, 10], key="local_idx")
    local_img = f"notebooks/shap_local_{idx}.png"
    try:
        st.image(
            local_img,
            caption=f"Waterfall Plot for Customer {idx}: Shows how each feature pushes this customer's prediction away from the base value. Base value = average model output across all customers.",
            use_container_width=True,
        )
    except Exception:
        st.warning(f"{local_img} not found in notebooks/.")

    st.markdown("---")
    st.subheader("3. Business Insights")

    insights = [
        {
            "Finding": "Short tenure is the top churn driver",
            "Impact": "Customers in first 0–12 months are significantly more likely to churn",
            "Recommended Action": "Implement early-engagement touchpoints at 30/60/90 day milestones",
        },
        {
            "Finding": "Month-to-month contract has highest churn rate",
            "Impact": "42%+ churn rate vs <3% for two-year contracts",
            "Recommended Action": "Offer incentives for annual contract upgrades; add 6-month loyalty discount",
        },
        {
            "Finding": "Fiber optic customers churn more",
            "Impact": "Fiber customers churn at 42% vs 19% for DSL — may reflect service quality or pricing issues",
            "Recommended Action": "Audit fiber service quality; consider bundling with tech support to reduce friction",
        },
        {
            "Finding": "Lack of TechSupport & OnlineSecurity",
            "Impact": "Customers without these add-ons churn at 40%+ vs 15% with them",
            "Recommended Action": "Proactively offer free trial of TechSupport; include in onboarding bundle",
        },
        {
            "Finding": "Electronic check payment method linked to high churn",
            "Impact": "45% of electronic check customers churn — strongest payment method signal",
            "Recommended Action": "Encourage auto-pay via credit card or bank transfer with small incentive",
        },
    ]

    df_insights = pd.DataFrame(insights)
    st.dataframe(
        df_insights.style.set_properties(
            **{
                "text-align": "left",
                "max-width": "300px",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown('<div class="footer">Built with FastAPI + XGBoost + SHAP + Streamlit</div>', unsafe_allow_html=True)
