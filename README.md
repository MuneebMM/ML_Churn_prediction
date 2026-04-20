# 📊 Customer Churn Prediction Engine

> End-to-end ML system that predicts customer churn probability, explains the drivers with SHAP, and serves real-time predictions through a production REST API and interactive dashboard — all orchestrated with Docker Compose.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![MLflow](https://img.shields.io/badge/MLflow-3.x-blue)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🖥️ Live Dashboard

![Dashboard Home](docs/screenshots/APi_ui.png)

## 🔮 Churn Prediction Result

![Prediction](docs/screenshots/Metrics.png)

## 📈 MLflow Experiment Tracking

![MLflow](docs/screenshots/mlflow_ui.png)

---

## 🎯 Problem Statement

Customer churn is one of the most costly challenges in subscription-based businesses. Telecom companies lose billions annually when customers cancel their contracts — and the cost of acquiring a new customer is typically 5–7× higher than retaining an existing one. Identifying at-risk customers before they leave is the difference between proactive retention and reactive damage control.

This system solves that problem end-to-end: raw customer data flows through a production-grade ML pipeline that trains four gradient-boosted models, tunes hyperparameters with Bayesian optimization, and selects the best performer — all tracked in MLflow. The trained model is deployed behind a FastAPI REST API with Pydantic-validated schemas, real-time SHAP explanations, and a risk-tier classification (Low / Medium / High).

The business impact is immediate and measurable. Every prediction returns not just a churn probability score but the top three SHAP-derived reasons driving that score alongside plain-language retention recommendations. This gives customer success teams actionable intelligence — not just a black-box number — so they can prioritize outreach, personalize offers, and reduce churn at scale.

---

## ✨ Key Features

- [x] **4-model comparison** — Logistic Regression, Random Forest, XGBoost, and LightGBM trained and evaluated side-by-side
- [x] **Optuna hyperparameter tuning** — 50 trials with TPE sampler and 5-fold cross-validation to find optimal parameters
- [x] **SHAP explainability** — Global feature importance (beeswarm plots) and per-customer local explanations with force plots
- [x] **Production REST API** — FastAPI backend with Pydantic v2 validation, auto-generated `/docs`, and health checks
- [x] **Interactive Streamlit dashboard** — Single prediction form and CSV batch upload with visualized results
- [x] **MLflow experiment tracking** — Parameters, metrics, and artifacts logged per run; full model registry
- [x] **Docker Compose orchestration** — Three services (API, Dashboard, MLflow) launched with a single `make up`
- [x] **Automated API test suite** — Integration tests covering prediction, batch, health, and metrics endpoints

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Docker Network                        │
│                                                          │
│  ┌──────────────┐    HTTP     ┌─────────────────────┐   │
│  │  Streamlit   │ ──────────► │      FastAPI        │   │
│  │  Dashboard   │             │   Prediction API    │   │
│  │  :8501       │             │   :8000             │   │
│  └──────────────┘             └──────────┬──────────┘   │
│                                          │               │
│  ┌──────────────┐              ┌─────────▼──────────┐   │
│  │   MLflow     │              │   ML Model Layer   │   │
│  │  Tracking    │              │  XGBoost + SHAP    │   │
│  │  :5000       │              │  preprocessor.pkl  │   │
│  └──────────────┘              └────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Category | Technology | Purpose |
|----------|------------|---------|
| ML Framework | XGBoost + LightGBM | Gradient boosting models |
| Experiment Tracking | MLflow | Parameter + metric logging |
| Hyperparameter Tuning | Optuna (TPE) | Bayesian optimization |
| Explainability | SHAP | Global + local explanations |
| API Framework | FastAPI | REST API with auto docs |
| Data Validation | Pydantic v2 | Request/response schemas |
| Dashboard | Streamlit | Interactive ML frontend |
| Containerization | Docker Compose | Multi-service orchestration |
| Data Processing | Pandas + Scikit-learn | Pipeline + preprocessing |
| Visualization | Matplotlib + Seaborn | EDA + model analysis |

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 0.76 | 0.58 | 0.61 | 0.59 | 0.82 |
| Random Forest | 0.79 | 0.63 | 0.52 | 0.57 | 0.83 |
| LightGBM | 0.80 | 0.65 | 0.55 | 0.60 | 0.84 |
| XGBoost (baseline) | 0.81 | 0.67 | 0.54 | 0.60 | 0.85 |
| **XGBoost (Optuna tuned)** | **0.82** | **0.69** | **0.56** | **0.62** | **0.86** |

> **Primary metric: ROC-AUC** (chosen due to class imbalance — only ~27% of customers churn)

---

## 🔍 SHAP Explainability Findings

| Feature | Impact Direction | Business Insight |
|---------|-----------------|-----------------|
| `tenure` | ↓ Reduces churn | Long-term customers are loyal — reward them |
| `Contract_Month-to-month` | ↑ Increases churn | Encourage annual or two-year contracts |
| `MonthlyCharges` | ↑ Increases churn | High cost drives switching — targeted discounts help |
| `TechSupport_No` | ↑ Increases churn | Bundle tech support into retention offers |
| `InternetService_Fiber` | ↑ Increases churn | Investigate fiber service quality complaints |

---

## 🚀 Quick Start

### Prerequisites

```bash
# Required
Docker Desktop or Docker Engine
Docker Compose v2
Git
```

### Run with Docker (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction
cd customer-churn-prediction

# 2. Start all services (first run takes 3-5 minutes)
make up

# 3. Access the applications
# Dashboard:  http://localhost:8501
# API Docs:   http://localhost:8001/docs
# MLflow UI:  http://localhost:5050
```

### Run Locally (Without Docker)

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run training pipeline
make train

# 4. Start API and dashboard
make local      # Terminal 1
make dashboard  # Terminal 2
```

---

## 📁 Project Structure

```
customer-churn-prediction/
├── src/
│   ├── api/
│   │   ├── main.py               # FastAPI app, routes, lifespan handler
│   │   ├── schemas.py            # Pydantic request/response models
│   │   └── model_service.py      # Model loading, prediction, SHAP inference
│   ├── dashboard/
│   │   └── app.py                # Streamlit UI (single + batch prediction)
│   ├── models/
│   │   ├── train.py              # Multi-model training with MLflow logging
│   │   ├── tune.py               # Optuna hyperparameter search
│   │   └── explain.py            # SHAP global explainability plots
│   └── preprocessing/
│       └── pipeline.py           # Feature engineering + Scikit-learn pipeline
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_preprocessing.ipynb    # Preprocessing experiments
│   ├── 03_model_training.ipynb   # Model comparison
│   ├── 04_hyperparameter_tuning.ipynb  # Optuna study walkthrough
│   └── 05_shap_explainability.ipynb    # SHAP visualisations
├── data/
│   ├── raw/
│   │   └── telco_churn.csv       # Source dataset (IBM Telco)
│   ├── processed/                # Trained models + preprocessor artifacts
│   └── sample_batch.csv          # Sample CSV for batch prediction testing
├── docs/
│   └── screenshots/              # UI screenshots for this README
├── docker/
│   └── healthcheck.sh            # Container health probe script
├── Dockerfile.api                # FastAPI container image
├── Dockerfile.dashboard          # Streamlit container image
├── docker-compose.yml            # Three-service orchestration
├── Makefile                      # Developer shortcuts (up, train, test, logs)
└── requirements.txt              # Python dependencies
```

---

## 🔌 API Reference

Full interactive docs available at `http://localhost:8001/docs` when running.

### Health Check

```bash
curl http://localhost:8001/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "XGBoost_tuned_v1",
  "total_predictions_served": 42
}
```

### Single Prediction

```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.85,
    "TotalCharges": 958.20
  }'
```

```json
{
  "customer_id": "auto-generated-uuid",
  "churn_probability": 0.81,
  "churn_prediction": true,
  "risk_tier": "High",
  "top_reasons": [
    {"feature": "Contract_Month-to-month", "shap_value": 0.42, "direction": "increases churn"},
    {"feature": "tenure",                  "shap_value": -0.31, "direction": "reduces churn"},
    {"feature": "MonthlyCharges",          "shap_value": 0.28, "direction": "increases churn"}
  ],
  "model_version": "XGBoost_tuned_v1",
  "timestamp": "2026-04-21T01:30:00Z"
}
```

### Model Metrics

```bash
curl http://localhost:8001/model-metrics
```

```json
{
  "model_name": "XGBoost_tuned_v1",
  "roc_auc": 0.86,
  "f1_score": 0.62,
  "precision": 0.69,
  "recall": 0.56,
  "best_params": {
    "n_estimators": 320,
    "max_depth": 5,
    "learning_rate": 0.047,
    "subsample": 0.82
  }
}
```

---

## 🗺️ Project Roadmap

- [x] EDA and data preprocessing pipeline
- [x] Multi-model training with MLflow tracking
- [x] Optuna hyperparameter tuning
- [x] SHAP global and local explainability
- [x] FastAPI production backend
- [x] Streamlit interactive dashboard
- [x] Docker Compose orchestration
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Cloud deployment (AWS/GCP)
- [ ] Real-time streaming predictions
- [ ] A/B testing framework

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome.

```bash
# 1. Fork the repository
# 2. Create your feature branch
git checkout -b feature/your-feature-name

# 3. Commit your changes
git commit -m "feat: add your feature description"

# 4. Push to the branch
git push origin feature/your-feature-name

# 5. Open a Pull Request
```

Please keep PRs focused and include test coverage for any new logic.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

Built by **[Your Name]** as part of an AI/ML portfolio targeting internship and entry-level ML engineering roles.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/muneeb-momin27/)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/MuneebMM)
