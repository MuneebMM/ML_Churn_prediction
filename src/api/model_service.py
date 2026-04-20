"""
ModelService: loads artifacts and serves predictions with SHAP explanations.
"""

import json
import os
import uuid
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap

from src.api.schemas import ModelMetricsResponse, PredictionResponse

_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


class ModelService:
    """
    Singleton service that owns all ML artifacts and serves predictions.

    Attributes
    ----------
    model : XGBClassifier
        Fitted tuned XGBoost model.
    preprocessor : ColumnTransformer
        Fitted sklearn preprocessing pipeline.
    feature_names : list of str
        Post-encoding feature names aligned with SHAP columns.
    best_params : dict
        Hyperparameters used to train the model.
    explainer : shap.TreeExplainer
        SHAP explainer wrapping the model.
    prediction_count : int
        Running total of predictions served since startup.
    model_version : str
        Semantic version string for the deployed model.
    """

    def __init__(self, data_dir: str = None):
        """
        Load all artifacts from data_dir and initialise the SHAP explainer.

        Parameters
        ----------
        data_dir : str, optional
            Path to the directory containing model artifacts. Defaults to
            <project_root>/data/processed.
        """
        if data_dir is None:
            data_dir = os.path.join(_PROJECT_ROOT, "data", "processed")

        self.model        = joblib.load(os.path.join(data_dir, "best_model.pkl"))
        self.preprocessor = joblib.load(os.path.join(data_dir, "preprocessor.pkl"))

        with open(os.path.join(data_dir, "feature_names.json")) as f:
            self.feature_names: list[str] = json.load(f)

        with open(os.path.join(data_dir, "best_params.json")) as f:
            self.best_params: dict = json.load(f)

        self.explainer       = shap.TreeExplainer(self.model)
        self.prediction_count = 0
        self.model_version    = "1.0.0"

        print("ModelService initialized successfully")

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def preprocess_input(self, customer_data: dict) -> np.ndarray:
        """
        Convert a raw customer dict into the transformed feature array.

        Parameters
        ----------
        customer_data : dict
            Keys match CustomerInput field names.

        Returns
        -------
        np.ndarray
            Shape (1, n_features) ready for model inference.
        """
        df = pd.DataFrame([customer_data])
        return self.preprocessor.transform(df)

    # ------------------------------------------------------------------
    # Risk tier
    # ------------------------------------------------------------------

    def get_risk_tier(self, probability: float) -> str:
        """
        Map a churn probability to a human-readable risk tier.

        Parameters
        ----------
        probability : float
            Predicted churn probability in [0, 1].

        Returns
        -------
        str
            'Low' (<0.3), 'Medium' (0.3–0.7), or 'High' (>=0.7).
        """
        if probability < 0.3:
            return "Low"
        if probability < 0.7:
            return "Medium"
        return "High"

    # ------------------------------------------------------------------
    # SHAP explanations
    # ------------------------------------------------------------------

    def get_top_reasons(self, transformed_input: np.ndarray) -> list[dict]:
        """
        Compute SHAP values for a single preprocessed input and return
        the top 3 feature contributions sorted by absolute impact.

        Parameters
        ----------
        transformed_input : np.ndarray
            Shape (1, n_features) preprocessed feature array.

        Returns
        -------
        list of dict
            Each dict has keys 'feature' (str) and 'impact' (float).
            Sorted descending by |impact|, length <= 3.
        """
        shap_values = self.explainer.shap_values(transformed_input)[0]
        pairs = [
            {"feature": name, "impact": round(float(sv), 4)}
            for name, sv in zip(self.feature_names, shap_values)
        ]
        pairs.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return pairs[:3]

    # ------------------------------------------------------------------
    # Predict single
    # ------------------------------------------------------------------

    def predict(
        self,
        customer_data: dict,
        customer_id: str = None,
    ) -> dict:
        """
        Run end-to-end prediction for one customer.

        Parameters
        ----------
        customer_data : dict
            Raw customer fields matching CustomerInput.
        customer_id : str, optional
            Caller-supplied identifier. A UUID4 is generated if omitted.

        Returns
        -------
        dict
            Fields matching PredictionResponse.
        """
        if customer_id is None:
            customer_id = str(uuid.uuid4())

        transformed   = self.preprocess_input(customer_data)
        churn_prob    = float(self.model.predict_proba(transformed)[0, 1])
        churn_pred    = bool(self.model.predict(transformed)[0])
        risk_tier     = self.get_risk_tier(churn_prob)
        top_reasons   = self.get_top_reasons(transformed)

        self.prediction_count += 1

        return PredictionResponse(
            customer_id=customer_id,
            churn_probability=round(churn_prob, 4),
            churn_prediction=churn_pred,
            risk_tier=risk_tier,
            top_reasons=top_reasons,
            model_version=self.model_version,
            timestamp=datetime.now(timezone.utc).isoformat(),
        ).model_dump()

    # ------------------------------------------------------------------
    # Predict batch
    # ------------------------------------------------------------------

    def predict_batch(self, customers: list[dict]) -> list[dict]:
        """
        Score a list of customers, returning one result per input.

        Parameters
        ----------
        customers : list of dict
            Each element matches CustomerInput field names.

        Returns
        -------
        list of dict
            Each element matches PredictionResponse.
        """
        return [self.predict(customer) for customer in customers]

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def get_metrics(self) -> dict:
        """
        Return test-set evaluation metrics for the deployed model.

        Metrics were computed on the held-out 20% test split from Phase 3/4.

        Returns
        -------
        dict
            Fields matching ModelMetricsResponse.
        """
        return ModelMetricsResponse(
            model_name="XGBoost (Optuna-tuned)",
            roc_auc=0.8393,
            f1_score=0.6043,
            precision=0.4782,
            recall=0.8209,
            best_params=self.best_params,
        ).model_dump()
