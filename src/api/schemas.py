"""
Pydantic request and response schemas for the Churn Prediction API.
"""

from typing import Any
from pydantic import BaseModel, ConfigDict, model_validator


class CustomerInput(BaseModel):
    """Raw customer data as received from the API caller."""

    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
                "TotalCharges": 958.2,
            }
        }
    )


class PredictionResponse(BaseModel):
    """Churn prediction result for a single customer."""

    customer_id: str
    churn_probability: float
    churn_prediction: bool
    risk_tier: str
    top_reasons: list[dict[str, Any]]
    model_version: str
    timestamp: str


class BatchPredictionRequest(BaseModel):
    """Batch of customers to score in one request.

    Accepts two equivalent body formats:

    Plain list (recommended)::

        [{...customer...}, {...customer...}]

    Wrapped object::

        {"customers": [{...customer...}, {...customer...}]}
    """

    customers: list[CustomerInput]

    @model_validator(mode="before")
    @classmethod
    def _coerce_plain_list(cls, v: Any) -> Any:
        """Allow callers to POST a bare JSON array instead of the wrapped object."""
        if isinstance(v, list):
            return {"customers": v}
        return v


class HealthResponse(BaseModel):
    """API and model health status."""

    status: str
    model_loaded: bool
    model_version: str
    total_predictions_served: int


class ModelMetricsResponse(BaseModel):
    """Test-set evaluation metrics for the deployed model."""

    model_name: str
    roc_auc: float
    f1_score: float
    precision: float
    recall: float
    best_params: dict[str, Any]
