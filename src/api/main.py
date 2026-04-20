"""
FastAPI application for the Customer Churn Prediction API.

Endpoints:
    GET  /                  — Welcome message
    GET  /health            — Model health and prediction count
    GET  /model-metrics     — Test-set evaluation metrics
    POST /predict           — Single customer churn prediction
    POST /predict/batch     — Batch churn predictions (max 100)
"""

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.api.model_service import ModelService
from src.api.schemas import (
    BatchPredictionRequest,
    CustomerInput,  # used by /predict endpoint
    HealthResponse,
    ModelMetricsResponse,
    PredictionResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model_service: ModelService = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML artifacts on startup; release resources on shutdown."""
    global model_service
    model_service = ModelService()
    logger.info("API started, model loaded")
    yield
    logger.info("API shutting down")


app = FastAPI(
    title="Churn Prediction API",
    version="1.0.0",
    description="Production ML API for customer churn prediction",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", summary="Welcome")
def root() -> dict:
    """API entry point — returns name, version, and docs URL."""
    return {
        "api_name": "Churn Prediction API",
        "version": "1.0.0",
        "docs_url": "/docs",
    }


@app.get("/health", response_model=HealthResponse, summary="Health check")
def health() -> HealthResponse:
    """Return model load status and running prediction count."""
    loaded = model_service is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_version=model_service.model_version if loaded else "unknown",
        total_predictions_served=model_service.prediction_count if loaded else 0,
    )


@app.get(
    "/model-metrics",
    response_model=ModelMetricsResponse,
    summary="Model evaluation metrics",
)
def model_metrics() -> dict:
    """Return test-set ROC-AUC, F1, precision, recall, and best params."""
    return model_service.get_metrics()


@app.post("/predict", response_model=PredictionResponse, summary="Single prediction")
def predict(
    customer: CustomerInput,
    customer_id: str = Query(default=None, description="Optional caller-supplied ID"),
) -> dict:
    """
    Predict churn probability for a single customer.

    Returns probability, binary prediction, risk tier (Low/Medium/High),
    and the top 3 SHAP-derived reasons driving the score.
    """
    try:
        return model_service.predict(customer.model_dump(), customer_id=customer_id)
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/predict/batch",
    response_model=list[PredictionResponse],
    summary="Batch predictions",
)
def predict_batch(request: BatchPredictionRequest) -> list[dict]:
    """
    Predict churn for a list of customers in one call (max 100).

    Accepts either a plain JSON array ``[{...}, ...]`` or the wrapped
    object ``{"customers": [{...}, ...]}``.  Returns one PredictionResponse
    per input customer, in the same order.
    """
    if len(request.customers) > 100:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(request.customers)} exceeds the maximum of 100.",
        )
    return model_service.predict_batch([c.model_dump() for c in request.customers])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
