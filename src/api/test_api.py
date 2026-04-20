"""
Integration tests for the Churn Prediction API.

Assumes the API is running at http://localhost:8000.
Start with:  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

import requests

BASE_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Shared customer fixtures
# ---------------------------------------------------------------------------

_HIGH_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 79.95,
    "TotalCharges": 159.9,
}

_LOW_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 65.0,
    "TotalCharges": 3900.0,
}

_MEDIUM_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 18,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 71.3,
    "TotalCharges": 1283.4,
}


# ---------------------------------------------------------------------------
# Individual tests
# ---------------------------------------------------------------------------


def test_health() -> None:
    """GET /health should return status 200 with status='ok'."""
    resp = requests.get(f"{BASE_URL}/health", timeout=5)
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"

    body = resp.json()
    assert body["status"] == "ok", f"Expected status='ok', got '{body['status']}'"
    assert body["model_loaded"] is True, "model_loaded should be True"
    assert isinstance(body["model_version"], str), "model_version should be a string"
    assert isinstance(body["total_predictions_served"], int), (
        "total_predictions_served should be an int"
    )


def test_metrics() -> None:
    """GET /model-metrics should return ROC-AUC > 0.8 and required keys."""
    resp = requests.get(f"{BASE_URL}/model-metrics", timeout=5)
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"

    body = resp.json()
    assert body["roc_auc"] > 0.8, (
        f"Expected roc_auc > 0.8, got {body['roc_auc']}"
    )
    for key in ("model_name", "f1_score", "precision", "recall", "best_params"):
        assert key in body, f"Missing key '{key}' in metrics response"
    assert isinstance(body["best_params"], dict), "best_params should be a dict"


def test_predict_high_risk() -> None:
    """POST /predict with a high-risk customer should return tier=High and prediction=True."""
    resp = requests.post(
        f"{BASE_URL}/predict",
        json=_HIGH_RISK_CUSTOMER,
        timeout=10,
    )
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"

    body = resp.json()
    assert body["risk_tier"] == "High", (
        f"Expected risk_tier='High', got '{body['risk_tier']}'"
    )
    assert body["churn_prediction"] is True, (
        f"Expected churn_prediction=True, got {body['churn_prediction']}"
    )
    assert body["churn_probability"] >= 0.7, (
        f"Expected churn_probability >= 0.7, got {body['churn_probability']}"
    )
    assert len(body["top_reasons"]) == 3, (
        f"Expected 3 top_reasons, got {len(body['top_reasons'])}"
    )
    for reason in body["top_reasons"]:
        assert "feature" in reason and "impact" in reason, (
            f"top_reasons entry missing keys: {reason}"
        )


def test_predict_low_risk() -> None:
    """POST /predict with a low-risk customer should return tier=Low and prediction=False."""
    resp = requests.post(
        f"{BASE_URL}/predict",
        json=_LOW_RISK_CUSTOMER,
        timeout=10,
    )
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"

    body = resp.json()
    assert body["risk_tier"] == "Low", (
        f"Expected risk_tier='Low', got '{body['risk_tier']}'"
    )
    assert body["churn_prediction"] is False, (
        f"Expected churn_prediction=False, got {body['churn_prediction']}"
    )
    assert body["churn_probability"] < 0.3, (
        f"Expected churn_probability < 0.3, got {body['churn_probability']}"
    )
    assert isinstance(body["customer_id"], str) and len(body["customer_id"]) > 0, (
        "customer_id should be a non-empty string"
    )
    assert isinstance(body["timestamp"], str) and len(body["timestamp"]) > 0, (
        "timestamp should be a non-empty ISO string"
    )


def test_batch_predict() -> None:
    """POST /predict/batch with 3 customers should return exactly 3 responses."""
    payload = [_HIGH_RISK_CUSTOMER, _LOW_RISK_CUSTOMER, _MEDIUM_RISK_CUSTOMER]
    resp = requests.post(f"{BASE_URL}/predict/batch", json=payload, timeout=15)
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"

    body = resp.json()
    assert isinstance(body, list), f"Expected a list, got {type(body)}"
    assert len(body) == 3, f"Expected 3 responses, got {len(body)}"

    for i, result in enumerate(body):
        for key in (
            "customer_id", "churn_probability", "churn_prediction",
            "risk_tier", "top_reasons", "model_version", "timestamp",
        ):
            assert key in result, f"Response {i} missing key '{key}'"
        assert 0.0 <= result["churn_probability"] <= 1.0, (
            f"Response {i}: churn_probability out of [0, 1] range"
        )
        assert result["risk_tier"] in ("Low", "Medium", "High"), (
            f"Response {i}: unexpected risk_tier '{result['risk_tier']}'"
        )

    # First customer is high risk, last is low risk
    assert body[0]["risk_tier"] == "High", (
        f"First customer should be High risk, got '{body[0]['risk_tier']}'"
    )
    assert body[1]["risk_tier"] == "Low", (
        f"Second customer should be Low risk, got '{body[1]['risk_tier']}'"
    )


def test_invalid_input() -> None:
    """Sending incomplete customer objects should return HTTP 422 on both endpoints."""
    incomplete = {"gender": "Male", "tenure": 10}  # all other required fields missing

    # Single predict
    r1 = requests.post(f"{BASE_URL}/predict", json=incomplete, timeout=5)
    assert r1.status_code == 422, (
        f"Expected 422 on /predict, got {r1.status_code}"
    )
    assert "detail" in r1.json(), "422 body should contain 'detail' key"

    # Batch predict — list containing an incomplete customer
    r2 = requests.post(f"{BASE_URL}/predict/batch", json=[incomplete], timeout=5)
    assert r2.status_code == 422, (
        f"Expected 422 on /predict/batch, got {r2.status_code}"
    )
    assert "detail" in r2.json(), "422 body should contain 'detail' key"


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------


def run_all_tests() -> None:
    """Run every test, print PASSED/FAILED per test, and show a final score."""
    tests = [
        test_health,
        test_metrics,
        test_predict_high_risk,
        test_predict_low_risk,
        test_batch_predict,
        test_invalid_input,
    ]

    passed = 0
    print(f"\n{'='*55}")
    print("  Churn Prediction API — Integration Test Suite")
    print(f"  Target: {BASE_URL}")
    print(f"{'='*55}\n")

    for test_fn in tests:
        label = test_fn.__name__
        try:
            test_fn()
            print(f"  ✓ PASSED  {label}")
            passed += 1
        except AssertionError as exc:
            print(f"  ✗ FAILED  {label}")
            print(f"           AssertionError: {exc}")
        except requests.exceptions.ConnectionError:
            print(f"  ✗ FAILED  {label}")
            print(f"           ConnectionError: is the API running at {BASE_URL}?")
        except Exception as exc:  # noqa: BLE001
            print(f"  ✗ FAILED  {label}")
            print(f"           {type(exc).__name__}: {exc}")

    total = len(tests)
    print(f"\n{'='*55}")
    print(f"  Result: {passed}/{total} tests passed")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    run_all_tests()
