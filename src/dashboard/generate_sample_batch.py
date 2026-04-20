"""
Generate a 20-row sample CSV for testing the /predict/batch endpoint and the
Streamlit dashboard's batch upload page.

Customer mix:
    7 high-risk   — month-to-month, high charges, low tenure, fiber optic, no tech support
    7 medium-risk — one-year contract, mid tenure, mixed add-ons
    6 low-risk    — two-year contract, high tenure, tech support, auto-pay
"""

import os
import random

import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_PATH   = os.path.join(_PROJECT_ROOT, "data", "sample_batch.csv")

COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]


def _total_charges(monthly: float, tenure: int) -> float:
    """Approximate cumulative charges with small random noise."""
    base  = monthly * max(tenure, 1)
    noise = random.uniform(-0.05, 0.05) * base
    return round(max(monthly, base + noise), 2)


def _high_risk() -> dict:
    """Month-to-month, fiber, no tech support, low tenure, high charges."""
    tenure  = random.randint(1, 6)
    monthly = round(random.uniform(80.0, 110.0), 2)
    return {
        "gender"           : random.choice(["Male", "Female"]),
        "SeniorCitizen"    : random.choice([0, 1]),
        "Partner"          : "No",
        "Dependents"       : "No",
        "tenure"           : tenure,
        "PhoneService"     : "Yes",
        "MultipleLines"    : random.choice(["Yes", "No"]),
        "InternetService"  : "Fiber optic",
        "OnlineSecurity"   : "No",
        "OnlineBackup"     : random.choice(["No", "Yes"]),
        "DeviceProtection" : "No",
        "TechSupport"      : "No",
        "StreamingTV"      : random.choice(["Yes", "No"]),
        "StreamingMovies"  : random.choice(["Yes", "No"]),
        "Contract"         : "Month-to-month",
        "PaperlessBilling" : "Yes",
        "PaymentMethod"    : "Electronic check",
        "MonthlyCharges"   : monthly,
        "TotalCharges"     : _total_charges(monthly, tenure),
    }


def _medium_risk() -> dict:
    """One-year contract, mid tenure, mixed service add-ons."""
    tenure  = random.randint(12, 36)
    monthly = round(random.uniform(55.0, 85.0), 2)
    internet = random.choice(["DSL", "Fiber optic"])
    return {
        "gender"           : random.choice(["Male", "Female"]),
        "SeniorCitizen"    : random.choice([0, 0, 1]),  # slight skew to non-senior
        "Partner"          : random.choice(["Yes", "No"]),
        "Dependents"       : random.choice(["Yes", "No"]),
        "tenure"           : tenure,
        "PhoneService"     : "Yes",
        "MultipleLines"    : random.choice(["Yes", "No"]),
        "InternetService"  : internet,
        "OnlineSecurity"   : random.choice(["Yes", "No"]),
        "OnlineBackup"     : random.choice(["Yes", "No"]),
        "DeviceProtection" : random.choice(["Yes", "No"]),
        "TechSupport"      : random.choice(["Yes", "No"]),
        "StreamingTV"      : random.choice(["Yes", "No"]),
        "StreamingMovies"  : random.choice(["Yes", "No"]),
        "Contract"         : "One year",
        "PaperlessBilling" : random.choice(["Yes", "No"]),
        "PaymentMethod"    : random.choice(
            ["Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        ),
        "MonthlyCharges"   : monthly,
        "TotalCharges"     : _total_charges(monthly, tenure),
    }


def _low_risk() -> dict:
    """Two-year contract, high tenure, tech support, auto-pay."""
    tenure  = random.randint(40, 72)
    monthly = round(random.uniform(30.0, 80.0), 2)
    internet = random.choice(["DSL", "DSL", "No"])  # skew away from fiber
    has_internet = internet != "No"
    return {
        "gender"           : random.choice(["Male", "Female"]),
        "SeniorCitizen"    : 0,
        "Partner"          : "Yes",
        "Dependents"       : random.choice(["Yes", "No"]),
        "tenure"           : tenure,
        "PhoneService"     : "Yes",
        "MultipleLines"    : random.choice(["Yes", "No"]),
        "InternetService"  : internet,
        "OnlineSecurity"   : "Yes" if has_internet else "No internet service",
        "OnlineBackup"     : "Yes" if has_internet else "No internet service",
        "DeviceProtection" : "Yes" if has_internet else "No internet service",
        "TechSupport"      : "Yes" if has_internet else "No internet service",
        "StreamingTV"      : (random.choice(["Yes", "No"]) if has_internet else "No internet service"),
        "StreamingMovies"  : (random.choice(["Yes", "No"]) if has_internet else "No internet service"),
        "Contract"         : "Two year",
        "PaperlessBilling" : random.choice(["Yes", "No"]),
        "PaymentMethod"    : random.choice(
            ["Bank transfer (automatic)", "Credit card (automatic)"]
        ),
        "MonthlyCharges"   : monthly,
        "TotalCharges"     : _total_charges(monthly, tenure),
    }


def generate_sample_batch() -> pd.DataFrame:
    """Build a 20-row DataFrame mixing the three risk tiers."""
    random.seed(42)

    rows  = [_high_risk()   for _ in range(7)]
    rows += [_medium_risk() for _ in range(7)]
    rows += [_low_risk()    for _ in range(6)]

    random.shuffle(rows)

    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    df = generate_sample_batch()
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Sample batch CSV created at data/sample_batch.csv")
