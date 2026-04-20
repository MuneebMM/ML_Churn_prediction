"""
Preprocessing pipeline for the Telco Customer Churn dataset.

Functions:
    - load_and_clean_data: Load raw CSV and apply structural cleaning.
    - build_preprocessing_pipeline: Build a ColumnTransformer for numerical
      and categorical features.
    - prepare_data: End-to-end prepare_data function that cleans, splits,
      transforms, and persists artifacts.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw Telco Churn CSV and apply structural cleaning.

    Steps:
        1. Load CSV.
        2. Drop `customerID` (not a predictive feature).
        3. Convert `TotalCharges` to numeric, coercing errors to NaN.
        4. Drop rows where `TotalCharges` is NaN.
        5. Encode `Churn` as binary: 'Yes' -> 1, 'No' -> 0.

    Parameters
    ----------
    filepath : str
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with binary target column.
    """
    df = pd.read_csv(filepath)

    df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    nan_before = df["TotalCharges"].isna().sum()
    df = df.dropna(subset=["TotalCharges"])
    if nan_before > 0:
        print(f"Dropped {nan_before} rows with invalid TotalCharges.")

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    Build a ColumnTransformer that processes numerical and categorical
    features independently.

    Numerical features: tenure, MonthlyCharges, TotalCharges
        -> SimpleImputer (median) then StandardScaler.

    Categorical features: all remaining object-dtype columns except Churn
        -> SimpleImputer (most_frequent) then OneHotEncoder.

    Returns
    -------
    ColumnTransformer
        Unfitted ColumnTransformer preprocessor.
    """
    numerical_features = ["tenure", "MonthlyCharges", "TotalCharges"]

    categorical_features = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


def prepare_data(filepath: str = "data/raw/telco_churn.csv"):
    """
    End-to-end data preparation: clean, split, transform, and persist.

    Parameters
    ----------
    filepath : str
        Path to the raw CSV file.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, preprocessor)
    """
    df = load_and_clean_data(filepath)
    print(f"Cleaned DataFrame shape: {df.shape}")

    target_col = "Churn"
    X = df.drop(columns=[target_col])
    y = df[target_col].values

    preprocessor = build_preprocessing_pipeline()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    processed_dir = os.path.join(_PROJECT_ROOT, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    joblib.dump(preprocessor, os.path.join(processed_dir, "preprocessor.pkl"))
    print("Saved preprocessor to data/processed/preprocessor.pkl")

    np.save(os.path.join(processed_dir, "X_train.npy"), X_train_processed)
    np.save(os.path.join(processed_dir, "X_test.npy"), X_test_processed)
    np.save(os.path.join(processed_dir, "y_train.npy"), y_train)
    np.save(os.path.join(processed_dir, "y_test.npy"), y_test)
    print("Saved train/test arrays to data/processed/")

    print(f"\nX_train shape: {X_train_processed.shape}")
    print(f"X_test shape:  {X_test_processed.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape:  {y_test.shape}")

    train_pos_rate = y_train.mean()
    test_pos_rate = y_test.mean()
    print(f"\ny_train class distribution: {train_pos_rate:.3f} positive (churn)")
    print(f"y_test  class distribution: {test_pos_rate:.3f} positive (churn)")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor


if __name__ == "__main__":
    prepare_data("data/raw/telco_churn.csv")
    print("Preprocessing complete!")
