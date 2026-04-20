"""
Model training and evaluation for the Telco Customer Churn project.

Functions:
    - get_models: Return a dict of unfitted model instances.
    - evaluate_model: Evaluate a fitted model on test data.
    - train_all_models: Train all models under MLflow tracking,
      persist artifacts, and return a comparison DataFrame.
"""

import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def get_models() -> dict:
    """
    Return a dictionary of unfitted model instances.

    All models use `class_weight='balanced'` or `scale_pos_weight`
    to account for the ~27/73 class imbalance in the target variable.

    Returns
    -------
    dict
        Mapping of model name (str) to model instance.
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            random_state=42,
            scale_pos_weight=2.7,
            eval_metric="logloss",
            verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
            verbose=-1,
        ),
    }


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluate a fitted model on test data and return a dictionary of metrics.

    Parameters
    ----------
    model : sklearn-compatible fitted model
        Must support `predict` and `predict_proba`.
    X_test : np.ndarray
        Test feature matrix.
    y_test : np.ndarray
        True test labels (0 / 1).

    Returns
    -------
    dict
        Dictionary of metric names to float values.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def train_all_models(
    data_dir: str = "data/processed",
    experiment_name: str = "churn_prediction",
) -> pd.DataFrame:
    """
    Train all models from `get_models` under MLflow tracking.

    Pipeline for each model:
        1. Start an MLflow run named after the model.
        2. Log hyperparameters via `mlflow.log_params`.
        3. Train on X_train / y_train.
        4. Evaluate on X_test / y_test via `evaluate_model`.
        5. Log metrics via `mlflow.log_metrics`.
        6. Log the fitted model via the appropriate MLflow log_model API.
        7. Persist the model to `data/processed/{model_name}.pkl`.

    Parameters
    ----------
    data_dir : str
        Directory containing the preprocessed numpy arrays.
    experiment_name : str
        MLflow experiment name to use.

    Returns
    -------
    pd.DataFrame
        Results table sorted by ROC-AUC descending.
    """
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050"))
    mlflow.set_experiment(experiment_name)

    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape} | y_test: {y_test.shape}")

    results = []
    models = get_models()

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)

            metrics = evaluate_model(model, X_test, y_test)

            for param, value in model.get_params().items():
                mlflow.log_param(param, value)
            for metric, value in metrics.items():
                mlflow.log_metric(metric, value)

            model_path = os.path.join(data_dir, f"{name}.pkl")
            joblib.dump(model, model_path)
            print(f"  Saved model to {model_path}")

            mlflow.sklearn.log_model(model, artifact_path=name)

            results.append({"model": name, **metrics})
            print(f"  Metrics: {metrics}")

    results_df = (
        pd.DataFrame(results)
        .sort_values("roc_auc", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(
        results_df[["model", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(
            index=False
        )
    )

    return results_df


if __name__ == "__main__":
    results = train_all_models()
    print(f"\nBest model by ROC-AUC:\n{results.iloc[0].to_string()}")
