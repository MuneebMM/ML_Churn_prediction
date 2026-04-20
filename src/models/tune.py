"""
Optuna-based hyperparameter tuning for XGBoost on the Telco Churn dataset.

Functions:
    - objective: Optuna objective function returning mean CV ROC-AUC.
    - run_tuning: Run Optuna study, log to MLflow, persist best model.
    - plot_tuning_results: Visualize Optuna study results.
"""

import json
import os

import joblib
import mlflow
import numpy as np
import optuna
from sklearn.model_selection import cross_val_score, StratifiedKFold
from xgboost import XGBClassifier


def objective(trial, X_train: np.ndarray, y_train: np.ndarray) -> float:
    """
    Optuna objective function for XGBoost hyperparameter tuning.

    Search space:
        n_estimators       : int  [100, 500]
        max_depth         : int  [3, 9]
        learning_rate     : float log [0.01, 0.3]
        subsample         : float [0.6, 1.0]
        colsample_bytree  : float [0.6, 1.0]
        min_child_weight  : int  [1, 7]
        gamma             : float [0.0, 0.5]
        scale_pos_weight  : float [2.0, 3.5]

    Parameters
    ----------
    trial : optuna.Trial
        Optuna trial object used to sample hyperparameters.
    X_train : np.ndarray
        Training feature matrix.
    y_train : np.ndarray
        Training labels.

    Returns
    -------
    float
        Mean ROC-AUC across 5-fold StratifiedKFold.
    """
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.3, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
        "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 2.0, 3.5),
        "random_state": 42,
        "eval_metric": "logloss",
        "verbosity": 0,
    }

    model = XGBClassifier(**params)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
    )

    return scores.mean()


def run_tuning(
    n_trials: int = 50,
    data_dir: str = "data/processed",
    experiment_name: str = "churn_prediction_tuning",
):
    """
    Run Optuna hyperparameter tuning for XGBoost and log results to MLflow.

    Steps:
        1. Load X_train / y_train from data_dir.
        2. Create Optuna study (maximize ROC-AUC).
        3. Run study.optimize for n_trials.
        4. Start MLflow run 'XGBoost_Optuna_Best'.
        5. Log best params and CV metrics to MLflow.
        6. Train final model on full X_train with best params.
        7. Evaluate on X_test / y_test and log test metrics to MLflow.
        8. Persist best model and params to data/processed.

    Parameters
    ----------
    n_trials : int
        Number of Optuna trials to run.
    data_dir : str
        Directory containing preprocessed numpy arrays.
    experiment_name : str
        MLflow experiment name.

    Returns
    -------
    tuple
        (best_model, best_params_dict, study)
    """
    mlflow.set_experiment(experiment_name)

    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, X_train, y_train),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = study.best_trial.params
    best_roc_auc_cv = study.best_trial.value

    print(f"Best trial: #{study.best_trial.number}")
    print(f"Best CV ROC-AUC: {best_roc_auc_cv:.4f}")
    print(f"Best params: {best_params}")

    with mlflow.start_run(run_name="XGBoost_Optuna_Best"):
        for param, value in best_params.items():
            mlflow.log_param(param, value)
        mlflow.log_metric("best_roc_auc_cv", best_roc_auc_cv)

        final_model = XGBClassifier(
            **best_params,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
        )
        final_model.fit(X_train, y_train)

        y_pred = final_model.predict(X_test)
        y_proba = final_model.predict_proba(X_test)[:, 1]

        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        test_metrics = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, zero_division=0),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
        }

        for metric, value in test_metrics.items():
            mlflow.log_metric(metric, value)

        print(f"Test metrics: {test_metrics}")

        model_path = os.path.join(data_dir, "best_model.pkl")
        joblib.dump(final_model, model_path)
        print(f"Saved best model to {model_path}")

        params_path = os.path.join(data_dir, "best_params.json")
        with open(params_path, "w") as f:
            json.dump(best_params, f, indent=2)
        print(f"Saved best params to {params_path}")

    return final_model, best_params, study


def plot_tuning_results(study: optuna.Study):
    """
    Visualize Optuna study results as a 2x2 figure.

    Subplots:
        1. Optimization history (trial vs best ROC-AUC).
        2. Parameter importance bar chart.
        3. Slice plot: learning_rate vs objective.
        4. Slice plot: max_depth vs objective.

    Saves figure to ``notebooks/optuna_tuning_results.png``.

    Parameters
    ----------
    study : optuna.Study
        Fitted Optuna study object.

    Returns
    -------
    matplotlib.Figure
    """
    import matplotlib.pyplot as plt

    trials = [t for t in study.trials if t.value is not None]
    values = [t.value for t in trials]

    # Best value so far (cumulative max)
    best_so_far = []
    running_best = 0.0
    for v in values:
        running_best = max(running_best, v)
        best_so_far.append(running_best)

    trial_numbers = list(range(len(trials)))

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Optimization history
    axes[0, 0].plot(trial_numbers, best_so_far, color="steelblue", lw=2)
    axes[0, 0].scatter(trial_numbers, values, color="steelblue", alpha=0.4, s=20)
    axes[0, 0].set_xlabel("Trial Number")
    axes[0, 0].set_ylabel("Best ROC-AUC")
    axes[0, 0].set_title("Optimization History")
    axes[0, 0].grid(True)

    # Plot 2: Parameter importance
    imp_dict = optuna.importance.get_param_importances(study)
    params = list(imp_dict.keys())
    vals = list(imp_dict.values())
    axes[0, 1].barh(params, vals, color="steelblue")
    axes[0, 1].set_xlabel("Importance")
    axes[0, 1].set_title("Parameter Importances")
    axes[0, 1].grid(True, axis="x")

    # Plot 3: Slice — learning_rate
    lr_x = [t.params.get("learning_rate", None) for t in trials]
    lr_y = [t.value for t in trials]
    axes[1, 0].scatter(lr_x, lr_y, alpha=0.5, color="steelblue")
    axes[1, 0].set_xlabel("learning_rate")
    axes[1, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_title("Slice: learning_rate")
    axes[1, 0].grid(True)

    # Plot 4: Slice — max_depth
    md_x = [t.params.get("max_depth", None) for t in trials]
    md_y = [t.value for t in trials]
    axes[1, 1].scatter(md_x, md_y, alpha=0.5, color="steelblue")
    axes[1, 1].set_xlabel("max_depth")
    axes[1, 1].set_ylabel("ROC-AUC")
    axes[1, 1].set_title("Slice: max_depth")
    axes[1, 1].grid(True)

    plt.tight_layout()
    os.makedirs("notebooks", exist_ok=True)
    fig.savefig("notebooks/optuna_tuning_results.png", dpi=150)
    print("Saved optuna_tuning_results.png to notebooks/")

    return fig


if __name__ == "__main__":
    import pickle

    # Run tuning
    best_model, best_params, study = run_tuning(n_trials=50)

    # Persist study for future reuse
    study_path = os.path.join("data", "processed", "optuna_study.pkl")
    with open(study_path, "wb") as f:
        pickle.dump(study, f)

    plot_tuning_results(study)
    print("Tuning complete! Best model saved.")
