"""
SHAP-based model explainability for the Telco Customer Churn XGBoost model.

Functions:
    - load_artifacts: Load model, preprocessor, and test arrays from disk.
    - compute_shap_values: Compute SHAP values via TreeExplainer.
    - get_feature_names: Extract and clean feature names from the preprocessor.
    - plot_global_explanations: Beeswarm, bar importance, and dependence plots.
    - plot_local_explanation: Waterfall plot for a single customer prediction.
    - generate_all_explanations: Orchestrate full SHAP analysis and persist outputs.
"""

import json
import os

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import shap

matplotlib.use("Agg")

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_NOTEBOOKS_DIR = os.path.join(_PROJECT_ROOT, "notebooks")


def load_artifacts(data_dir: str = "data/processed"):
    """
    Load the trained model, preprocessor, and test arrays from disk.

    Parameters
    ----------
    data_dir : str
        Directory containing best_model.pkl, preprocessor.pkl,
        X_test.npy, and y_test.npy.

    Returns
    -------
    tuple
        (model, preprocessor, X_test, y_test)
    """
    model       = joblib.load(os.path.join(data_dir, "best_model.pkl"))
    preprocessor = joblib.load(os.path.join(data_dir, "preprocessor.pkl"))
    X_test      = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test      = np.load(os.path.join(data_dir, "y_test.npy"))
    print(f"Loaded model: {type(model).__name__}")
    print(f"X_test shape: {X_test.shape} | y_test shape: {y_test.shape}")
    return model, preprocessor, X_test, y_test


def compute_shap_values(model, X_test: np.ndarray):
    """
    Compute SHAP values for all test samples using TreeExplainer.

    TreeExplainer is optimised for tree-based models (XGBoost, LightGBM,
    RandomForest) and produces exact Shapley values in polynomial time.

    Parameters
    ----------
    model : XGBClassifier
        Fitted XGBoost model.
    X_test : np.ndarray
        Test feature matrix of shape (n_samples, n_features).

    Returns
    -------
    tuple
        (explainer, shap_values) where shap_values has shape (n_samples, n_features).
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    print(f"SHAP values computed. Shape: {shap_values.shape}")
    print(f"Base value (expected output): {float(explainer.expected_value):.4f}")
    return explainer, shap_values


def get_feature_names(preprocessor) -> list:
    """
    Extract and clean feature names produced by the ColumnTransformer.

    The ColumnTransformer prefixes each feature name with the transformer
    name (e.g. 'numerical__tenure', 'categorical__gender_Male'). This
    function strips everything up to and including the first '__'.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Fitted sklearn ColumnTransformer with OneHotEncoder for categorical
        features and StandardScaler for numerical features.

    Returns
    -------
    list of str
        Cleaned feature names (e.g. ['tenure', 'MonthlyCharges', 'gender_Male', ...]).
    """
    raw_names = preprocessor.get_feature_names_out()
    cleaned   = [name.split("__", 1)[-1] for name in raw_names]
    print(f"Extracted {len(cleaned)} feature names.")
    return cleaned


def plot_global_explanations(
    shap_values: np.ndarray,
    X_test: np.ndarray,
    feature_names: list,
):
    """
    Generate and save three global SHAP explanation plots.

    Plots produced:
        1. Beeswarm summary (plot_type='dot') — every sample as a dot,
           coloured by feature value. Saved to notebooks/shap_summary_beeswarm.png.
        2. Global feature importance bar chart (mean |SHAP|), top 15 features.
           Saved to notebooks/shap_feature_importance.png.
        3. Dependence plot for 'tenure' — how SHAP value varies with tenure.
           Saved to notebooks/shap_dependence_tenure.png.

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values array of shape (n_samples, n_features).
    X_test : np.ndarray
        Test feature matrix (same row order as shap_values).
    feature_names : list of str
        Cleaned feature names aligned with columns of X_test.
    """
    os.makedirs(_NOTEBOOKS_DIR, exist_ok=True)

    # Plot 1: Beeswarm summary
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        plot_type="dot",
        show=False,
    )
    plt.title("SHAP Summary — Beeswarm", fontsize=13, fontweight="bold", pad=12)
    beeswarm_path = os.path.join(_NOTEBOOKS_DIR, "shap_summary_beeswarm.png")
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved beeswarm plot to {beeswarm_path}")

    # Plot 2: Global feature importance bar
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        plot_type="bar",
        max_display=15,
        show=False,
    )
    plt.title("SHAP Feature Importance (Top 15)", fontsize=13, fontweight="bold", pad=12)
    bar_path = os.path.join(_NOTEBOOKS_DIR, "shap_feature_importance.png")
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved feature importance plot to {bar_path}")

    # Plot 3: Dependence plot for tenure
    tenure_idx = feature_names.index("tenure")
    shap.dependence_plot(
        tenure_idx,
        shap_values,
        X_test,
        feature_names=feature_names,
        show=False,
    )
    plt.title("SHAP Dependence — tenure", fontsize=13, fontweight="bold", pad=12)
    dep_path = os.path.join(_NOTEBOOKS_DIR, "shap_dependence_tenure.png")
    plt.savefig(dep_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved dependence plot to {dep_path}")


def plot_local_explanation(
    explainer,
    shap_values: np.ndarray,
    X_test: np.ndarray,
    feature_names: list,
    sample_index: int = 0,
    save_path: str = None,
) -> dict:
    """
    Generate a SHAP waterfall plot explaining one customer's prediction.

    The waterfall plot starts from the model's base value and shows how
    each feature pushes the prediction higher (red) or lower (blue),
    arriving at the final output for this specific customer.

    Parameters
    ----------
    explainer : shap.TreeExplainer
        Fitted SHAP TreeExplainer.
    shap_values : np.ndarray
        Full SHAP values array of shape (n_samples, n_features).
    X_test : np.ndarray
        Test feature matrix.
    feature_names : list of str
        Cleaned feature names.
    sample_index : int
        Row index of the customer to explain.
    save_path : str, optional
        Output path for the PNG. Defaults to notebooks/shap_local_explanation.png.

    Returns
    -------
    dict
        Top 3 features driving this prediction: {feature_name: shap_value}.
    """
    if save_path is None:
        save_path = os.path.join(_NOTEBOOKS_DIR, "shap_local_explanation.png")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    sample_sv   = shap_values[sample_index]
    sample_data = X_test[sample_index]
    base_val    = float(explainer.expected_value)

    # Predicted churn probability via the model's output space
    # (base_value + sum(shap_values) approximates log-odds; use sigmoid for probability)
    log_odds_pred = base_val + float(sample_sv.sum())
    churn_prob    = 1.0 / (1.0 + np.exp(-log_odds_pred))

    explanation = shap.Explanation(
        values=sample_sv,
        base_values=base_val,
        data=sample_data,
        feature_names=feature_names,
    )

    shap.plots.waterfall(explanation, max_display=10, show=False)
    plt.title(
        f"Local Explanation — Customer #{sample_index} "
        f"| Predicted Churn Probability: {churn_prob:.1%}",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved local explanation (index={sample_index}) to {save_path}")

    # Top 3 reasons by absolute SHAP value
    sorted_idx = np.argsort(np.abs(sample_sv))[::-1][:3]
    top3 = {feature_names[i]: float(sample_sv[i]) for i in sorted_idx}
    return top3


def generate_all_explanations(data_dir: str = "data/processed"):
    """
    Orchestrate the full SHAP explanation pipeline.

    Steps:
        1. Load artifacts (model, preprocessor, X_test, y_test).
        2. Load raw cleaned data for context.
        3. Compute SHAP values via TreeExplainer.
        4. Extract and clean feature names from the preprocessor.
        5. Generate global explanation plots (beeswarm, bar, dependence).
        6. Generate local waterfall explanations for customers 0, 5, and 10.
        7. Persist shap_values.npy and feature_names.json to data_dir.
        8. Print a summary: total feature count and top 5 by mean |SHAP|.

    Parameters
    ----------
    data_dir : str
        Directory containing all preprocessed artifacts.

    Returns
    -------
    tuple
        (shap_values, feature_names)
    """
    from src.preprocessing.pipeline import load_and_clean_data

    # Step 1 & 2: load artifacts and raw data
    model, preprocessor, X_test, y_test = load_artifacts(data_dir)

    raw_csv = os.path.join(_PROJECT_ROOT, "data", "raw", "telco_churn.csv")
    df_raw  = load_and_clean_data(raw_csv)
    print(f"Raw cleaned data shape: {df_raw.shape}")

    # Step 3: SHAP values
    explainer, shap_values = compute_shap_values(model, X_test)

    # Step 4: feature names
    feature_names = get_feature_names(preprocessor)

    # Step 5: global plots
    plot_global_explanations(shap_values, X_test, feature_names)

    # Step 6: local explanations for three customers
    for idx in [0, 5, 10]:
        save_path = os.path.join(_NOTEBOOKS_DIR, f"shap_local_{idx}.png")
        top3 = plot_local_explanation(
            explainer, shap_values, X_test, feature_names,
            sample_index=idx, save_path=save_path,
        )
        print(f"  Customer #{idx} top 3 drivers: {top3}")

    # Step 7: persist arrays
    shap_npy_path  = os.path.join(data_dir, "shap_values.npy")
    feat_json_path = os.path.join(data_dir, "feature_names.json")

    np.save(shap_npy_path, shap_values)
    print(f"Saved SHAP values to {shap_npy_path}")

    with open(feat_json_path, "w") as f:
        json.dump(feature_names, f, indent=2)
    print(f"Saved feature names to {feat_json_path}")

    # Step 8: summary
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top5_idx      = np.argsort(mean_abs_shap)[::-1][:5]

    print(f"\n{'='*60}")
    print(f"SHAP Analysis Summary")
    print(f"{'='*60}")
    print(f"Total features: {len(feature_names)}")
    print("Top 5 most important features (mean |SHAP|):")
    for rank, i in enumerate(top5_idx, 1):
        print(f"  {rank}. {feature_names[i]:<35} {mean_abs_shap[i]:.4f}")

    return shap_values, feature_names


if __name__ == "__main__":
    import sys
    sys.path.insert(0, _PROJECT_ROOT)
    generate_all_explanations()
    print("SHAP analysis complete!")
