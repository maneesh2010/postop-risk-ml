"""Evaluation and explainability helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, output_dir: Path) -> Dict[str, float]:
    """Compute standard classification metrics and save core plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y_test, y_proba) if y_test.nunique() > 1 else float("nan"),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    print("[evaluate] Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    if y_test.nunique() > 1:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC={metrics['roc_auc']:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "roc_curve.png", dpi=150)
        plt.close()

        frac_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=10, strategy="uniform")
        plt.figure(figsize=(6, 5))
        plt.plot(mean_pred, frac_pos, marker="o", label="Model")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
        plt.xlabel("Mean predicted probability")
        plt.ylabel("Observed event rate")
        plt.title("Calibration curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "calibration_curve.png", dpi=150)
        plt.close()

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_display.png", dpi=150)
    plt.close()

    pd.DataFrame([metrics]).to_csv(output_dir / "metrics_summary.csv", index=False)
    return metrics


def save_shap_explanations(model: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, output_dir: Path) -> None:
    """Generate and save SHAP summary and local explanation plots."""
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    X_train_t_df = pd.DataFrame(X_train_t, columns=feature_names)
    X_test_t_df = pd.DataFrame(X_test_t, columns=feature_names)

    bg = X_train_t_df.sample(min(200, len(X_train_t_df)), random_state=42) if len(X_train_t_df) > 0 else X_train_t_df
    explain_df = X_test_t_df.sample(min(200, len(X_test_t_df)), random_state=42) if len(X_test_t_df) > 0 else X_test_t_df

    if len(explain_df) == 0:
        return

    explainer = shap.Explainer(estimator, bg)
    shap_values = explainer(explain_df)

    plt.figure()
    shap.summary_plot(shap_values, explain_df, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_local_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_case_studies(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, output_dir: Path) -> None:
    """Save representative low/medium/high risk examples for demos and judges."""
    output_dir.mkdir(parents=True, exist_ok=True)

    probs = model.predict_proba(X_test)[:, 1]
    case_df = X_test.copy()
    case_df["true_label"] = y_test.values
    case_df["predicted_risk"] = probs
    case_df["risk_band"] = pd.cut(
        case_df["predicted_risk"],
        bins=[-0.001, 0.33, 0.66, 1.0],
        labels=["low", "medium", "high"],
    )

    selected = []
    for band in ["low", "medium", "high"]:
        subset = case_df[case_df["risk_band"] == band]
        if len(subset) > 0:
            selected.append(subset.sort_values("predicted_risk", ascending=(band == "low")).head(1))

    if selected:
        pd.concat(selected).to_csv(output_dir / "judge_case_studies.csv", index=False)


def save_subgroup_metrics(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, output_dir: Path) -> None:
    """Save simple subgroup metrics by sex when available."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if "sex" not in X_test.columns:
        return

    rows = []
    for subgroup, idx in X_test.groupby("sex").groups.items():
        y_true = y_test.loc[idx]
        if len(y_true) == 0:
            continue
        y_pred = model.predict(X_test.loc[idx])
        y_proba = model.predict_proba(X_test.loc[idx])[:, 1]
        rows.append(
            {
                "sex": subgroup,
                "n": len(y_true),
                "roc_auc": roc_auc_score(y_true, y_proba) if y_true.nunique() > 1 else float("nan"),
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
            }
        )

    if rows:
        pd.DataFrame(rows).to_csv(output_dir / "subgroup_metrics_by_sex.csv", index=False)
