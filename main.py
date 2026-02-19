"""Main runner script for the end-to-end ML pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from config import DEFAULT_CONFIG
from data_loader import build_postop_cohort, load_mimic_tables
from evaluate import (
    evaluate_model,
    save_case_studies,
    save_shap_explanations,
    save_subgroup_metrics,
)
from features import build_feature_table
from train import save_model, train_models


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for running the pipeline."""
    parser = argparse.ArgumentParser(description="Post-op deterioration pipeline runner")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CONFIG.data_dir)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CONFIG.output_dir)
    parser.add_argument("--use-sqlite", action="store_true")
    parser.add_argument("--sqlite-path", type=Path, default=DEFAULT_CONFIG.sqlite_path)
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.random_seed)
    return parser.parse_args()


def main() -> None:
    """Execute full training + evaluation + explainability flow."""
    args = parse_args()

    print("[main] Loading source tables...")
    tables = load_mimic_tables(
        data_dir=args.data_dir,
        use_sqlite=args.use_sqlite,
        sqlite_path=args.sqlite_path,
    )

    print("[main] Building postoperative cohort...")
    cohort = build_postop_cohort(tables)
    print(f"[main] Cohort rows: {len(cohort)}")

    print("[main] Engineering features...")
    feature_table = build_feature_table(cohort, tables)
    print(f"[main] Feature table shape: {feature_table.shape}")

    print("[main] Training candidate models...")
    artifacts = train_models(feature_table, random_seed=args.seed)
    print(f"[main] Best model: {artifacts.best_model_name}")

    print("[main] Evaluating best model...")
    metrics = evaluate_model(
        artifacts.best_pipeline,
        artifacts.X_test,
        artifacts.y_test,
        output_dir=args.output_dir,
    )

    print("[main] Saving model artifacts...")
    save_model(artifacts, args.output_dir)

    print("[main] Generating SHAP explanations...")
    save_shap_explanations(
        artifacts.best_pipeline,
        artifacts.X_train,
        artifacts.X_test,
        output_dir=args.output_dir,
    )

    print("[main] Creating judge-ready case studies and subgroup report...")
    save_case_studies(artifacts.best_pipeline, artifacts.X_test, artifacts.y_test, args.output_dir)
    save_subgroup_metrics(artifacts.best_pipeline, artifacts.X_test, artifacts.y_test, args.output_dir)

    print("[main] Final metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":
    main()
