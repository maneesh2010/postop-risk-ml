"""Training utilities for postoperative deterioration prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


@dataclass
class TrainArtifacts:
    best_model_name: str
    best_pipeline: Pipeline
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    model_scores: Dict[str, float]


def _build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, list[str], list[str]]:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )
    return preprocessor, numeric_cols, categorical_cols


def train_models(feature_table: pd.DataFrame, random_seed: int = 42) -> TrainArtifacts:
    """Train logistic regression, random forest, and xgboost pipelines."""
    target_col = "deterioration_24h"
    drop_cols = [c for c in ["subject_id", "hadm_id", "stay_id", "icustay_id", target_col] if c in feature_table.columns]

    X = feature_table.drop(columns=drop_cols)
    y = feature_table[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_seed,
        stratify=y if y.nunique() > 1 else None,
    )

    preprocessor, _, _ = _build_preprocessor(X_train)

    pos_weight = max((y_train == 0).sum() / max((y_train == 1).sum(), 1), 1.0)

    models = {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_seed),
            {
                "model__C": [0.1, 1.0, 5.0],
                "model__solver": ["liblinear", "lbfgs"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=random_seed),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 8, 16],
                "model__min_samples_split": [2, 10],
            },
        ),
        "xgboost": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=random_seed,
                scale_pos_weight=pos_weight,
            ),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [3, 6],
                "model__learning_rate": [0.03, 0.1],
                "model__subsample": [0.8, 1.0],
            },
        ),
    }

    best_name = ""
    best_pipe = None
    best_auc = -1.0
    scores: Dict[str, float] = {}

    cv_folds = 3 if len(X_train) >= 30 else 2

    for model_name, (estimator, param_grid) in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv_folds,
            n_jobs=-1,
            verbose=1,
        )
        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        proba = best_estimator.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba) if y_test.nunique() > 1 else float("nan")
        scores[model_name] = auc
        print(f"[train] {model_name} best CV score={search.best_score_:.4f}, test ROC AUC={auc:.4f}")

        if np.isnan(auc):
            continue
        if auc > best_auc:
            best_auc = auc
            best_name = model_name
            best_pipe = best_estimator

    if best_pipe is None:
        best_name = "logistic_regression"
        best_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", models[best_name][0])])
        best_pipe.fit(X_train, y_train)

    return TrainArtifacts(
        best_model_name=best_name,
        best_pipeline=best_pipe,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        model_scores=scores,
    )


def save_model(artifacts: TrainArtifacts, output_dir: Path) -> None:
    """Persist trained model artifacts to disk using joblib."""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts.best_pipeline, output_dir / "best_model.joblib")
    joblib.dump(
        {
            "best_model_name": artifacts.best_model_name,
            "model_scores": artifacts.model_scores,
        },
        output_dir / "model_metadata.joblib",
    )


def load_model(model_path: Path) -> Pipeline:
    """Load a persisted sklearn pipeline model."""
    return joblib.load(model_path)
