"""Strict anti-leakage preprocessing, training, calibration, and subgroup evaluation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ml.config import ALL_MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from ml.dataset import PROJECT_ROOT, load_dataset

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"

MODEL_CATALOG: dict[str, dict[str, str]] = {
    "decision_tree": {
        "name": "Decision Tree",
        "role": "Interpretable Baseline",
        "description": "Single CART decision tree providing transparent threshold rules.",
    },
    "random_forest": {
        "name": "Random Forest",
        "role": "Bagged Ensemble",
        "description": "220-tree bootstrap ensemble robust to non-linear nutrient interactions.",
    },
    "svm": {
        "name": "Support Vector Machine (RBF)",
        "role": "Kernel Margin Classifier",
        "description": "RBF-kernel SVC paired with median imputation and StandardScaler.",
    },
    "knn": {
        "name": "K-Nearest Neighbours",
        "role": "Distance-Based Local Classifier",
        "description": "Distance-weighted 7-NN classifier paired with StandardScaler.",
    },
    "gradient_boosting": {
        "name": "Gradient-Boosted Trees",
        "role": "Boosted Ensemble",
        "description": "Histogram-based gradient boosted decision trees (HistGradientBoostingClassifier).",
    },
}


def build_preprocessor() -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for numeric + categorical soil/location features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _create_estimator(model_key: str, random_state: int):
    if model_key == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=3, random_state=random_state
        )
    if model_key == "random_forest":
        return RandomForestClassifier(
            n_estimators=220, min_samples_leaf=2, random_state=random_state, n_jobs=1
        )
    if model_key == "svm":
        return SVC(kernel="rbf", C=3.0, gamma="scale", random_state=random_state)
    if model_key == "knn":
        return KNeighborsClassifier(n_neighbors=7, weights="distance")
    if model_key == "gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=180, max_depth=8, learning_rate=0.08, random_state=random_state
        )
    raise ValueError(f"Unknown model key: {model_key}")


def _compute_train_distribution(X_train: pd.DataFrame) -> dict[str, Any]:
    """Capture training-partition statistics for runtime OOD and missing-context checks."""
    numeric_stats: dict[str, dict[str, float | None]] = {}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        if len(series) == 0:
            numeric_stats[col] = {
                "min": None, "max": None, "p01": None, "p99": None, "median": None, "count": 0
            }
        else:
            numeric_stats[col] = {
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "p01": round(float(np.quantile(series, 0.01)), 4),
                "p99": round(float(np.quantile(series, 0.99)), 4),
                "median": round(float(series.median()), 4),
                "count": int(len(series)),
            }

    soil_counts = X_train["soil_type"].value_counts().to_dict()
    region_counts = X_train["region"].value_counts().to_dict()
    return {
        "numeric": numeric_stats,
        "soil_type_counts": {str(k): int(v) for k, v in soil_counts.items()},
        "region_counts": {str(k): int(v) for k, v in region_counts.items()},
    }


def _compute_subgroup_metrics(
    X_test: pd.DataFrame,
    y_test_labels: np.ndarray,
    y_pred_labels: np.ndarray,
    group_col: str,
    train_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Compute held-out test metrics broken down by soil_type or region."""
    results: list[dict[str, Any]] = []
    groups = X_test[group_col].fillna("Unknown").astype(str)
    for group_value in sorted(groups.unique().tolist()):
        mask = (groups == group_value).to_numpy()
        y_true_g = y_test_labels[mask]
        y_pred_g = y_pred_labels[mask]
        support = int(mask.sum())
        train_support = int(train_counts.get(group_value, 0))
        acc = float(accuracy_score(y_true_g, y_pred_g))
        f1_mac = float(f1_score(y_true_g, y_pred_g, average="macro", zero_division=0))
        top_crops = (
            pd.Series(y_true_g).value_counts().head(4).to_dict()
        )
        results.append(
            {
                "group": group_value,
                "test_support": support,
                "train_support": train_support,
                "accuracy": round(acc, 4),
                "macro_f1": round(f1_mac, 4),
                "low_support_warning": bool(support < 10 or train_support < 25),
                "top_crops": {str(k): int(v) for k, v in top_crops.items()},
            }
        )
    return sorted(results, key=lambda item: item["test_support"], reverse=True)


def train_and_evaluate(
    dataset_path: Path | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    random_state: int = 42,
    test_size: float = 0.15,
    val_size: float = 0.15,
) -> dict[str, Any]:
    """
    Run strict anti-leakage training & evaluation across all 5 candidate classifiers:
      1. Load raw dataset and split into Train / Val / Test BEFORE fitting any transformer.
      2. Fit unified preprocessing + model pipeline strictly on Train split.
      3. Calibrate probabilities via 3-fold CV strictly inside Train split (when class counts allow).
      4. Score Val split for model selection & permutation feature importance.
      5. Score untouched held-out Test split for overall, per-class, confusion matrix, and subgroup metrics.
    """
    df, dataset_summary = load_dataset(dataset_path)

    X = df[ALL_MODEL_FEATURES].copy()
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(df["crop"].astype(str))
    class_names = label_encoder.classes_.tolist()

    # Step 1: Partition FIRST before any imputation, scaling, or encoding
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        stratify=y_encoded,
        random_state=random_state,
    )
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=random_state,
    )

    train_distribution = _compute_train_distribution(X_train)
    models_dir = artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save label encoder alongside models
    joblib.dump(label_encoder, models_dir / "label_encoder.joblib")

    min_class_count = int(pd.Series(y_train).value_counts().min())
    can_calibrate = min_class_count >= 3
    cv_folds = min(3, min_class_count) if can_calibrate else 0

    y_test_labels = label_encoder.inverse_transform(y_test)
    model_results: dict[str, Any] = {}

    for model_key, meta in MODEL_CATALOG.items():
        t0 = time.perf_counter()
        base_pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", _create_estimator(model_key, random_state)),
            ]
        )

        # Fit an uncalibrated pipeline on X_train strictly for permutation importance on X_val
        base_pipeline.fit(X_train, y_train)

        if can_calibrate:
            calibrated_model = CalibratedClassifierCV(
                estimator=Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor()),
                        ("classifier", _create_estimator(model_key, random_state)),
                    ]
                ),
                cv=cv_folds,
                method="sigmoid",
            )
            calibrated_model.fit(X_train, y_train)
            inference_artifact = calibrated_model
            is_calibrated = True
            calibration_note = f"Sigmoid Platt scaling via {cv_folds}-fold CV strictly on training partition"
        else:
            inference_artifact = base_pipeline
            is_calibrated = False
            calibration_note = "Uncalibrated (insufficient samples per class in training partition)"

        train_duration = round(time.perf_counter() - t0, 3)

        # Validation evaluation (for model selection + feature importance)
        val_pred = inference_artifact.predict(X_val)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_macro_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))

        # Held-out Test evaluation
        test_pred = inference_artifact.predict(X_test)
        test_pred_labels = label_encoder.inverse_transform(test_pred)
        test_acc = float(accuracy_score(y_test, test_pred))
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
            y_test, test_pred, average="weighted", zero_division=0
        )
        prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
            y_test, test_pred, average="macro", zero_division=0
        )

        test_log_loss: float | None = None
        if hasattr(inference_artifact, "predict_proba"):
            proba = inference_artifact.predict_proba(X_test)
            try:
                test_log_loss = round(float(log_loss(y_test, proba, labels=np.arange(len(class_names)))), 4)
            except Exception:
                test_log_loss = None

        cm = confusion_matrix(y_test, test_pred, labels=np.arange(len(class_names)))

        per_class_p, per_class_r, per_class_f1, per_class_sup = precision_recall_fscore_support(
            y_test, test_pred, labels=np.arange(len(class_names)), average=None, zero_division=0
        )
        per_class_metrics = [
            {
                "crop": class_names[idx],
                "precision": round(float(per_class_p[idx]), 4),
                "recall": round(float(per_class_r[idx]), 4),
                "f1": round(float(per_class_f1[idx]), 4),
                "support": int(per_class_sup[idx]),
            }
            for idx in range(len(class_names))
        ]

        # Permutation importance on X_val (raw columns, zero test leakage)
        perm = permutation_importance(
            base_pipeline,
            X_val,
            y_val,
            n_repeats=5,
            random_state=random_state,
            scoring="f1_macro",
            n_jobs=1,
        )
        feature_importances = sorted(
            [
                {
                    "feature": col,
                    "importance_mean": round(float(max(0.0, perm.importances_mean[i])), 4),
                    "importance_std": round(float(perm.importances_std[i]), 4),
                }
                for i, col in enumerate(ALL_MODEL_FEATURES)
            ],
            key=lambda x: x["importance_mean"],
            reverse=True,
        )

        # Subgroup evaluations on held-out test set
        soil_breakdown = _compute_subgroup_metrics(
            X_test, y_test_labels, test_pred_labels, "soil_type", train_distribution["soil_type_counts"]
        )
        region_breakdown = _compute_subgroup_metrics(
            X_test, y_test_labels, test_pred_labels, "region", train_distribution["region_counts"]
        )

        # Persist unified pipeline artifact
        artifact_payload = {
            "model_key": model_key,
            "model_name": meta["name"],
            "pipeline": inference_artifact,
            "label_encoder": label_encoder,
            "class_names": class_names,
            "is_calibrated": is_calibrated,
            "calibration_note": calibration_note,
            "train_distribution": train_distribution,
            "feature_columns": ALL_MODEL_FEATURES,
        }
        joblib.dump(artifact_payload, models_dir / f"{model_key}.joblib")

        model_results[model_key] = {
            "model_key": model_key,
            "name": meta["name"],
            "role": meta["role"],
            "description": meta["description"],
            "is_calibrated": is_calibrated,
            "calibration_note": calibration_note,
            "train_duration_sec": train_duration,
            "validation_metrics": {
                "accuracy": round(val_acc, 4),
                "macro_f1": round(val_macro_f1, 4),
            },
            "test_metrics": {
                "accuracy": round(test_acc, 4),
                "precision_weighted": round(float(prec_w), 4),
                "recall_weighted": round(float(rec_w), 4),
                "f1_weighted": round(float(f1_w), 4),
                "precision_macro": round(float(prec_m), 4),
                "recall_macro": round(float(rec_m), 4),
                "macro_f1": round(float(f1_m), 4),
                "log_loss": test_log_loss,
            },
            "confusion_matrix": {
                "labels": class_names,
                "matrix": cm.tolist(),
            },
            "per_class_metrics": per_class_metrics,
            "feature_importances": feature_importances,
            "subgroup_breakdown": {
                "by_soil_type": soil_breakdown,
                "by_region": region_breakdown,
            },
        }

    # Select best model strictly based on VALIDATION macro_f1 (never test set!)
    best_model_key = max(
        model_results.keys(),
        key=lambda k: (
            model_results[k]["validation_metrics"]["macro_f1"],
            model_results[k]["validation_metrics"]["accuracy"],
        ),
    )

    report = {
        "status": "trained",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "anti_leakage_protocol": {
            "split_before_preprocessing": True,
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "preprocessing": (
                "ColumnTransformer(num=MedianImputer+StandardScaler, "
                "cat=ConstantUnknownImputer+OneHotEncoder(handle_unknown='ignore')) "
                "fitted strictly inside training partition."
            ),
            "model_selection_criterion": "Validation Macro-F1 (test set held out strictly for final reporting)",
        },
        "dataset": dataset_summary,
        "train_distribution": train_distribution,
        "best_model_key": best_model_key,
        "models": model_results,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_file = artifacts_dir / "evaluation_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_evaluation_report(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any] | None:
    """Return the latest saved evaluation report, or None if not trained yet."""
    report_file = artifacts_dir / "evaluation_report.json"
    if not report_file.exists():
        return None
    return json.loads(report_file.read_text(encoding="utf-8"))
