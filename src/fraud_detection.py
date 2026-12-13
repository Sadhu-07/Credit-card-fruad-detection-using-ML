"""Reproducible credit-card fraud classification workflow.

The original notebook is retained separately. This module adds a portable,
leakage-aware training and evaluation pipeline for the Credit Card Fraud
Detection 2023 dataset (binary target: Class, positive class: 1).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger("fraud_detection")


def load_dataset(path: str | Path, target: str = "Class",
                 id_column: str | None = "id") -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV, validate the binary target, and exclude identifiers."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download the CSV and pass its path with --data."
        )

    frame = pd.read_csv(path)
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' is missing. Found: {list(frame.columns)}")

    frame = frame.dropna(subset=[target]).copy()
    y = pd.to_numeric(frame[target], errors="raise").astype(int)
    classes = set(y.unique().tolist())
    if classes != {0, 1}:
        raise ValueError(f"Expected a binary target encoded as 0 and 1; found {sorted(classes)}")

    excluded = [target]
    if id_column and id_column in frame.columns:
        excluded.append(id_column)

    X = frame.drop(columns=excluded)
    X = X.apply(pd.to_numeric, errors="coerce")
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after excluding target and ID.")

    # Remove columns that contain no usable numeric values.
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns found in the dataset.")

    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series, test_size: float = 0.20,
                  validation_size: float = 0.20, random_state: int = 42):
    """Create stratified train/validation/test partitions."""
    if test_size <= 0 or validation_size <= 0 or test_size + validation_size >= 1:
        raise ValueError("test_size and validation_size must be positive and sum to less than 1.")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size + validation_size,
        stratify=y, random_state=random_state
    )
    relative_test_size = test_size / (test_size + validation_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_size,
        stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    """Impute missing numeric values and scale features within each pipeline."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        [("numeric", numeric_pipeline, feature_names)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models(feature_names: list[str], random_state: int = 42) -> dict[str, Pipeline]:
    """Return comparable baseline and non-linear classification pipelines."""
    return {
        "logistic_regression": Pipeline([
            ("preprocess", build_preprocessor(feature_names)),
            ("classifier", LogisticRegression(
                max_iter=1500, solver="lbfgs", random_state=random_state
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("preprocess", build_preprocessor(feature_names)),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=120,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                early_stopping=True,
                random_state=random_state,
            )),
        ]),
    }


def choose_threshold(y_true: pd.Series | np.ndarray,
                     probabilities: np.ndarray) -> float:
    """Choose the F1-maximising threshold using validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if thresholds.size == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    return float(thresholds[int(np.nanargmax(f1_values))])


def evaluate_predictions(y_true: pd.Series | np.ndarray,
                         probabilities: np.ndarray,
                         threshold: float) -> dict[str, Any]:
    """Calculate thresholded classification metrics and ranking metrics."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_true, predictions, labels=[0, 1],
            target_names=["legitimate", "fraud"], output_dict=True, zero_division=0
        ),
    }


def save_evaluation_plots(y_true: pd.Series, probabilities: np.ndarray,
                          threshold: float, output_dir: Path) -> None:
    """Save a precision-recall curve and confusion matrix for the test set."""
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = (probabilities >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y_true, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, label="Precision–Recall")
    ax.set(xlabel="Recall", ylabel="Precision", title="Test-set Precision–Recall Curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
        xlabel="Predicted label", ylabel="Actual label",
        title="Test-set Confusion Matrix",
    )
    for row in range(2):
        for col in range(2):
            ax.text(col, row, f"{matrix[row, col]:,}", ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def train(data_path: str | Path, output_dir: str | Path = "artifacts",
          target: str = "Class", id_column: str | None = "id",
          random_state: int = 42) -> dict[str, Any]:
    """Train candidate models, select on validation AP, and evaluate once on test."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(data_path, target=target, id_column=id_column)
    LOGGER.info("Loaded %s rows and %s features.", len(X), X.shape[1])
    LOGGER.info("Class distribution: %s", y.value_counts().sort_index().to_dict())

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y, random_state=random_state
    )
    candidates = build_models(list(X.columns), random_state=random_state)

    validation_scores: dict[str, float] = {}
    fitted_models: dict[str, Pipeline] = {}
    for name, model in candidates.items():
        LOGGER.info("Training %s ...", name)
        model.fit(X_train, y_train)
        val_probabilities = model.predict_proba(X_val)[:, 1]
        score = float(average_precision_score(y_val, val_probabilities))
        validation_scores[name] = score
        fitted_models[name] = model
        LOGGER.info("%s validation average precision: %.5f", name, score)

    best_name = max(validation_scores, key=validation_scores.get)
    best_model = fitted_models[best_name]
    val_probabilities = best_model.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_probabilities)

    # The held-out test set is touched only after model and threshold selection.
    test_probabilities = best_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_probabilities, threshold)

    summary = {
        "dataset": str(data_path),
        "target": target,
        "positive_class": 1,
        "rows": int(len(X)),
        "features": list(X.columns),
        "class_distribution": {
            str(k): int(v) for k, v in y.value_counts().sort_index().items()
        },
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "validation_average_precision": validation_scores,
        "selected_model": best_name,
        "test_metrics": test_metrics,
        "random_state": random_state,
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    joblib.dump(
        {"model": best_model, "threshold": threshold, "feature_columns": list(X.columns)},
        output_dir / "fraud_detection_model.joblib",
    )
    predictions_frame = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "fraud_probability": test_probabilities,
        "predicted": (test_probabilities >= threshold).astype(int),
    })
    predictions_frame.to_csv(output_dir / "test_predictions.csv", index=False)
    save_evaluation_plots(y_test, test_probabilities, threshold, output_dir)

    LOGGER.info("Selected model: %s", best_name)
    LOGGER.info("Test metrics: %s", {
        key: test_metrics[key] for key in
        ("precision", "recall", "f1", "roc_auc", "average_precision")
    })
    LOGGER.info("Artifacts saved to %s", output_dir.resolve())
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default="data/creditcard_2023.csv",
        help="Path to the downloaded CSV dataset (default: data/creditcard_2023.csv)."
    )
    parser.add_argument("--target", default="Class", help="Binary target column.")
    parser.add_argument("--id-column", default="id",
                        help="Identifier column to exclude; use '' if not present.")
    parser.add_argument("--output-dir", default="artifacts",
                        help="Directory for model, metrics, predictions, and plots.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    train(
        data_path=args.data,
        output_dir=args.output_dir,
        target=args.target,
        id_column=args.id_column or None,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
