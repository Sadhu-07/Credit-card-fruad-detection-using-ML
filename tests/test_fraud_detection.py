import numpy as np
import pandas as pd
import pytest

from src.fraud_detection import (
    choose_threshold,
    evaluate_predictions,
    load_dataset,
    split_dataset,
)


def test_load_dataset_drops_identifier_and_keeps_binary_target(tmp_path):
    frame = pd.DataFrame({
        "id": [10, 11, 12, 13, 14, 15],
        "V1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        "Amount": [10, 20, 30, 40, 50, 60],
        "Class": [0, 0, 0, 1, 1, 1],
    })
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)

    X, y = load_dataset(path)

    assert "id" not in X.columns
    assert "Class" not in X.columns
    assert list(y) == [0, 0, 0, 1, 1, 1]


def test_load_dataset_rejects_non_binary_target(tmp_path):
    frame = pd.DataFrame({"feature": [1, 2, 3], "Class": [0, 1, 2]})
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="binary target"):
        load_dataset(path, id_column=None)


def test_split_dataset_is_stratified_and_disjoint():
    X = pd.DataFrame({"feature": np.arange(1000)})
    y = pd.Series([0] * 900 + [1] * 100)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)

    assert len(X_train) + len(X_val) + len(X_test) == len(X)
    assert set(X_train.index).isdisjoint(set(X_val.index))
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert set(X_val.index).isdisjoint(set(X_test.index))
    for part in (y_train, y_val, y_test):
        assert abs(part.mean() - 0.1) < 0.02


def test_threshold_and_metrics_use_probabilities():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    threshold = choose_threshold(y_true, probabilities)
    metrics = evaluate_predictions(y_true, probabilities, threshold)

    assert 0.0 <= threshold <= 1.0
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
