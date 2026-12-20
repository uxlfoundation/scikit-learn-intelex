# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scoring import evaluate, score, train
from sklearn.datasets import make_classification

from sklearnex import is_patched_instance


def test_paired_dense_and_csr_predictions(caplog) -> None:
    """Check actual dispatch and predictions on the same evaluation data."""
    X, y = make_classification(n_samples=160, n_features=8, random_state=814)
    model = train(X[:120], y[:120])
    assert is_patched_instance(model)
    for features, backend, message in (
        (X[120:], "onedal", "running accelerated version on CPU"),
        (csr_matrix(X[120:]), "scikit-learn", "fallback to original Scikit-learn"),
    ):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="sklearnex"):
            result = evaluate(model, features)
            observed = caplog.messages.copy()
            expected = model.predict(features)
        assert isinstance(result["predictions"], np.ndarray)
        assert result["backend"] == backend
        assert any(
            "RandomForestClassifier.predict:" in log and message in log
            for log in observed
        )
        np.testing.assert_array_equal(result["predictions"], expected)
        np.testing.assert_array_equal(score(model, features), expected)


def test_score_preserves_the_input(monkeypatch) -> None:
    """Verify the original CSR object reaches the estimator."""
    X, y = make_classification(n_samples=70, n_features=8, random_state=67)
    model = train(X, y)
    features = csr_matrix(X[:8])
    original = model.predict
    seen = []

    def record(value: csr_matrix) -> NDArray:
        seen.append(value)
        return original(value)

    monkeypatch.setattr(model, "predict", record)
    score(model, features)
    assert len(seen) == 1 and seen[0] is features
