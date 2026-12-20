# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import logging

import numpy as np
import pytest
from incident import diagnose
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score


@pytest.mark.parametrize(
    "algorithm,metric,blockers",
    [
        ("auto", "euclidean", []),
        ("ball_tree", "euclidean", ["algorithm"]),
        ("auto", "manhattan", ["metric"]),
        ("ball_tree", "manhattan", ["algorithm", "metric"]),
        ("kd_tree", "chebyshev", ["algorithm", "metric"]),
    ],
)
def test_diagnosis(algorithm: str, metric: str, blockers: list[str], caplog) -> None:
    """Compare labels to stock DBSCAN and corroborate each reported check."""
    X, _ = make_blobs(
        n_samples=130, centers=[(-1, 0), (1, 0)], cluster_std=0.24, random_state=23
    )
    X = np.vstack((X, [[0, 5], [5, 1], [-4, -5]]))
    with caplog.at_level(logging.DEBUG, logger="sklearnex"):
        result = diagnose(X, algorithm, metric)
    expected = DBSCAN(
        eps=0.4, min_samples=4, algorithm=algorithm, metric=metric
    ).fit_predict(X)
    assert isinstance(result["labels"], np.ndarray)
    assert sorted(result["unsupported"]) == sorted(blockers)
    assert result["backend"] == ("scikit-learn" if blockers else "onedal")
    message = "fallback to original" if blockers else "running accelerated"
    logs = [line for line in caplog.messages if "DBSCAN.fit:" in line]
    assert any(message in line for line in logs)
    for blocker in blockers:
        assert any(f" {blocker} is not supported" in line for line in logs)
    assert adjusted_rand_score(expected, result["labels"]) == 1.0
    np.testing.assert_array_equal(expected == -1, result["labels"] == -1)
