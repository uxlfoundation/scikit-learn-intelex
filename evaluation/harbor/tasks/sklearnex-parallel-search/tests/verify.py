# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import os
import time

import numpy as np
import pytest
import search
from numpy.typing import NDArray
from sklearn.datasets import make_classification
from sklearn.model_selection import GridSearchCV

from sklearnex import config_context, get_config, is_patched_instance


class PolicyTelemetry:
    """Return the worker PID after checking the customer's real scorer."""

    def __init__(self, score) -> None:
        self.score = score

    def __call__(self, estimator, X: NDArray, y: NDArray) -> float:
        self.score(estimator, X, y)
        time.sleep(0.05)
        return float(os.getpid())


def test_parallel_fallback_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove that the scorer succeeds inside real child processes."""
    X, y = make_classification(
        n_samples=240, n_features=8, n_informative=5, class_sep=1.8, random_state=384
    )
    with config_context(allow_fallback_to_host=False):
        fitted = search.tune(X, y)
        assert get_config()["allow_fallback_to_host"] is False
    assert isinstance(fitted, GridSearchCV)
    assert fitted.n_jobs == 2 and fitted.cv == 3
    assert list(fitted.cv_results_["param_max_depth"]) == [2, 4, 6]
    assert fitted.best_estimator_.n_jobs == 1
    assert is_patched_instance(fitted.best_estimator_)
    assert np.isfinite(fitted.cv_results_["mean_test_score"]).all()
    assert fitted.best_score_ >= 0.75

    monkeypatch.setattr(
        search, "fallback_policy_score", PolicyTelemetry(search.fallback_policy_score)
    )
    observed = search.tune(X, y).cv_results_
    pids = np.concatenate([observed[f"split{i}_test_score"] for i in range(3)])
    assert len(set(pids)) == 2 and os.getpid() not in pids
