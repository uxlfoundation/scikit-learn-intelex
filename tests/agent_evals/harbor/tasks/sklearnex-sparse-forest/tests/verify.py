# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
    fallback = "fallback to original Scikit-learn"
    for features, warm_start, backend, message in (
        (X[120:], False, "onedal", "running accelerated version on CPU"),
        (csr_matrix(X[120:]), False, "scikit-learn", fallback),
        (X[120:], True, "scikit-learn", fallback),
    ):
        model.set_params(warm_start=warm_start)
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
