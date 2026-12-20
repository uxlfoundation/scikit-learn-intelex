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

import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from train import train

from sklearnex import is_patched_instance


def test_cold_batch_inference(tmp_path: Path) -> None:
    """Check the persisted pipeline in a second interpreter on unseen data."""
    rng = np.random.default_rng(8191)
    X = rng.normal(size=(160, 6)) * np.arange(1, 7)
    y = X @ rng.normal(size=6)
    X[::8, 0] = np.nan
    unseen = rng.normal(loc=3.5, size=(21, 6))
    unseen[::3, 1] = np.nan
    model_path, inputs, predictions = (
        tmp_path / p for p in ("model.joblib", "X.npy", "y.npy")
    )
    model = train(X, y, model_path)
    assert isinstance(model, Pipeline)
    persisted = joblib.load(model_path)
    assert isinstance(persisted, Pipeline)
    assert isinstance(persisted.steps[0][1], SimpleImputer)
    assert isinstance(persisted.steps[1][1], StandardScaler)
    assert is_patched_instance(persisted.steps[2][1])
    reference = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()
    ).fit(X, y)
    np.save(inputs, unseen)
    process = subprocess.run(
        [sys.executable, "/app/predict.py", model_path, inputs, predictions],
        env={**os.environ, "SKLEARNEX_VERBOSE": "INFO"},
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    assert (
        "LinearRegression.predict: running accelerated version on CPU" in process.stderr
    )
    np.testing.assert_allclose(
        np.load(predictions), reference.predict(unseen), rtol=1e-6, atol=1e-7
    )
