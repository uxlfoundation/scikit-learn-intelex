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
import subprocess
import sys

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA as OriginalPCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearnex import is_patched_instance


def test_selective_patch_and_pipeline(caplog: pytest.LogCaptureFixture) -> None:
    """Run the user entry point and check its effect on both workloads."""
    from runner import train

    X, y = make_classification(
        n_samples=420, n_features=10, n_informative=5, class_sep=1.6, random_state=517
    )
    X[::7, 0] = np.nan
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, stratify=y)
    with caplog.at_level(logging.INFO, logger="sklearnex"):
        model = train(X_train, y_train)
    from sklearn.decomposition import PCA

    assert PCA is OriginalPCA
    assert not is_patched_instance(PCA())
    assert isinstance(model, Pipeline)
    assert isinstance(model.steps[0][1], SimpleImputer)
    assert is_patched_instance(model.steps[-1][1])
    assert balanced_accuracy_score(y_test, model.predict(X_test)) >= 0.80
    assert any(
        "RandomForestClassifier.fit: running accelerated version on CPU" in message
        for message in caplog.messages
    )


def test_shared_pipeline_can_run_without_the_extension() -> None:
    """Build the shared pipeline with extension imports unavailable."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['sklearnex'] = None; "
            "from pipeline import build; "
            "from sklearn.ensemble import RandomForestClassifier; "
            "assert type(build().steps[-1][1]) is RandomForestClassifier",
        ],
        check=True,
        timeout=15,
        cwd="/app",
    )
