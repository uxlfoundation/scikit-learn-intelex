#!/bin/sh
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

set -eu
cd /app
cat > search.py <<'PYTHON'
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from joblib import parallel_config
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV

from sklearnex import config_context, get_config, patch_sklearn
from sklearnex.ensemble import RandomForestClassifier


def fallback_policy_score(estimator, X, y):
    if not get_config()["allow_fallback_to_host"]:
        raise RuntimeError("Expected host fallback to be enabled in the CV worker")
    return balanced_accuracy_score(y, estimator.predict(X))


def tune(X, y):
    patch_sklearn()
    search = GridSearchCV(
        RandomForestClassifier(n_estimators=12, n_jobs=1, random_state=43),
        {"max_depth": [2, 4, 6]},
        scoring=fallback_policy_score,
        cv=3,
        n_jobs=2,
        error_score="raise",
    )
    with config_context(allow_fallback_to_host=True), parallel_config(backend="loky"):
        search.fit(X, y)
    return search
PYTHON
