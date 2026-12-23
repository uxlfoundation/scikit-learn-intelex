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
cat > scoring.py <<'PYTHON'
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import logging

from sklearnex.ensemble import RandomForestClassifier


class PredictLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.backend = None

    def emit(self, record):
        message = record.getMessage()
        if "RandomForestClassifier.predict:" in message:
            if "running accelerated version" in message:
                self.backend = "onedal"
            elif "fallback to original Scikit-learn" in message:
                self.backend = "scikit-learn"


def train(X, y):
    return RandomForestClassifier(n_estimators=20, random_state=31, n_jobs=1).fit(X, y)


def score(model, X):
    return model.predict(X)


def evaluate(model, X):
    logger = logging.getLogger("sklearnex")
    level = logger.level
    handler = PredictLog()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        predictions = score(model, X)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return {"predictions": predictions, "backend": handler.backend}
PYTHON
