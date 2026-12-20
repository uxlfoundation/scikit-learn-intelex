#!/bin/sh
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

set -eu
cd /app
cat > train.py <<'PYTHON'
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import joblib
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearnex.linear_model import LinearRegression


def train(X, y, model_path):
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LinearRegression()
    ).fit(X, y)
    joblib.dump(model, model_path)
    return model
PYTHON
