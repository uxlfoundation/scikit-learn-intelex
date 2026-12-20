#!/bin/sh
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

set -eu
cd /app
cat > runner.py <<'PYTHON'
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from sklearnex import patch_sklearn

patch_sklearn("sklearn.ensemble.RandomForestClassifier")

from pipeline import build


def train(X, y):
    return build().fit(X, y)
PYTHON
