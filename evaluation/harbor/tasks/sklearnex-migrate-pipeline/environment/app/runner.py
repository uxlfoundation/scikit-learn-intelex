# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from pipeline import build

from sklearnex import patch_sklearn

patch_sklearn("RandomForestClassifier")


def train(X, y):
    return build().fit(X, y)
