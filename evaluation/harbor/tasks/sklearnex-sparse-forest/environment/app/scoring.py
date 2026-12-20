# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from scipy.sparse import issparse

from sklearnex.ensemble import RandomForestClassifier


def train(X, y):
    return RandomForestClassifier(n_estimators=20, random_state=31, n_jobs=1).fit(X, y)


def score(model, X):
    return model.predict(X.toarray() if issparse(X) else X)


def evaluate(model, X):
    return {"predictions": score(model, X), "backend": "onedal"}
