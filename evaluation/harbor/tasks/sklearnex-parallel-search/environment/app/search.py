# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV

from sklearnex import config_context, get_config
from sklearnex.ensemble import RandomForestClassifier


def fallback_policy_score(estimator, X, y):
    if not get_config()["allow_fallback_to_host"]:
        raise RuntimeError("Expected host fallback to be enabled in the CV worker")
    return balanced_accuracy_score(y, estimator.predict(X))


def tune(X, y):
    search = GridSearchCV(
        RandomForestClassifier(n_estimators=12, n_jobs=1, random_state=43),
        {"max_depth": [2, 4, 6]},
        scoring=fallback_policy_score,
        cv=3,
        n_jobs=2,
        error_score="raise",
    )
    with config_context(allow_fallback_to_host=True):
        search.fit(X, y)
    return search
