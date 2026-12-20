# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


def build():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=20, random_state=19, n_jobs=1),
    )
