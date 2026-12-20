# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

from sklearnex.cluster import DBSCAN


def diagnose(X, algorithm, metric):
    labels = DBSCAN(
        eps=0.4, min_samples=4, algorithm=algorithm, metric=metric
    ).fit_predict(X)
    return {"labels": labels, "backend": "onedal", "unsupported": []}
