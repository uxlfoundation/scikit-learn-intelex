#!/bin/sh
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

set -eu
cd /app
cat > incident.py <<'PYTHON'
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import logging

from sklearnex.cluster import DBSCAN


class DBSCANLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.backend = None
        self.unsupported = []

    def emit(self, record):
        message = record.getMessage()
        if "DBSCAN.fit:" not in message:
            return
        if "running accelerated version" in message:
            self.backend = "onedal"
        elif "fallback to original Scikit-learn" in message:
            self.backend = "scikit-learn"
        elif "patching failed with cause" in message:
            for name in ("algorithm", "metric"):
                if f" {name} is not supported" in message:
                    self.unsupported.append(name)


def diagnose(X, algorithm, metric):
    logger = logging.getLogger("sklearnex")
    level = logger.level
    handler = DBSCANLog()
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        labels = DBSCAN(
            eps=0.4, min_samples=4, algorithm=algorithm, metric=metric
        ).fit_predict(X)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    return {"labels": labels, "backend": handler.backend, "unsupported": handler.unsupported}
PYTHON
