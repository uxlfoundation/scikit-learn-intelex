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
