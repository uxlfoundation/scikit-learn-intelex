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
cat > projection.py <<'PYTHON'
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from sklearnex.preview.decomposition import IncrementalPCA


def fit_projection(batches, n_components):
    model = IncrementalPCA(n_components=n_components)
    pending = []
    size = 0
    fitted = False
    for batch in batches:
        if fitted:
            model.partial_fit(batch)
            continue
        pending.append(batch)
        size += len(batch)
        if size >= n_components:
            model.partial_fit(np.concatenate(pending))
            pending.clear()
            fitted = True
    return model
PYTHON
