#!/bin/sh
# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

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
