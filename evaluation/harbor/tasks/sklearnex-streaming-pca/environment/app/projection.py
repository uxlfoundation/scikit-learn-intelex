# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from sklearn.decomposition import PCA


def fit_projection(batches, n_components):
    X = np.concatenate(list(batches))
    return PCA(n_components=n_components).fit(X)
