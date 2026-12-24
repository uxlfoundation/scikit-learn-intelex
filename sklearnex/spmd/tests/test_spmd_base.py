# ==============================================================================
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
# ==============================================================================

import numpy as np
import pytest

from sklearnex.spmd import (
    basic_statistics,
    cluster,
    covariance,
    decomposition,
    ensemble,
    linear_model,
    neighbors,
    preprocessing,
)
from sklearnex.spmd._base import SPMDEstimator

_SPMD_MODULES = [
    basic_statistics,
    cluster,
    covariance,
    decomposition,
    ensemble,
    linear_model,
    neighbors,
    preprocessing,
]
_SPMD_ESTIMATORS = [
    getattr(module, name) for module in _SPMD_MODULES for name in module.__all__
]


@pytest.mark.parametrize("estimator_cls", _SPMD_ESTIMATORS)
def test_spmd_cpu_not_supported(estimator_cls):
    estimator = estimator_cls()
    assert isinstance(estimator, SPMDEstimator)
    with pytest.raises(RuntimeError, match="not supported on CPU"):
        estimator._onedal_cpu_supported("fit")


@pytest.mark.parametrize(
    "estimator", [cluster.KMeans(n_clusters=2), linear_model.LinearRegression()]
)
def test_spmd_fit_on_cpu_raises(estimator):
    X = np.arange(20, dtype=np.float64).reshape(10, 2)
    y = np.arange(10, dtype=np.float64)
    with pytest.raises(RuntimeError, match="not supported on CPU"):
        estimator.fit(X, y)
