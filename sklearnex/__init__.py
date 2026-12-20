# ==============================================================================
# Copyright 2021 Intel Corporation
# Copyright 2024 Fujitsu Limited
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

"""Accelerate supported scikit-learn operations with oneDAL.

Call ``patch_sklearn()`` before importing estimators from scikit-learn,
or import an estimator directly from its ``sklearnex`` submodule. Use
``get_patch_names()`` for the names accepted by selective patching.

Set ``SKLEARNEX_VERBOSE=INFO`` before importing ``sklearnex`` to see the
backend used by each call. Use ``DEBUG`` to see fallback reasons.
"""

import os

from . import utils
from ._config import config_context, get_config, set_config
from .dispatcher import (
    get_patch_map,
    get_patch_names,
    is_patched_instance,
    patch_sklearn,
    sklearn_is_patched,
    unpatch_sklearn,
)

__all__ = [
    "basic_statistics",
    "cluster",
    "config_context",
    "covariance",
    "decomposition",
    "dummy",
    "ensemble",
    "get_config",
    "get_hyperparameters",
    "get_patch_map",
    "get_patch_names",
    "is_patched_instance",
    "linear_model",
    "manifold",
    "metrics",
    "model_selection",
    "neighbors",
    "patch_sklearn",
    "reset_hyperparameters",
    "set_config",
    "sklearn_is_patched",
    "svm",
    "unpatch_sklearn",
    "utils",
]
__version__ = "2199.9.9"
from onedal import _spmd_backend
from onedal.common.hyperparameters import get_hyperparameters, reset_hyperparameters

if _spmd_backend is not None:
    __all__.append("spmd")

from ._utils import set_sklearn_ex_verbose

set_sklearn_ex_verbose()
