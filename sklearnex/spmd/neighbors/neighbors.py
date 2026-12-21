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

from sklearn.utils._array_api import get_namespace

from onedal.spmd.neighbors import KNeighborsClassifier as onedal_KNeighborsClassifier
from onedal.spmd.neighbors import KNeighborsRegressor as onedal_KNeighborsRegressor
from onedal.spmd.neighbors import NearestNeighbors as onedal_NearestNeighbors
from onedal.utils._array_api import _is_numpy_namespace

from ...base import onedal_spmd_estimator
from ...neighbors import KNeighborsClassifier as base_KNeighborsClassifier
from ...neighbors import KNeighborsRegressor as base_KNeighborsRegressor
from ...neighbors import NearestNeighbors as base_NearestNeighbors


class BaseSPMDKNN:
    def __sklearn_array_api_convert__(self, converter):
        raise ValueError("Cannot move SPMD estimators in the KNN family")


@onedal_spmd_estimator
class KNeighborsClassifier(BaseSPMDKNN, base_KNeighborsClassifier):
    _onedal_estimator = onedal_KNeighborsClassifier

    def _onedal_predict(self, X, queue=None):
        """Override to call SPMD estimator predict directly."""
        return self._onedal_estimator.predict(X, queue=queue)

    def predict_proba(self, X):
        """Compute class probabilities for X.

        Not supported in distributed (SPMD) mode.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data.

        Raises
        ------
        NotImplementedError
            Always raised. Use ``predict`` instead.
        """
        raise NotImplementedError(
            "predict_proba is not supported in distributed (SPMD) mode."
        )


@onedal_spmd_estimator
class KNeighborsRegressor(BaseSPMDKNN, base_KNeighborsRegressor):
    _onedal_estimator = onedal_KNeighborsRegressor

    def _onedal_fit(self, X, y, queue=None):
        # SPMD is always GPU; extract queue from data when not provided
        if queue is None:
            xp, is_array_api = get_namespace(X)
            if is_array_api and not _is_numpy_namespace(xp):
                queue = X.sycl_queue
        return super()._onedal_fit(X, y, queue=queue)

    def _onedal_predict(self, X, queue=None):
        """Override to call SPMD estimator predict directly."""
        return self._onedal_estimator.predict(X, queue=queue)


@onedal_spmd_estimator
class NearestNeighbors(BaseSPMDKNN, base_NearestNeighbors):
    _onedal_estimator = onedal_NearestNeighbors
