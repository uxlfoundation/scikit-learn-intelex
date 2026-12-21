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
from sklearn.utils.validation import check_is_fitted

from onedal.spmd.neighbors import KNeighborsClassifier as onedal_KNeighborsClassifier
from onedal.spmd.neighbors import KNeighborsRegressor as onedal_KNeighborsRegressor
from onedal.spmd.neighbors import NearestNeighbors as onedal_NearestNeighbors
from onedal.utils._array_api import _is_numpy_namespace

from ..._device_offload import dispatch
from ...neighbors import KNeighborsClassifier as base_KNeighborsClassifier
from ...neighbors import KNeighborsRegressor as base_KNeighborsRegressor
from ...neighbors import NearestNeighbors as base_NearestNeighbors
from .._base import SPMDEstimator


class BaseSPMDKNN(SPMDEstimator):
    def __sklearn_array_api_convert__(self, converter):
        raise ValueError("Cannot move SPMD estimators in the KNN family")

    def kneighbors(self, X=None, n_neighbors=None, return_distance=True):
        if X is not None:
            return super().kneighbors(X, n_neighbors, return_distance)

        if n_neighbors is not None:
            self._validate_n_neighbors(n_neighbors)
        check_is_fitted(self)
        self._kneighbors_validation(X, n_neighbors)

        # dispatch() selects the device from its data arguments, and a
        # training-set query has none. Hand it the fitted data so the queue
        # from fit is found; _kneighbors_onedal_on_fit queries that data as
        # training data, excluding each sample from its own neighbors.
        return dispatch(
            self,
            "kneighbors",
            {
                "onedal": self.__class__._kneighbors_onedal_on_fit,
                "sklearn": self.__class__._kneighbors_sklearn_on_fit,
            },
            self._fit_X,
            n_neighbors=n_neighbors,
            return_distance=return_distance,
        )

    def _kneighbors_onedal_on_fit(
        self, X, n_neighbors=None, return_distance=True, queue=None
    ):
        return self._onedal_kneighbors(
            None, n_neighbors=n_neighbors, return_distance=return_distance, queue=queue
        )

    def _kneighbors_sklearn_on_fit(self, X, n_neighbors=None, return_distance=True):
        return super().kneighbors(None, n_neighbors, return_distance)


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


class NearestNeighbors(BaseSPMDKNN, base_NearestNeighbors):
    _onedal_estimator = onedal_NearestNeighbors
