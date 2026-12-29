# Copyright 2024 Intel Corporation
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

from .._device_offload import supports_queue
from ..common._backend import bind_default_backend
from ..datatypes import from_table, return_type_constructor, to_table
from ..utils import _sycl_queue_manager as QM
from .basic_statistics import BasicStatistics


class IncrementalBasicStatistics(BasicStatistics):
    """Incremental oneDAL low order moments estimator.

    Calculate basic statistics for data split into batches.

    Parameters
    ----------
    result_options : str or list, default=str('all')
        List of statistics to compute.

    algorithm : str, default=str('by_default')
        Method for statistics computation.

    Attributes
    ----------
        min_ : ndarray of shape (n_features,)
            Minimum of each feature over all samples.

        max_ : ndarray of shape (n_features,)
            Maximum of each feature over all samples.

        sum_ : ndarray of shape (n_features,)
            Sum of each feature over all samples.

        mean_ : ndarray of shape (n_features,)
            Mean of each feature over all samples.

        variance_ : ndarray of shape (n_features,)
            Variance of each feature over all samples.

        variation_ : ndarray of shape (n_features,)
            Variation of each feature over all samples.

        sum_squares_ : ndarray of shape (n_features,)
            Sum of squares for each feature over all samples.

        standard_deviation_ : ndarray of shape (n_features,)
            Standard deviation of each feature over all samples.

        sum_squares_centered_ : ndarray of shape (n_features,)
            Centered sum of squares for each feature over all samples.

        second_order_raw_moment_ : ndarray of shape (n_features,)
            Second order moment of each feature over all samples.

    Notes
    -----
        Attributes are populated only for corresponding result options.
    """

    def __init__(self, result_options="all", algorithm="by_default"):
        super().__init__(result_options, algorithm)
        self._reset()
        self._queue = None

    @bind_default_backend("basic_statistics")
    def partial_compute_result(self): ...

    @bind_default_backend("basic_statistics")
    def partial_compute(self, *args, **kwargs): ...

    @bind_default_backend("basic_statistics")
    def finalize_compute(self, *args, **kwargs): ...

    def _reset(self):
        self._need_to_finalize = False
        self._outtype = None
        self._queue = None
        # get the _partial_result pointer from backend
        self._partial_result = self.partial_compute_result()

    def _create_model(self, n_rows, sums, sum_squares, sum_squares_centered, queue=None):
        # Continue from statistics computed elsewhere, as if partial_fit had seen them.
        self._reset()
        result = self._partial_result
        (
            result.partial_n_rows,
            result.partial_sum,
            result.partial_sum_squares,
            result.partial_sum_squares_centered,
        ) = to_table(n_rows, sums, sum_squares, sum_squares_centered, queue=queue)

    def __getstate__(self):
        # Since finalize_fit can't be dispatched without directly provided queue
        # and the dispatching policy can't be serialized, the computation is finalized
        # here and the policy is not saved in serialized data.
        self.finalize_fit()
        data = self.__dict__.copy()
        data.pop("_queue", None)

        return data

    @supports_queue
    def partial_fit(self, X, sample_weight=None, queue=None):
        """Generate partial statistics from batch data in `_partial_result`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data batch, where `n_samples` is the number of samples
            in the batch, and `n_features` is the number of features.

        sample_weight : array-like of shape (n_samples,), default=None
            Individual weights for each sample.

        queue : SyclQueue or None, default=None
            SYCL Queue object for device code execution. Default
            value None causes computation on host.

        Returns
        -------
        self : object
            Returns the instance itself.
        """

        self._queue = queue
        if not self._outtype:
            self._outtype = return_type_constructor(X)

        X_table, sample_weight_table = to_table(X, sample_weight, queue=queue)

        if not hasattr(self, "_onedal_params"):
            self._onedal_params = self._get_onedal_params(False, dtype=X_table.dtype)

        self._partial_result = self.partial_compute(
            self._onedal_params, self._partial_result, X_table, sample_weight_table
        )

        self._need_to_finalize = True
        self._queue = queue

    def finalize_fit(self):
        """Finalize statistics from the current `_partial_result`.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        if self._need_to_finalize:
            with QM.manage_global_queue(self._queue):
                result = self.finalize_compute(self._onedal_params, self._partial_result)

            for opt in self.options:
                setattr(
                    self,
                    opt + "_",
                    from_table(getattr(result, opt), like=self._outtype)[0, :],
                )

            self._outtype = None
            self._need_to_finalize = False

        return self
