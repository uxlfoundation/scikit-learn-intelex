# ==============================================================================
# Copyright Contributors to the oneDAL Project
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

from functools import partial

from sklearn.preprocessing import MaxAbsScaler as _sklearn_MaxAbsScaler
from sklearn.preprocessing import StandardScaler as _sklearn_StandardScaler
from sklearn.preprocessing._data import _handle_zeros_in_scale
from sklearn.utils._array_api import (
    _max_precision_float_dtype,
    get_namespace,
    get_namespace_and_device,
)
from sklearn.utils.validation import check_array

from daal4py.sklearn._n_jobs_support import control_n_jobs
from daal4py.sklearn._utils import is_sparse, sklearn_check_version
from onedal.basic_statistics import (
    IncrementalBasicStatistics as onedal_IncrementalBasicStatistics,
)

from ..._device_offload import dispatch
from ..._utils import PatchingConditionsChain
from ...base import oneDALEstimator
from ...utils._array_api import enable_array_api
from ...utils.validation import assert_all_finite, validate_data

__check_kwargs = {
    "dtype": None,
    "ensure_2d": False,
    "ensure_min_samples": 0,
    "ensure_min_features": 0,
    "accept_sparse": True,
    "ensure_all_finite": False,
}

_check_array = partial(check_array, **__check_kwargs)


@enable_array_api
@control_n_jobs(decorated_methods=["fit", "partial_fit", "_onedal_finalize_fit"])
class MaxAbsScaler(oneDALEstimator, _sklearn_MaxAbsScaler):
    __doc__ = _sklearn_MaxAbsScaler.__doc__

    _parameter_constraints: dict = {
        **_sklearn_MaxAbsScaler._parameter_constraints,
    }

    if sklearn_check_version("1.8"):

        def __init__(self, *, copy=True, clip=False):
            self.copy = copy
            self.clip = clip
            self._need_to_finalize = False

    else:

        def __init__(self, *, copy=True):
            self.copy = copy
            self._need_to_finalize = False

    _onedal_incremental_basic_statistics = staticmethod(onedal_IncrementalBasicStatistics)

    def _onedal_supported(self, method_name, *data):
        # The patching condition here checks whether the data is fit for oneDAL.
        # oneDAL's IncrementalBasicStatistics expects dense input in float32/float64 format.
        # MaxAbsScaler in sklearn naturally supports sparse matrices, which creates a scenario
        # for a required fallback to standard sklearn if the input is sparse.

        patching_status = PatchingConditionsChain(
            f"sklearn.preprocessing.{self.__class__.__name__}.{method_name}"
        )
        if method_name in ["fit", "partial_fit"]:
            X = data[0]
            try:
                X_test = _check_array(X)
                assert_all_finite(X_test)  # minimally verify the data
                input_is_finite = True
            except ValueError:
                input_is_finite = False
            patching_status.and_conditions(
                [
                    (not is_sparse(X), "Sparse input is not supported"),
                    (input_is_finite, "Non-finite input is not supported."),
                ]
            )

        return patching_status

    _onedal_cpu_supported = _onedal_supported
    _onedal_gpu_supported = _onedal_supported

    def _onedal_finalize_fit(self, queue=None):
        # This function commits the basic statistics and extracts the values we need to compute scale_.
        # We need the min_ and max_ to compute the maximum absolute value per feature.
        assert hasattr(self, "_onedal_estimator")
        self._onedal_estimator.finalize_fit()

        xp, _ = get_namespace(self._onedal_estimator.min_)

        # Calculate the max absolute scaler
        min_abs = xp.abs(self._onedal_estimator.min_)
        max_abs = xp.abs(self._onedal_estimator.max_)
        self.max_abs_ = xp.maximum(min_abs, max_abs)
        self.scale_ = _handle_zeros_in_scale(self._max_abs_, copy=True)

        self._need_to_finalize = False

    def _onedal_partial_fit(self, X, queue=None, check_input=True):
        # partial_fit updates the internal _onedal_estimator with the present batch of X.
        first_pass = not hasattr(self, "n_samples_seen_") or self.n_samples_seen_ == 0

        # In sklearn, check_input is used to enforce validation.
        if check_input:
            xp, _ = get_namespace(X)
            X = validate_data(
                self,
                X,
                dtype=[xp.float64, xp.float32],
                reset=first_pass,
                ensure_all_finite=False,
            )

        # We keep track of the samples internally as well to mirror scikit-learn.
        if first_pass:
            self.n_samples_seen_ = X.shape[0]
        else:
            self.n_samples_seen_ += X.shape[0]

        if not hasattr(self, "_onedal_estimator"):
            # We specifically only ask for min and max to save overhead since those are the only two
            # statistics required to calculate the max_abs values.
            self._onedal_estimator = self._onedal_incremental_basic_statistics(
                result_options=["min", "max"]
            )

        self._onedal_estimator.partial_fit(X, queue=queue)
        self._need_to_finalize = True

    def _onedal_fit(self, X, queue=None):
        # For a full fit, we must reset the estimator and internal sample count to 0,
        # mimicking a fresh calculation.
        xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            dtype=[xp.float64, xp.float32],
            ensure_all_finite=False,
        )

        self.n_samples_seen_ = 0
        if hasattr(self, "_onedal_estimator"):
            self._onedal_estimator._reset()

        # Execute partial fit just once on the entire dataset.
        self._onedal_partial_fit(X, queue=queue, check_input=False)

        # Must compute the actual class attributes from the oneDAL values.
        self._onedal_finalize_fit()

        return self

    def partial_fit(self, X, y=None):
        # We use dispatch so that validation occurs appropriately. The check_input feature
        # acts identically to sklearn's checking strategy, hence passed through.
        self._validate_params()

        # Scikit-Learn implements a check within partial fit natively, so we pass check_input=True implicitly.
        dispatch(
            self,
            "partial_fit",
            {
                "onedal": self.__class__._onedal_partial_fit,
                "sklearn": _sklearn_MaxAbsScaler.partial_fit,
            },
            X,
        )
        return self

    def fit(self, X, y=None):
        self._validate_params()

        dispatch(
            self,
            "fit",
            {
                "onedal": self.__class__._onedal_fit,
                "sklearn": _sklearn_MaxAbsScaler.fit,
            },
            X,
        )
        return self

    # transform is inherited unchanged from scikit-learn: it relies only on the fitted
    # scale vectors and array API operations, so no oneDAL override is needed.

    fit.__doc__ = _sklearn_MaxAbsScaler.fit.__doc__
    partial_fit.__doc__ = _sklearn_MaxAbsScaler.partial_fit.__doc__

    # Ensure access to the derived properties without manually calling _onedal_finalize_fit
    # explicitly from the user. We wrap properties that require a finalized state.
    @property
    def max_abs_(self):
        if hasattr(self, "_onedal_estimator") and self._need_to_finalize:
            self._onedal_finalize_fit()
        return self._max_abs_

    @max_abs_.setter
    def max_abs_(self, value):
        self._max_abs_ = value

    @max_abs_.deleter
    def max_abs_(self):
        del self._max_abs_

    @property
    def scale_(self):
        if hasattr(self, "_onedal_estimator") and self._need_to_finalize:
            self._onedal_finalize_fit()
        return self._scale_

    @scale_.setter
    def scale_(self, value):
        self._scale_ = value

    @scale_.deleter
    def scale_(self):
        del self._scale_


@enable_array_api("1.8")
@control_n_jobs(decorated_methods=["fit", "partial_fit", "_onedal_finalize_fit"])
class StandardScaler(oneDALEstimator, _sklearn_StandardScaler):
    __doc__ = _sklearn_StandardScaler.__doc__

    _parameter_constraints: dict = {
        **_sklearn_StandardScaler._parameter_constraints,
    }

    def __init__(self, *, copy=True, with_mean=True, with_std=True):
        self.copy = copy
        self.with_mean = with_mean
        self.with_std = with_std
        self._need_to_finalize = False

    _onedal_incremental_basic_statistics = staticmethod(onedal_IncrementalBasicStatistics)

    def _onedal_supported(self, method_name, *data):
        patching_status = PatchingConditionsChain(
            f"sklearn.preprocessing.{self.__class__.__name__}.{method_name}"
        )
        if method_name in ["fit", "partial_fit"]:
            X, _, sample_weight = data
            patching_status.and_conditions(
                [
                    (not is_sparse(X), "Sparse input is not supported"),
                    (sample_weight is None, "sample_weight is not supported"),
                ]
            )
        if method_name == "partial_fit":
            # oneDAL merges batch variances by raw sums, which cancels badly when
            # |mean| >> std; scikit-learn's pairwise merge does not.
            patching_status.and_condition(
                not hasattr(self, "n_samples_seen_"),
                "Only the first partial_fit batch is supported",
            )

        if method_name in ["fit", "partial_fit"] and patching_status.get_status():
            try:
                X_test = _check_array(X)
                xp, _ = get_namespace(X_test)
                patching_status.and_conditions(
                    [
                        (
                            X_test.ndim > 0 and X_test.shape[0] > 1,
                            "Input with fewer than 2 rows is not supported",
                        ),
                        (
                            xp.isdtype(
                                X_test.dtype, ("bool", "integral", "real floating")
                            ),
                            "Non-numeric input is not supported",
                        ),
                    ]
                )
                if patching_status.get_status():
                    assert_all_finite(X_test)  # minimally verify the data
                input_is_finite = True
            except ValueError:
                input_is_finite = False
            patching_status.and_condition(
                input_is_finite, "Non-finite input is not supported."
            )

        return patching_status

    _onedal_cpu_supported = _onedal_supported
    _onedal_gpu_supported = _onedal_supported

    def _onedal_finalize_fit(self, queue=None):
        assert hasattr(self, "_onedal_estimator")
        self._onedal_estimator.finalize_fit()

        xp, _ = get_namespace(self._onedal_estimator.mean_)
        n = int(self.n_samples_seen_)
        mean = self._onedal_estimator.mean_
        # oneDAL's variance divides by n - 1; scikit-learn's divides by n.
        variance = self._onedal_estimator.variance_ * ((n - 1) / n)
        # Constant features get exactly zero variance, as in scikit-learn.
        variance[self._onedal_estimator.min_ == self._onedal_estimator.max_] = 0.0
        self.mean_ = mean
        self.var_ = variance
        # sklearn's _is_constant_feature bound, with the input dtype's eps instead of
        # its hard-coded float64 eps.
        eps = xp.finfo(variance.dtype).eps
        constant_mask = variance <= n * eps * variance + (n * mean * eps) ** 2
        self.scale_ = _handle_zeros_in_scale(
            xp.sqrt(variance), copy=False, constant_mask=constant_mask
        )
        if not self.with_std:
            self.var_ = None
            self.scale_ = None
            if not self.with_mean:
                self.mean_ = None

        self._need_to_finalize = False

    def _onedal_partial_fit(
        self, X, y=None, sample_weight=None, queue=None, check_input=True
    ):
        xp, _, device = get_namespace_and_device(X)
        # In sklearn, check_input is used to enforce validation.
        if check_input:
            X = validate_data(
                self,
                X,
                dtype=[xp.float64, xp.float32],
                ensure_all_finite=False,
            )

        # The scalar scikit-learn's partial_fit gives; it counts in floats from 1.8.
        dtype = xp.int64
        if sklearn_check_version("1.8") and (self.with_mean or self.with_std):
            dtype = _max_precision_float_dtype(xp, device)
        self.n_samples_seen_ = xp.asarray([X.shape[0]], dtype=dtype, device=device)[0]

        # min and max only detect constant features.
        self._onedal_estimator = self._onedal_incremental_basic_statistics(
            result_options=["mean", "variance", "min", "max"]
        )

        self._onedal_estimator.partial_fit(X, queue=queue)
        self._need_to_finalize = True

    def _onedal_fit(self, X, y=None, sample_weight=None, queue=None):
        xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            dtype=[xp.float64, xp.float32],
            ensure_all_finite=False,
        )

        # Execute partial fit just once on the entire dataset.
        self._onedal_partial_fit(X, queue=queue, check_input=False)

        # Must compute the actual class attributes from the oneDAL values.
        self._onedal_finalize_fit()

        return self

    def partial_fit(self, X, y=None, sample_weight=None):
        self._validate_params()
        # Later batches go to scikit-learn, which reads the statistics directly.
        if getattr(self, "_need_to_finalize", False):
            self._onedal_finalize_fit()
        # This batch falls back, so the backend would keep only the first batch.
        if hasattr(self, "n_samples_seen_") and hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator

        dispatch(
            self,
            "partial_fit",
            {
                "onedal": self.__class__._onedal_partial_fit,
                "sklearn": _sklearn_StandardScaler.partial_fit,
            },
            X,
            y,
            sample_weight,
        )
        return self

    def fit(self, X, y=None, sample_weight=None):
        self._validate_params()
        # Clear all previous state on either branch. _reset finalizes a pending
        # oneDAL partial_fit through the scale_ property before deleting it.
        self._reset()
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator

        dispatch(
            self,
            "fit",
            {
                "onedal": self.__class__._onedal_fit,
                "sklearn": _sklearn_StandardScaler.fit,
            },
            X,
            y,
            sample_weight,
        )
        return self

    # transform and inverse_transform are inherited unchanged from scikit-learn: they
    # only use the fitted attributes, so no oneDAL override is needed.

    fit.__doc__ = _sklearn_StandardScaler.fit.__doc__
    partial_fit.__doc__ = _sklearn_StandardScaler.partial_fit.__doc__

    # Fitted attributes are finalized lazily after oneDAL partial fits.
    @property
    def mean_(self):
        if hasattr(self, "_onedal_estimator") and self._need_to_finalize:
            self._onedal_finalize_fit()
        return self._mean_

    @mean_.setter
    def mean_(self, value):
        self._mean_ = value

    @mean_.deleter
    def mean_(self):
        del self._mean_

    @property
    def var_(self):
        if hasattr(self, "_onedal_estimator") and self._need_to_finalize:
            self._onedal_finalize_fit()
        return self._var_

    @var_.setter
    def var_(self, value):
        self._var_ = value

    @var_.deleter
    def var_(self):
        del self._var_

    @property
    def scale_(self):
        if hasattr(self, "_onedal_estimator") and self._need_to_finalize:
            self._onedal_finalize_fit()
        return self._scale_

    @scale_.setter
    def scale_(self, value):
        self._scale_ = value

    @scale_.deleter
    def scale_(self):
        del self._scale_
