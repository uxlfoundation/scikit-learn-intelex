# ===============================================================================
# Copyright 2021 Intel Corporation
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
# ===============================================================================

from numbers import Integral
from warnings import warn

import numpy as np
from sklearn.decomposition import PCA as _sklearn_PCA
from sklearn.decomposition._pca import _infer_dimension
from sklearn.utils._array_api import get_namespace
from sklearn.utils.validation import check_is_fitted

from daal4py.sklearn._n_jobs_support import control_n_jobs
from daal4py.sklearn._utils import is_sparse, sklearn_check_version
from onedal._device_offload import _transfer_to_host
from onedal.decomposition import PCA as onedal_PCA
from onedal.utils._array_api import _is_numpy_namespace
from onedal.utils.validation import _num_features, _num_samples

from .._device_offload import dispatch, wrap_output_data
from .._utils import PatchingConditionsChain, register_hyperparameters
from ..base import oneDALEstimator
from ..utils._array_api import base_move_estimator_to, enable_array_api
from ..utils.validation import validate_data

if sklearn_check_version("1.9"):
    from sklearn.utils._array_api import check_same_namespace, get_namespace_and_device
else:
    from sklearn.utils.extmath import stable_cumsum


@enable_array_api
@register_hyperparameters({"fit": ("pca", "train")})
@control_n_jobs(decorated_methods=["fit", "transform", "fit_transform"])
class PCA(oneDALEstimator, _sklearn_PCA):
    __doc__ = _sklearn_PCA.__doc__
    _parameter_constraints = _sklearn_PCA._parameter_constraints

    def __init__(
        self,
        n_components=None,
        *,
        copy=True,
        whiten=False,
        svd_solver="auto",
        tol=0.0,
        iterated_power="auto",
        n_oversamples=10,
        power_iteration_normalizer="auto",
        random_state=None,
    ):
        self.n_components = n_components
        self.copy = copy
        self.whiten = whiten
        self.svd_solver = svd_solver
        self.tol = tol
        self.iterated_power = iterated_power
        self.n_oversamples = n_oversamples
        self.power_iteration_normalizer = power_iteration_normalizer
        self.random_state = random_state

    _onedal_PCA = staticmethod(onedal_PCA)
    # A second fit gives an accurate noise variance when little variance is discarded.
    _refit_for_noise_variance = True

    def _onedal_supported(self, method_name, *data):
        class_name = self.__class__.__name__
        patching_status = PatchingConditionsChain(
            f"sklearn.decomposition.{class_name}.{method_name}"
        )
        X = data[0]
        dal_ready = patching_status.and_conditions(
            [
                (not is_sparse(X), "oneDAL PCA does not support sparse data"),
            ]
        )
        if not dal_ready:
            return patching_status

        if method_name in ["fit", "fit_transform"]:
            # pulling shape of the input is required before offloading
            # due to the nature of sklearn's PCA._fit routine, which is
            # behind a ``validate_data`` call and cannot be used
            # without a performance impact
            n_samples = _num_samples(X)
            n_features = _num_features(X)
            # in the case that the code falls back to sklearn
            # self._fit_svd_solver will be clobbered in ``PCA._fit``
            # setting values in dispatching is generally forbidden, but
            # must be done in this case due to the sklearn estimator
            # design.
            self._fit_svd_solver = (
                self._select_svd_solver(n_samples, n_features)
                if self.svd_solver == "auto"
                else self.svd_solver
            )

            patching_status.and_conditions(
                [
                    (
                        n_samples > 1,
                        "oneDAL requires more than a single sample",
                    ),
                    (
                        self._fit_svd_solver in ["covariance_eigh", "full"],
                        "Only 'covariance_eigh' and 'full' solvers are supported.",
                    ),
                ]
            )
        elif method_name == "transform":
            # Can happen when calling `.set_params(whiten=True)` on a fitted object or similar.
            patching_status.and_conditions(
                [
                    (
                        not self.whiten
                        or hasattr(self, "_onedal_estimator")
                        or hasattr(self, "explained_variance_"),
                        "Cannot recreate object with 'whiten=True' without all necessary arrays",
                    ),
                ]
            )

        return patching_status

    _onedal_cpu_supported = _onedal_supported
    _onedal_gpu_supported = _onedal_supported

    def _validate_n_components(self, X):
        # This reproduces the initial n_components validation in PCA._fit_full
        # Also a maintenance burden, but is isolated for compartmentalization
        n_samples, n_features = X.shape
        if self.n_components == "mle":
            if n_samples < n_features:
                raise ValueError(
                    "n_components='mle' is only supported if n_samples >= n_features"
                )
        elif not 0 <= self.n_components <= min(n_samples, n_features):
            raise ValueError(
                "n_components=%r must be between 0 and "
                "min(n_samples, n_features)=%r with "
                "svd_solver='full'" % (self.n_components, min(n_samples, n_features))
            )

    def _postprocess_n_components(self):
        # this method extracts aspects of post-processing located in
        # PCA._fit_full which cannot be reused.
        if self.n_components == "mle":
            return _infer_dimension(
                self._onedal_estimator.explained_variance_, self.n_samples_
            )
        else:
            ratio = self._onedal_estimator.explained_variance_ratio_
            if sklearn_check_version("1.9"):
                xp, _, device = get_namespace_and_device(ratio)
                ratio_cumsum = xp.cumulative_sum(ratio)
                n_components = (
                    xp.searchsorted(
                        ratio_cumsum,
                        xp.asarray(self.n_components, device=device),
                        side="right",
                    )
                    + 1
                )
                return n_components
            else:
                if not isinstance(ratio, np.ndarray):
                    # this is suboptimal, but the implementation in sklearn is not much
                    # better/ does the same thing.
                    _, (ratio,) = _transfer_to_host(ratio)
                ratio_cumsum = stable_cumsum(ratio)
                return np.searchsorted(ratio_cumsum, self.n_components, side="right") + 1

    def _compute_noise_variance(self, n_sf_min, xp):
        # generally replicates capability seen in sklearn.PCA._fit_full
        explained_variance = self._onedal_estimator.explained_variance_
        if self._n_components_ < n_sf_min:
            if explained_variance.shape[0] == n_sf_min:
                return xp.mean(
                    xp.clip(explained_variance[self._n_components_ :], 0.0, None)
                )
            elif explained_variance.shape[0] < n_sf_min:
                # replicates capability seen in sklearn.PCA._fit_truncated
                # this is necessary as oneDAL will fit only to self.n_components
                # which leads to self.explained_variance_ not containing the
                # full information (and therefore can't replicate
                # sklearn.PCA._fit_full)
                resid_var = xp.sum(self._onedal_estimator.var_) - xp.sum(
                    explained_variance
                )
                return resid_var / (n_sf_min - self._n_components_)
        else:
            return 0.0

    def _select_svd_solver(self, n_samples, n_features):
        n_sf_min = min(n_samples, n_features)
        n_components = n_sf_min if self.n_components is None else self.n_components
        # This is matching aspects of sklearn.decomposition.PCA's ``_fit`` method
        # Must be done this way as the logic hidden behind a ``validate_data`` call
        # in sklearn cannot be reused without performance loss. This is likely to be
        # high maintenance, but is written to be as simple and straightforward as
        # possible.
        if n_features <= 1_000 and n_samples >= 10 * n_features:
            return "covariance_eigh"
        elif max(n_samples, n_features) <= 500 or n_components == "mle":
            return "full"
        elif 1 <= n_components < 0.8 * n_sf_min:
            return "randomized"
        else:
            return "full"

    def fit(self, X, y=None):
        self._validate_params()
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator

        dispatch(
            self,
            "fit",
            {
                "onedal": self.__class__._onedal_fit,
                "sklearn": _sklearn_PCA.fit,
            },
            X,
        )
        return self

    def _onedal_fit(self, X, queue=None):
        if self._fit_svd_solver == "full" and self.svd_solver == "auto":
            self._fit_svd_solver = "covariance_eigh"
            # warning should only be emitted if to be offloaded to oneDAL
            warn(
                "Sklearnex always uses `covariance_eigh` solver instead of `full` "
                "when `svd_solver` parameter is set to `auto` "
                "for performance purposes."
            )

        xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            dtype=[xp.float64, xp.float32],
            ensure_2d=True,
            copy=self._fit_svd_solver == "full",
        )

        if self.n_components is not None:
            self._validate_n_components(X)

        # unless the components are explicitly given as an integer, post-processing
        # will set the components having first trained using the minimum size of the
        # input dimensions. This is done in sklearnex and not in the onedal estimator
        n_components = (
            self.n_components if isinstance(self.n_components, Integral) else min(X.shape)
        )
        onedal_params = {
            "n_components": n_components,
            "is_deterministic": True,
            "method": "svd" if self._fit_svd_solver == "full" else "cov",
            "whiten": self.whiten,
        }
        self._onedal_estimator = self._onedal_PCA(**onedal_params)
        self._onedal_estimator.fit(X, queue=queue)

        n_sf_min = min(X.shape)
        if self._refit_for_noise_variance and n_components < n_sf_min:
            # the discarded variance is lost to rounding when it is a tiny part of the
            # total, so all eigenvalues are needed to get the noise variance
            total_var = xp.sum(self._onedal_estimator.var_)
            resid_var = total_var - xp.sum(self._onedal_estimator.explained_variance_)
            if resid_var <= xp.finfo(X.dtype).eps ** 0.5 * total_var:
                onedal_params["n_components"] = n_sf_min
                self._onedal_estimator = self._onedal_PCA(**onedal_params)
                self._onedal_estimator.fit(X, queue=queue)

        self.n_samples_ = X.shape[0]
        self.n_features_in_ = X.shape[1]

        # post-process the number of components
        if self.n_components is not None and not isinstance(self.n_components, Integral):
            n_components = self._postprocess_n_components()

        # set attributes necessary for calls to transform, will modify
        # self._onedal_estimator, and clear any previous fit models
        # Follow guidance from sklearn PCA._fit_full and copy the data
        self.n_components_ = n_components
        self.noise_variance_ = self._compute_noise_variance(
            min(self.n_samples_, self.n_features_in_), xp
        )

        # oneDAL PCA eigenvalues are not guaranteed to be >=0 and must be clipped.
        # This is likely due to accumulated numerical error in the oneDAL calculation.
        self.explained_variance_ = xp.clip(
            self._onedal_estimator.explained_variance_[:n_components], 0.0, None
        )
        self.mean_ = self._onedal_estimator.mean_

        # set other fit attributes, first by modifying the onedal_estimator
        self._onedal_estimator.components_ = self._onedal_estimator.components_[
            :n_components, ...
        ]
        self._onedal_estimator.singular_values_ = self._onedal_estimator.singular_values_[
            :n_components
        ]
        self._onedal_estimator.explained_variance_ratio_ = (
            self._onedal_estimator.explained_variance_ratio_[:n_components]
        )

        self.components_ = self._onedal_estimator.components_[:n_components, ...]
        self.singular_values_ = self._onedal_estimator.singular_values_
        self.explained_variance_ratio_ = self._onedal_estimator.explained_variance_ratio_

        # return X for use in fit_transform, as it is validated and ready
        return X

    def _create_onedal_model_from_fitted_attrs(self, whiten=None) -> None:
        if not hasattr(self, "_onedal_estimator"):
            onedal_params = {
                "n_components": self.n_components_,
                "is_deterministic": True,
                "method": "svd" if self._fit_svd_solver == "full" else "cov",
                "whiten": self.whiten if whiten is None else whiten,
            }
            self._onedal_estimator = self._onedal_PCA(**onedal_params)

        self._onedal_estimator.n_components_ = self.n_components_
        self._onedal_estimator.mean_ = self.mean_
        self._onedal_estimator.components_ = self.components_
        if hasattr(self, "explained_variance_"):
            self._onedal_estimator.explained_variance_ = self.explained_variance_
        self._onedal_estimator._create_model()

    @wrap_output_data
    def transform(self, X):
        check_is_fitted(self)
        return dispatch(
            self,
            "transform",
            {
                "onedal": self.__class__._onedal_transform,
                "sklearn": _sklearn_PCA.transform,
            },
            X,
        )

    def _onedal_transform(self, X, queue=None):
        if sklearn_check_version("1.9"):
            check_same_namespace(X, self, attribute="components_", method="transform")
        xp, _ = get_namespace(X)
        X = validate_data(
            self,
            X,
            dtype=[xp.float64, xp.float32],
            reset=False,
        )

        if not hasattr(self, "_onedal_estimator"):
            self._create_onedal_model_from_fitted_attrs()

        return self._onedal_estimator.predict(X, queue=queue)

    def _onedal_fit_transform(self, X, queue=None):
        X = self._onedal_fit(X, queue=queue)
        return self._onedal_estimator.predict(X, queue=queue)

    @wrap_output_data
    def fit_transform(self, X, y=None):
        self._validate_params()
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator
        return dispatch(
            self,
            "fit_transform",
            {
                "onedal": self.__class__._onedal_fit_transform,
                "sklearn": _sklearn_PCA.fit_transform,
            },
            X,
        )

    if not sklearn_check_version("1.9"):

        def inverse_transform(self, X):
            # sklearn does not properly input check inverse_transform using
            # ``validate_data`` (as of sklearn 1.7). Yielding the namespace
            # in this way will conform to sklearn and various inputs without
            # causing issues with dimensionality checks, array api support,
            # etc. evaluated in ``validate_data``. This is a special solution.
            xp = (
                func()
                if (func := getattr(X, "__array_namespace__", None))
                else get_namespace(X)[0]
            )

            mean = self.mean_
            if self.whiten:
                components = (
                    xp.sqrt(self.explained_variance_[:, np.newaxis]) * self.components_
                )
            else:
                components = self.components_

            if not _is_numpy_namespace(xp):
                # Force matching type to input data if possible
                components = xp.asarray(components, device=X.device)
                mean = xp.asarray(mean, device=X.device)

            return X @ components + mean

    def __sklearn_array_api_convert__(self, converter):
        out, is_fitted, is_supported_device = base_move_estimator_to(
            self, converter, ["_onedal_estimator"], "_components_"
        )
        if is_fitted and is_supported_device:
            if hasattr(self, "_onedal_estimator"):
                whiten = self._onedal_estimator.whiten
            else:
                whiten = self.whiten
            out._create_onedal_model_from_fitted_attrs(whiten=whiten)
        return out

    # set properties for deleting the onedal_estimator model if:
    # n_components_, components_, mean_ or explained_variance_ are
    # changed. This assists in speeding up multiple uses of onedal
    # transform as a model must now only be generated once.

    @property
    def n_components_(self):
        return self._n_components_

    @n_components_.setter
    def n_components_(self, value):
        if hasattr(self, "_onedal_estimator"):
            self._onedal_estimator.n_components_ = value
            self._onedal_estimator._onedal_model = None
        self._n_components_ = value

    @n_components_.deleter
    def n_components_(self):
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator
        del self._n_components_

    @property
    def components_(self):
        return self._components_

    @components_.setter
    def components_(self, value):
        if hasattr(self, "_onedal_estimator"):
            self._onedal_estimator.components_ = value
            self._onedal_estimator._onedal_model = None
        self._components_ = value

    @components_.deleter
    def components_(self):
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator
        del self._components_

    @property
    def mean_(self):
        return self._mean_

    @mean_.setter
    def mean_(self, value):
        if hasattr(self, "_onedal_estimator"):
            self._onedal_estimator.mean_ = value
            self._onedal_estimator._onedal_model = None
        self._mean_ = value

    @mean_.deleter
    def mean_(self):
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator
        del self._mean_

    @property
    def explained_variance_(self):
        return self._explained_variance_

    @explained_variance_.setter
    def explained_variance_(self, value):
        if hasattr(self, "_onedal_estimator"):
            self._onedal_estimator.explained_variance_ = value
            self._onedal_estimator._onedal_model = None
        self._explained_variance_ = value

    @explained_variance_.deleter
    def explained_variance_(self):
        if hasattr(self, "_onedal_estimator"):
            del self._onedal_estimator
        del self._explained_variance_

    fit.__doc__ = _sklearn_PCA.fit.__doc__
    transform.__doc__ = _sklearn_PCA.transform.__doc__
    fit_transform.__doc__ = _sklearn_PCA.fit_transform.__doc__

    if not sklearn_check_version("1.9"):
        inverse_transform.__doc__ = _sklearn_PCA.inverse_transform.__doc__
